"""Bounded, stream-ordered resource reuse for the communication benchmark."""
from collections import defaultdict
from contextlib import contextmanager
import time

import torch

WEIGHT_DTYPES = ('bf16', 'mxfp8', 'mxfp4')


def _mx_scale_shape(rows: int, cols: int) -> tuple[int, int]:
    # Quantizer pads row dim to 128 and block-32 scale col dim to 4 (16B-aligned rows).
    padded_rows = ((rows + 127) // 128) * 128
    padded_cols = (((cols + 31) // 32) + 3) // 4 * 4
    return padded_rows, padded_cols


def expert_specs(H: int, Hp: int, weight_dtype: str = 'bf16'):
    """Build (weight_spec, scale_spec) for BF16, MXFP8, or MXFP4 expert weights."""
    from moonep import ExpertSpec

    if weight_dtype == 'bf16':
        return ExpertSpec.from_gate_shape(torch.bfloat16, (Hp, H)), None
    if weight_dtype == 'mxfp8':
        weight = ExpertSpec.from_gate_shape(torch.float8_e4m3fn, (Hp, H))
        scale = ExpertSpec(
            torch.uint8,
            _mx_scale_shape(Hp, H),
            _mx_scale_shape(Hp, H),
            _mx_scale_shape(H, Hp),
        )
        return weight, scale
    if weight_dtype == 'mxfp4':
        if H % 2 or Hp % 2:
            raise ValueError(f'mxfp4 requires even H and Hp, got H={H}, Hp={Hp}')
        weight = ExpertSpec.from_gate_shape('mxfp4', (Hp, H // 2))
        scale = ExpertSpec(
            torch.uint8,
            _mx_scale_shape(Hp, H),
            _mx_scale_shape(Hp, H),
            _mx_scale_shape(H, Hp),
        )
        return weight, scale
    raise ValueError(f'Unknown weight_dtype {weight_dtype!r}; choose from {", ".join(WEIGHT_DTYPES)}')


def _init_tensor(tensor: torch.Tensor):
    if tensor.dtype in (torch.bfloat16, torch.float32):
        tensor.normal_()
    elif tensor.dtype == torch.float8_e4m3fn:
        # 0x38 is 1.0 in FP8 E4M3; avoids extra temporary float allocation.
        tensor.view(torch.uint8).fill_(0x38)
    else:
        tensor.fill_(0x55)


def source_info(ctx, plan):
    """Recover inverse token IDs for untimed validation of a dispatch."""
    nvs = ctx['NvS']
    tr = ctx['transport']
    routes = torch.empty((plan.R, plan.N), dtype=plan.dst.dtype, device=plan.dst.device)
    tr.comm.allgather(plan.dst, routes, stream=torch.cuda.current_stream().cuda_stream)
    raw = torch.where(routes >= 0, routes, -routes - 1)
    source, choice = torch.where(raw // nvs == ctx['rank'])
    result = torch.full((nvs,), -1, dtype=torch.int32, device=routes.device)
    result[(raw[source, choice] % nvs).long()] = (source * nvs + choice).int()
    return result


class BenchResources:
    """Discover the physical topology before allocating shape-dependent Buffers.

    Calls must be collective and ordered identically on the EP group. Captured
    CUDA graphs must have completed and been released before finish_case/close.

    Reuse modes:
    - ``transport`` (default): create one ``CommTransport`` per EP group and
      reuse it across all workload shapes. Reuse one ``Buffer`` and expert
      windows across all Max VIO tiers of the same shape.
    - ``buffer``: reuse ``Buffer`` within the same shape, recreate transport on
      shape change.
    - ``none``: full per-case teardown for A/B lifecycle measurements.
    """

    def __init__(self, group, R, num_sms=None, transport="auto",
                 reuse="transport", *,
                 num_contexts=0, expected_lsa_size=None, rdma_timing=None):
        if reuse not in ("none", "buffer", "transport"):
            raise ValueError(f"Unknown reuse mode: {reuse}")
        from moonep.api import _sm_budget
        from moonep.constants import DEFAULT_COMM_SMS

        self.group, self.R = group, R
        if torch.cuda.is_available():
            self.num_sms, _ = _sm_budget(num_sms)
        else:
            self.num_sms = DEFAULT_COMM_SMS if num_sms is None else num_sms
        self.transport, self.reuse = transport, reuse
        self.num_contexts = num_contexts
        self.expected_lsa_size = expected_lsa_size
        self._rdma_timing = rdma_timing
        self.shared_transport = None
        self.buffer = self.shape = self.external = None
        self.pending = defaultdict(float)
        self.total = defaultdict(float)
        self.counts = defaultdict(int)

    @contextmanager
    def timed(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.pending[name] += elapsed
            self.total[name] += elapsed
            self.counts[name] += 1

    def take_timings(self):
        result = dict(self.pending)
        self.pending.clear()
        return result

    def _validate_topology(self, tr):
        if self.transport == "rdma" and not tr.enabled:
            raise ValueError("RDMA benchmarking requires more than one domain")
        if self.transport == "nvlink" and tr.enabled:
            raise ValueError("NVLink benchmarking requires a single physical domain")
        if self.expected_lsa_size is not None:
            expected_domains = self.R // self.expected_lsa_size
            if (tr.lsa_size, tr.num_domains) != (self.expected_lsa_size, expected_domains):
                raise RuntimeError(
                    f"Physical NCCL topology mismatch: expected LSA={self.expected_lsa_size}, "
                    f"got LSA={tr.lsa_size}, num_domains={tr.num_domains}. "
                    "Check GPU placement and NCCL_MNNVL_CLIQUE_ID."
                )

    @property
    def lsa_size(self):
        return self._ensure_transport().lsa_size

    def _ensure_transport(self):
        if self.shared_transport is None:
            from moonep.transport import CommTransport

            with self.timed("transport_create"):
                self.shared_transport = CommTransport(
                    self.group,
                    num_sms=self.num_sms,
                    num_contexts=self.num_contexts,
                    timing=self._rdma_timing,
                )
            try:
                self._validate_topology(self.shared_transport)
                # A later shape may recreate the transport after quotas have
                # been computed. Require the same topology throughout the sweep.
                self.expected_lsa_size = self.shared_transport.lsa_size
            except BaseException:
                self.close()
                raise
        return self.shared_transport

    def prepare(self, S, H, K, E, Hp, *, weight_dtype="bf16", need_grad=True,
                token_quotas=None):
        from moonep import Buffer, ExpertSpec

        quotas_key = tuple(token_quotas) if token_quotas is not None else None
        shape = (S, H, K, E, Hp, weight_dtype, bool(need_grad), quotas_key)
        if self.buffer is not None and self.shape == shape:
            return self.buffer
        self.release_buffer()
        shared_tr = self._ensure_transport()
        weight_spec, scale_spec = expert_specs(H, Hp, weight_dtype)
        grad_spec = ExpertSpec(torch.float32) if need_grad else None
        with self.timed("buffer_create"):
            self.buffer = Buffer(
                S, H, K, E, self.R, num_sms=self.num_sms, group=self.group,
                token_quotas=token_quotas,
                weight=weight_spec,
                grad=grad_spec,
                scale=scale_spec,
                explicitly_destroy=True,
                _shared_transport=shared_tr,
            )
        self.shape = shape
        return self.buffer

    def experts(self, *, need_grad=None):
        """Allocate once per shape; restore the original inputs each case."""
        from moonep import ExpertPool

        _, H, _, E, Hp, _, _, _ = self.shape
        epn = E // self.R
        layout = self.buffer._expert_layout
        alloc_grad = (layout.grad is not None) if need_grad is None else (bool(need_grad) and layout.grad is not None)
        if self.external is None:
            with self.timed("expert_create"):
                weight_shapes = tuple((epn, *s) for s in layout.weight.shapes)
                weights = tuple(torch.empty(shape, dtype=layout.weight.dtype, device='cuda') for shape in weight_shapes)
                grad_shapes = ((epn, Hp, H), (epn, Hp, H), (epn, H, Hp)) if alloc_grad else None
                grads = (
                    tuple(torch.empty(shape, dtype=torch.float32, device='cuda') for shape in grad_shapes)
                    if grad_shapes is not None else None
                )
                scale_shapes = tuple((epn, *s) for s in layout.scale.shapes) if layout.scale is not None else None
                scales = (
                    tuple(torch.empty(shape, dtype=layout.scale.dtype, device='cuda') for shape in scale_shapes)
                    if scale_shapes is not None else None
                )
                pools = tuple(ExpertPool(w.shape, w.dtype, self.group) for w in weights)
                scale_pools = (tuple(ExpertPool(s.shape, s.dtype, self.group) for s in scales)
                               if scales is not None else None)
                reduce = (tuple(ExpertPool(g.shape, g.dtype, self.group) for g in grads)
                          if grads is not None else None)
                self.buffer.prepare_expert_pools((*pools, *(scale_pools or ()), *(reduce or ())))
                self.external = weights, pools, scales, scale_pools, grads, reduce
        elif not alloc_grad and self.external[4] is not None:
            # Retire idle grad tensors and reduce pools (e.g. when PM reuses a
            # Phase 1 Buffer without grad_reduce) while keeping the Buffer intact.
            weights, pools, scales, scale_pools, _, reduce = self.external
            self.buffer.release_expert_pools(reduce)
            self.external = weights, pools, scales, scale_pools, None, None
            del reduce
            torch.cuda.empty_cache()
        weights, pools, scales, scale_pools, grads, reduce = self.external
        for weight in weights:
            _init_tensor(weight)
        if alloc_grad and grads is not None:
            for grad, target in zip(grads, reduce):
                grad.zero_()
                target.local.normal_()
        if scales is not None:
            for scale in scales:
                _init_tensor(scale)
        return self.external

    def release_buffer(self):
        if self.buffer is None:
            return
        with self.timed("buffer_destroy"):
            self.buffer.destroy()
        self.buffer = None
        self.external = None
        self.shape = None
        if self.reuse != "transport":
            self._release_transport()

    def finish_case(self):
        if self.reuse == "none":
            self.release_buffer()
        elif self.buffer is not None and self.external is not None:
            self.buffer.release_captured_plans()

    def close(self):
        self.release_buffer()
        self._release_transport()

    def _release_transport(self):
        if self.shared_transport is not None:
            with self.timed("transport_destroy"):
                self.shared_transport.destroy()
            self.shared_transport = None
