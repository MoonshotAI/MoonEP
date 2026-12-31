# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Local, CUDA-free mirror of the ``moonep/planning.py`` data structures.

``MoonEPCommPlan`` and ``allocate_planning_outputs`` are ported verbatim except
they depend only on torch (device comes from ``ctx``), so this module imports
cleanly without CUDA/CuTe. The planning *kernel* itself is provided by the
``PlanningOp`` (AscendC kernel migration).

This module also defines the shape conventions of the Ascend rank/server dedup plans.
"""

from dataclasses import dataclass, field

import torch

# Default A5 domain. A3 MTE server dedup plans carry their explicit 16-rank domain.
RANKS_PER_SERVER = 8
_SUPPORTED_SERVER_WIDTHS = (RANKS_PER_SERVER, 16)


@dataclass(frozen=True, slots=True)
class MoonEPCommPlan:
    dst: torch.Tensor
    experts_to_copy: torch.Tensor
    zero_fill_ranges: torch.Tensor
    remote_stats: torch.Tensor
    N: int
    R: int
    E: int
    B: int
    NvS: int
    K: int

    # Dedup structures materialized by the dispatch builder and consumed by the
    # dispatch epilogue / combine prologue. dup_counts = [n_groups, n_dup_loffs];
    # only the compact prefix of dup_groups/dup_loffs is valid.
    # Server mode additionally stores full destination encodings and [G,D,P...]; the counts shape tells the modes apart.
    dup_groups: torch.Tensor
    dup_loffs: torch.Tensor
    dup_counts: torch.Tensor
    ranks_per_server: int = field(default=RANKS_PER_SERVER, kw_only=True)
    # Produced by PlanningOp for UDMA combine; clone() copies its immutable tables.
    combine_execution_plan: object | None = field(default=None, repr=False, compare=False)
    # Native routing writes do not advance Tensor._version. Track this plan only,
    # so rebuilding a different plan does not invalidate independent snapshots.
    _planning_generation: int = field(default=0, repr=False, compare=False)

    def __post_init__(self) -> None:
        N = int(self.N)
        R = int(self.R)
        E = int(self.E)
        B = int(self.B)
        NvS = int(self.NvS)
        server_dedup = self.dedup_mode == "server"
        assert NvS >= N and (not server_dedup or NvS == N), "invalid NvS for the selected dedup mode"
        # A5 uses eight ranks/domain; the A3 MTE server dedup backend uses sixteen.
        if server_dedup:
            if isinstance(self.ranks_per_server, bool) or not isinstance(self.ranks_per_server, int):
                raise TypeError('ranks_per_server must be an int')
            assert self.ranks_per_server in _SUPPORTED_SERVER_WIDTHS
            assert R > 0 and R % self.ranks_per_server == 0
        assert self.dst.dtype == torch.int32 and self.dst.is_contiguous()
        assert self.dst.numel() == N
        assert self.experts_to_copy.dtype == torch.int32 and self.experts_to_copy.is_contiguous()
        assert tuple(self.experts_to_copy.shape) == (R, B)
        assert self.remote_stats.dtype == torch.int32 and self.remote_stats.is_contiguous()
        assert tuple(self.remote_stats.shape) == (2,)
        assert self.zero_fill_ranges.dtype == torch.int32 and self.zero_fill_ranges.is_contiguous()
        assert tuple(self.zero_fill_ranges.shape) == (E + B, 2)
        assert self.dup_groups.dtype == torch.int32 and self.dup_groups.is_contiguous()
        assert tuple(self.dup_groups.shape) == (NvS, 3)
        assert self.dup_loffs.dtype == torch.int32 and self.dup_loffs.is_contiguous()
        dup_capacity = self.ranks_per_server * NvS if server_dedup else NvS
        count_size = R + 2 if server_dedup else 2
        assert tuple(self.dup_loffs.shape) == (dup_capacity,)
        assert self.dup_counts.dtype == torch.int32 and self.dup_counts.is_contiguous()
        assert tuple(self.dup_counts.shape) == (count_size,)

    @property
    def dedup_mode(self) -> str:
        """Distinguish the protocol from the counts shape, avoiding a separate mode field that could go stale."""
        return "server" if tuple(self.dup_counts.shape) == (self.R + 2,) else "rank"

    def clone(self) -> "MoonEPCommPlan":
        """Copy routing and any prepared combine tables locally, without communication.

        The snapshot remains bound to the same Buffer and its reusable workspace;
        overlapping combine calls on that workspace are still unsupported.
        """
        execution = self.combine_execution_plan
        if execution is not None:
            execution.validate(execution.owner_ctx, self)
            import torch_npu
            stream = torch_npu.npu.current_stream()
            stream.wait_event(execution.ready)
        snapshot = type(self)(
            dst=self.dst.clone(),
            experts_to_copy=self.experts_to_copy.clone(),
            zero_fill_ranges=self.zero_fill_ranges.clone(),
            remote_stats=self.remote_stats.clone(),
            dup_groups=self.dup_groups.clone(),
            dup_loffs=self.dup_loffs.clone(),
            dup_counts=self.dup_counts.clone(),
            N=self.N,
            R=self.R,
            E=self.E,
            B=self.B,
            NvS=self.NvS,
            K=self.K,
            _planning_generation=self._planning_generation,
            ranks_per_server=self.ranks_per_server,
        )
        if execution is not None:
            storage = execution.storage.clone()
            ready = torch_npu.npu.Event()
            ready.record(stream)
            for plan in (self, snapshot):
                for tensor in (plan.dst, plan.experts_to_copy, plan.zero_fill_ranges,
                               plan.remote_stats, plan.dup_groups, plan.dup_loffs,
                               plan.dup_counts):
                    tensor.record_stream(stream)
            execution.storage.record_stream(stream)
            storage.record_stream(stream)
            copied_execution = CombineExecutionPlan(
                storage=storage, routing_id=id(snapshot), workspace=execution.workspace,
                key=execution.key, route_stamps=tuple(map(_stamp, _routes(snapshot))),
                storage_stamp=_stamp(storage), generation=snapshot._planning_generation,
                ready=ready, owner_ctx=execution.owner_ctx,
                prepare_begin=execution.prepare_begin, prepare_end=execution.prepare_end,
                fused=execution.fused,
            )
            object.__setattr__(snapshot, 'combine_execution_plan', copied_execution)
        return snapshot


# ---- Immutable combine execution-plan ownership and validation ----
# Reuse across hidden/weight updates is allowed; routing changes require all
# ranks to prepare again, in the same collective order.
def _routes(plan):
    return (plan.dst, plan.dup_groups, plan.dup_loffs, plan.dup_counts)


def _stamp(tensor):
    try:
        version = tensor._version
    except RuntimeError:  # Inference tensors have no version counter.
        version = None
    return (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype, tensor.device, version)


def _key(ctx):
    return tuple(int(ctx[name]) for name in ('S', 'H', 'K', 'R', 'rank'))


def _execution_key(ctx):
    # Keep the five native launch arguments stable. The local cached-plan key
    # also binds the private ring ABI and workspace geometry.
    from .combine import (COMBINE_RING_PLAN_ABI, COMBINE_RING_STREAMS,
                          COMBINE_RING_DEPTH, COMBINE_RING_GROUPS_PER_PAGE)
    return (*_key(ctx), COMBINE_RING_PLAN_ABI, COMBINE_RING_STREAMS,
            COMBINE_RING_DEPTH, COMBINE_RING_GROUPS_PER_PAGE,
            int(ctx['combine_workspace'].numel()))


@dataclass
class CombineExecutionPlan:
    storage: torch.Tensor
    routing_id: int  # Avoid plan -> execution -> plan cycles retaining large tensors.
    workspace: torch.Tensor
    key: tuple
    route_stamps: tuple
    storage_stamp: tuple
    generation: int
    ready: object
    owner_ctx: dict
    prepare_begin: object = None
    prepare_end: object = None
    fused: bool = False

    def validate(self, ctx, plan):
        if (ctx.get('_comm_owner_ctx', ctx) is not self.owner_ctx
                or _execution_key(ctx) != self.key):
            raise ValueError('execution plan belongs to a different Buffer/topology/shape')
        if ctx['combine_workspace'].data_ptr() != self.workspace.data_ptr():
            raise ValueError('combine workspace changed; collectively prepare a new plan')
        if id(plan) != self.routing_id or tuple(map(_stamp, _routes(plan))) != self.route_stamps:
            raise ValueError('routing changed; all ranks must prepare a new execution plan')
        if plan._planning_generation != self.generation:
            raise ValueError('planning was rerun; all ranks must prepare a new execution plan')
        if _stamp(self.storage) != self.storage_stamp:
            raise ValueError('execution plan storage was modified')


# Optional timing hooks: record on the current stream without synchronizing.
# Benchmark code reads and reports the samples outside timed combine calls.
def begin_base_planning_timing(ctx, plan):
    import torch_npu
    stream = torch_npu.npu.current_stream()
    begin = torch_npu.npu.Event(enable_timing=True)
    end = torch_npu.npu.Event(enable_timing=True)
    ctx['_planning_timing_events'] = dict(
        begin=begin, end=end, stream=stream, routing_id=id(plan),
        generation=ctx.get('_combine_plan_generation', 0))
    begin.record(stream)


def end_base_planning_timing(ctx):
    events = ctx['_planning_timing_events']
    events['end'].record(events['stream'])


def begin_fused_combine_plan():
    import torch_npu
    stream = torch_npu.npu.current_stream()
    begin = torch_npu.npu.Event(enable_timing=True)
    end = torch_npu.npu.Event(enable_timing=True)
    begin.record(stream)
    return begin, end, stream


def prepare_combine_plan(ctx, plan, *, storage=None, fused_timing=None):
    """Attach fused planning output, or prepare explicitly hand-built routes.

    Also available for callers which construct dst/dup_* manually. All ranks
    must call after routing changes; this reads metadata only, not hidden/weights.
    """
    from .launchers import _resolve_use_udma
    if not _resolve_use_udma('combine', ctx.get('_combine_use_udma')):
        raise ValueError('execution plans require UDMA combine')
    if plan.dedup_mode != "server":
        raise ValueError(
            'combine execution plans are a server-level dedup feature; '
            'rank-level dedup uses the legacy combine kernel')
    object.__setattr__(plan, 'combine_execution_plan', None)
    fused = fused_timing is not None
    begin, end, stream = fused_timing if fused else begin_fused_combine_plan()
    tensors = _routes(plan)
    if fused:
        if storage is None:
            raise ValueError('fused planner did not return execution storage')
    else:
        storage = torch.classes.AscendMoonEP.Planning().prepare_combine_plan(
            ctx['combine_workspace'], *tensors, *_key(ctx))
    end.record(stream)
    for tensor in (storage, *tensors, ctx['combine_workspace']):
        tensor.record_stream(stream)
    execution = CombineExecutionPlan(storage, id(plan), ctx['combine_workspace'], _execution_key(ctx),
        tuple(map(_stamp, tensors)), _stamp(storage),
        plan._planning_generation, end, ctx, begin, end)
    execution.fused = fused
    object.__setattr__(plan, 'combine_execution_plan', execution)
    return execution


def _round4(n: int) -> int:
    return (n + 3) & ~3


def allocate_planning_outputs(ctx: dict):
    """Allocate a ``(MoonEPCommPlan, cu_seqlens)`` pair on ctx's NPU device.

    The plan-owned dedup tensors are allocated here; the Ascend Planning kernel
    materializes their compact prefixes together with ``dup_counts``.

    The dedup domain is a property of the Buffer, fixed at construction:
    ``ctx['dedup_mode']`` is ``"rank"`` (the default, same as the local
    rank-level code path) or ``"server"``, and ``ctx['ranks_per_server']`` is
    the compiled server size (16 on A3, 8 on A5).
    There is deliberately no per-call override: dispatching with a dedup mode
    that differs from the Buffer's would mix two workspace/layout contracts.
    Synthetic contexts that predate these keys keep the rank-level behavior.
    """
    E = ctx['E']
    B = ctx.get('B', 0)
    S = ctx['S']
    K = ctx['K']
    N = S * K
    NvS = ctx['NvS']
    R = ctx['R']
    dedup_mode = ctx.get('dedup_mode', 'rank')
    ranks_per_server = ctx.get('ranks_per_server', RANKS_PER_SERVER)
    if dedup_mode not in ('rank', 'server'):
        raise ValueError("dedup_mode must be 'rank' or 'server'")
    if isinstance(ranks_per_server, bool) or not isinstance(ranks_per_server, int):
        raise TypeError("ranks_per_server must be an int")
    if ranks_per_server <= 0:
        raise ValueError("ranks_per_server must be positive")
    server_dedup = dedup_mode == 'server'
    # Server mode addresses physical boards; an incomplete board cannot be treated as one dedup domain.
    if server_dedup:
        if ranks_per_server not in _SUPPORTED_SERVER_WIDTHS:
            raise NotImplementedError(
                "supported server domains are 8 (A5) or 16 (A3 MTE server dedup), "
                f"got {ranks_per_server}")
        if R <= 0 or R % ranks_per_server != 0:
            raise ValueError(
                f"server planning requires R divisible by {ranks_per_server}")
    if NvS < N or (server_dedup and NvS != N):
        raise ValueError("invalid NvS for the selected dedup mode")
    dev = ctx['weights_buf'].device

    # Over-allocate output tensors to a multiple of 4 and then slice, avoiding
    # an out-of-bounds full-vector write at the tail (returned shapes unchanged).
    dst = torch.empty(_round4(N), dtype=torch.int32, device=dev)[:N]
    cu_seqlens = torch.empty(_round4(E + B), dtype=torch.int32, device=dev)[:E + B]
    experts_to_copy = torch.empty(_round4(ctx['R'] * B), dtype=torch.int32, device=dev)[
        :ctx['R'] * B
    ].view(ctx['R'], B)
    zero_fill_ranges = torch.empty(
        _round4((E + B) * 2), dtype=torch.int32, device=dev
    )[:(E + B) * 2].view(E + B, 2)
    remote_stats = torch.empty(_round4(2), dtype=torch.int32, device=dev)[:2]
    dup_groups = torch.empty(
        _round4(NvS * 3), dtype=torch.int32, device=dev
    )[:NvS * 3].view(NvS, 3)
    # Only server mode enlarges the secondary list and reserves a group start for each source.
    dup_capacity = ranks_per_server * NvS if server_dedup else NvS
    count_size = R + 2 if server_dedup else 2
    dup_loffs = torch.empty(_round4(dup_capacity), dtype=torch.int32, device=dev)[:dup_capacity]
    dup_counts = torch.empty(_round4(count_size), dtype=torch.int32, device=dev)[:count_size]

    plan = MoonEPCommPlan(
        dst=dst,
        experts_to_copy=experts_to_copy,
        zero_fill_ranges=zero_fill_ranges,
        remote_stats=remote_stats,
        dup_groups=dup_groups,
        dup_loffs=dup_loffs,
        dup_counts=dup_counts,
        N=N,
        R=ctx['R'],
        E=E,
        B=B,
        NvS=NvS,
        K=K,
        ranks_per_server=ranks_per_server,
    )
    return plan, cu_seqlens
