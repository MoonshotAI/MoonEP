"""
MoonEP Top-level API.

Each of R EP ranks routes S input tokens to K experts per token. E is the
total number of experts, epn = ceil(E/R) is the number of replica slots per
rank, H is the hidden size and H' is the expert FFN intermediate size.

By default each rank receives exactly S*K routed rows before padding.
With custom token_quotas, rank r receives at most q[r] such rows.
For C = buffer.max_token_quota and p = token_padding, the dispatch output
capacity on every rank is NvS = align_up(C + 2 * epn * (p - 1), p).
Only rows [0, cu_seqlens[-1]) belong to the local padded expert groups.

Usage:
    buffer = Buffer(S, H, K, E, num_ep_ranks,
                    weight=ExpertSpec.from_tensors(local_gate_weight, local_up_weight, local_down_weight), grad=ExpertSpec(torch.float32))

    # dispatch fwd
    hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buffer.dispatch(
        hidden_sh, route_weights_sk, topk_experts_sk, tokens_per_expert,
    )
    buffer.prefetch_weight(
        plan=plan,
        local_gate_weight=local_gate_weight,
        local_up_weight=local_up_weight,
        local_down_weight=local_down_weight,
        gate_prefetch_buffer=gate_prefetch_buffer,
        up_prefetch_buffer=up_prefetch_buffer,
        down_prefetch_buffer=down_prefetch_buffer,
    )

    # combine fwd
    output_sh, gathered_route_weights_sk, _ = buffer.combine(
        plan=plan,
        hidden_nvsh=expert_output_nvsh,
        route_weights_nvs=route_weights_nvs,
    )

    # combine bwd: re-dispatch the output grad with the saved plan
    grad_expert_output_nvsh, _, _, _ = buffer.dispatch(grad_output_sh, plan=plan)

    # dispatch bwd: combine the hidden grad back to token-major, and reduce
    # duplicated experts' weight grads to their home ranks
    grad_hidden_sh, _, _ = buffer.combine(plan=plan, hidden_nvsh=grad_hidden_nvsh)
    buffer.reduce_grad(
        plan=plan,
        local_gate_grad=local_gate_grad,
        local_up_grad=local_up_grad,
        local_down_grad=local_down_grad,
        gate_reduce_buffer=gate_reduce_buffer,
        up_reduce_buffer=up_reduce_buffer,
        down_reduce_buffer=down_reduce_buffer,
    )

    buffer.destroy()
"""

from collections.abc import Sequence
from contextlib import ExitStack, nullcontext, suppress
import logging
import warnings

import torch
import torch.distributed as dist

from . import mxfp8
from ._handle import MoonEPHandle
from ._launch_order import LaunchOrder

from .buffer import (
    ExpertPool,
    _collective_setup,
    _require_nccl_group,
)
from .expert_layout import ExpertLayout, ExpertSpec, _expert_range
from .constants import DEFAULT_COMM_SMS, KIDX_BITS, MAX_PLANNING_EXPERTS
from .planning import (
    MoonEPCommPlan,
    allocate_planning_outputs,
    launch_planning,
)
from .inter_rank_sync import launch_inter_rank_sync
from .dispatch import NvlinkDispatch
from .dispatch_epilogue import launch_dispatch_epilogue
from .combine import prepare_combine
from .combine_prologue import launch_combine_prologue
from .transport import CommTransport, CommWindow, WindowTensor, _validate_num_contexts

logger = logging.getLogger(__name__)
_META_REGION_ALIGN = 128


def _align_up(x: int, alignment: int) -> int:
    """Round x up to a multiple of alignment."""
    return ((x + alignment - 1) // alignment) * alignment


def _drain_failed_launch(stream, origin):
    """Keep inputs live until pending work finishes, or rejoin the capture."""
    if not torch.cuda.is_current_stream_capturing():
        try:
            stream.synchronize()
            return
        except RuntimeError:
            pass
    if stream != origin:
        with suppress(RuntimeError):
            origin.wait_stream(stream)


def _log_context_buffer_size(ctx: dict, windows: set[CommWindow]) -> None:
    if ctx['rank'] != 0 or not logger.isEnabledFor(logging.INFO):
        return

    def cuda_storages(values):
        return {t.untyped_storage() for t in values if isinstance(t, torch.Tensor) and t.is_cuda}

    def format_nbytes(nbytes: int) -> str:
        for unit, size in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
            if nbytes >= size:
                return f"{nbytes / size:.2f} {unit} ({nbytes} B)"
        return f"{nbytes} B"

    rdma = ctx['rdma'] is not None
    log_lines = [
        f"MoonEP comm buffer sizes: {'RDMA' if rdma else 'NVLink'}, rank 0, after Buffer construction",
        "  config                 : "
        f"R={ctx['R']}, S={ctx['S']}, H={ctx['H']}, E={ctx['num_experts']}, "
        f"K={ctx['K']}, NvS={ctx['NvS']}",
        "  sm_count               : "
        f"num_sms={ctx['num_sms']}, num_sms_dedup={ctx['num_sms_dedup']}",
    ]

    def log_size(label, nbytes):
        log_lines.append(f"  {label:<23}: {format_nbytes(nbytes)}")

    mapped = (ctx['hidden_buf'], ctx['meta_buf'])
    scratch = cuda_storages(ctx.values()) - cuda_storages(mapped)
    bindings = dict(ctx['comm_windows'])
    planner = ctx['planner']
    owners = [planner, planner.histogram, ctx['prefetch'], ctx['grad_reduce']]
    if rdma:
        owners.extend([ctx['rdma_dispatch'], ctx['rdma_combine']])
        bindings.update({
            'combine_send': ctx['rdma_combine'].send,
            'combine_recv': ctx['rdma_combine'].recv,
        })
    else:
        owners.append(ctx['nvlink_dispatch'])
    bindings['planner_histogram'] = planner.histogram.buffer
    for owner in owners:
        if owner is not None:
            scratch.update(cuda_storages(vars(owner).values()))

    # Buffer construction records its own windows even when the transport is shared.
    # A single padded backing can serve several tensor views and operator roles.
    window_roles = {w.backing.untyped_storage(): [] for w in windows}
    for name, binding in bindings.items():
        roles = window_roles.get(binding.window.backing.untyped_storage())
        if roles is not None:
            roles.append(name)
    scratch.difference_update(window_roles)
    comm_bytes = sum(storage.nbytes() for storage in window_roles)
    log_size("registered_window_size", comm_bytes)
    for storage, roles in sorted(window_roles.items(), key=lambda item: item[1]):
        label = ' / '.join(roles) or 'unnamed'
        if label in ('hidden', 'meta'):
            label += '_buffer_size'
        log_size(f"  {label}", storage.nbytes())

    scratch_bytes = sum(storage.nbytes() for storage in scratch)
    log_size("local_temp_buffer_size", scratch_bytes)
    log_size("total_size", comm_bytes + scratch_bytes)
    scope = "Buffer windows + local scratch (excludes ExpertPool and NCCL internal allocations)"
    log_lines.append(f"  {'scope':<23}: {scope}")
    logger.info("\n".join(log_lines))


def _sm_budget(num_sms: int | None) -> tuple[int, int]:
    if num_sms is not None:
        if not isinstance(num_sms, int) or isinstance(num_sms, bool):
            raise TypeError(
                f"num_sms must be an int >= 4, got "
                f"{type(num_sms).__name__}"
            )
        if num_sms < 4:
            raise ValueError(f"num_sms must be >= 4, got {num_sms}")

    max_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if num_sms is None:
        num_sms = min(DEFAULT_COMM_SMS, max_sms)
    if num_sms < 4:
        raise ValueError(
            f"num_sms ({num_sms}) must be >= 4 (device SM count is {max_sms})"
        )
    if num_sms > max_sms:
        raise ValueError(
            f"num_sms ({num_sms}) must not exceed the device SM count "
            f"({max_sms})"
        )

    return num_sms, max_sms


def _normalize_token_quotas(
    token_quotas: Sequence[int] | torch.Tensor | None,
    R: int,
    N: int,
    max_token_quota: int | None = None,
) -> tuple[tuple[int, ...], int]:
    """Return the default quotas and the fixed capacity for future dispatches."""
    int32_max = 2**31 - 1
    if token_quotas is None:
        raw = [N] * R
    elif isinstance(token_quotas, torch.Tensor):
        if token_quotas.ndim != 1:
            raise ValueError(
                f"token_quotas tensor must be 1D of length {R}, got shape {tuple(token_quotas.shape)}"
            )
        if token_quotas.dtype == torch.bool or token_quotas.is_floating_point() or token_quotas.is_complex():
            raise TypeError(
                f"token_quotas tensor must have an integer dtype, got {token_quotas.dtype}"
            )
        raw = token_quotas.detach().cpu().tolist()
    elif isinstance(token_quotas, Sequence) and not isinstance(token_quotas, (str, bytes, bytearray)):
        raw = list(token_quotas)
    else:
        raise TypeError(
            f"token_quotas must be a Sequence[int], 1D integer torch.Tensor, or None, "
            f"got {type(token_quotas).__name__}"
        )

    if len(raw) != R:
        raise ValueError(f"token_quotas length ({len(raw)}) must equal num_ep_ranks ({R})")

    parsed: list[int] = []
    for idx, q in enumerate(raw):
        if not isinstance(q, int) or isinstance(q, bool):
            raise TypeError(
                f"token_quotas[{idx}] must be an int, got {type(q).__name__}"
            )
        if q < 0:
            raise ValueError(f"token_quotas[{idx}] must be non-negative, got {q}")
        if q > int32_max:
            raise ValueError(
                f"token_quotas[{idx}] ({q}) exceeds int32 max ({int32_max})"
            )
        parsed.append(q)

    total = sum(parsed)
    min_total = R * N
    if total < min_total:
        raise ValueError(
            f"sum(token_quotas) ({total}) must be >= R*S*K ({min_total})"
        )
    if total > int32_max:
        raise ValueError(
            f"sum(token_quotas) ({total}) exceeds int32 max ({int32_max})"
        )
    max_quota = max(parsed)
    if (R - 1) * max_quota > total:
        raise ValueError(
            f"token_quotas violates (R - 1) * max(token_quotas) <= sum(token_quotas) "
            f"({R - 1} * {max_quota} = {(R - 1) * max_quota} > {total} for R={R}; "
            f"equivalently sum_r(1 - q_r / q_max) <= 1) "
            f"required to guarantee at most epn redundant experts per rank"
        )
    if max_token_quota is None:
        max_token_quota = max_quota
    elif not isinstance(max_token_quota, int) or isinstance(max_token_quota, bool):
        raise TypeError("max_token_quota must be an integer")
    elif not max_quota <= max_token_quota <= int32_max:
        raise ValueError(f"max_token_quota must be in [{max_quota}, {int32_max}], got {max_token_quota}")
    return tuple(parsed), max_token_quota


def _check_collective_token_quotas(
    quotas: tuple[int, ...],
    capacity: int,
    group: "dist.ProcessGroup | None",
) -> None:
    """Verify all EP ranks agree on the defaults and the communication layout."""
    world_size = dist.get_world_size(group=group)
    if world_size <= 1:
        return
    gathered = [None] * world_size
    dist.all_gather_object(gathered, (quotas, capacity), group=group)
    ref = gathered[0]
    for r, val in enumerate(gathered[1:], start=1):
        if val != ref:
            raise ValueError(
                f"All EP ranks must agree on token_quotas and max_token_quota "
                f"(rank 0 has {ref}; rank {r} has {val})"
            )


def _create_context(
    S: int,
    H: int,
    K: int,
    E: int,
    num_ep_ranks: int,
    num_sms: int,
    max_sms: int,
    token_padding: int = 128,
    group: "dist.ProcessGroup | None" = None,
    transport: CommTransport | None = None,
    meta_regions: dict[str, tuple[int, torch.dtype]] | None = None,
    *,
    token_quotas: tuple[int, ...],
    max_token_quota: int,
    shared_hidden: WindowTensor | None = None,
    capacity_pool: bool = False,
) -> dict:
    """Pre-allocate NCCL window communication buffers and local planning scratch.

    Here E is the padded expert slot count, so epn = E // num_ep_ranks.
    The hidden window has logical shape [NvS, H] in BF16. The int32 view
    of the metadata window starts with NvS FP32 route weights followed
    by NvS duplicate links at LINKS_OFF. The remaining aligned regions
    hold the histogram and operator workspaces.
    VMM alignment applies to the backing allocations only.
    """
    assert transport is not None, "_create_context requires a live NCCL transport"
    rdma = transport if transport.enabled else None
    device = torch.cuda.current_device()
    rank = dist.get_rank(group=group)
    R = num_ep_ranks
    assert R == dist.get_world_size(group=group), (
        f"num_ep_ranks ({R}) must equal group world size "
        f"({dist.get_world_size(group=group)})"
    )
    N = S * K
    dev = f"cuda:{device}"
    num_sms_dedup = max_sms

    epn = E // R
    assert E % R == 0, f"E ({E}) must be divisible by R ({R})"
    assert isinstance(token_padding, int) and token_padding > 0, \
        f"token_padding must be a positive int, got {token_padding}"

    _check_collective_token_quotas(token_quotas, max_token_quota, group)

    # All ranks reserve the largest quota plus padding for up to epn home
    # groups and epn replicas. Each group adds at most token_padding - 1 rows.
    # Align the full capacity for tiled operators. The local padded groups
    # end at cu_seqlens[-1], which can be smaller than NvS.
    token_padding_extra = (token_padding - 1) * 2 * epn
    NvS = _align_up(max_token_quota + token_padding_extra, token_padding)

    # ================================================================
    # Planning int32 range guards
    # ================================================================
    int32_max = 2**31 - 1
    assert 0 < N < int32_max, (
        "planning requires 0 < S*K < int32_max: "
        f"S={S}, K={K}, S*K={N}, int32_max={int32_max}"
    )
    nvs_max = (1 << (32 - 1 - KIDX_BITS)) - 1
    if NvS > nvs_max:
        raise ValueError(
            f"NvS ({NvS}) derived from max_token_quota ({max_token_quota}) exceeds "
            f"primary_packed encoding limit ({nvs_max})"
        )
    if R * NvS > int32_max:
        raise ValueError(
            "dst linear rank/offset encoding would overflow CuTe Int32 arithmetic: "
            f"R={R}, S={S}, K={K}, max_token_quota={max_token_quota}, "
            f"NvS={NvS}, R*NvS={R * NvS}, int32_max={int32_max}"
        )

    # Unified meta layout for both NVLink (D == 1) and RDMA (D > 1):
    #   [0, NvS):                weights (fp32, alias as int32)
    #   [LINKS_OFF, +NvS):       duplicate token links published by fresh dispatch
    WEIGHTS_OFF = 0
    links_off = _align_up(NvS, 4)
    meta_chunk_logical = links_off + NvS

    assert meta_chunk_logical <= int32_max, f"per-rank metadata size exceeds int32: {meta_chunk_logical}"

    if meta_regions:
        meta_bytes = meta_chunk_logical * 4
        cursor = meta_bytes
        packed = []
        for name, (nbytes, dtype) in meta_regions.items():
            off = _align_up(cursor, _META_REGION_ALIGN)
            packed.append((name, off, nbytes, dtype))
            cursor = off + nbytes
    if shared_hidden is None:
        hidden_binding = transport.allocate((NvS, H), torch.bfloat16)
    else:
        # All peers address the same registered window at offset zero. Derive
        # the prefix from this tier's padded row count, not the raw S * K.
        prefix = shared_hidden.tensor[:NvS]
        if shared_hidden.offset or prefix.shape != (NvS, H) or prefix.dtype != torch.bfloat16:
            raise ValueError("shared hidden window cannot cover this capacity")
        hidden_binding = shared_hidden.window.bind(prefix)
    try:
        meta_alloc = (transport.allocate((cursor,), torch.uint8) if meta_regions
                      else transport.allocate((meta_chunk_logical,), torch.int32))
    except BaseException:
        # The transport unregisters the first window. Do not pin its storage in the traceback.
        hidden_binding = None
        raise

    if meta_regions:
        meta_window = meta_alloc.window
        meta_backing = meta_window.backing
        comm_windows = {
            'hidden': hidden_binding,
            'meta': meta_window.bind(meta_backing[:meta_bytes].view(torch.int32)),
        }
        for name, off, nbytes, dtype in packed:
            comm_windows[name] = meta_window.bind(meta_backing[off:off + nbytes].view(dtype))
    else:
        comm_windows = {'hidden': hidden_binding, 'meta': meta_alloc}
    hidden_buf = comm_windows['hidden'].tensor
    meta_buf = comm_windows['meta'].tensor

    dist.barrier(group=group)

    # ================================================================
    # Local buffers
    # ================================================================
    # A local OOM must not let peers start the next tier's collective setup.
    with (_collective_setup(group, "Allocate capacity tier scratch") if capacity_pool else nullcontext()):
        grid_sync_bar = torch.zeros(1, dtype=torch.int32, device=dev)
        rank_token_quotas = torch.tensor(token_quotas, dtype=torch.int32, device=dev)
        builder_bar = torch.zeros(2, dtype=torch.int32, device=dev)
        singleton_cursor = torch.zeros(1, dtype=torch.int32, device=dev)
        if rdma is None:
            dispatch_counter = torch.zeros(1, dtype=torch.int32, device=dev)
            combine_counter = torch.zeros(1, dtype=torch.int32, device=dev)

    ctx = {
        'rank': rank,
        'group': group,
        'R': R, 'E': E, 'S': S, 'K': K, 'H': H,
        'N': N, 'NvS': NvS,
        'NvS_capacity': max_token_quota,
        'token_quotas': token_quotas,
        'rank_token_quotas': rank_token_quotas,
        'num_sms': num_sms,
        'num_sms_dedup': num_sms_dedup,
        'token_padding': token_padding,
        'device': device,
        # NCCL window-backed comm buffers (local views)
        'hidden_buf': hidden_buf,
        'meta_buf': meta_buf,
        # Meta layout
        'WEIGHTS_OFF': WEIGHTS_OFF,
        'LINKS_OFF': links_off,
        'grid_sync_bar': grid_sync_bar,
        'builder_bar': builder_bar,
        'singleton_cursor': singleton_cursor,
        # Local views
        'hidden_buf_local': hidden_buf,
        'weights_buf_local': meta_buf[WEIGHTS_OFF:WEIGHTS_OFF + NvS],
        'transport': transport,
        'rdma': rdma,
        'comm_windows': comm_windows,
        'captured_frames': {},
    }
    if rdma is None:
        ctx['dispatch_counter'] = dispatch_counter
        ctx['combine_counter'] = combine_counter
    return ctx


class Buffer:
    """MoonEP communication buffer owner.

    A Buffer owns the NVLink/VMM communication buffers, local scratch tensors,
    and the async communication stream used by dispatch/prefetch/combine/reduce. Call
    ``destroy()`` before tearing down the process group.

    Submit collectives in the same order on all ranks, including across Buffers.
    Keep construction and destruction separate from concurrent launches.
    Buffers on the same process group and device order their launches in eager
    mode and within each CUDA graph capture. Explicitly order graph replays
    with other replays and eager calls, and order overlapping process groups.
    """

    _launch_order: LaunchOrder | None = None
    _capacity_owner: "Buffer | None" = None
    _capacity_stream: torch.cuda.Stream | None = None

    @classmethod
    def create_capacity_pool(
        cls,
        capacities: Sequence[int],
        H: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        *,
        weight: ExpertSpec,
        grad: ExpertSpec | None = None,
        allocator=None,
        group: "dist.ProcessGroup | None" = None,
        num_sms: int | None = None,
        token_padding: int = 128,
        explicitly_destroy: bool = True,
        comm_stream_priority: int = -1,
    ) -> dict[int, "Buffer"]:
        """Build one BF16 inference Buffer per distinct per-rank token capacity.

        All ranks must supply the same capacities and use the same tier for each
        collective. The largest Buffer owns the transport and hidden window.
        Smaller tiers bind prefixes of that window and keep private metadata,
        planning and scratch space. Destroy all smaller tiers before the owner,
        in the same order on all ranks.

        Only single-domain, eager, synchronous copy-out on the creating CUDA
        stream is supported. Never use a communication buffer view as persistent
        storage across calls to any tier.
        """
        _require_nccl_group(group)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct capacity pools outside CUDA Graph capture")
        # Agree before registering any windows, including when just one rank
        # supplied invalid capacities or an unsupported expert format.
        error = None
        if (not isinstance(capacities, Sequence) or isinstance(capacities, (str, bytes, bytearray)) or not capacities
                or any(type(s) is not int or s <= 0 for s in capacities)):
            error = "capacities must be a nonempty sequence of positive integers"
        elif grad is not None or not isinstance(weight, ExpertSpec) or weight.dtype != torch.bfloat16:
            error = "capacity pools require BF16 inference with grad=None"
        world = dist.get_world_size(group=group)
        tiers = tuple(sorted(set(capacities))) if error is None else ()
        config = (tiers, H, K, E, num_ep_ranks, num_sms, token_padding,
                  weight.shapes if error is None else None)
        gathered = [None] * world
        dist.all_gather_object(gathered, config, group=group)
        if error is not None:
            raise ValueError(error)
        if num_ep_ranks != world or any(other != config for other in gathered):
            raise ValueError("all EP ranks must agree on capacity pool configuration")

        kwargs = {
            "weight": weight, "grad": grad, "group": group, "num_sms": num_sms,
            "token_padding": token_padding, "explicitly_destroy": explicitly_destroy,
            "comm_stream_priority": comm_stream_priority, "_capacity_stream": torch.cuda.current_stream(),
        }
        with ExitStack() as cleanup:
            owner = cls(tiers[-1], H, K, E, num_ep_ranks, allocator=allocator, **kwargs)
            cleanup.callback(owner.destroy)
            buffers = {tiers[-1]: owner}
            for capacity in reversed(tiers[:-1]):
                view = cls(capacity, H, K, E, num_ep_ranks, _shared_transport=owner._transport,
                           _capacity_owner=owner, **kwargs)
                cleanup.callback(view.destroy)
                buffers[capacity] = view
            cleanup.pop_all()
        return buffers

    def __init__(
        self,
        S: int,
        H: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        num_sms: int | None = None,
        token_padding: int = 128,
        group: "dist.ProcessGroup | None" = None,
        comm_stream_priority: int = -1,
        *,
        token_quotas: Sequence[int] | torch.Tensor | None = None,
        max_token_quota: int | None = None,
        explicitly_destroy: bool = False,
        weight: ExpertSpec,
        grad: ExpertSpec | None,
        scale: ExpertSpec | None = None,
        num_contexts: int = 0,
        allocator=None,
        _rdma_timing=None,
        _shared_transport: CommTransport | None = None,
        _capacity_owner: "Buffer | None" = None,
        _capacity_stream: torch.cuda.Stream | None = None,
    ):
        """Allocate and hold all communication buffers.

        Args:
            weight: ExpertSpec for BF16, FP8, or packed MXFP4 expert weights.
            grad: ExpertSpec(torch.float32) for training or None for inference.
            scale: optional ExpertSpec with dtype and physical per-expert scale shapes.
            S: input tokens per rank.
            H: hidden size.
            K: routed top-k per token.
            E: total real experts, at least num_ep_ranks. Rank r owns IDs in [r*E//R, (r+1)*E//R).
                Every rank can receive ceil(E/R) remote expert replicas.
                Both NVLink and RDMA require ceil(E/R) * R <= 4096.
            num_ep_ranks: EP group size (R); must equal the group world size.
            num_sms: SM budget for communication, at least 4 and at most the
                device SM count. RDMA planning, dispatch, combine, weight
                prefetch, and gradient reduce each launch this many CTAs (with
                four dispatch/combine channels per SM). None defaults to the
                smaller of 16 and the device SM count.
            token_padding: each non-empty VM group is padded to a multiple
                of this many rows. With ``p = token_padding``, ``epn = ceil(E/R)``
                and ``C = self.max_token_quota``, the output capacity on every rank
                is ``NvS = align_up(C + 2 * epn * (p - 1), p)``.
            group: torch.distributed process group with a CUDA NCCL backend
                (e.g. ``'nccl'`` or ``'cpu:gloo,cuda:nccl'``); None uses the
                default group. CPU-only / ``'gloo'`` groups are not supported.
                Must be called after ``init_process_group``.
            comm_stream_priority: priority of the async comm stream; the
                default -1 gives it higher priority than the main stream.
            token_quotas: default upper bounds on routed rows received per rank
                before padding. None gives each rank exactly ``S * K`` rows.
                All EP ranks must supply the same valid length-R sequence or
                1D tensor of non-negative integers. Local validation precedes
                the collective check, so one invalid input can leave peers waiting.
                The bounds ``sum(q) >= R * S * K`` and ``(R - 1) * max(q) <= sum(q)``
                guarantee that at most ``epn`` replicas per rank suffice.
            max_token_quota: reserve this many unpadded rows per rank for
                per-dispatch quotas. Defaults to the largest default quota.
                All EP ranks must reserve the same capacity.
            allocator: optional callable receiving a padded byte count and returning a fresh
                aligned NCCL-compatible 1D CUDA uint8 tensor on the current device. Only
                window allocations use it. MoonEP still owns registration and teardown.
            explicitly_destroy: if True, warn (instead of auto-destroying)
                when the Buffer is garbage-collected without ``destroy()``.
            num_contexts: 0 (default) discovers the NCCL topology. A single LSA
                team uses NVLink without configuring GIN contexts. For multi-domain
                RDMA, 0 selects a budget of 17 on ConnectX-8, 33 on ConnectX-7, or
                65 if neither adapter is detected. Automatic combine and prefetch
                can use up to 32 contexts on ConnectX-8, one per communication
                CTA. A positive integer sets a common upper bound for all
                operators. All EP ranks must agree on the budgets.
        """
        assert E >= num_ep_ranks > 0, f"MoonEP requires E >= EP > 0, got E={E}, EP={num_ep_ranks}"
        slot_count = _align_up(E, num_ep_ranks)
        if slot_count > MAX_PLANNING_EXPERTS:
            raise ValueError(
                f"E={E}, R={num_ep_ranks} require {slot_count} padded expert slots, "
                f"exceeding the planner limit of {MAX_PLANNING_EXPERTS}"
            )
        assert isinstance(comm_stream_priority, int), (
            f"comm_stream_priority must be an int, got "
            f"{type(comm_stream_priority).__name__}"
        )
        normalized_quotas, capacity = _normalize_token_quotas(
            token_quotas, num_ep_ranks, S * K, max_token_quota
        )
        self._expert_layout = ExpertLayout(H, weight, grad, scale)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct Buffer before CUDA Graph capture")
        self.explicitly_destroy = explicitly_destroy
        self.comm_stream_priority = comm_stream_priority
        self._comm_stream: torch.cuda.Stream | None = None
        self._ctx = None
        self._destroyed = False
        self._transport = None
        self._owns_transport = True
        self._capacity_owner = _capacity_owner
        self._capacity_stream = _capacity_stream
        self._buffer_windows: set[CommWindow] = set()
        self._expert_pools: dict[ExpertPool, WindowTensor] = {}
        existing_windows: set[CommWindow] = set()
        try:
            num_sms, max_sms = _sm_budget(num_sms)
            _validate_num_contexts(num_contexts)
            resolved_group = _require_nccl_group(group)
            if _shared_transport is not None:
                if allocator is not None:
                    raise ValueError("supply the allocator on the shared transport instead")
                if not isinstance(_shared_transport, CommTransport):
                    raise TypeError("_shared_transport must be a CommTransport instance")
                if _shared_transport.closed:
                    raise RuntimeError("_shared_transport has been destroyed")
                if _shared_transport.group is not group or _shared_transport.world_size != num_ep_ranks:
                    raise ValueError("_shared_transport group/world_size must match Buffer")
                if _shared_transport.device != torch.cuda.current_device():
                    raise ValueError("_shared_transport device must match current CUDA device")
                if _shared_transport.enabled:
                    from .constants import RDMA_CHANNELS_PER_SM
                    if _shared_transport.num_channels != RDMA_CHANNELS_PER_SM * num_sms:
                        raise ValueError("_shared_transport num_channels does not match num_sms")
                self._transport = _shared_transport
                self._owns_transport = False
            else:
                self._transport = CommTransport(
                    group, num_sms=num_sms, num_contexts=num_contexts, timing=_rdma_timing,
                    allocator=allocator,
                )
            existing_windows = (
                set(self._transport._windows.values())
                if not self._owns_transport
                else set()
            )
            if _capacity_stream is not None and self._transport.enabled:
                raise RuntimeError("capacity pools require one NVLink domain")
            from .planning.exchange import ExchangeLayout
            from .planning.planner import RdmaPlanner
            from .rdma_prefetch import RdmaPrefetch
            from .rdma_grad_reduce import RdmaGradReduce

            layout = self._expert_layout
            plan_ctx = {
                'transport': self._transport, 'rdma': self._transport,
                'E': slot_count, 'S': S, 'H': H, 'K': K, 'num_sms': num_sms,
            }
            hist_bytes = ExchangeLayout(num_ep_ranks, self._transport.lsa_size, slot_count).words * 4
            meta_regions = {'planner_histogram': (hist_bytes, torch.int32)}
            if layout.grad is not None:
                reduce_scratch_bytes, reduce_control_bytes = RdmaGradReduce.workspace_sizes(plan_ctx, layout.grad)
                meta_regions['reduce_control'] = (reduce_control_bytes, torch.uint8)
            else:
                reduce_scratch_bytes = 0
            prefetch_scratch_bytes, prefetch_control_bytes = RdmaPrefetch.workspace_sizes(
                plan_ctx, layout.weight, scale_payload=layout.scale,
            )
            meta_regions['prefetch_weight_control'] = (prefetch_control_bytes, torch.uint8)
            shared_scratch_bytes = max(reduce_scratch_bytes, prefetch_scratch_bytes)
            meta_regions['expert_scratch'] = (shared_scratch_bytes, torch.uint8)
            if self._transport.enabled:
                from .rdma_dispatch import RdmaDispatch
                from .rdma_combine import RdmaCombine
                dispatch_send_bytes, dispatch_recv_bytes = RdmaDispatch.workspace_sizes(plan_ctx)
                meta_regions['dispatch_send'] = (dispatch_send_bytes, torch.uint8)
                meta_regions['dispatch_recv'] = (dispatch_recv_bytes, torch.uint8)

            shared_hidden = None
            if _capacity_owner is not None:
                if self._transport is not _capacity_owner._transport:
                    raise ValueError("capacity tiers must share their owner's transport")
                shared_hidden = _capacity_owner._require_ctx()['comm_windows']['hidden']
            ctx = self._ctx = _create_context(
                S, H, K, slot_count, num_ep_ranks, num_sms, max_sms,
                token_padding=token_padding, group=group, transport=self._transport,
                token_quotas=normalized_quotas, max_token_quota=capacity, meta_regions=meta_regions,
                shared_hidden=shared_hidden, capacity_pool=_capacity_stream is not None,
            )
            ctx['num_experts'] = E
            ctx['comm_arg'] = self._transport._attach_buffer(self)
            # In a single domain, all remaining allocations are rank-local.
            # Agree on success before any rank starts constructing another tier.
            with (_collective_setup(group, "Initialize capacity tier operators")
                  if _capacity_stream is not None else nullcontext()):
                shared_scratch = ctx['comm_windows'].pop('expert_scratch')
                planner = RdmaPlanner._for_transport(
                    self._transport, slot_count, ctx['NvS_capacity'],
                    routing=(ctx['N'], K, ctx['NvS'], token_padding),
                    num_sms=num_sms, histogram_buffer=ctx['comm_windows']['planner_histogram'],
                    comm_arg=ctx['comm_arg'],
                )
                ctx['planner'] = planner
                ctx['rdma_planner'] = planner
                grad_reduce = (
                    RdmaGradReduce(
                        ctx, layout.grad,
                        scratch=shared_scratch, control=ctx['comm_windows']['reduce_control'],
                    )
                    if layout.grad is not None else None
                )
                prefetch = RdmaPrefetch(
                    ctx, layout.weight, scale_payload=layout.scale,
                    scratch=shared_scratch, control=ctx['comm_windows']['prefetch_weight_control'],
                )
                ctx['grad_reduce'] = grad_reduce
                ctx['rdma_grad_reduce'] = grad_reduce
                ctx['prefetch'] = prefetch
                ctx['rdma_prefetch'] = prefetch
                frame_layouts = [op.frame_layout for op in (prefetch, grad_reduce) if op is not None]
                if self._transport.enabled:
                    ctx['rdma_dispatch'] = RdmaDispatch(
                        ctx, frame_layouts,
                        send=ctx['comm_windows']['dispatch_send'],
                        recv=ctx['comm_windows']['dispatch_recv'],
                    )
                    ctx['rdma_combine'] = RdmaCombine(ctx, ctx['rdma_dispatch'])
                else:
                    ctx['nvlink_dispatch'] = NvlinkDispatch(ctx, frame_layouts)
                self._buffer_windows = set(self._transport._windows.values()) - existing_windows
                self._comm_stream = torch.cuda.Stream(device=int(ctx['device']), priority=self.comm_stream_priority)
                _log_context_buffer_size(ctx, self._buffer_windows)
                if shared_hidden is not None:
                    self._buffer_windows.add(shared_hidden.window)
                self._launch_order = LaunchOrder.attach(self, resolved_group, ctx['device'])
        except BaseException:
            if self._transport is not None and not self._owns_transport:
                self._buffer_windows = set(self._transport._windows.values()) - existing_windows
            self.destroy()
            raise

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def rdma_enabled(self) -> bool:
        """Whether this Buffer uses registered RDMA pools for expert communication."""
        return self._require_ctx()['rdma'] is not None

    @property
    def num_sms(self) -> int:
        return self._require_ctx()['num_sms']

    @property
    def token_quotas(self) -> tuple[int, ...]:
        """Default quotas used when a fresh dispatch omits token_quotas."""
        return self._require_ctx()['token_quotas']

    @property
    def max_token_quota(self) -> int:
        """Fixed per-rank capacity before padding."""
        return self._require_ctx()['NvS_capacity']

    @property
    def lsa_size(self) -> int:
        """Number of consecutive EP ranks in each NVLink domain."""
        return self._require_ctx()['transport'].lsa_size

    @property
    def num_contexts(self) -> int:
        """Usable GIN context budget for dispatch and gradient reduce."""
        rdma = self._require_ctx()['rdma']
        return rdma.num_contexts if rdma is not None else 0

    @property
    def combine_num_contexts(self) -> int:
        """GIN contexts used by combine, at most one per communication CTA."""
        ctx = self._require_ctx()
        return ctx['rdma_combine'].num_contexts if ctx['rdma'] is not None else 0

    @property
    def allocated_gin_contexts(self) -> int:
        """Raw GIN context count reported by NCCL for this Buffer."""
        rdma = self._require_ctx()['rdma']
        return rdma.allocated_contexts if rdma is not None else 0

    def _expert_pool_view(self, pool: ExpertPool):
        if not isinstance(pool, ExpertPool):
            raise TypeError("expected an ExpertPool for expert replica slots")
        if pool not in self._expert_pools:
            ctx = self._require_ctx()
            group = dist.group.WORLD if ctx['group'] is None else ctx['group']
            if (pool.group is not group or pool.local.device.index != ctx['device']
                    or torch.cuda.current_device() != ctx['device']):
                raise ValueError("expert pool must belong to this Buffer's group and device")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Call prepare_expert_pools before CUDA Graph capture")
            transport = self._transport
            window = None
            try:
                with _collective_setup(group, "Register expert pool"):
                    window = transport.register(pool._backing)
                    view = window.bind(pool.local)
            except BaseException:
                # All ranks drain, including ranks without a new local window.
                acquired = (window,) if window is not None and window not in self._buffer_windows else ()
                self._unregister_windows(acquired)
                raise
            self._buffer_windows.add(window)
            self._expert_pools[pool] = view
        return self._expert_pools[pool]

    def prepare_expert_pools(self, pools) -> None:
        """Collectively prepare pools before first use in CUDA graph capture.

        Eager prefetch and reduce prepare their pools on first use. All ranks
        must prepare pools in the same order.
        """
        for pool in pools:
            self._expert_pool_view(pool)

    def release_expert_pools(self, pools) -> None:
        """Collectively drain uses and detach these pools. Release captured graphs first."""
        bound = [pool for pool in pools if pool in self._expert_pools]
        if not bound:
            return
        self._require_ctx()
        self._unregister_windows(self._expert_pools[pool].window for pool in bound)
        for pool in bound:
            self._expert_pools.pop(pool, None)

    def release_captured_plans(self) -> None:
        """Collectively drop frame bindings kept alive for CUDA Graph replay.

        First reset or destroy ALL graphs using this Buffer's prefetch or
        gradient reduction. This drains outstanding work but cannot prevent
        a later replay from using the freed addresses. Pools stay registered.
        """
        ctx = self._require_ctx()
        self._transport.synchronize()
        ctx['captured_frames'].clear()

    def _unregister_windows(self, windows) -> None:
        """Collectively drain work and close windows after their last Buffer detaches."""
        transport = self._transport
        windows = set(windows)
        retiring = windows.copy()
        for other in transport._attached_buffers:
            if other is not self:
                retiring.difference_update(other._buffer_windows)
        transport.unregister(retiring)
        self._buffer_windows.difference_update(windows)

    @property
    def hidden_nvsh_buffer_view(self) -> torch.Tensor:
        """The local rank's [NvS, H] bf16 communication buffer.

        Exposed for zero-copy integration: callers may write expert outputs
        into this view and hand it back to ``combine(zero_copy=True)``. The
        view aliases persistent comm state that every dispatch/combine on
        this Buffer overwrites — never let it (or any tensor sharing its
        storage) cross into autograd-saved state.
        """
        return self._require_ctx()['hidden_buf_local']

    @property
    def router_weight_buffer_view(self) -> torch.Tensor:
        """fp32 view of the local rank's [NvS] route-weights comm buffer.

        Same aliasing/lifetime rules as ``hidden_nvsh_buffer_view``.
        """
        return self._require_ctx()['weights_buf_local'].view(torch.float32)

    def _require_ctx(self) -> dict:
        assert not self._destroyed, "MoonEP Buffer has been destroyed"
        assert self._ctx is not None, "MoonEP Buffer is not initialized"
        return self._ctx

    def destroy(self) -> None:
        """Collectively drain work and release all owned windows and communicators.

        Release captured CUDA graphs first. Call before tearing down the EP
        process group. Repeated calls after a successful destroy are harmless.
        """
        if self._destroyed:
            return
        if (self._capacity_stream is not None and self._owns_transport and self._transport is not None
                and any(other._capacity_owner is self for other in self._transport._attached_buffers)):
            raise RuntimeError("destroy smaller capacity tiers before the owner")
        ctx = self._ctx
        planner = ctx.get('rdma_planner') if ctx is not None else None
        if planner is not None and ctx['rdma'] is not None:
            # Retire the private GIN communicator before its parent transport.
            planner.close()
        if self._transport is not None:
            if self._owns_transport:
                # Also owns allocations made before _create_context or a kernel constructor failed.
                self._transport.destroy()
            else:
                if self._comm_stream is not None:
                    self._comm_stream.synchronize()
                if not self._transport.closed:
                    self._unregister_windows(w for w in self._buffer_windows if w.is_valid)
                self._transport._detach_buffer(self)
            self._buffer_windows.clear()
            self._transport = None
        if ctx is not None:
            if planner is not None and ctx['rdma'] is None:
                # This histogram borrows the window and DevComm. Keep its epoch
                # alive through the transport's drain on every execution stream.
                planner.close(transport_drained=True)
            # Release tensor views before their window mappings.
            for key in ('hidden_buf_local', 'weights_buf_local', 'meta_buf', 'hidden_buf'):
                ctx.pop(key, None)
            ctx.clear()
        self._expert_pools.clear()
        if self._launch_order is not None:
            self._launch_order.detach(self)
            self._launch_order = None
        self._ctx = None
        self._comm_stream = None
        self._capacity_owner = None
        self._capacity_stream = None
        self._destroyed = True

    def __del__(self):
        if getattr(self, "_destroyed", True):
            return
        if getattr(self, "explicitly_destroy", False):
            if self._comm_stream is not None:
                self._comm_stream.synchronize()
            warnings.warn(
                "MoonEP Buffer was not destroyed explicitly; resources may leak.",
                ResourceWarning,
            )
            return
        try:
            self.destroy()
        except Exception as exc:
            warnings.warn(
                f"MoonEP Buffer destructor failed to destroy resources: {exc!r}",
                ResourceWarning,
            )

    def _check_capacity_use(self, ctx, plan, async_finish, *, zero_copy=False):
        if self._capacity_stream is None:
            return
        if async_finish or zero_copy:
            raise ValueError("capacity pools require synchronous copy-out")
        if torch.cuda.is_current_stream_capturing() or torch.cuda.current_stream() != self._capacity_stream:
            raise RuntimeError("capacity pools require eager execution on the creating CUDA stream")
        # Different S*K values can round to the same NvS. Checking the padded
        # stride alone would permit reusing a plan with the wrong route count.
        if plan is not None and (plan.N != ctx['N'] or plan.K != ctx['K']):
            raise ValueError("plan does not match this capacity tier")

    def _launch(self, async_finish: bool, operation, *args, **kwargs) -> MoonEPHandle | None:
        order = self._launch_order
        ordered = order is not None and order.shared
        if not async_finish and not ordered:
            operation(*args, **kwargs)
            return None

        comm = self._comm_stream
        assert comm is not None, "MoonEP Buffer communication stream is not initialized"
        origin = torch.cuda.current_stream(comm.device)
        stream = comm if async_finish else origin
        # The previous event, submission and new event must stay together
        # even when a launcher releases the GIL. Preserve each stream's priority.
        with (order.lock if ordered else nullcontext()):
            if async_finish:
                comm.wait_stream(origin)
            with torch.cuda.stream(stream):
                try:
                    capture_id = order.wait(stream) if ordered else None
                    operation(*args, **kwargs)
                    done = stream.record_event()
                except BaseException:
                    # A partial launch can leave work without a completion event.
                    # Drain it before admitting another Buffer and dropping args.
                    _drain_failed_launch(stream, origin)
                    raise
                if ordered:
                    order.record(capture_id, stream, done)
        if async_finish:
            return MoonEPHandle(done, origin, (args, kwargs))
        return None

    def _run_dispatch_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        route_weights_sk: torch.Tensor | None,
        planning_args,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        route_weights_nvs: torch.Tensor | None,
        *,
        zero_copy: bool,
        route_weights_zero_copy: bool,
    ) -> None:
        launch_inter_rank_sync(ctx)
        if planning_args is not None:
            topk, tokens_per_expert, cu_seqlens, quotas = planning_args
            launch_planning(ctx, topk, tokens_per_expert, cu_seqlens, plan, token_quotas=quotas)
        if ctx.get('rdma') is not None:
            ctx['rdma_dispatch'].launch(hidden_sh, route_weights_sk, plan, build_plan=planning_args is not None)
        else:
            ctx['nvlink_dispatch'].launch(hidden_sh, route_weights_sk, plan, build_plan=planning_args is not None)
        weights_out = (
            None
            if (route_weights_nvs is None or route_weights_zero_copy)
            else route_weights_nvs
        )
        if isinstance(hidden_nvsh, tuple):
            # Expand duplicates directly into the two GEMM outputs in the
            # existing epilogue, including the destination-row scale swizzle
            # and optional non-zero-copy routing-weights copy.
            launch_dispatch_epilogue(
                ctx, plan, mxfp8_out=hidden_nvsh, weights_out=weights_out,
            )
        else:
            launch_dispatch_epilogue(
                ctx,
                plan,
                hidden_out=None if zero_copy else hidden_nvsh,
                weights_out=weights_out,
            )

    def _run_combine_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        route_weights_sk: torch.Tensor | None,
        *,
        zero_copy: bool,
        router_weights_zero_copy: bool,
    ) -> None:
        launch_inter_rank_sync(ctx)
        hidden_in = None if zero_copy else hidden_nvsh
        weights_in = (
            None
            if (route_weights_nvs is None or router_weights_zero_copy)
            else route_weights_nvs
        )
        if ctx.get('rdma') is not None:
            ctx['rdma_combine'].launch(
                plan, hidden_sh, route_weights_sk,
                hidden_in=hidden_in, weights_in=weights_in,
            )
        else:
            # The prologue mutates zero-copy inputs. Validate the selected
            # communication kernel first so a failed launch can be retried.
            compiled, args = prepare_combine(ctx, hidden_sh, plan.dst, route_weights_sk)
            launch_combine_prologue(
                ctx, plan, hidden_in=hidden_in, weights_in=weights_in,
            )
            compiled(*args)

    def _run_reduce_grad_on_current_stream(
        self,
        ctx: dict,
        plan: MoonEPCommPlan,
        grad_reduce_args,
    ) -> None:
        op = ctx['grad_reduce']
        op._launch_validated(op.bind(plan.rail, plan), *grad_reduce_args)

    def _run_prefetch_weight_on_current_stream(self, ctx: dict, plan: MoonEPCommPlan, sources, pools) -> None:
        op = ctx['prefetch']
        op._launch_validated(op.bind(plan.rail, plan), sources, pools)

    def dispatch(
        self,
        hidden_sh: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        route_weights_sk: torch.Tensor | None = None,
        topk_experts_sk: torch.Tensor | None = None,
        tokens_per_expert: torch.Tensor | None = None,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        token_quotas: torch.Tensor | None = None,
        zero_copy: bool = False,
        router_weights_zero_copy: bool = False,
    ):
        """dispatch fwd: run planning (unless reusing a plan) and scatter tokens
        to their expert-grouped positions on remote ranks. All ranks synchronize
        on the execution stream before planning or reusing a plan.

        Args:
            hidden_sh: [S, H] BF16 or a rowwise MXFP8 pair (E4M3FN data,
                uint8 UE8M0 scales in cuBLAS 128x4 layout). Data and scales
                must be contiguous and 4B aligned. Prefer 16B-aligned data
                for bulk loads.
                Keep them separate from the communication window and
                unmodified until dispatch finishes. One scale per
                32 channels, padded to [ceil(S/128)*128, ceil(H/128)*4].
                All ranks must use the same format in each call. Plans are
                reusable across formats. MXFP8 requires zero_copy=False.
            route_weights_sk: [S, K] fp32 routing weights. On each call,
                all ranks must pass a tensor or all must pass None to skip
                routing weights.
            topk_experts_sk: [S, K] int32 expert ids; required when ``plan``
                is None.
            tokens_per_expert: [E] int32 local token count per expert;
                required when ``plan`` is None.
            plan: saved MoonEPCommPlan to reuse — planning is skipped and
                ``topk_experts_sk`` / ``tokens_per_expert`` are ignored. This
                is the combine bwd path: re-dispatching ``grad_output_sh``
                with the fwd plan scatters the output grad back to VM group
                order. The plan must match the Buffer's real expert count, EP
                size and padded output capacity ``NvS``.
            token_quotas: override the Buffer defaults for this fresh plan only.
                Supply a contiguous int32 [R] tensor on the Buffer's CUDA device.
                All EP ranks must provide identical values satisfying the
                constructor bounds and ``q[r] <= self.max_token_quota``.
                Only tensor metadata is checked on the host. Do not mutate the
                tensor until dispatch completes. During graph replay update the
                same allocation in place before replay. Omit when reusing a plan.
            async_finish: run on the comm stream and append a MoonEPHandle to
                the return value.
            zero_copy: return a view of the communication buffer
                (``hidden_buf_local``) instead of a fresh tensor. The view
                aliases state that the next dispatch/combine on this Buffer
                overwrites, so callers must not keep it across communication
                calls (in particular autograd must not save it for backward
                — that is exactly the case that requires ``zero_copy=False``).
                Row content is only defined within the ``cu_seqlens``-covered
                padded segments.
            router_weights_zero_copy: like ``zero_copy`` but for
                ``route_weights_nvs`` (the fp32 view of ``weights_buf_local``).
                Defaults to False even when ``zero_copy=True``: the weights
                view is the dangerous special case (tiny tensor, commonly
                saved into autograd state by training frameworks), so callers
                that only consume it before the next dispatch — e.g.
                inference — opt in explicitly.

        Returns:
            ``(hidden_nvsh, route_weights_nvs, cu_seqlens, plan)``, plus a
            ``MoonEPHandle`` when ``async_finish=True``:

            - hidden_nvsh: dispatched tokens in physical VM group order,
              in the input format with NvS in place of S.
            - route_weights_nvs: [NvS] fp32, or None when ``route_weights_sk``
              is None.
            - cu_seqlens: int32 exclusive end offsets for the padded groups of
              local real experts followed by ``ceil(E/R)`` replica slots. Only
              ``[0, cu_seqlens[-1])`` is defined for hidden rows and route weights.
              It includes per-group zero padding. Exclude the remaining rows up
              to ``NvS`` from computation. Save these offsets with the plan,
              since dispatch returns None for this field when reusing a plan.
            - plan: MoonEPCommPlan; save it for prefetch/combine and both
              backward passes.
        """
        ctx = self._require_ctx()
        if self._capacity_stream is not None:
            self._check_capacity_use(ctx, plan, async_finish, zero_copy=zero_copy or router_weights_zero_copy)
            if token_quotas is not None or isinstance(hidden_sh, tuple):
                raise ValueError("capacity pools require default quotas and BF16 dispatch")

        if token_quotas is not None:
            if plan is not None:
                raise ValueError("token_quotas cannot override a saved plan")
            # Reject malformed inputs before enqueuing any collective work.
            ctx['planner'].check_token_quotas(token_quotas)
        if plan is None:
            assert topk_experts_sk is not None and tokens_per_expert is not None
            assert topk_experts_sk.dtype == torch.int32 and topk_experts_sk.numel() == int(ctx['N'])
            assert tokens_per_expert.dtype == torch.int32
            assert tokens_per_expert.numel() == ctx['num_experts'] and tokens_per_expert.is_contiguous()
            plan, cu_seqlens = allocate_planning_outputs(ctx)
            if ctx.get('rdma') is not None:
                plan = ctx['rdma_dispatch'].make_plan(plan)
            planning_args = (topk_experts_sk, tokens_per_expert, cu_seqlens, token_quotas)
        else:
            cu_seqlens = None
            planning_args = None
            assert isinstance(plan, MoonEPCommPlan)
            plan._check_expert_layout(ctx)

        device = ctx['hidden_buf_local'].device
        is_mxfp8 = isinstance(hidden_sh, tuple)
        if is_mxfp8:
            if zero_copy:
                raise ValueError("MXFP8 dispatch requires copy-out to restore the scale layout")
            mxfp8.validate(hidden_sh, ctx['S'], ctx['H'], device)
        else:
            assert hidden_sh is not None
            assert hidden_sh.dtype == torch.bfloat16 and hidden_sh.is_contiguous() and hidden_sh.is_cuda
            assert tuple(hidden_sh.shape) == (int(ctx['S']), int(ctx['H']))
            assert hidden_sh.device == device
            assert hidden_sh.data_ptr() % 16 == 0
        if route_weights_sk is not None:
            assert route_weights_sk.dtype == torch.float32 and route_weights_sk.is_contiguous()
            assert route_weights_sk.is_cuda and route_weights_sk.device == device
            assert tuple(route_weights_sk.shape) == (int(ctx['S']), int(ctx['K']))

        if is_mxfp8:
            hidden_nvsh = mxfp8.allocate_output(ctx['NvS'], ctx['H'], device)
        elif zero_copy:
            # Return an independent Tensor object sharing the shard storage so
            # autograd.Function cannot attach grad_fn to Buffer._ctx['hidden_buf_local'].
            hidden_nvsh = ctx['hidden_buf_local'].detach()
        else:
            hidden_nvsh = torch.empty_like(ctx['hidden_buf_local'])
        if route_weights_sk is None:
            route_weights_nvs = None
        elif router_weights_zero_copy:
            route_weights_nvs = ctx['weights_buf_local'].view(torch.float32)
        else:
            route_weights_nvs = torch.empty(
                ctx['NvS'], dtype=torch.float32, device=ctx['meta_buf'].device
            )

        # Detach returned outputs inside the handle so storing the handle on an
        # autograd.Function ctx cannot close a cycle through output.grad_fn.
        launch_output = hidden_nvsh
        if async_finish:
            if is_mxfp8:
                data, scales = hidden_nvsh
                launch_output = (data.detach(), scales.detach())
            else:
                launch_output = hidden_nvsh.detach()
        done = self._launch(
            async_finish,
            self._run_dispatch_on_current_stream,
            ctx,
            hidden_sh,
            route_weights_sk,
            planning_args,
            plan,
            launch_output,
            (
                None
                if route_weights_nvs is None
                else (route_weights_nvs.detach() if async_finish else route_weights_nvs)
            ),
            zero_copy=zero_copy,
            route_weights_zero_copy=router_weights_zero_copy,
        )
        result = (hidden_nvsh, route_weights_nvs, cu_seqlens, plan)
        return (*result, done) if async_finish else result

    def _validate_expert_pairs(self, ctx, payload, sources, pools, role):
        epn = ctx['E'] // ctx['R']
        local_experts = len(_expert_range(ctx['num_experts'], ctx['R'], ctx['rank']))
        if any(x is None for x in (*sources, *pools)):
            raise ValueError(f"provide gate/up/down {role} tensors and pools together")
        pools = tuple(self._expert_pool_view(pool) for pool in pools)
        tensors = payload._rdma_sources(self._transport, sources, pools, epn, role, local_experts)
        if ctx.get('rdma') is None and any(t.data_ptr() % 16 for t in tensors):
            raise ValueError(f"NVLink {role} source must be 16-byte aligned")
        return tensors, pools

    def prefetch_weight(
        self,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        local_gate_weight: torch.Tensor | None = None,
        local_up_weight: torch.Tensor | None = None,
        local_down_weight: torch.Tensor | None = None,
        gate_prefetch_buffer: ExpertPool | None = None,
        up_prefetch_buffer: ExpertPool | None = None,
        down_prefetch_buffer: ExpertPool | None = None,
        local_gate_scale: torch.Tensor | None = None,
        local_up_scale: torch.Tensor | None = None,
        local_down_scale: torch.Tensor | None = None,
        gate_scale_prefetch_buffer: ExpertPool | None = None,
        up_scale_prefetch_buffer: ExpertPool | None = None,
        down_scale_prefetch_buffer: ExpertPool | None = None,
    ) -> MoonEPHandle | None:
        """Push local expert weights selected by ``plan`` into all ranks'
        prefetch slots (dispatch fwd, weight side).

        Pass an ExpertPool for each destination and read its replica slots through
        ``pool.local`` or a compute alias of its shareable handle. Every local
        weight, scale and pool view must have a 16-byte-aligned start and a per-expert
        payload size divisible by 16 bytes on every rank. Prefetch completes
        for this physical NVLink domain. A stream that waits on the returned
        handle can consume its local pool. Synchronize explicitly before a
        consumer on one domain reads another domain's pool. Registration and
        binding happen before capture and are reused across calls.

        Args:
            plan: MoonEPCommPlan returned by ``dispatch``.
            async_finish: run on the comm stream and return a MoonEPHandle.
            local_gate_weight / local_up_weight / local_down_weight:
                Contiguous [num_local_experts, I, H] gate/up and [num_local_experts, H, I] down.
                MXFP4 packs the last dimension by two.
                BF16 for unquantized experts, uint8 for packed MXFP4, or FP8 E4M3/E5M2 on RDMA.
            gate_prefetch_buffer / up_prefetch_buffer /
            down_prefetch_buffer:
                ExpertPool with local shape [epn, I, H] gate/up or [epn, H, I]
                down.
            local_gate_scale / local_up_scale / local_down_scale:
                optional [num_local_experts, ...] contiguous local block-scale tensors.
            gate_scale_prefetch_buffer / up_scale_prefetch_buffer /
            down_scale_prefetch_buffer:
                Optional ExpertPools with local shape [ceil(E/R), *local_scale.shape[1:]]
                for each projection.

        Returns:
            None in synchronous mode, or a ``MoonEPHandle`` when
            ``async_finish=True``.

        Kept separate from ``dispatch`` so the plan-reuse path (combine bwd)
        can skip re-prefetching. Async dispatch and prefetch run in order on the
        comm stream. Keep both handles and wait on each at the consumer boundary
        to release each operation's inputs.
        """
        ctx = self._require_ctx()

        assert isinstance(plan, MoonEPCommPlan), "Buffer.prefetch_weight: plan is required"
        self._check_capacity_use(ctx, plan, async_finish)
        plan._check_expert_layout(ctx)
        sources, pools = self._validate_expert_pairs(
            ctx, self._expert_layout.weight,
            (local_gate_weight, local_up_weight, local_down_weight),
            (gate_prefetch_buffer, up_prefetch_buffer, down_prefetch_buffer), "weight",
        )

        scale_sources = (local_gate_scale, local_up_scale, local_down_scale)
        scale_pools = (gate_scale_prefetch_buffer, up_scale_prefetch_buffer, down_scale_prefetch_buffer)
        scale = self._expert_layout.scale
        if scale is not None:
            scale_sources, scale_pools = self._validate_expert_pairs(ctx, scale, scale_sources, scale_pools, "scale")
            sources += scale_sources
            pools += scale_pools
        elif any(t is not None for t in (*scale_sources, *scale_pools)):
            raise ValueError("scale tensors require a scale ExpertSpec at Buffer construction")

        return self._launch(async_finish, self._run_prefetch_weight_on_current_stream, ctx, plan, sources, pools)

    def combine(
        self,
        plan: MoonEPCommPlan | None = None,
        hidden_nvsh: torch.Tensor | None = None,
        route_weights_nvs: torch.Tensor | None = None,
        async_finish: bool = False,
        *,
        zero_copy: bool = False,
        router_weights_zero_copy: bool = False,
    ):
        """combine fwd: gather expert outputs from the NVL buffer and K-sum
        back to token-major [S, H].

        Also serves as dispatch bwd: combining ``grad_hidden_nvsh`` sums each
        token's K dispatched grad copies back to its token-major grad. All ranks
        synchronize on the execution stream before staging expert outputs.

        Args:
            plan: MoonEPCommPlan returned by ``dispatch``.
            hidden_nvsh: [NvS, H] bf16 expert outputs in physical VM group
                order.
            route_weights_nvs: [NvS] fp32, optional. Passing a tensor supplies
                this rank's expert-slot weights and requests a token-major
                result. On each call, all ranks must pass a tensor or all
                must pass None, even ranks with zero quota. This choice
                does not affect the hidden sum.
            async_finish: run on the comm stream and return a MoonEPHandle.
            zero_copy: ``hidden_nvsh`` must be exactly the view returned by a
                ``zero_copy=True`` dispatch — the caller's FFN writes its
                output in place on the shard and no boundary copy is performed
                (asserted via ``data_ptr()``). With ``zero_copy=False`` the
                input is an ordinary tensor that is first copied into the
                shard.
            router_weights_zero_copy: same contract for ``route_weights_nvs``
                (the fp32 view of ``weights_buf_local``); default False, i.e.
                an ordinary tensor that is copied into the shard first.

        Returns:
            ``(hidden_sh, route_weights_sk, handle)``:

            - hidden_sh: [S, H] bf16 combined token-major output, allocated
              by MoonEP.
            - route_weights_sk: [S, K] fp32 gathered routing weights, or None
              when ``route_weights_nvs`` is None.
            - handle: ``MoonEPHandle`` when ``async_finish=True``, else
              None.
        """
        ctx = self._require_ctx()

        assert isinstance(plan, MoonEPCommPlan), "Buffer.combine: plan is required"
        self._check_capacity_use(ctx, plan, async_finish, zero_copy=zero_copy or router_weights_zero_copy)
        plan._check_expert_layout(ctx)

        assert hidden_nvsh is not None
        assert hidden_nvsh.dtype == torch.bfloat16
        assert hidden_nvsh.is_contiguous()
        assert tuple(hidden_nvsh.shape) == (int(ctx['NvS']), int(ctx['H']))
        assert hidden_nvsh.data_ptr() % 16 == 0
        if route_weights_nvs is not None:
            assert route_weights_nvs.dtype == torch.float32
            assert route_weights_nvs.is_contiguous()
            assert tuple(route_weights_nvs.shape) == (int(ctx['NvS']),)
        if zero_copy:
            assert hidden_nvsh.data_ptr() == ctx['hidden_buf_local'].data_ptr(), (
                "combine(zero_copy=True): hidden_nvsh must alias the NVL shard "
                "view returned by dispatch(zero_copy=True)"
            )
        if router_weights_zero_copy and route_weights_nvs is not None:
            assert route_weights_nvs.data_ptr() == \
                ctx['weights_buf_local'].data_ptr(), (
                "combine(router_weights_zero_copy=True): route_weights_nvs must "
                "alias the NVL weights view returned by "
                "dispatch(router_weights_zero_copy=True)"
            )

        hidden_sh = torch.empty(
            int(ctx['S']),
            int(ctx['H']),
            dtype=hidden_nvsh.dtype,
            device=hidden_nvsh.device,
        )
        route_weights_sk = (
            torch.empty(
                int(ctx['S']),
                int(ctx['K']),
                dtype=torch.float32,
                device=hidden_nvsh.device,
            )
            if route_weights_nvs is not None else None
        )

        # Detach returned outputs inside the handle so storing the handle on an
        # autograd.Function ctx cannot close a cycle through output.grad_fn.
        done = self._launch(
            async_finish,
            self._run_combine_on_current_stream,
            ctx,
            hidden_sh.detach() if async_finish else hidden_sh,
            plan,
            hidden_nvsh,
            route_weights_nvs,
            (
                None
                if route_weights_sk is None
                else (route_weights_sk.detach() if async_finish else route_weights_sk)
            ),
            zero_copy=zero_copy,
            router_weights_zero_copy=router_weights_zero_copy,
        )
        return hidden_sh, route_weights_sk, done

    def reduce_grad(
        self,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        local_gate_grad: torch.Tensor | None = None,
        local_up_grad: torch.Tensor | None = None,
        local_down_grad: torch.Tensor | None = None,
        gate_reduce_buffer: ExpertPool | None = None,
        up_reduce_buffer: ExpertPool | None = None,
        down_reduce_buffer: ExpertPool | None = None,
    ) -> MoonEPHandle | None:
        """Reduce duplicated experts' weight grads back to their home ranks
        (dispatch bwd, weight side).

        Write replica gradients through ``pool.local`` or a compute alias of its
        shareable handle. Both NVLink and RDMA use the unified scatter-broadcast
        rail plan with an in-domain entry rendezvous to return FP32 partials to
        each expert owner, accumulate into the existing owner gradient, and
        clear the consumed local slots before they can be reused by the next
        microbatch.

        Args:
            plan: MoonEPCommPlan returned by ``dispatch``.
            async_finish: run on the comm stream and return a MoonEPHandle.
            local_gate_grad / local_up_grad / local_down_grad:
                Contiguous FP32 gradients with num_local_experts gate/up/down rows.
            gate_reduce_buffer / up_reduce_buffer / down_reduce_buffer:
                ExpertPools with local shape [ceil(E/R), *local_grad.shape[1:]] for
                each projection.

        Returns:
            None in synchronous mode, or a ``MoonEPHandle`` when
            ``async_finish=True``.

        Kept separate from ``combine``; the shared comm stream serializes
        the Buffer's resources. Gradient production must precede this call
        on the current stream. Wait on the returned handle before consuming
        gradients or reusing temporary pools.
        """
        ctx = self._require_ctx()

        gradient = self._expert_layout.grad
        if gradient is None:
            raise ValueError("reduce_grad requires grad=ExpertSpec(torch.float32); this Buffer is configured for inference")
        if not isinstance(plan, MoonEPCommPlan):
            raise TypeError("Buffer.reduce_grad requires the dispatch plan")
        plan._check_expert_layout(ctx)
        local_grads = (local_gate_grad, local_up_grad, local_down_grad)
        reduce_buffers = (gate_reduce_buffer, up_reduce_buffer, down_reduce_buffer)
        local_grads, reduce_buffers = self._validate_expert_pairs(ctx, gradient, local_grads, reduce_buffers, "gradient")
        return self._launch(
            async_finish, self._run_reduce_grad_on_current_stream, ctx, plan, (local_grads, reduce_buffers),
        )
