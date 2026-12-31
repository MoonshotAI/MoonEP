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
Ascend port of ``moonep/api.py``.

Same public API (``Buffer`` / ``dispatch`` / ``prefetch_weight`` / ``combine`` /
``reduce_grad``) and the same ``ctx`` layout contract, but the communication
memory is shmem symmetric memory allocated via the shmem Python API, and the
kernels are invoked through op objects created at Buffer init (ascend_deepep
-style architecture: op constructed at init, ``compute`` on demand).
"""

import logging
import os
import warnings
from collections.abc import Sequence

import torch
import torch_npu
import torch.distributed as dist
# Plan B: the C-interface path no longer depends on the shmem Python package.
# import shmem.core as core

from . import _C

from ._common import (
    BARRIER_SLOTS,
    OP_WS_BYTES_DEFAULT,
    cross_rank_barrier,
    dispatch_sync_buffer_nbytes,
    record_streams,
    validate_server_dispatch_ranks,
)
from .buffer_c import (
    _OWNER_SOURCE_VA_ATTR,
    _SLOT_SOURCE_VA_ATTR,
    create_sym_tensor_from_ptr,
    create_sym_tensor_from_source,
    create_vmm_physical,
    map_to_sym_ptr,
)
from .planning import RANKS_PER_SERVER, MoonEPCommPlan, allocate_planning_outputs
from .ops import (
    CombineOp,
    DispatchOp,
    GradReduceOp,
    PlanningOp,
    PrefetchOp,
)
from .launchers import planning_workspace_sizes
from .combine import combine_put_workspace_bytes
from .shmem_runtime import ShmemRuntime, publish_dedup_env
from .buffer_bindings import (
    CommBuffers, ExpertPointerBinding, GradReduceBinding, WeightPrefetchBinding, comm_context, overlaps,
    symmetric_source, tensor_signature, validate_unchanged,
)

logger = logging.getLogger(__name__)

_SERVER_COMBINE_SYNC_BYTES_PER_RANK = 16 * 6 * 512
_SERVER_COMBINE_LOCAL_SYNC_BYTES = 16 * 4 * 512

def _is_ascend950(device: int, props) -> bool:
    names = [os.environ.get("SOC_VERSION", ""), os.environ.get("ASCEND_SOC_VERSION", ""),
             getattr(props, "name", ""), getattr(props, "soc_name", "")]
    get_device_name = getattr(torch.npu, "get_device_name", None)
    if get_device_name is not None:
        try:
            names.append(get_device_name(device))
        except TypeError:
            try:
                names.append(get_device_name())
            except Exception:
                pass
        except Exception:
            pass
    return any("ascend950" in "".join(c for c in str(name).lower() if c.isalnum()) for name in names)


def _num_sms_dedup_from_env(max_sms: int) -> int:
    """Resolve the local epilogue/prologue SM count (same env override as CUDA)."""
    raw = os.environ.get("MOONEP_NUM_SMS_DEDUP")
    if raw is None or raw == "":
        return max_sms
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"MOONEP_NUM_SMS_DEDUP must be an integer in [1, {max_sms}], got {raw!r}"
        ) from exc
    if not (1 <= value <= max_sms):
        raise ValueError(
            f"MOONEP_NUM_SMS_DEDUP must be in [1, {max_sms}], got {value}"
        )
    return value


def _op_ws_bytes_from_env(default: int = OP_WS_BYTES_DEFAULT) -> int:
    """Per-op symmetric workspace bytes (tunable for benchmarks).

    v1 uses a single generous workspace per RMA-capable op; M4 tunes it down to
    the kernels' actual scratch needs. No 2 MiB alignment is required on Ascend
    (individual symmetric allocations are aligned by the allocator internally).
    """
    raw = os.environ.get("MOONEP_ASCEND_OP_WS_BYTES")
    if raw is None or raw == "":
        return default
    return int(raw)


def _validate_dedup_config(
    dedup_mode: str,
    ranks_per_server: int | None,
    R: int,
    udma_supported: bool,
    mte_server_available: bool = False,
) -> int:
    """Validate the Buffer-level dedup domain.

    The dedup domain is fixed once, at Buffer construction. Rank-level dedup is
    the default and reproduces the local code path; server-level dedup groups
    ``ranks_per_server`` consecutive ranks (A5: 8, A3: 16 by default) into one
    domain. Per-op UDMA requirements are intentionally *not* checked here: a
    server plan can be used by Combine-only workloads (``use_udma=False`` with
    ``combine_use_udma=True``), and dispatch/combine validate their own engine
    at the call site.
    """
    expected = _C.SERVER_RANKS_PER_DOMAIN if dedup_mode == "server" else RANKS_PER_SERVER
    if ranks_per_server is None:
        ranks_per_server = expected
    if dedup_mode not in ("rank", "server"):
        raise ValueError(
            f"dedup_mode must be 'rank' or 'server', got {dedup_mode!r}")
    if isinstance(ranks_per_server, bool) or not isinstance(ranks_per_server, int):
        raise TypeError(
            "ranks_per_server must be an int, got "
            f"{type(ranks_per_server).__name__}")
    if ranks_per_server <= 0:
        raise ValueError(
            f"ranks_per_server must be positive, got {ranks_per_server}")
    if dedup_mode != "server":
        return ranks_per_server
    if ranks_per_server != expected:
        raise NotImplementedError(
            "server dedup kernels are compiled for "
            f"{expected} ranks/server; got ranks_per_server="
            f"{ranks_per_server} for this build.")
    if R <= 0 or R % ranks_per_server != 0:
        raise ValueError(
            f"server dedup requires num_ep_ranks divisible by "
            f"{ranks_per_server}, got {R}")
    if not udma_supported and not mte_server_available:
        raise RuntimeError(
            "server dedup requires an A3 or A5 build")
    return ranks_per_server


def _validate_plan_layout(ctx: dict, plan: MoonEPCommPlan) -> None:
    """Require a saved plan to match the Buffer's layout and dedup domain."""
    if not isinstance(plan, MoonEPCommPlan):
        raise TypeError("expected a MoonEPCommPlan")
    dedup_mode = ctx.get('dedup_mode', 'rank')
    if plan.dedup_mode != dedup_mode:
        raise ValueError(
            f"plan uses {plan.dedup_mode} dedup, but this Buffer was "
            f"constructed with dedup_mode={dedup_mode!r}")
    if dedup_mode == 'server' and plan.ranks_per_server != ctx['ranks_per_server']:
        raise ValueError('plan belongs to another server domain')
    identity = (plan.N, plan.R, plan.E, plan.B, plan.NvS, plan.K)
    expected = tuple(int(ctx[name]) for name in ('N', 'R', 'E', 'B', 'NvS', 'K'))
    if tuple(int(value) for value in identity) != expected:
        raise RuntimeError("plan belongs to another Buffer layout")


def _log_context_buffer_size(ctx: dict) -> None:
    def tensor_nbytes(tensor: torch.Tensor) -> int:
        return int(tensor.numel()) * int(tensor.element_size())

    def format_nbytes(nbytes: int) -> str:
        if nbytes >= 1 << 30:
            return f"{nbytes / (1 << 30):.2f} GiB"
        if nbytes >= 1 << 20:
            return f"{nbytes / (1 << 20):.2f} MiB"
        if nbytes >= 1 << 10:
            return f"{nbytes / (1 << 10):.2f} KiB"
        return f"{nbytes} B"

    if int(ctx['rank']) != 0:
        return

    R = int(ctx['R'])
    hidden_chunk_bytes = tensor_nbytes(ctx['hidden_buf'])
    meta_vars_bytes = sum(tensor_nbytes(ctx[name]) for name in (
        'weights_buf',
        'barrier_buf',
        'dispatch_sync_buffer',
    ))
    if 'combine_sync_buffer' in ctx:
        meta_vars_bytes += tensor_nbytes(ctx['combine_sync_buffer'])
    local_temp_bytes = tensor_nbytes(ctx['planning_workspace'])
    op_workspace_bytes = sum(op._ws_bytes for op in ctx['kernels'].values())
    combine_udma_local_workspace_bytes = ctx['_rank_combine_workspace_bytes']

    log_lines = [
        "MoonEP-Ascend comm buffer sizes (per rank):",
        "  config                 : "
        f"R={ctx['R']}, S={ctx['S']}, H={ctx['H']}, E={ctx['E']}, "
        f"K={ctx['K']}, NvS={ctx['NvS']}",
        "  sm_count               : "
        f"num_sms={ctx['num_sms']}, num_sms_dedup={ctx['num_sms_dedup']}",
        f"  hidden_chunk           : {format_nbytes(hidden_chunk_bytes)}",
        f"  meta_vars              : {format_nbytes(meta_vars_bytes)}",
        f"  local_temp             : {format_nbytes(local_temp_bytes)}",
        f"  op_symmetric_workspace : {format_nbytes(op_workspace_bytes)}",
        f"  combine_udma_ws (lazy) : "
        f"{format_nbytes(combine_udma_local_workspace_bytes)}",
        f"  total_shmem+local      : "
        f"{format_nbytes(hidden_chunk_bytes + meta_vars_bytes + local_temp_bytes + op_workspace_bytes + combine_udma_local_workspace_bytes)}",
    ]
    logger.info("\n".join(log_lines))


def _create_context(
    S: int,
    H: int,
    K: int,
    E: int,
    num_ep_ranks: int,
    num_sms: int | None = None,
    token_padding: int = 128,
    B: int | None = None,
    group: "dist.ProcessGroup | None" = None,
    rank: int | None = None,
    use_udma: bool = True,
    udma_flags: dict | None = None,
    barrier_mode: str | None = None,
    dedup_mode: str = "rank",
    ranks_per_server: int | None = None,
) -> dict:
    """Pre-allocate all shmem symmetric chunks and local temp buffers.

    Ascend applies no token/expert padding and no per-allocation 2 MiB padding:
    ``NvS`` is exactly ``S*K``. Planning owns one exact-size symmetric workspace
    for device communication and the context owns one contiguous local int32
    workspace whose aligned subregions are derived by the C++ launcher.
    There is no cross-rank contiguous VA: remote chunk access goes through the
    peer symmetric address (host put/get, or device aclshmem_ptr in kernels).
    """
    if num_sms is None:
        num_sms = 32
    if type(num_sms) is not int or num_sms <= 0:
        raise ValueError(f"num_sms must be a positive int, got {num_sms}")
    R = num_ep_ranks
    uses_process_group = rank is None
    if uses_process_group:
        rank = dist.get_rank(group=group)
        assert R == dist.get_world_size(group=group), (
            f"num_ep_ranks ({R}) must equal group world size "
            f"({dist.get_world_size(group=group)})"
        )
    else:
        assert group is None, "group must be None when rank is provided explicitly"
        assert isinstance(rank, int) and 0 <= rank < R, (
            f"rank must be an int in [0, {R}), got {rank}"
        )
    N = S * K
    device = torch.npu.current_device()
    dev = f"npu:{device}"
    props = torch.npu.get_device_properties(device)
    max_sms = getattr(props, "multi_processor_count", 32)
    num_sms_dedup = _num_sms_dedup_from_env(max_sms)
    udma_supported = _C.UDMA_AVAILABLE and _is_ascend950(device, props)
    ranks_per_server = _validate_dedup_config(
        dedup_mode, ranks_per_server, R, udma_supported, _C.MTE_SERVER_DEDUP)
    server_dedup = dedup_mode == "server"

    ctx_udma_flags = {'planning': False, 'dispatch': True, 'combine': True,
                      'prefetch': True, 'grad_reduce': True}
    requested_udma = {name: bool(use_udma) for name in ctx_udma_flags}
    if udma_flags:
        requested_udma.update({name: bool(value) for name, value in udma_flags.items()})
    effective_udma = {name: bool(udma_supported and ctx_udma_flags[name] and requested_udma[name])
                      for name in ctx_udma_flags}
    route_udma = effective_udma['dispatch'] or effective_udma['combine']
    epn = E // R
    if B is None:
        B = epn
    if server_dedup and not route_udma:
        # Shared MTE buffer bounds, checked before any symmetric allocation.
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0
               for x in (S, H, K, E, R, num_sms, B)):
            raise ValueError("MTE server dimensions must be positive integers")
        if E > 1024 or E % R or B != epn:
            raise ValueError("MTE server requires E <= 1024, E divisible by R and B=E/R")
        # Allow for the largest rounded partition before num_sms is clamped.
        if S > ((1 << 31) - 56) // K // R:
            raise ValueError("MTE server indices exceed signed int32")
        if H % 16 or H > 7168 or K not in (8, 16):
            raise ValueError("MTE server requires H aligned to 16 and <= 7168, K=8/16")
    # Only the server URMA schedule fixes the Buffer budget at 32.
    if server_dedup and route_udma:
        if num_sms != 32:
            warnings.warn(f'MoonEP server URMA enabled; using num_sms=32 (requested {num_sms})',
                          RuntimeWarning, stacklevel=3)
            num_sms = 32
    elif route_udma:
        # Keep this in sync with RankUrmaGroupWidth in the native scheduler:
        # R<=16 uses one lane per rank; larger worlds use 16-lane waves when
        # divisible by 16 and otherwise the 8-rank server group width.
        rank_urma_width = R if R <= 16 else (16 if R % 16 == 0 else 8)
        required_sms = max(8, rank_urma_width)
        if not required_sms <= num_sms <= 64:
            raise ValueError(
                f'Rank URMA requires num_sms in [{required_sms}, 64] for R={R}')
    elif not 8 <= num_sms <= 56:
        bounded = min(max(num_sms, 8), 56)
        warnings.warn(f'MoonEP MTE planning supports num_sms in [8, 56]; '
                      f'using num_sms={bounded} (requested {num_sms})',
                      RuntimeWarning, stacklevel=3)
        num_sms = bounded

    assert E % R == 0, f"E ({E}) must be divisible by R ({R})"
    assert isinstance(token_padding, int) and token_padding > 0, \
        f"token_padding must be a positive int, got {token_padding}"
    assert isinstance(B, int) and B > 0, f"B must be a positive int, got {B}"

    # Ascend: no token-padding / expert-alignment padding and no 2 MiB-aligned
    # padding. shmem cross-rank transfer needs no padding to a fixed length, and
    # individual symmetric allocations need no 2 MiB alignment (only the per-PE
    # heap ``mem_size`` must be 2 MiB-aligned). The logical NvS is exactly the
    # route count S*K, and the hidden chunk is allocated at that exact shape.
    NvS = S * K

    # Planning int32 range guard (there is no cross-rank contiguous VA).
    int32_max = 2**31 - 1
    assert 0 < N < int32_max, (
        "planning requires 0 < S*K < int32_max: "
        f"S={S}, K={K}, S*K={N}, int32_max={int32_max}"
    )
    rank_dispatch = effective_udma['dispatch'] and not server_dedup
    mte_sms = min(num_sms, 56)
    planning_sms = min(num_sms, 32) if rank_dispatch else mte_sms
    barrier_mode = _extend_context(planning_sms, barrier_mode=barrier_mode)
    # Only rank planning has a transport-specific workspace layout.
    planning_kwargs = {'server_dedup': server_dedup}
    if not server_dedup:
        planning_kwargs['use_udma'] = rank_dispatch
    planning_local_elems, planning_symmetric_bytes = planning_workspace_sizes(
        S, K, E, NvS, R, planning_sms, **planning_kwargs
    )
    rank_combine_bytes = 0
    if effective_udma['combine'] and not server_dedup:
        rank_combine_bytes = _C._rank_combine_workspace_bytes(S, H, K, R)
    # ================================================================
    # Allocate communication chunks as CANN VMM physical chunks (collective).
    # Buffer-backed path only: Buffers are constructed while shmem is still
    # uninitialized; the comm chunks are CANN VMM (source VA) allocations
    # registered in the global descriptor registry. After constructing every
    # Buffer the caller runs ShmemRuntime.init_with_buffer, and
    # Buffer._ensure_shmem_views then maps each chunk to the symmetric
    # address the kernels use (not the source VA).
    # ================================================================
    hidden_buf, _, _ = create_vmm_physical([NvS, H], torch.bfloat16, device)
    # Cross-rank (symmetric) dispatch metadata.
    weights_buf, _, _ = create_vmm_physical([NvS], torch.int32, device)
    barrier_buf, _, _ = create_vmm_physical(
        [BARRIER_SLOTS], torch.int32, device)
    vmm_chunks = {
        'hidden_buf': hidden_buf._vmm_allocation,
        'weights_buf': weights_buf._vmm_allocation,
        'barrier_buf': barrier_buf._vmm_allocation,
    }

    # Rank GET has no signal pool. Keep the server pool for standalone A5 launchers.
    server_sync = server_dedup and _C.UDMA_AVAILABLE
    shmem_chunks = [hidden_buf, weights_buf, barrier_buf]
    if server_sync:
        combine_sync_bytes = R * _SERVER_COMBINE_SYNC_BYTES_PER_RANK + _SERVER_COMBINE_LOCAL_SYNC_BYTES
        combine_sync_buffer, _, _ = create_vmm_physical([combine_sync_bytes], torch.uint8, device)
        combine_sync_buffer.zero_()
        vmm_chunks['combine_sync_buffer'] = combine_sync_buffer._vmm_allocation
        shmem_chunks.append(combine_sync_buffer)

    dispatch_sync_buffer, _, _ = create_vmm_physical(
        [dispatch_sync_buffer_nbytes(R, server_dedup=server_sync)], torch.uint8, device)
    dispatch_sync_buffer.zero_()
    vmm_chunks['dispatch_sync_buffer'] = dispatch_sync_buffer._vmm_allocation
    shmem_chunks.append(dispatch_sync_buffer)
    if server_dedup and effective_udma['combine']:
        combine_workspace, _, _ = create_vmm_physical(
            [combine_put_workspace_bytes(NvS, H, R, K)], torch.uint8, device)
        vmm_chunks['combine_workspace'] = combine_workspace._vmm_allocation
        shmem_chunks.append(combine_workspace)
    else:
        combine_workspace = None
    # Zero this rank's barrier words (writes through to the VMM source VA).
    barrier_buf.zero_()

    planning_workspace = torch.empty(
        planning_local_elems, dtype=torch.int32, device=dev
    )

    # ================================================================
    # Kernel ops (ascend_deepep-style: created at Buffer init)
    # ================================================================
    ws = _op_ws_bytes_from_env()
    kernels = {
        'planning': PlanningOp(ws_bytes=planning_symmetric_bytes, num_sms=planning_sms),
        'dispatch': DispatchOp(ws_bytes=ws, num_sms=num_sms if effective_udma['dispatch'] else mte_sms),
        'combine': CombineOp(ws_bytes=ws, num_sms=num_sms if effective_udma['combine'] else mte_sms),
        'prefetch': PrefetchOp(ws_bytes=0, num_sms=num_sms),
        'grad_reduce': GradReduceOp(ws_bytes=0, num_sms=num_sms),
    }
    os.environ['ASCEND_MOONEP_USE_UDMA'] = '1' if any(effective_udma.values()) else '0'
    for name, enabled in effective_udma.items():
        os.environ[f'ASCEND_MOONEP_{name.upper()}_USE_UDMA'] = '1' if enabled else '0'

    ctx = {
        'rank': rank,
        'group': group,
        '_uses_process_group': uses_process_group,
        'R': R, 'E': E, 'S': S, 'K': K, 'H': H,
        'B': B,
        'N': N, 'NvS': NvS,
        'num_sms': num_sms,
        'num_sms_dedup': num_sms_dedup,
        'dedup_mode': dedup_mode,
        'ranks_per_server': ranks_per_server,
        'device': device,
        '_udma_supported': udma_supported,
        '_udma_ctx_flags': ctx_udma_flags,
        '_udma_user_flags': requested_udma,
        '_rank_combine_workspace_bytes': rank_combine_bytes,
        '_planning_use_udma': effective_udma['planning'],
        '_dispatch_use_udma': effective_udma['dispatch'],
        '_combine_use_udma': effective_udma['combine'],
        '_prefetch_use_udma': effective_udma['prefetch'],
        '_grad_reduce_use_udma': effective_udma['grad_reduce'],
        # shmem symmetric chunks (tensors; tensor.data_ptr() is the symmetric
        # base for peer addressing / device RMA — no separate Buffer handles).
        'hidden_buf': hidden_buf,
        'weights_buf': weights_buf,
        'barrier_buf': barrier_buf,
        'combine_workspace': combine_workspace,
        'dispatch_sync_buffer': dispatch_sync_buffer,
        'shmem_chunks': shmem_chunks,
        # CANN VMM allocations (source_va + mem_handle + shareable_va):
        # collected by the framework for buffer-backed shmem init
        # (ShmemRuntime.init_with_buffer); Buffer.destroy reverses the VMM ops.
        'vmm_chunks': vmm_chunks,
        # One local allocation; C++ slices every 32-byte-aligned subregion.
        'planning_workspace': planning_workspace,
        # Local views (rebuilt over translated shmem addresses once
        # _ensure_shmem_views runs after init_with_buffer).
        'hidden_buf_local': hidden_buf[:NvS],
        'weights_buf_local': weights_buf[:NvS],
        # Kernel ops + barrier state
        'kernels': kernels,
        'barrier_mode': barrier_mode,
        '_barrier_round': 0,
        # Buffer-backed: translated by _ensure_shmem_views after
        # init_with_buffer.
        '_shmem_views_ready': False,
        # Total VA bytes registered with buffer-backed init (actual 2 MiB-gran
        # aligned sizes of the VMM chunks / op workspaces); used by the
        # framework to budget descriptor size.
        'shmem_footprint_bytes': (
            sum(a.size for a in vmm_chunks.values())
            + sum(
                int(op._ws_tensor._vmm_allocation.size)
                if op._ws_tensor is not None
                and getattr(op._ws_tensor, '_vmm_allocation', None) is not None
                else 0
                for op in kernels.values()
            )
        ),
    }
    if server_sync:
        ctx['combine_sync_buffer'] = combine_sync_buffer
    _log_context_buffer_size(ctx)
    publish_dedup_env(dedup_mode)
    return ctx


def _extend_context(num_sms: int, *, barrier_mode: str | None) -> str:
    """Validate the process-wide policy before VMM allocation; bind after construction."""
    from . import buffer_c
    if (ShmemRuntime.is_initialized() or getattr(ShmemRuntime, '_poisoned', False)
            or buffer_c._SHMEM_BACKING_LOCKED):
        raise RuntimeError('extend context before SHMEM initialization and backing lock')
    mode = (os.environ.get('ASCEND_MOONEP_BARRIER_MODE', 'aiv-unified')
            if barrier_mode is None else barrier_mode)
    if mode not in ('mixed', 'aiv', 'aiv-unified'):
        raise ValueError('barrier_mode must be mixed, aiv, or aiv-unified')
    _C._set_world_barrier_policy(mode, num_sms, validate_only=True)
    return mode


class Buffer:
    """Ascend MoonEP communication buffer owner (buffer-backed path only).

    A Buffer owns the communication chunks, local scratch tensors, the kernel
    op objects (created at init), and the async communication stream.

    Buffer-backed only (see analysis doc §4): the comm chunks are CANN VMM
    allocations (source VA + shareable VA) registered in the global descriptor
    registry at construction; after constructing all Buffers the caller runs
    ``ShmemRuntime.init_with_buffer`` once, and on the first
    dispatch/combine/prefetch/reduce_grad the Buffer maps the chunks to the
    symmetric addresses the kernels use via ``_ensure_shmem_views``.
    Call ``destroy()`` before tearing down the process group; shmem runtime
    finalize is owned by the framework/caller (Buffer never finalizes itself).
    """

    def __init__(
        self,
        S: int,
        H: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        num_sms: int | None = None,
        token_padding: int = 128,
        B: int | None = None,
        group: "dist.ProcessGroup | None" = None,
        comm_stream_priority: int = -1,
        enable_pdl: bool = True,
        explicitly_destroy: bool = False,
        rank: int | None = None,
        *,
        dedup_mode: str = "rank",
        ranks_per_server: int | None = None,
        **kwargs,
    ):
        """Allocate and hold all communication buffers.

        Args: same as ``moonep.api.Buffer``. ``token_padding`` is accepted for
        moonep API compatibility but ignored on Ascend (no token-padding in the
        NvS layout). ``enable_pdl`` is reserved on Ascend (CUDA programmatic
        dependent launch has no equivalent) and kept only for API compatibility.
        ``rank`` may be supplied by bootstrap paths that do not create a
        torch.distributed process group. On A2/A3/A5, the default on-stream
        barrier mode is ``aiv-unified``, using this Buffer's effective
        ``num_sms``. An explicit mode overrides ``ASCEND_MOONEP_BARRIER_MODE``.
        ``mixed`` and single-AIV ``aiv`` remain available.
        """
        # Buffer-backed only: at construction shmem is uninitialized; the comm
        # chunks are CANN VMM allocations registered in the global descriptor
        # registry, awaiting ShmemRuntime.init_with_buffer from the
        # framework/tests. Call sites that need shmem addresses
        # (dispatch/combine/prefetch/reduce_grad) verify and map them through
        # _ensure_shmem_views.
        allowed_udma = {'planning', 'dispatch', 'combine', 'prefetch', 'grad_reduce'}
        use_udma = kwargs.pop('use_udma', False)
        barrier_mode = kwargs.pop('barrier_mode', None)
        if not isinstance(use_udma, bool):
            raise TypeError('use_udma must be a bool')
        udma_flags = {}
        for name in allowed_udma:
            for key in (f'{name}_use_udma', f'use_udma_{name}'):
                if key in kwargs:
                    value = kwargs.pop(key)
                    if not isinstance(value, bool):
                        raise TypeError(f'{key} must be a bool')
                    udma_flags[name] = value
                    break
        if kwargs:
            raise TypeError(f'unexpected Buffer kwargs: {sorted(kwargs)}')
        self._shmem_ready = False
        assert isinstance(comm_stream_priority, int), (
            f"comm_stream_priority must be an int, got "
            f"{type(comm_stream_priority).__name__}"
        )
        assert isinstance(enable_pdl, bool), (
            f"enable_pdl must be a bool, got {type(enable_pdl).__name__}"
        )
        self.explicitly_destroy = explicitly_destroy
        self.comm_stream_priority = comm_stream_priority
        self.enable_pdl = enable_pdl
        self._comm_buffers: CommBuffers | None = None
        self._comm_stream: torch_npu.npu.Stream | None = None
        self._destroyed = False
        self._ctx = _create_context(
            S, H, K, E, num_ep_ranks,
            num_sms=num_sms,
            token_padding=token_padding,
            B=B,
            group=group,
            rank=rank,
            use_udma=use_udma,
            udma_flags=udma_flags,
            dedup_mode=dedup_mode,
            ranks_per_server=ranks_per_server,
            barrier_mode=barrier_mode,
        )
        self._comm_stream = torch_npu.npu.Stream(
            device=int(self._ctx['device']),
            priority=self.comm_stream_priority,
        )
        _C._set_world_barrier_policy(self._ctx['barrier_mode'], self._ctx['kernels']['planning'].num_sms)

    @property
    def dedup_mode(self) -> str:
        """Dedup domain of this Buffer (``"rank"`` or ``"server"``).

        Fixed at construction; no Buffer method takes a dedup argument.
        """
        return self._require_ctx()['dedup_mode']

    @property
    def ranks_per_server(self) -> int:
        """Number of cards in one server for server-level dedup (8)."""
        return int(self._require_ctx()['ranks_per_server'])

    @property
    def destroyed(self) -> bool:
        return self._destroyed

    @property
    def symmetric_footprint(self) -> int:
        """Total CANN VMM bytes of this Buffer's comm chunks + RMA op workspaces
        (i.e. the descriptor size registered with buffer-backed shmem init).

        The framework-side local physical segments of full weight/grad/reduce
        buffers are not counted; per §6 the framework collects
        ``buffer_c.symmetric_descriptors()`` and calls init_with_buffer once.
        """
        ctx = self._ctx
        assert ctx is not None, "Buffer is destroyed"
        return int(ctx['shmem_footprint_bytes'])

    def _require_ctx(self) -> dict:
        assert not self._destroyed, "MoonEP-Ascend Buffer has been destroyed"
        assert self._ctx is not None, "MoonEP-Ascend Buffer is not initialized"
        return self._ctx

    def _ensure_shmem_views(self) -> None:
        """Translate the VMM communication chunks to their kernel-facing shmem
        addresses once the buffer-backed shmem heap is initialized.

        After ``ShmemRuntime.init_with_buffer`` each registered source VA maps
        to a local shmem symmetric address (``map_to_sym_ptr``); the kernels
        address the chunks via that symmetric address (``aclshmem_ptr`` / device
        RMA), so the ctx chunk tensors are rebuilt over the translated pointers.
        Idempotent; raises if shmem is not yet buffer-backedly initialized.
        """
        ctx = self._require_ctx()
        if ctx.get('_shmem_views_ready'):
            return
        if not ShmemRuntime.is_initialized():
            raise RuntimeError(
                "MoonEP-Ascend Buffer requires the buffer-backed shmem heap "
                "(ShmemRuntime.init_with_buffer) before dispatch/combine/"
                "prefetch/reduce_grad; construct all Buffers first, then call "
                "ShmemRuntime.init_with_buffer")
        if ctx['_dispatch_use_udma'] or ctx['_combine_use_udma']:
            rank, world, qps = ShmemRuntime._active_config
            allowed = (2,) if ctx['dedup_mode'] == 'server' else (1, 2, 3, 6)
            if (rank, world) != (ctx['rank'], ctx['R']) or qps not in allowed:
                raise ValueError('Buffer topology or QP count does not match the URMA runtime')
        for name, allocation in ctx['vmm_chunks'].items():
            sym = map_to_sym_ptr(allocation.source_va, name)
            src = ctx[name]
            ctx[name] = create_sym_tensor_from_ptr(
                sym, src.shape, src.dtype, src.device)
        ctx['hidden_buf_local'] = ctx['hidden_buf'][:ctx['NvS']]
        ctx['weights_buf_local'] = ctx['weights_buf'][:ctx['NvS']]
        ctx['_shmem_views_ready'] = True
        self._shmem_ready = True

    def destroy(self) -> None:
        """Synchronize and release all shmem symmetric resources.

        Collective: every rank must call ``destroy`` together. Must be called
        before tearing down the process group. Idempotent.

        Ordering contract (R4): ``ShmemRuntime.finalize()`` MUST run before
        this method. The Buffer never finalizes shmem itself (that belongs to
        the framework/caller); the VMM physical handles must stay alive until
        ``aclshmem_finalize`` completes (shmem_host_init.h) — freeing physical
        memory before finalize is a use-after-free. See
        kernel_test_utils.destroy_active_buffers.
        """
        if self._destroyed:
            return
        ctx = self._ctx
        if ctx is None:
            self._destroyed = True
            return

        # Reject before touching any op while SHMEM still owns VMM backing,
        # including when collective finalize failed.
        from . import buffer_c
        if buffer_c._SHMEM_BACKING_LOCKED:
            raise RuntimeError(
                'cannot release VMM descriptor backing before a successful '
                'collective shmem finalize')

        # torch_npu.npu.synchronize() below already drains every stream on the
        # device, including the comm stream, so no separate comm-stream sync.
        torch_npu.npu.synchronize()
        group = ctx.get('group')
        uses_process_group = bool(ctx.get('_uses_process_group', True))
        if uses_process_group and dist.is_initialized():
            dist.barrier(group=group)

        # Collective teardown: kernel ops first (their workspaces), then the
        # VMM communication chunks (unmap -> release -> free_physical), then a
        # trailing barrier so no rank frees memory another rank is still using.
        # Global shmem init/finalize belongs to the framework/caller (the
        # Buffer does not shmem_finalize itself).
        for op in ctx['kernels'].values():
            op.destroy()
        for allocation in ctx['vmm_chunks'].values():
            allocation.destroy()
        if uses_process_group:
            dist.barrier(group=group)

        # Drop views before owners. Tensor deleters must NOT release the shmem
        # allocations — release happened via core.free above.
        for key in (
            'hidden_buf_local',
            'weights_buf_local',
            'hidden_buf',
            'weights_buf',
            'barrier_buf',
            'combine_sync_buffer',
            'planning_workspace',
            'dispatch_sync_buffer',
            'combine_workspace',
        ):
            ctx.pop(key, None)
        ctx.clear()
        self._ctx = None
        self._comm_stream = None
        self._destroyed = True
        self._comm_buffers = None
        self.__dict__.get('_native_storage_bindings', []).clear()

    def __del__(self):
        if getattr(self, "_destroyed", True):
            return
        if getattr(self, "explicitly_destroy", False):
            warnings.warn(
                "MoonEP-Ascend Buffer was not destroyed explicitly; resources may leak.",
                ResourceWarning,
            )
            return
        try:
            self.destroy()
        except Exception as exc:
            warnings.warn(
                f"MoonEP-Ascend Buffer destructor failed to destroy resources: {exc!r}",
                ResourceWarning,
            )

    @staticmethod
    def _record_streams(tensors, stream: torch_npu.npu.Stream) -> None:
        record_streams(tensors, stream)

    @staticmethod
    def _plan_runtime_tensors(plan: MoonEPCommPlan):
        return (
            plan.dst,
            plan.experts_to_copy,
            plan.zero_fill_ranges,
            plan.remote_stats,
            plan.dup_groups,
            plan.dup_loffs,
            plan.dup_counts,
        )

    @property
    def comm_stream(self):
        """The single ordered native communication stream (read-only binding)."""
        self._require_ctx()
        return self._comm_stream

    def barrier_on_stream(self, stream):
        """Enqueue the configured collective fence; caller owns its ordering."""
        self._require_ctx()
        if stream.device != self._comm_stream.device:
            raise ValueError('barrier stream must share the Buffer device')
        _C.acl_shmem_barrier_all_on_stream(stream.npu_stream)

    def prepare_comm_buffers(self, hidden_source, route_source):
        """Prepare caller-owned banks after SHMEM init, before hot calls.

        Register the VMM backing for both sources before init_with_buffer.
        This method only maps views; it does not allocate memory or choose capacity.
        """
        ctx = self._require_ctx()
        nvs, hidden_size = int(ctx['NvS']), int(ctx['H'])
        if (hidden_source.dtype != torch.bfloat16 or route_source.dtype != torch.int32 or
                tuple(hidden_source.shape) != (nvs, hidden_size) or
                tuple(route_source.shape) != (nvs,) or
                hidden_source.device != ctx['hidden_buf_local'].device or
                route_source.device != hidden_source.device or overlaps(hidden_source, route_source)):
            raise ValueError('expected distinct capacity-sized BF16 hidden and INT32 route VMM sources')
        hidden, route = symmetric_source(hidden_source), symmetric_source(route_source)
        result = CommBuffers(hidden, route, (hidden_source, route_source))
        self.__dict__.setdefault('_native_storage_bindings', []).append(result)
        return result

    def set_comm_buffers(self, comm_buffers: CommBuffers | None) -> None:
        """Select prepared storage for subsequent Dispatch and Combine calls.

        Selection does not wait for outstanding work or release the old bank.
        Use one host submission thread; callers own cross-rank and reuse order.
        None selects the Buffer's default storage.
        """
        self._require_ctx()
        if comm_buffers is not None and not isinstance(comm_buffers, CommBuffers):
            raise TypeError('comm_buffers must be CommBuffers or None')
        self._comm_buffers = comm_buffers

    def prepare_expert_binding(self, expert_tensors, comm_buffer_source) -> ExpertPointerBinding:
        """Prepare expert addresses and one registered local communication buffer.

        The communication buffer dtype selects BF16 expert weight sources or
        FP32 canonical gradient destinations; expert tensors must match it.
        All device pointer metadata/scratch is prepared
        here, never on an execution-path cache miss. Addresses must stay fixed.
        Prepare and submit from the same caller stream. Async submission makes
        the communication stream wait for that caller stream.
        """
        ctx = self._require_ctx()
        expert_tensors = tuple(expert_tensors)
        ranks, slots = int(ctx['R']), int(ctx['B'])
        local_experts = int(ctx['E']) // ranks
        dtype = comm_buffer_source.dtype
        if dtype not in (torch.bfloat16, torch.float32):
            raise TypeError('expert communication buffer must be BF16 or FP32')
        if (comm_buffer_source.ndim != 3 or comm_buffer_source.shape[0] != slots or
                min(comm_buffer_source.shape[1:]) <= 0 or
                comm_buffer_source.device != ctx['hidden_buf_local'].device):
            raise ValueError('expert communication buffer must be local [B,M,N] on the Buffer device')
        comm_buffer = symmetric_source(comm_buffer_source)
        addresses, ranges = self._validate_expert_tensors(
            expert_tensors, comm_buffer, dtype=dtype, operation='prepare expert pointers', expected_experts=local_experts)
        self._validate_expert_ranges(ranges, comm_buffer_source, comm_buffer, dtype=dtype)
        if dtype == torch.float32:
            self._prepare_grad_reduce_storage(ctx, comm_buffer)
        expert_views = tuple(ref.detach() for ref in expert_tensors)
        expert_ptrs = torch.tensor(addresses, dtype=torch.int64, device=comm_buffer.device)
        result = ExpertPointerBinding(expert_tensors, expert_views, comm_buffer, comm_buffer_source, expert_ptrs,
            tuple(tensor_signature(ref) for ref in expert_tensors))
        self.__dict__.setdefault('_native_storage_bindings', []).append(result)
        return result

    def prepare_weight_prefetch_binding(self, comm_buffer_source: torch.Tensor) -> WeightPrefetchBinding:
        """Prepare a registered BF16 [B,M,N] slot and an INT64 [L] table after SHMEM init."""
        ctx = self._require_ctx()
        slots = int(ctx['B'])
        if (not isinstance(comm_buffer_source, torch.Tensor) or
                comm_buffer_source.dtype != torch.bfloat16 or
                comm_buffer_source.ndim != 3 or comm_buffer_source.shape[0] != slots or
                min(comm_buffer_source.shape[1:]) <= 0 or not comm_buffer_source.is_contiguous() or
                comm_buffer_source.device != ctx['hidden_buf_local'].device):
            raise ValueError('weight prefetch slots must be contiguous BF16 [B,M,N] on the Buffer device')
        comm_buffer = symmetric_source(comm_buffer_source)
        local_experts = int(ctx['E']) // int(ctx['R'])
        rows, cols = map(int, comm_buffer.shape[1:])
        expert_bytes = rows * cols * comm_buffer.element_size()
        slot_bytes = slots * expert_bytes
        slot_ranges = tuple((start, start + slot_bytes)
                            for start in (comm_buffer_source.data_ptr(), comm_buffer.data_ptr()))
        expert_ptrs = torch.empty(local_experts, dtype=torch.int64, device=comm_buffer.device)
        binding = WeightPrefetchBinding(comm_buffer, comm_buffer_source, expert_ptrs,
                                        (local_experts, rows, cols), expert_bytes, slot_ranges, self._comm_stream)
        self.__dict__.setdefault('_native_storage_bindings', []).append(binding)
        return binding

    def prepare_grad_reduce_binding(self, comm_buffer_source: torch.Tensor) -> GradReduceBinding:
        """Prepare registered FP32 slots and an INT64 target table after SHMEM init."""
        ctx = self._require_ctx()
        slots = int(ctx['B'])
        if (not isinstance(comm_buffer_source, torch.Tensor) or
                comm_buffer_source.dtype != torch.float32 or
                comm_buffer_source.ndim != 3 or comm_buffer_source.shape[0] != slots or
                min(comm_buffer_source.shape[1:]) <= 0 or not comm_buffer_source.is_contiguous() or
                comm_buffer_source.device != ctx['hidden_buf_local'].device):
            raise ValueError('grad reduce slots must be contiguous FP32 [B,M,N] on the Buffer device')
        comm_buffer = symmetric_source(comm_buffer_source)
        self._prepare_grad_reduce_storage(ctx, comm_buffer)
        expert_ptrs = torch.empty(slots, dtype=torch.int64, device=comm_buffer.device)
        binding = GradReduceBinding(comm_buffer, comm_buffer_source, expert_ptrs, self._comm_stream)
        self.__dict__.setdefault('_native_storage_bindings', []).append(binding)
        return binding

    @staticmethod
    def _prepare_grad_reduce_storage(ctx, comm_buffer):
        ranks, slots = int(ctx['R']), int(ctx['B'])
        if slots != int(ctx['E']) // ranks:
            raise ValueError('gradient reduction requires one gradient slot per local expert')
        if ctx.get('_grad_reduce_use_udma', False) and ctx.get('_grad_reduce_target_workspace') is None:
            elements = _C._grad_reduce_workspace_elements(ctx['num_sms'])
            ctx['_grad_reduce_target_workspace'] = torch.empty(
                elements, dtype=torch.float32, device=comm_buffer.device)

    def _update_expert_binding(self, binding: WeightPrefetchBinding, local_weight: torch.Tensor | None) -> None:
        """Refresh the device pointer table on the stream that will consume it."""
        if (not isinstance(local_weight, torch.Tensor) or local_weight.shape != binding.local_shape or
                local_weight.dtype != torch.bfloat16 or local_weight.device != binding.comm_buffer.device or
                not local_weight.is_contiguous()):
            raise ValueError(f'expected contiguous BF16 local_weight {binding.local_shape} on the Buffer device')

        start = local_weight.data_ptr()
        end = start + binding.local_shape[0] * binding.expert_bytes
        if any(start < slot_end and slot_start < end for slot_start, slot_end in binding.slot_ranges):
            raise ValueError('local_weight must not alias its communication buffer')
        # Each copy has its own pinned input. TorchNPU tracks its lifetime until the H2D copy finishes.
        addresses = torch.tensor(list(range(start, end, binding.expert_bytes)), dtype=torch.int64,
                                 device='cpu', pin_memory=True)
        binding.expert_ptrs.copy_(addresses, non_blocking=True)
        local_weight.record_stream(torch_npu.npu.current_stream())

    def _update_grad_binding(self, binding: GradReduceBinding, grad_targets: Sequence[torch.Tensor] | None,
                             stream: torch.Stream) -> None:
        """Refresh the device target table on the stream that will consume it."""
        if grad_targets is None:
            raise TypeError('GradReduceBinding requires grad_targets')
        targets = tuple(grad_targets)
        addresses, ranges = self._validate_expert_tensors(
            targets, binding.comm_buffer, dtype=torch.float32, operation='reduce grad to pointers',
            expected_experts=binding.expert_ptrs.numel())
        self._validate_expert_ranges(ranges, binding.comm_buffer_source, binding.comm_buffer, dtype=torch.float32)
        self._record_streams(targets, stream)
        pinned_addresses = torch.tensor(addresses, dtype=torch.int64, device='cpu', pin_memory=True)
        binding.expert_ptrs.copy_(pinned_addresses, non_blocking=True)

    def _validate_pointer_binding(self, binding, plan, *, dtype):
        ctx = self._require_ctx()
        dynamic_type = WeightPrefetchBinding if dtype == torch.bfloat16 else GradReduceBinding
        dynamic = isinstance(binding, dynamic_type)
        if not dynamic and not isinstance(binding, ExpertPointerBinding):
            raise TypeError(f'expert pointer binding must be ExpertPointerBinding or {dynamic_type.__name__}')
        if not ShmemRuntime.is_initialized() or getattr(ShmemRuntime, '_poisoned', False):
            raise RuntimeError('expert pointer execution requires initialized healthy SHMEM')
        if dynamic:
            if binding._comm_stream is not self._comm_stream:
                operation = 'weight prefetch' if dtype == torch.bfloat16 else 'grad reduce'
                raise ValueError(f'{operation} binding belongs to another Buffer')
        else:
            validate_unchanged(binding.expert_tensors, binding.tensor_signatures)
        if binding.comm_buffer.dtype != dtype:
            raise TypeError('expert pointer binding has the wrong projection dtype')
        self._validate_expert_plan(plan, binding.comm_buffer, 'expert pointer communication')
        return ctx

    def prefetch_weight_from_ptrs(self, plan, weight_binding, async_finish: bool = False, *,
                                  local_weight: torch.Tensor | None = None):
        """Prefetch BF16 expert weights through their prepared address table.

        For a WeightPrefetchBinding, pass the current contiguous BF16 [L,M,N]
        local_weight. The caller orders preparation before first use and the
        weight and plan producers before each submission. Across streams, order
        each reuse after the previous table readers and slot consumers. Order
        weight reshard or storage reuse after prefetch completes.
        """
        binding = weight_binding
        ctx = self._validate_pointer_binding(binding, plan, dtype=torch.bfloat16)
        dynamic = isinstance(binding, WeightPrefetchBinding)
        if not dynamic and local_weight is not None:
            raise TypeError('local_weight requires a WeightPrefetchBinding')
        operation = ctx['kernels']['prefetch'].compute_from_ptrs
        args = (ctx, binding.expert_ptrs, binding.comm_buffer, plan.experts_to_copy)
        if not async_finish:
            if dynamic:
                self._update_expert_binding(binding, local_weight)
            operation(*args)
            return None

        prev_stream = torch_npu.npu.current_stream()
        with torch_npu.npu.stream(self._comm_stream):
            if prev_stream != self._comm_stream:
                self._comm_stream.wait_stream(prev_stream)
            if dynamic:
                self._update_expert_binding(binding, local_weight)
            operation(*args)
            tensors = (binding.comm_buffer, binding.comm_buffer_source, binding.expert_ptrs, plan.experts_to_copy)
            if not dynamic:
                tensors = (*binding.expert_views, *tensors)
            self._record_streams(tensors, self._comm_stream)
        done = self._comm_stream.record_event()
        return done

    def reduce_grad_to_ptrs(self, plan, grad_binding, async_finish: bool = False, *,
                            grad_targets: Sequence[torch.Tensor] | None = None):
        """Accumulate FP32 slot gradients into prepared expert destinations.

        For a GradReduceBinding, supply one contiguous FP32 tensor per local
        expert in grad_targets. Every reduction adds to its targets' current
        values. When continuing an accumulation in replacement storage, carry
        over the previous gradients before submission.

        Publish all ranks' slots before reduction. The caller orders target
        producers, target consumers and the reuse of slots, the pointer table
        and the shared UDMA workspace. Use the returned event to order other
        streams after an async reduction and its slot clear.
        """
        binding = grad_binding
        ctx = self._validate_pointer_binding(binding, plan, dtype=torch.float32)
        dynamic = isinstance(binding, GradReduceBinding)
        if not dynamic and grad_targets is not None:
            raise TypeError('grad_targets requires a GradReduceBinding')

        operation = ctx['kernels']['grad_reduce'].compute_targets
        args = (ctx, binding.expert_ptrs, binding.comm_buffer, plan.experts_to_copy)
        rank, num_sms = int(ctx['rank']), int(ctx['num_sms'])
        tensors = (binding.comm_buffer, binding.comm_buffer_source, binding.expert_ptrs, plan.experts_to_copy,
                   ctx.get('_grad_reduce_target_workspace'))
        if not async_finish:
            if dynamic:
                stream = torch_npu.npu.current_stream()
                self._update_grad_binding(binding, grad_targets, stream)
                self._record_streams(tensors, stream)
            operation(*args, rank=rank, num_sms=num_sms)
            return None

        prev_stream = torch_npu.npu.current_stream()
        with torch_npu.npu.stream(self._comm_stream):
            if prev_stream != self._comm_stream:
                self._comm_stream.wait_stream(prev_stream)
            if dynamic:
                self._update_grad_binding(binding, grad_targets, self._comm_stream)
            operation(*args, rank=rank, num_sms=num_sms)
            if not dynamic:
                tensors = (*binding.expert_views, *tensors)
            self._record_streams(tensors, self._comm_stream)
        done = self._comm_stream.record_event()
        return done


    def _run_dispatch_on_current_stream(
        self,
        ctx: dict,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None,
        planning_args,
        plan: MoonEPCommPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        *,
        inter_rank_sync: bool,
        zero_copy: bool,
        router_weights_zero_copy: bool = False,
    ) -> None:
        stream = torch_npu.npu.current_stream().npu_stream
        if inter_rank_sync:
            cross_rank_barrier(ctx, stream)

        if planning_args is not None:
            topk_flat, tokens_per_expert, cu_seqlens = planning_args
            ctx['kernels']['planning'].compute(
                ctx.get('_comm_owner_ctx', ctx), topk_flat, tokens_per_expert, cu_seqlens, plan,
                shmem_instance_id=0)

        ctx['kernels']['dispatch'].compute(
            ctx,
            hidden_sh,
            route_weights_sk,
            plan,
            build_dedup_map=planning_args is not None,
            shmem_instance_id=0,
        )
        if not zero_copy:
            # master-style boundary copy of the hidden shard (same stream).
            hidden_nvsh.copy_(ctx['hidden_buf_local'])
        if route_weights_nvs is not None and not router_weights_zero_copy:
            route_weights_nvs.copy_(
                ctx['weights_buf_local'].view(torch.float32)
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
        inter_rank_sync: bool,
        zero_copy: bool,
        router_weights_zero_copy: bool = False,
    ) -> None:
        if not zero_copy:
            # master-style boundary copy of the hidden shard (same stream).
            ctx['hidden_buf_local'].copy_(hidden_nvsh)
        if route_weights_nvs is not None and not router_weights_zero_copy:
            ctx['weights_buf_local'].copy_(
                route_weights_nvs.view(torch.int32)
            )
        # Publish the local shard before either implementation starts reading
        # peer shards.  Keeping this boundary common lets CombineOp own the
        # implementation selection without duplicating Buffer call paths.
        if inter_rank_sync:
            # Fetch the raw stream after the copies to flush torch_npu's CPU
            # task queue before enqueueing the SHMEM barrier (upstream PR #14).
            stream = torch_npu.npu.current_stream().npu_stream
            cross_rank_barrier(ctx, stream)
        # Prologue is folded into moonEP_combine (cf. dispatch_epilogue).
        ctx['kernels']['combine'].compute(
            ctx,
            hidden_sh,
            plan,
            output_sk=route_weights_sk,
            shmem_instance_id=0,
        )

    @staticmethod
    def _validate_expert_tensors(expert_tensors, comm_buffer, *, dtype, operation, expected_experts):
        """Host metadata validation only; never materialize a device tensor."""
        expert_tensors = tuple(expert_tensors)
        if _C is None:
            raise RuntimeError(f"{operation} requires the npu_patch native extension")
        if not isinstance(comm_buffer, torch.Tensor) or comm_buffer.ndim < 2:
            raise TypeError(f"{operation} comm_buffer must be a [B,...] Tensor")
        if not comm_buffer.is_contiguous() or comm_buffer.dtype != dtype:
            raise TypeError(f"{operation} comm_buffer must be contiguous {dtype}")
        count = expected_experts
        if type(count) is not int or count <= 0 or len(expert_tensors) != count:
            raise ValueError(f"{operation} requires exactly {count} local expert references")
        row_shape = tuple(int(value) for value in comm_buffer.shape[1:])
        addresses = []
        ranges = []
        for index, ref in enumerate(expert_tensors):
            if not isinstance(ref, torch.Tensor):
                raise TypeError(f"{operation} reference {index} is not a Tensor")
            if ref.device != comm_buffer.device:
                raise RuntimeError(f"{operation} references and slots must share one NPU")
            if ref.dtype != dtype or not ref.is_contiguous():
                raise TypeError(f"{operation} references must be contiguous {dtype}")
            if tuple(int(value) for value in ref.shape) != row_shape:
                raise ValueError(
                    f"{operation} reference {index} shape {tuple(ref.shape)} "
                    f"does not match slot row {row_shape}"
                )
            begin = int(ref.data_ptr())
            end = begin + int(ref.numel()) * int(ref.element_size())
            addresses.append(begin)
            ranges.append((begin, end))
        return addresses, ranges

    @staticmethod
    def _validate_expert_ranges(ranges, comm_buffer_source, comm_buffer, *, dtype):
        slot_bytes = comm_buffer_source.numel() * comm_buffer_source.element_size()
        if any(start < base + slot_bytes and base < end
               for base in (comm_buffer_source.data_ptr(), comm_buffer.data_ptr()) for start, end in ranges):
            raise ValueError('expert tensors must not alias their communication buffer')
        if dtype == torch.float32:
            ordered = sorted(ranges)
            if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
                raise ValueError('canonical gradient destinations must not overlap')


    def _validate_expert_plan(self, plan, comm_buffer, operation):
        if not isinstance(plan, MoonEPCommPlan):
            raise TypeError(f"{operation} requires a MoonEPCommPlan")
        ctx = self._require_ctx()
        _validate_plan_layout(ctx, plan)
        experts_to_copy = plan.experts_to_copy
        if (
            experts_to_copy.dtype != torch.int32
            or experts_to_copy.ndim != 2
            or not experts_to_copy.is_contiguous()
        ):
            raise TypeError(f"{operation} plan must contain contiguous INT32 [R,B] experts")
        if experts_to_copy.device != comm_buffer.device:
            raise RuntimeError(f"{operation} plan and comm_buffer must share one NPU")
        if int(experts_to_copy.shape[1]) != int(comm_buffer.shape[0]):
            raise ValueError(f"{operation} plan B does not match comm_buffer")


    def _run_prefetch_weight_on_current_stream(
        self,
        ctx: dict,
        experts_to_copy: torch.Tensor,
        weight_prefetch_args,
    ) -> None:
        """Prefetch expert weights into the local prefetch slots.

        Buffer-backed only: each ``full_weight`` is a framework-side CANN VMM
        ``[E+B, H, H']`` tensor. Map it to the local symmetric base
        (``map_to_sym_ptr``) and build the op's *local* shmem tensors:
          - ``weight_home``  = this rank's local home chunk (logical shape
            ``[E]``; data_ptr is the local home symmetric base, only rows
            [0, epn) are backed/read);
          - ``weight_slots`` = this rank's local slot chunk, shape
            ``[B, H, H']``.
        This matches the kernel addressing ``owner = expert/epn`` and
        ``source = (expert%epn)*H*Hp`` (analysis §4.2).
        """
        self._ensure_shmem_views()
        server_dedup = ctx['dedup_mode'] == 'server'
        if server_dedup:
            cross_rank_barrier(ctx, torch_npu.npu.current_stream().npu_stream)
        E = int(ctx['E'])
        local_experts = experts_to_copy[int(ctx['rank'])]  # this rank's [B] row
        # The op layer requires shmem tensors pointing at the "local part of
        # symmetric memory": this rank's local home chunk / [B] slot chunk,
        # with every rank's chunks occupying the same symmetric slots.
        # The kernel resolves peers via aclshmem_ptr with
        # owner=expert/epn, source=(expert%epn)*H*Hp, where epn is derived
        # from weight_home.shape[0] (logical E), while data_ptr is the local
        # home symmetric base (only rows [0, epn) are backed). Per §6 the
        # framework registers the full weight's *local physical segments* and
        # attaches this rank's source VAs to the tensor:
        #   _moonep_owner_source_va -- source VA of the local home chunk
        #   _moonep_slot_source_va  -- source VA of the local slot chunk
        # Buffer maps them to local symmetric bases via get_buffer_ptr and
        # builds the shmem tensors.
        B = int(ctx['B'])
        for full_weight in weight_prefetch_args:
            H = int(full_weight.shape[1])
            Hp = int(full_weight.shape[2])
            owner_src = getattr(full_weight, _OWNER_SOURCE_VA_ATTR, None)
            slot_src = getattr(full_weight, _SLOT_SOURCE_VA_ATTR, None)
            if owner_src is None or slot_src is None:
                raise RuntimeError(
                    "full_weight is missing _moonep_owner_source_va / "
                    "_moonep_slot_source_va: the framework must attach this "
                    "rank's local home/slot chunk source VAs (buffer_c."
                    "attach_local_source_vas) so the Buffer can translate them "
                    "via get_buffer_ptr (analysis §4.2 / §6)")
            # Logical shape [E] (the kernel derives epn from it); data_ptr is
            # the local home base.
            weight_home = create_sym_tensor_from_source(
                owner_src, [E, H, Hp], torch.bfloat16, full_weight.device,
                'weight_home', allow_logical_extent=True)
            weight_slots = create_sym_tensor_from_source(
                slot_src, [B, H, Hp], torch.bfloat16, full_weight.device,
                'weight_slots')
            ctx['kernels']['prefetch'].compute(
                ctx,
                weight_home,
                weight_slots,
                local_experts,
                shmem_instance_id=0,
            )
        if server_dedup:
            cross_rank_barrier(ctx, torch_npu.npu.current_stream().npu_stream)

    def _run_reduce_grad_on_current_stream(
        self,
        ctx: dict,
        experts_to_copy: torch.Tensor,
        projection_grads,
        reduce_buffers,
    ) -> None:
        """Reduce duplicated experts' weight grads back to their home ranks.

        Buffer-backed only: ``full_grad`` (``[E+B,H,H']`` fp32) and
        ``reduce_buffer`` (the ``[R,B,H,H']`` compatibility view or a
        ``[B,H,H']`` local slot carrier) are framework-side VMM tensors; map
        them to local symmetric bases and build the op's *local* shmem tensors
        (analysis §4.3):
          - ``full_grad_home`` = this rank's home grad rows (physical
            ``[E/R]``; data_ptr points at the local home base);
          - ``reduce_slots``   = this rank's local reduction slots
            ``[B, H, H']``.
        ``experts_to_copy`` still carries the full ``[R, B]`` plan.
        """
        self._ensure_shmem_views()
        if ctx['dedup_mode'] == 'server':
            cross_rank_barrier(ctx, torch_npu.npu.current_stream().npu_stream)
        rank = int(ctx['rank'])
        E = int(ctx['E'])
        R = int(ctx['R'])
        if R <= 0 or E % R:
            raise RuntimeError(
                f'invalid expert layout for grad reduce: E={E}, R={R}')
        epn = E // R
        B = int(ctx['B'])
        num_sms = int(ctx['num_sms'])
        for full_grad, reduce_buffer in zip(projection_grads, reduce_buffers):
            # Buffer-backed only: full_grad / reduce_buffer -> local shmem
            # tensors. The framework attaches this rank's local physical
            # segment source VAs (_moonep_owner_source_va /
            # _moonep_slot_source_va), which the Buffer maps to local symmetric
            # bases via get_buffer_ptr:
            #   full_grad_home = symmetric base of this rank's home grad chunk
            #     (physical shape [epn=E/R], data_ptr on the local home
            #     backing). The GradReduce native ABI accepts epn directly
            #     since 43aba6a; faking this view as [E] makes the kernel run
            #     past the caller-owned physical allocation when EP > 1.
            #   reduce_slots   = symmetric base of this rank's local reduce
            #     slot chunk.
            H = int(full_grad.shape[1])
            Hp = int(full_grad.shape[2])
            owner_src = getattr(full_grad, _OWNER_SOURCE_VA_ATTR, None)
            slot_src = getattr(reduce_buffer, _SLOT_SOURCE_VA_ATTR, None)
            if owner_src is None or slot_src is None:
                raise RuntimeError(
                    "full_grad / reduce_buffer missing "
                    "_moonep_owner_source_va / _moonep_slot_source_va: the "
                    "framework must attach this rank's local home/slot chunk "
                    "source VAs (buffer_c.attach_local_source_vas) so the "
                    "Buffer can translate them via get_buffer_ptr (analysis "
                    "§4.3 / §6)")
            full_grad_home = create_sym_tensor_from_source(
                owner_src, [epn, H, Hp], torch.float32, full_grad.device,
                'full_grad_home')
            reduce_slots = create_sym_tensor_from_source(
                slot_src, [B, H, Hp], torch.float32, reduce_buffer.device,
                'reduce_slots')
            ctx['kernels']['grad_reduce'].compute(
                ctx,
                full_grad_home,
                reduce_slots,
                experts_to_copy,
                rank=rank,
                num_sms=num_sms,
                shmem_instance_id=0,
            )

    # ------------------------------------------------------------------
    # Public API (identical signatures to moonep.api.Buffer)
    # ------------------------------------------------------------------
    def dispatch(
        self,
        hidden_sh: torch.Tensor,
        route_weights_sk: torch.Tensor | None = None,
        topk_experts_sk: torch.Tensor | None = None,
        tokens_per_expert: torch.Tensor | None = None,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        inter_rank_sync: bool = True,
        zero_copy: bool = False,
        router_weights_zero_copy: bool = False,
    ):
        """dispatch fwd: run planning (unless reusing a plan) and scatter tokens
        to their expert-grouped positions on remote ranks.

        Same contract as ``moonep.api.Buffer.dispatch``; ``zero_copy`` returns a
        hidden view of the local symmetric shard (which remote ranks have written
        into via the peer address), and ``router_weights_zero_copy`` independently
        returns the ``route_weights_nvs`` fp32 view of ``weights_buf_local``
        instead of a fresh copy (default False, matching the CUDA API).
        Autograd integrations must manage their own Tensor wrappers and saved
        values before returning these aliases through a custom Function.
        Input shapes must match S, H and K fixed at Buffer construction.
        Only plan-defined rows are valid; callers own initialization of unused
        carrier capacity before including it in downstream computation.
        """
        ctx = self._require_ctx()
        if ctx['dedup_mode'] == 'server' and ctx['_dispatch_use_udma']:
            validate_server_dispatch_ranks(int(ctx['R']))

        comm_buffers = getattr(self, '_comm_buffers', None)
        self._ensure_shmem_views()

        if plan is None:
            assert topk_experts_sk is not None and tokens_per_expert is not None
            topk_flat = topk_experts_sk.reshape(-1)
            assert topk_flat.dtype == torch.int32 and topk_flat.numel() == int(ctx['N'])
            assert tokens_per_expert.dtype == torch.int32
            assert tokens_per_expert.numel() == int(ctx['E']) and tokens_per_expert.is_contiguous()
            plan, cu_seqlens = allocate_planning_outputs(ctx)
            planning_args = (topk_flat, tokens_per_expert, cu_seqlens)
        else:
            cu_seqlens = None
            planning_args = None
            _validate_plan_layout(ctx, plan)

        if comm_buffers is not None:
            ctx = comm_context(ctx, comm_buffers)

        if zero_copy:
            hidden_nvsh = ctx['hidden_buf_local']
        else:
            hidden_nvsh = torch.empty_like(ctx['hidden_buf_local'])
        if route_weights_sk is None:
            route_weights_nvs = None
        elif router_weights_zero_copy:
            route_weights_nvs = ctx['weights_buf_local'].view(torch.float32)
        else:
            route_weights_nvs = torch.empty(
                ctx['NvS'], dtype=torch.float32, device=ctx['weights_buf'].device)

        if not async_finish:
            self._run_dispatch_on_current_stream(
                ctx,
                hidden_sh,
                route_weights_sk,
                planning_args,
                plan,
                hidden_nvsh,
                route_weights_nvs,
                inter_rank_sync=inter_rank_sync,
                zero_copy=zero_copy,
                router_weights_zero_copy=router_weights_zero_copy,
            )
            return hidden_nvsh, route_weights_nvs, cu_seqlens, plan

        # True async: launch the kernels on a dedicated comm_stream and return
        # its event without blocking the host. Cross-rank sync runs on
        # comm_stream via cross_rank_barrier's on-stream primitive
        # (acl_shmem_barrier_all_on_stream); no torch.npu.synchronize +
        # dist.barrier needed. Back-to-back async ops use _barrier_round
        # generations to avoid deadlocking on the shared sync_counter.
        tensors = (
            hidden_sh, route_weights_sk, hidden_nvsh, route_weights_nvs,
            plan.dst, plan.experts_to_copy, plan.zero_fill_ranges,
            plan.remote_stats, plan.dup_groups, plan.dup_loffs,
            plan.dup_counts,
            *(planning_args or ()),
        )
        if comm_buffers is not None:
            tensors += (*comm_buffers.sources, comm_buffers.hidden, comm_buffers.route)
        # First make comm_stream wait for sync work already queued on the
        # current stream (e.g. a preceding dispatch) to drain, then launch
        # async on comm_stream; otherwise the two streams race over the same
        # dependent data and the device-side barrier desyncs and hangs.
        # wait_stream is an inter-stream event handshake (no host block).
        prev_stream = torch_npu.npu.current_stream()
        with torch_npu.npu.stream(self._comm_stream):
            self._comm_stream.wait_stream(prev_stream)
            self._run_dispatch_on_current_stream(
                ctx,
                hidden_sh,
                route_weights_sk,
                planning_args,
                plan,
                hidden_nvsh,
                route_weights_nvs,
                inter_rank_sync=inter_rank_sync,
                zero_copy=zero_copy,
                router_weights_zero_copy=router_weights_zero_copy,
            )
            self._record_streams(tensors, self._comm_stream)
        done = self._comm_stream.record_event()

        return hidden_nvsh, route_weights_nvs, cu_seqlens, plan, done

    def prefetch_weight(
        self,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        *,
        full_gate_weight: torch.Tensor | None = None,
        full_up_weight: torch.Tensor | None = None,
        full_down_weight: torch.Tensor | None = None,
    ):
        """Prefetch the remote expert weights selected by ``plan`` into the
        local prefetch slots (dispatch fwd, weight side)."""
        weight_prefetch_args = (full_gate_weight, full_up_weight, full_down_weight)
        assert all(w is not None for w in weight_prefetch_args), \
            "prefetch_weight tensors must be provided together"
        return self.prefetch_projections(
            plan=plan,
            projections=weight_prefetch_args,
            async_finish=async_finish,
        )

    def prefetch_projections(
        self,
        plan: MoonEPCommPlan | None,
        projections: Sequence[torch.Tensor],
        async_finish: bool = False,
    ):
        """Prefetch an arbitrary non-empty sequence of expert projections.

        Every projection is a contiguous bf16 ``[E+B, M, N]`` tensor with
        ``_moonep_owner_source_va`` and ``_moonep_slot_source_va`` attached.
        ``M`` and ``N`` are derived per projection, so FC1 ``[hidden, ffn]``
        and FC2 ``[ffn, hidden]`` may be supplied in the same call.
        This is the minimal framework-facing API; ``prefetch_weight`` remains
        the three-projection compatibility wrapper.
        """
        ctx = self._require_ctx()
        assert isinstance(plan, MoonEPCommPlan), \
            "Buffer.prefetch_projections: plan is required"
        assert isinstance(projections, Sequence) and len(projections) > 0, \
            "prefetch_projections requires a non-empty projection sequence"
        projections = tuple(projections)
        for projection in projections:
            assert projection.dtype == torch.bfloat16 and projection.is_contiguous()
            assert projection.ndim == 3
            assert int(projection.shape[0]) == int(ctx['E']) + int(ctx['B'])
            assert all(int(dimension) > 0 for dimension in projection.shape[1:])

        if not async_finish:
            self._run_prefetch_weight_on_current_stream(
                ctx,
                plan.experts_to_copy,
                projections,
            )
            return None

        # True async: launch on the dedicated comm_stream and return its event
        # without blocking the host.
        prev_stream = torch_npu.npu.current_stream()
        with torch_npu.npu.stream(self._comm_stream):
            self._comm_stream.wait_stream(prev_stream)
            self._run_prefetch_weight_on_current_stream(
                ctx,
                plan.experts_to_copy,
                projections,
            )
            self._record_streams(
                (*projections, plan.experts_to_copy), self._comm_stream)
        done = self._comm_stream.record_event()

        return done

    def prepare_combine_plan(self, plan: MoonEPCommPlan):
        """Collectively prepare manually built routes before UDMA combine.

        All ranks call after dst is ready. Ordinary dispatch planning does this
        automatically, and plan.clone() preserves those prepared tables locally.
        No preparation is hidden inside the combine timed loop.
        """
        ctx = self._require_ctx()
        self._ensure_shmem_views()
        if not ctx['_combine_use_udma']:
            raise RuntimeError('prepare_combine_plan requires UDMA combine')
        _validate_plan_layout(ctx, plan)
        from .planning import prepare_combine_plan
        return prepare_combine_plan(ctx, plan)

    def combine(
        self,
        plan: MoonEPCommPlan | None = None,
        hidden_nvsh: torch.Tensor | None = None,
        route_weights_nvs: torch.Tensor | None = None,
        async_finish: bool = False,
        inter_rank_sync: bool = True,
        *,
        zero_copy: bool = False,
        router_weights_zero_copy: bool = False,
    ):
        """combine fwd: gather expert outputs from the symmetric shard and
        K-sum back to token-major [S, H]. Also serves as dispatch bwd.

        Prepared communication storage is selected with set_comm_buffers().
        """
        ctx = self._require_ctx()
        comm_buffers = getattr(self, '_comm_buffers', None)
        self._ensure_shmem_views()

        assert isinstance(plan, MoonEPCommPlan), "Buffer.combine: plan is required"

        _validate_plan_layout(ctx, plan)

        if comm_buffers is not None:
            ctx = comm_context(ctx, comm_buffers)

        assert hidden_nvsh is not None
        assert hidden_nvsh.dtype == torch.bfloat16
        assert hidden_nvsh.is_contiguous()
        assert tuple(hidden_nvsh.shape) == (int(ctx['NvS']), int(ctx['H']))
        if route_weights_nvs is not None:
            assert route_weights_nvs.dtype == torch.float32
            assert route_weights_nvs.is_contiguous()
            assert tuple(route_weights_nvs.shape) == (int(ctx['NvS']),)
        if zero_copy:
            assert hidden_nvsh.data_ptr() == ctx['hidden_buf_local'].data_ptr(), (
                "combine(zero_copy=True): hidden_nvsh must alias the shard view "
                "returned by dispatch(zero_copy=True)"
            )
        if router_weights_zero_copy and route_weights_nvs is not None:
            assert route_weights_nvs.data_ptr() == \
                ctx['weights_buf_local'].data_ptr(), (
                "combine(router_weights_zero_copy=True): route_weights_nvs must "
                "alias the weights view returned by "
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

        if not async_finish:
            self._run_combine_on_current_stream(
                ctx,
                hidden_sh,
                plan,
                hidden_nvsh,
                route_weights_nvs,
                route_weights_sk,
                inter_rank_sync=inter_rank_sync,
                zero_copy=zero_copy,
                router_weights_zero_copy=router_weights_zero_copy,
            )
            return hidden_sh, route_weights_sk, None

        # True async: launch on the dedicated comm_stream and return its event
        # without blocking the host.
        tensors = (
            hidden_nvsh, route_weights_nvs, hidden_sh, route_weights_sk,
            plan.dst, plan.experts_to_copy, plan.zero_fill_ranges,
            plan.remote_stats, plan.dup_groups, plan.dup_loffs,
            plan.dup_counts,
        )
        if comm_buffers is not None:
            tensors += (*comm_buffers.sources, comm_buffers.hidden, comm_buffers.route)
        prev_stream = torch_npu.npu.current_stream()
        with torch_npu.npu.stream(self._comm_stream):
            self._comm_stream.wait_stream(prev_stream)
            self._run_combine_on_current_stream(
                ctx,
                hidden_sh,
                plan,
                hidden_nvsh,
                route_weights_nvs,
                route_weights_sk,
                inter_rank_sync=inter_rank_sync,
                zero_copy=zero_copy,
                router_weights_zero_copy=router_weights_zero_copy,
            )
            self._record_streams(tensors, self._comm_stream)
        done = self._comm_stream.record_event()

        return hidden_sh, route_weights_sk, done

    def reduce_grad(
        self,
        plan: MoonEPCommPlan | None = None,
        async_finish: bool = False,
        full_gate_grad: torch.Tensor | None = None,
        full_up_grad: torch.Tensor | None = None,
        full_down_grad: torch.Tensor | None = None,
        gate_reduce_buffer: torch.Tensor | None = None,
        up_reduce_buffer: torch.Tensor | None = None,
        down_reduce_buffer: torch.Tensor | None = None,
    ):
        """Reduce duplicated experts' weight grads back to their home ranks
        (dispatch bwd, weight side).

        Same layout contract as ``moonep.api.Buffer.reduce_grad``: each
        ``full_*_grad`` is ``[E+B, H, H']`` fp32 — rows ``[0, E)`` are this
        rank's home grads, rows ``[E, E+B)`` are backed by the reduce buffer —
        and each ``*_reduce_buffer`` is the full ``[R, B, H, H']`` fp32 view
        (all R ranks' reduce buffers mapped as one).

        """
        projection_grads = (full_gate_grad, full_up_grad, full_down_grad)
        reduce_buffers = (
            gate_reduce_buffer, up_reduce_buffer, down_reduce_buffer)
        assert all(t is not None for t in (*projection_grads, *reduce_buffers)), \
            "reduce_grad tensors must be provided together"
        # Preserve the legacy entry point and its historical [R,B,H,H'] view;
        # only the generic entry point exposes local [B,H,H'] carriers.
        ctx = self._require_ctx()
        for reduce_buffer in reduce_buffers:
            assert reduce_buffer.ndim == 4
            assert tuple(reduce_buffer.shape[:2]) == (
                int(ctx['R']), int(ctx['B']))
        return self.reduce_projection_grads(
            plan=plan,
            projection_grads=tuple(zip(projection_grads, reduce_buffers)),
            async_finish=async_finish,
        )

    def reduce_projection_grads(
        self,
        plan: MoonEPCommPlan | None,
        projection_grads: (
            Sequence[tuple[torch.Tensor, torch.Tensor]] |
            Sequence[torch.Tensor]
        ),
        reduce_buffers: Sequence[torch.Tensor] | None = None,
        async_finish: bool = False,
    ):
        """Reduce an arbitrary non-empty sequence of projection gradients.

        The primary contract is ``projection_grads=Sequence[(full_grad,
        reduce_buffer)]``. ``full_grad`` is contiguous fp32 ``[E+B,M,N]`` and
        carries this rank's ``_moonep_owner_source_va``. ``reduce_buffer`` may be
        either the historical cross-rank compatibility view
        ``[R,B,M,N]`` or a contiguous local ``[B,M,N]`` carrier.  In both
        cases it must carry this rank's ``_moonep_slot_source_va``; the kernel
        performs peer addressing from that local symmetric slot VA, so a
        framework does not need to construct a secondary peer-import alias.

        For source compatibility, callers may alternatively pass separate
        ``projection_grads`` and ``reduce_buffers`` sequences.
        """
        ctx = self._require_ctx()
        assert isinstance(plan, MoonEPCommPlan), \
            "Buffer.reduce_projection_grads: plan is required"
        assert isinstance(projection_grads, Sequence) and len(projection_grads) > 0, \
            "reduce_projection_grads requires a non-empty projection sequence"
        if reduce_buffers is None:
            projection_pairs = tuple(projection_grads)
            assert all(
                isinstance(pair, Sequence) and len(pair) == 2
                for pair in projection_pairs
            ), "projection_grads must contain (full_grad, reduce_buffer) pairs"
            projection_grads = tuple(pair[0] for pair in projection_pairs)
            reduce_buffers = tuple(pair[1] for pair in projection_pairs)
        else:
            assert isinstance(reduce_buffers, Sequence), \
                "reduce_buffers must be a sequence"
            assert len(projection_grads) == len(reduce_buffers), \
                "projection_grads and reduce_buffers must have equal length"
            projection_grads = tuple(projection_grads)
            reduce_buffers = tuple(reduce_buffers)
        for full_grad, reduce_buffer in zip(projection_grads, reduce_buffers):
            assert full_grad.dtype == torch.float32 and full_grad.is_contiguous()
            assert full_grad.ndim == 3
            assert int(full_grad.shape[0]) == int(ctx['E']) + int(ctx['B'])
            assert all(int(dimension) > 0 for dimension in full_grad.shape[1:])
            matrix_shape = tuple(int(dimension) for dimension in full_grad.shape[1:])
            assert reduce_buffer.dtype == torch.float32
            local_shape = (int(ctx['B']), *matrix_shape)
            compatibility_shape = (int(ctx['R']), *local_shape)
            assert tuple(reduce_buffer.shape) in (local_shape, compatibility_shape), \
                ("reduce buffer must be local [B,M,N] or compatibility "
                 "[R,B,M,N]")
            if reduce_buffer.ndim == 3:
                assert reduce_buffer.is_contiguous(), \
                    "local [B,M,N] reduce-buffer carrier must be contiguous"
            assert getattr(reduce_buffer, _SLOT_SOURCE_VA_ATTR, None) is not None, \
                "reduce buffer must carry _moonep_slot_source_va"

        if not async_finish:
            self._run_reduce_grad_on_current_stream(
                ctx,
                plan.experts_to_copy,
                projection_grads,
                reduce_buffers,
            )
            return None

        # True async: launch on the dedicated comm_stream and return its event
        # without blocking the host.
        prev_stream = torch_npu.npu.current_stream()
        with torch_npu.npu.stream(self._comm_stream):
            self._comm_stream.wait_stream(prev_stream)
            self._run_reduce_grad_on_current_stream(
                ctx,
                plan.experts_to_copy,
                projection_grads,
                reduce_buffers,
            )
            recordable_reduce_buffers = tuple(
                getattr(reduce_buffer, "_npu_slot_chunk", reduce_buffer)
                for reduce_buffer in reduce_buffers
            )
            self._record_streams(
                (*projection_grads, *recordable_reduce_buffers,
                 plan.experts_to_copy),
                self._comm_stream,
            )
        done = self._comm_stream.record_event()

        return done
