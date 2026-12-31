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
``launch_*`` compatibility shims for the Ascend port.

The moonep stage tests call module-level launchers directly
(``launch_planning``, ``launch_dispatch``, ``launch_combine``,
``launch_inter_rank_sync``) rather than going through ``Buffer``. These shims
keep the ported Ascend tests minimal: they resolve the op object from
``ctx['kernels']`` (created at Buffer init) and call its ``compute``. The former
``launch_dispatch_epilogue`` / ``launch_combine_prologue`` steps are folded into
``launch_dispatch`` / ``launch_combine`` and no longer have their own shims.

These launchers are intentionally *not* shimmed through a Buffer ctx because the
standalone stage tests call them without one:
  - ``launch_prefetch(remote_expert, prefetch_buffers, experts_to_copy, num_sms)``
  - ``launch_prefetch_from_ptrs(source_ptrs, prefetch_buffers, plan, local_experts, ...)``
  - ``launch_grad_reduce(remote_expert_grads, reduce_buffers, plan, rank, ...)``
  - ``launch_grad_reduce_targets(target_ptrs, reduce_buffers, plan, rank, num_sms)``
Their Ascend contracts are described in ``ops.py``. Buffer ops pass their
effective backend explicitly; standalone launchers default to the environment.
"""

import torch
import torch_npu
import os

from ._common import cross_rank_barrier

_PLANNING = None
_DISPATCH = None
_COMBINE = None
_COMBINE_UDMA = None
_GRAD_REDUCE = None
_PREFETCH_WEIGHT = None


def _env_use_udma(name: str | None = None) -> bool:
    key = 'ASCEND_MOONEP_USE_UDMA' if name is None else f'ASCEND_MOONEP_{name.upper()}_USE_UDMA'
    return os.environ.get(key, '0').strip().lower() in ('1', 'true', 'yes', 'on')


def _resolve_use_udma(name: str, use_udma: bool | None) -> bool:
    return _env_use_udma(name) if use_udma is None else use_udma


def planning_workspace_sizes(
    num_tokens: int,
    num_topk: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    world_size: int,
    core_num: int,
    *,
    server_dedup: bool = False,
    use_udma: bool | None = None,
) -> tuple[int, int]:
    global _PLANNING
    if _PLANNING is None:
        _PLANNING = torch.classes.AscendMoonEP.Planning()
    local_elements = int(
        _PLANNING.local_workspace_elements(
            num_tokens,
            num_topk,
            num_experts,
            world_size,
            core_num,
            server_dedup,
            not server_dedup and _resolve_use_udma('dispatch', use_udma),
        )
    )
    symmetric_bytes = int(
        _PLANNING.symmetric_workspace_bytes(
            num_experts,
            num_max_tokens_per_rank,
            world_size,
            server_dedup,
        )
    )
    return local_elements, symmetric_bytes


def launch_planning_op(
    topk_idx: torch.Tensor,
    dst: torch.Tensor,
    cu_seqlens: torch.Tensor,
    experts_to_copy: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    local_workspace: torch.Tensor,
    symmetric_workspace_addr: int,
    symmetric_workspace_bytes: int,
    num_tokens: int,
    num_topk: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_prefetch_slots: int,
    core_num: int,
    rank: int,
    world_size: int,
    server_dedup: bool = False,
    combine_workspace: torch.Tensor | None = None,
    hidden_size: int = 0,
    *,
    use_udma: bool | None = None,
) -> torch.Tensor | None:
    """Launch planning.

    ``server_dedup`` selects the kernel family: ``True`` runs the server-level
    dedup planner (which can also emit the fused combine execution plan when
    ``combine_workspace`` is given), ``False`` runs the legacy rank-level
    planner and never produces a combine plan. For rank dedup, ``use_udma``
    selects placement according to the actual dispatch transport.
    """
    global _PLANNING
    if _PLANNING is None:
        _PLANNING = torch.classes.AscendMoonEP.Planning()
    args = (
        topk_idx,
        dst,
        cu_seqlens,
        experts_to_copy,
        dup_groups,
        dup_loffs,
        dup_counts,
        local_workspace,
        symmetric_workspace_addr,
        symmetric_workspace_bytes,
        num_tokens,
        num_topk,
        num_experts,
        num_max_tokens_per_rank,
        num_prefetch_slots,
        core_num,
        rank,
        world_size,
        _resolve_use_udma('planning' if server_dedup else 'dispatch', use_udma),
        bool(server_dedup),
    )
    if combine_workspace is not None:
        return _PLANNING.compute_fused(*args, combine_workspace, hidden_size)
    _PLANNING.compute(*args)
    return None


def launch_dispatch_op(
    hidden_sh: torch.Tensor,
    route_weights: torch.Tensor | None,
    dst: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    hidden_buf: torch.Tensor,
    route_weights_buf: torch.Tensor | None,
    sync_buffer: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    num_topk: int,
    world_size: int,
    rank: int,
    num_sms: int = 32,
    server_dedup: bool = False,
    use_udma: bool | None = None,
) -> None:
    """Launch dispatch within the requested AIV budget."""
    global _DISPATCH
    if _DISPATCH is None:
        _DISPATCH = torch.classes.AscendMoonEP.Dispatch()
    args = (
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        route_weights_buf,
        sync_buffer,
        num_tokens,
        hidden_size,
        num_topk,
        world_size,
        rank,
        _resolve_use_udma('dispatch', use_udma),
    )
    _DISPATCH.compute(*args, num_sms, bool(server_dedup))


def launch_dispatch_profile_op(
    hidden_sh: torch.Tensor,
    route_weights: torch.Tensor | None,
    dst: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    hidden_buf: torch.Tensor,
    route_weights_buf: torch.Tensor | None,
    sync_buffer: torch.Tensor,
    profile_cycles: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    num_topk: int,
    world_size: int,
    rank: int,
    server_dedup: bool = False,
    use_udma: bool | None = None,
) -> None:
    global _DISPATCH
    if _DISPATCH is None:
        _DISPATCH = torch.classes.AscendMoonEP.Dispatch()
    _DISPATCH.compute_profile(
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        route_weights_buf,
        sync_buffer,
        profile_cycles,
        num_tokens,
        hidden_size,
        num_topk,
        world_size,
        rank,
        _resolve_use_udma('dispatch', use_udma),
        bool(server_dedup),
    )


def launch_combine_op(
    hidden_buf: torch.Tensor,
    weight_buf: torch.Tensor | None,
    sync_buffer: torch.Tensor | None,
    dst: torch.Tensor,
    dup_groups: torch.Tensor,
    dup_loffs: torch.Tensor,
    dup_counts: torch.Tensor,
    hidden_sk_out: torch.Tensor,
    route_weights_sk_out: torch.Tensor | None,
    num_tokens: int,
    hidden_size: int,
    num_topk: int,
    world_size: int,
    rank: int,
    num_sms: int = 32,
    use_udma: bool | None = None,
) -> None:
    """Keep the sync_buffer argument for existing callers; rank GET needs no pool."""
    global _COMBINE, _COMBINE_UDMA
    if _resolve_use_udma('combine', use_udma):
        if _COMBINE_UDMA is None:
            _COMBINE_UDMA = torch.classes.AscendMoonEP.CombineUrma()
        _COMBINE_UDMA.compute(
            hidden_buf,
            weight_buf,
            sync_buffer,
            dst,
            dup_groups,
            dup_loffs,
            dup_counts,
            hidden_sk_out,
            route_weights_sk_out,
            num_tokens,
            hidden_size,
            num_topk,
            world_size,
            rank,
            num_sms,
        )
        return

    sk_stride = ((num_topk + 7) // 8) * 8
    route_weights_sk_launch = route_weights_sk_out
    if route_weights_sk_out is not None and sk_stride != num_topk:
        route_weights_sk_launch = torch.empty(
            (num_tokens, sk_stride),
            dtype=torch.float32,
            device=route_weights_sk_out.device,
        )

    if _COMBINE is None:
        _COMBINE = torch.classes.AscendMoonEP.Combine()
    _COMBINE.compute(
        hidden_buf,
        weight_buf,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_sk_out,
        route_weights_sk_launch,
        num_tokens,
        hidden_size,
        num_topk,
        world_size,
        rank,
        False,
        num_sms,
    )

    if route_weights_sk_out is not None and sk_stride != num_topk:
        route_weights_sk_out.copy_(route_weights_sk_launch[:, :num_topk])


def launch_planning(ctx: dict, topk_flat, tokens_per_expert, cu_seqlens, plan) -> None:
    """Mirror ``moonep.launch_planning``; returns None (the tests assert this)."""
    ctx['kernels']['planning'].compute(
        ctx, topk_flat, tokens_per_expert, cu_seqlens, plan,
        shmem_instance_id=0)
    return None


def launch_dispatch(
    ctx: dict,
    hidden_sh,
    route_weights_sk,
    plan,
    *,
    build_dedup_map: bool = True,
    pdl_trigger: bool = False,
) -> None:
    """Mirror ``moonep.launch_dispatch``. ``pdl_trigger`` is CUDA-only and ignored."""
    ctx['kernels']['dispatch'].compute(
        ctx, hidden_sh, route_weights_sk, plan,
        build_dedup_map=build_dedup_map, shmem_instance_id=0)
    return None


def launch_dispatch_profile(
    ctx: dict,
    hidden_sh,
    route_weights_sk,
    plan,
    profile_cycles,
    build_dedup_map: bool = True,
    pdl_trigger: bool = False,
) -> None:
    """Mirror ``moonep.launch_dispatch_profile``. ``pdl_trigger`` is CUDA-only and ignored."""
    ctx['kernels']['dispatch'].compute_profile(
        ctx, hidden_sh, route_weights_sk, plan, profile_cycles,
        build_dedup_map=build_dedup_map, shmem_instance_id=0)
    return None


def launch_combine(
    ctx: dict,
    output_sh,
    plan,
    output_sk=None,
    *,
    pdl_launch: bool = False,
) -> None:
    """Mirror ``moonep.launch_combine`` (Ascend: moonEP_combine kernel)."""
    ctx['kernels']['combine'].compute(
        ctx, output_sh, plan, output_sk=output_sk, shmem_instance_id=0)
    return None


def launch_inter_rank_sync(ctx: dict) -> None:
    """Ascend replacement for the CuTe DSL rank sync kernel: a host-side
    cross-rank signal barrier on the current stream."""

    cross_rank_barrier(ctx, torch_npu.npu.current_stream().npu_stream)
    return None


def launch_prefetch(
    remote_expert: torch.Tensor,
    prefetch_buffers: torch.Tensor,
    experts_to_copy: torch.Tensor,
    num_sms: int,
    *,
    use_udma: bool | None = None,
) -> torch.Tensor:
    """Prefetch selected expert weights using the registered custom class."""
    assert remote_expert.dtype == torch.bfloat16
    assert remote_expert.ndim == 3
    assert prefetch_buffers.dtype == torch.bfloat16
    assert prefetch_buffers.is_contiguous() and prefetch_buffers.ndim == 3
    assert experts_to_copy.dtype == torch.int32
    assert experts_to_copy.is_contiguous() and experts_to_copy.ndim == 1
    assert remote_expert.device == prefetch_buffers.device
    assert remote_expert.device == experts_to_copy.device
    num_experts = int(remote_expert.shape[0])
    assert prefetch_buffers.shape[0] == experts_to_copy.numel()
    assert remote_expert.shape[1:] == prefetch_buffers.shape[1:]
    assert isinstance(num_sms, int) and num_sms > 0

    global _PREFETCH_WEIGHT
    if _PREFETCH_WEIGHT is None:
        _PREFETCH_WEIGHT = torch.classes.AscendMoonEP.PrefetchWeight(0)
    return _PREFETCH_WEIGHT.compute(
        remote_expert, prefetch_buffers, experts_to_copy,
        num_experts, num_sms, 0, _resolve_use_udma('prefetch', use_udma))


def launch_prefetch_from_ptrs(source_ptrs, prefetch_buffers, experts_to_copy,
                              local_experts, *, num_sms: int = 32,
                              use_udma: bool | None = None):
    """Submit prepared weight pointers; MTE uses ``num_sms`` AIVs."""
    global _PREFETCH_WEIGHT
    if _PREFETCH_WEIGHT is None:
        _PREFETCH_WEIGHT = torch.classes.AscendMoonEP.PrefetchWeight(0)
    return _PREFETCH_WEIGHT.compute_from_ptrs(
        source_ptrs, prefetch_buffers, experts_to_copy,
        local_experts, _resolve_use_udma('prefetch', use_udma), num_sms)


def _grad_blocks(num_sms: int, use_udma: bool) -> int:
    if type(num_sms) is not int or num_sms < 1 or (use_udma and num_sms > 64):
        raise ValueError('expected a positive integer num_sms (at most 64 for URMA)')
    return min(num_sms, 64)


def launch_grad_reduce(
    remote_expert_grads: torch.Tensor,
    remote_reduce_buffers: torch.Tensor,
    experts_to_copy: torch.Tensor,
    rank: int,
    num_sms: int,
    meta_buf: torch.Tensor,
    meta_stride: int,
    barrier_off: int,
    grid_sync_bar: torch.Tensor,
    *,
    use_udma: bool | None = None,
) -> None:
    """Accumulate symmetric reduce slots into owner gradients.

    ``remote_expert_grads`` and ``remote_reduce_buffers`` must be separate
    symmetric allocations from the active CANN-SHMEM heap. Every PE owns one
    local ``remote_reduce_buffers[B, H, H']`` chunk; the ``[R, B]`` plan selects
    the source PE and its local slot. The allocations do not need to be
    adjacent in virtual address space. ``meta_buf``, ``meta_stride``,
    ``barrier_off`` and ``grid_sync_bar`` are retained only for MoonEP API
    compatibility; the Ascend implementation ignores them.
    """
    del meta_buf, meta_stride, barrier_off, grid_sync_bar

    if remote_reduce_buffers.numel() == 0 or experts_to_copy.numel() == 0:
        return

    assert remote_expert_grads.dtype == torch.float32
    assert remote_expert_grads.is_contiguous()
    assert remote_expert_grads.ndim == 3
    assert remote_reduce_buffers.dtype == torch.float32
    assert remote_reduce_buffers.is_contiguous()
    assert remote_reduce_buffers.ndim == 3
    assert experts_to_copy.dtype == torch.int32
    assert experts_to_copy.is_contiguous()
    assert experts_to_copy.ndim == 2
    assert isinstance(rank, int)
    use_udma = _resolve_use_udma('grad_reduce', use_udma)
    blocks = _grad_blocks(num_sms, use_udma)

    epn, H, Hp = (int(value) for value in remote_expert_grads.shape)
    B, buf_H, buf_Hp = (int(value) for value in remote_reduce_buffers.shape)
    R, plan_B = (int(value) for value in experts_to_copy.shape)
    assert (buf_H, buf_Hp) == (H, Hp)
    assert plan_B == B
    assert 0 <= rank < R
    device = remote_expert_grads.device
    assert device.type == "npu"
    assert remote_reduce_buffers.device == device
    assert experts_to_copy.device == device

    global _GRAD_REDUCE
    if _GRAD_REDUCE is None:
        _GRAD_REDUCE = torch.classes.AscendMoonEP.GradReduce()
    _GRAD_REDUCE.compute(
        remote_expert_grads,
        remote_reduce_buffers,
        experts_to_copy,
        epn,
        H,
        Hp,
        R,
        B,
        rank,
        blocks,
        use_udma,
    )


def launch_grad_reduce_targets(
    target_ptrs: torch.Tensor,
    reduce_buffers: torch.Tensor,
    experts_to_copy: torch.Tensor,
    rank: int,
    num_sms: int,
    udma_workspace: torch.Tensor | None = None,
    *,
    use_udma: bool | None = None,
) -> None:
    """Explicit canonical-pointer contract, distinct from the dense entry.

    ``target_ptrs`` is a setup-frozen contiguous INT64 [epn] table of local
    FP32 matrix addresses. Each target is contiguous [H, H']; targets remain
    alive, disjoint and address-stable until completion. They need not be
    symmetric or adjacent. Only ``reduce_buffers[B,H,H']`` is a symmetric
    source bank. Standalone calls default to the grad_reduce environment flag.
    UDMA needs setup-owned local FP32 scratch of at least
    ``_C._grad_reduce_workspace_elements(num_sms)`` elements through completion.
    The native entry validates the scratch metadata and capacity.
    Both backends accumulate into existing FP32 gradients in (rank, slot) order.
    Both fuse reduction, an AIV WORLD barrier and valid-slot clearing.
    Callers must establish cross-rank input readiness before submission.
    Completion covers local targets and local slot clearing, as in dense.
    """
    if reduce_buffers.numel() == 0 or experts_to_copy.numel() == 0:
        return

    assert target_ptrs.dtype == torch.int64
    assert target_ptrs.is_contiguous() and target_ptrs.ndim == 1
    assert reduce_buffers.dtype == torch.float32
    assert reduce_buffers.is_contiguous() and reduce_buffers.ndim == 3
    assert experts_to_copy.dtype == torch.int32
    assert experts_to_copy.is_contiguous() and experts_to_copy.ndim == 2
    assert isinstance(rank, int)
    epn = int(target_ptrs.numel())
    B, H, Hp = (int(value) for value in reduce_buffers.shape)
    R, plan_B = (int(value) for value in experts_to_copy.shape)
    assert plan_B == B
    assert 0 <= rank < R
    device = target_ptrs.device
    assert device.type == "npu"
    assert reduce_buffers.device == device
    assert experts_to_copy.device == device

    use_udma = _resolve_use_udma('grad_reduce', use_udma)
    blocks = _grad_blocks(num_sms, use_udma)
    global _GRAD_REDUCE
    if _GRAD_REDUCE is None:
        _GRAD_REDUCE = torch.classes.AscendMoonEP.GradReduce()
    _GRAD_REDUCE.compute_targets(
        target_ptrs, reduce_buffers, experts_to_copy,
        epn, H, Hp, R, B, rank, blocks, use_udma,
        udma_workspace if use_udma else None)
