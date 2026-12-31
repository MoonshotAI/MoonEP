"""Unified NVLink/RDMA communication plan types and planning launch helpers."""

from dataclasses import dataclass, field

import torch

from ..constants import KIDX_BITS, MAX_PLANNING_RANKS
from ..expert_layout import _expert_range
from .rail_plan import RailPlan


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _round4(n: int) -> int:
    return (n + 3) & ~3


@dataclass(frozen=True, slots=True)
class RdmaPlan:
    """Channel tables retained for multi-domain RDMA dispatch reuse and combine.

    send_index stores a signed, channel-local return row (-1 for no packet).
    Each recv_counts prefix names live contiguous K-choice rows. One byte
    per row records how many primary payloads combine will accumulate. A fresh
    plan also shares the frame descriptor tensors for each prepared weight,
    scale, or gradient frame count.
    """
    ranks_per_domain: int
    channels: int
    send_index: torch.Tensor
    recv_routes: torch.Tensor
    recv_counts: torch.Tensor
    combine_counts: torch.Tensor
    frames: dict[int, torch.Tensor] = field(default_factory=dict)
    frame_targets: torch.Tensor | None = None

    def frame_tensors(self):
        return (self.frame_targets, *self.frames.values()) if self.frame_targets is not None else ()

    def tensors(self):
        return self.send_index, self.recv_routes, self.recv_counts, self.combine_counts

    def clone(self, frame_targets=None):
        return type(self)(
            ranks_per_domain=self.ranks_per_domain,
            channels=self.channels,
            send_index=self.send_index.clone(),
            recv_routes=self.recv_routes.clone(),
            recv_counts=self.recv_counts.clone(),
            combine_counts=self.combine_counts.clone(),
            frames={t: table.clone() for t, table in self.frames.items()},
            frame_targets=(frame_targets if frame_targets is not None else
                           self.frame_targets.clone() if self.frame_targets is not None else None),
        )


@dataclass(frozen=True, slots=True)
class MoonEPCommPlan:
    dst: torch.Tensor
    experts_to_copy: torch.Tensor
    zero_fill_ranges: torch.Tensor
    N: int
    R: int
    E: int  # Number of real routed experts in the EP group.
    NvS: int
    K: int

    # Dedup structures written by fresh dispatch and consumed by the
    # dispatch epilogue / combine prologue. dup_counts = [n_groups, n_dup_loffs];
    # singleton_loffs holds the compact prefix [0, NvS - n_groups - n_dup_loffs)
    # of rows with link == 0 (singletons, padding, and tail rows).
    dup_groups: torch.Tensor
    dup_loffs: torch.Tensor
    dup_counts: torch.Tensor
    primary_loffs: torch.Tensor
    singleton_loffs: torch.Tensor

    # Unified placement & scatter-broadcast rail/frame metadata (NVLink & RDMA).
    rail: RailPlan
    frames: dict[int, torch.Tensor] = field(default_factory=dict)
    frame_targets: torch.Tensor | None = None
    rdma: RdmaPlan | None = None
    # N describes storage. Only the first num_valid_tokens * K destinations
    # belong to this source when dispatch uses a variable-length prefix.
    num_valid_tokens: int | None = None

    def __post_init__(self) -> None:
        N = int(self.N)
        R = int(self.R)
        E = int(self.E)
        epn = ceil_div(E, R)
        NvS = int(self.NvS)
        if self.num_valid_tokens is not None:
            if not isinstance(self.num_valid_tokens, int) or isinstance(self.num_valid_tokens, bool):
                raise TypeError("num_valid_tokens must be an integer or None")
            if not 0 <= self.num_valid_tokens <= N // self.K:
                raise ValueError("num_valid_tokens must be in [0, S]")
        assert self.dst.dtype == torch.int32 and self.dst.is_contiguous()
        assert self.dst.numel() == N
        assert self.experts_to_copy.dtype == torch.int32 and self.experts_to_copy.is_contiguous()
        assert tuple(self.experts_to_copy.shape) == (R, epn)
        assert isinstance(self.rail, RailPlan)
        assert self.zero_fill_ranges.dtype == torch.int32 and self.zero_fill_ranges.is_contiguous()
        assert tuple(self.zero_fill_ranges.shape) == (2 * epn, 2)
        assert self.dup_groups.dtype == torch.int32 and self.dup_groups.is_contiguous()
        assert tuple(self.dup_groups.shape) == (NvS, 3)
        assert self.dup_loffs.dtype == torch.int32 and self.dup_loffs.is_contiguous()
        assert tuple(self.dup_loffs.shape) == (NvS,)
        assert self.dup_counts.dtype == torch.int32 and self.dup_counts.is_contiguous()
        assert tuple(self.dup_counts.shape) == (2,)
        assert self.primary_loffs.dtype == torch.int32 and self.primary_loffs.is_contiguous()
        assert tuple(self.primary_loffs.shape) == (NvS,)
        assert self.singleton_loffs.dtype == torch.int32 and self.singleton_loffs.is_contiguous()
        assert tuple(self.singleton_loffs.shape) == (NvS,)

    def _check_expert_layout(self, ctx: dict) -> None:
        experts, ranks = ctx.get('num_experts', ctx['E']), ctx['R']
        if self.E != experts or self.R != ranks:
            raise ValueError(f"plan expert layout (E={self.E}, R={self.R}) does not match "
                             f"buffer (E={experts}, R={ranks})")
        # Destinations encode rank * NvS + offset. A different reservation can
        # change this stride even when the expert partition is identical.
        if self.NvS != ctx['NvS']:
            raise ValueError(f"plan NvS={self.NvS} does not match buffer NvS={ctx['NvS']}")
        if self.num_valid_tokens is not None:
            if self.K != ctx['K'] or self.N != ctx['S'] * ctx['K']:
                raise ValueError("valid-token plan requires matching S and K")
            if ctx.get('rdma') is not None:
                raise ValueError("num_valid_tokens requires a single NVLink domain")
            if any(q != self.N for q in ctx.get('token_quotas', ())):
                raise ValueError("num_valid_tokens requires default token quotas")

    def clone(self) -> "MoonEPCommPlan":
        copies = self.experts_to_copy.clone()
        rail_copies = copies if self.rail.experts_to_copy is self.experts_to_copy else self.rail.experts_to_copy.clone()
        rail = self.rail.clone(rail_copies)
        frame_targets = (
            rail.topology if self.frame_targets is self.rail.topology
            else (self.frame_targets.clone() if self.frame_targets is not None else None)
        )
        frames = {t: table.clone() for t, table in self.frames.items()}
        rdma = None
        if self.rdma is not None:
            rdma = RdmaPlan(
                ranks_per_domain=self.rdma.ranks_per_domain,
                channels=self.rdma.channels,
                send_index=self.rdma.send_index.clone(),
                recv_routes=self.rdma.recv_routes.clone(),
                recv_counts=self.rdma.recv_counts.clone(),
                combine_counts=self.rdma.combine_counts.clone(),
                frames=frames,
                frame_targets=frame_targets,
            )
        return type(self)(
            dst=self.dst.clone(),
            experts_to_copy=copies,
            zero_fill_ranges=self.zero_fill_ranges.clone(),
            dup_groups=self.dup_groups.clone(),
            dup_loffs=self.dup_loffs.clone(),
            dup_counts=self.dup_counts.clone(),
            primary_loffs=self.primary_loffs.clone(),
            singleton_loffs=self.singleton_loffs.clone(),
            rail=rail,
            frames=frames,
            frame_targets=frame_targets,
            rdma=rdma,
            N=self.N,
            R=self.R,
            E=self.E,
            NvS=self.NvS,
            K=self.K,
            num_valid_tokens=self.num_valid_tokens,
        )


def allocate_planning_outputs(ctx: dict, *, num_valid_tokens: int | None = None):
    """Allocate a ``(MoonEPCommPlan, cu_seqlens)`` pair on the current stream.

    Fresh planning fills ``plan.dst``, ``plan.experts_to_copy``, ``cu_seqlens``
    and ``plan.zero_fill_ranges``; fresh dispatch materializes the dedup tables,
    two-stage forwarding flags, topology, and per-payload frame queues.
    """
    E = ctx['E']
    epn = E // ctx['R']
    S = ctx['S']
    K = ctx['K']
    N = S * K
    NvS = ctx['NvS']
    dev = ctx['meta_buf'].device

    dst = torch.empty(_round4(N), dtype=torch.int32, device=dev)[:N]
    real = ctx.get('num_experts', E)
    compute_rows = 2 * epn if real == E else epn + len(_expert_range(real, ctx['R'], ctx['rank']))
    cu_seqlens = torch.empty(_round4(compute_rows), dtype=torch.int32, device=dev)[:compute_rows]
    experts_to_copy = torch.empty(
        _round4(ctx['R'] * epn), dtype=torch.int32, device=dev
    )[:ctx['R'] * epn].view(ctx['R'], epn)
    zero_fill_ranges = torch.empty((2 * epn, 2), dtype=torch.int32, device=dev)
    dup_groups = torch.empty(
        _round4(NvS * 3), dtype=torch.int32, device=dev
    )[:NvS * 3].view(NvS, 3)
    dup_loffs = torch.empty(_round4(NvS), dtype=torch.int32, device=dev)[:NvS]
    dup_counts = torch.empty(_round4(2), dtype=torch.int32, device=dev)[:2]
    primary_loffs = torch.empty(_round4(NvS), dtype=torch.int32, device=dev)[:NvS]
    singleton_loffs = torch.empty(_round4(NvS), dtype=torch.int32, device=dev)[:NvS]
    transport = ctx.get('transport')
    lsa_size = transport.lsa_size if transport is not None else ctx['R']
    rail = RailPlan.device_plan(experts_to_copy, lsa_size, ctx.get('rank', 0))

    plan = MoonEPCommPlan(
        rail=rail,
        dst=dst,
        experts_to_copy=experts_to_copy,
        zero_fill_ranges=zero_fill_ranges,
        dup_groups=dup_groups,
        dup_loffs=dup_loffs,
        dup_counts=dup_counts,
        primary_loffs=primary_loffs,
        singleton_loffs=singleton_loffs,
        N=N,
        R=ctx['R'],
        E=real,
        NvS=NvS,
        K=K,
        num_valid_tokens=num_valid_tokens,
    )
    if 'nvlink_dispatch' in ctx:
        plan = ctx['nvlink_dispatch'].make_plan(plan)
    return plan, cu_seqlens


def _check_planning_outputs(ctx: dict, cu_seqlens, plan) -> None:
    assert isinstance(plan, MoonEPCommPlan)
    plan._check_expert_layout(ctx)
    assert plan.N == ctx['S'] * ctx['K']
    assert plan.K == ctx['K']
    assert cu_seqlens.dtype == torch.int32


def _check_dedup_encoding_bounds(ctx: dict) -> None:
    R = int(ctx['R'])
    S = int(ctx['S'])
    K = int(ctx['K'])
    NvS = int(ctx['NvS'])
    NvS_BITS = 32 - 1 - KIDX_BITS
    N = S * K
    int32_max = 2**31 - 1
    assert N <= NvS, (
        f"dispatch routing requires S*K <= NvS, got S*K={N}, NvS={NvS}"
    )
    assert R * NvS <= int32_max, (
        "dispatch linear encoding requires R*NvS <= int32_max: "
        f"R={R}, NvS={NvS}, R*NvS={R * NvS}, int32_max={int32_max}"
    )
    assert 0 < R <= MAX_PLANNING_RANKS, f"planning requires 0 < R <= {MAX_PLANNING_RANKS}, got {R}"
    assert K <= (1 << KIDX_BITS) - 1, (
        f"link dedup encoding requires K <= {(1 << KIDX_BITS) - 1}, got {K}"
    )
    assert NvS <= (1 << NvS_BITS) - 1, (
        f"link dedup encoding requires NvS <= {(1 << NvS_BITS) - 1}, got {NvS}"
    )
    assert K <= 32, f"dispatch requires K <= 32, got {K}"


def launch_planning(
    ctx: dict,
    topk_experts_flat,
    tokens_per_expert,
    cu_seqlens,
    plan,
    *,
    token_quotas: torch.Tensor | None = None,
):
    """Fill the caller's planning outputs in place (unified NVLink & RDMA)."""
    _check_planning_outputs(ctx, cu_seqlens, plan)
    _check_dedup_encoding_bounds(ctx)
    if plan.num_valid_tokens is not None and token_quotas is not None:
        raise ValueError("num_valid_tokens requires default token quotas")
    planner = ctx.get('planner') or ctx.get('rdma_planner')
    if planner is None:
        raise ValueError('fresh planning needs a supported CUDA placement shape')
    planner.route(ctx, topk_experts_flat, tokens_per_expert, cu_seqlens, plan, token_quotas=token_quotas)
