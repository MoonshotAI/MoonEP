"""Test utilities for RDMA placement, frame tables, and offline traffic accounting."""

from dataclasses import dataclass
from fractions import Fraction
import functools

import torch
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.runtime import make_ptr
from cuda.bindings import driver as cuda

from moonep.planning.frame_schedule import FrameSchedule
from moonep.planning import RailPlan


def rail_plan_from_allocation(allocation, domain_size):
    """Keep hand-crafted test placements while using the runtime's rail routing."""
    from tests.prefetch_heuristic import local_two_stage
    from tests.rdma_planning_reference import validate_allocation

    capacity = max(1, int(allocation.sum(1).max()))
    copies = validate_allocation(allocation.sum(0), allocation, domain_size, capacity)
    return RailPlan(allocation, copies, local_two_stage(copies, domain_size), domain_size)


@dataclass
class FrameTables:
    ranks_per_domain: int
    frames: dict
    frame_targets: torch.Tensor


class _BuildFrames(FrameSchedule):
    @cute.jit
    def __call__(self, rank: Int32, copies, two_stage, table, topology, scratch, barrier, stream: cuda.CUstream):
        self.kernel(rank, copies, two_stage, table, topology, scratch, barrier).launch(
            grid=(self.blocks, 1, 1), block=(128, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(self, rank: Int32, copies, two_stage, table, topology, scratch, barrier):
        self.lower(rank, copies, two_stage, table, topology, scratch, barrier, True, True)


@functools.lru_cache(None)
def _compiled_frame_tables(ranks, width, experts, frames, blocks):
    builder = _BuildFrames(ranks, width, experts, frames, blocks, 128)
    ptr = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    return cute.compile(builder, Int32(0), *(ptr,) * 6, cuda.CUstream(0))


def _validate_reference(reference, layout):
    if not isinstance(reference, RailPlan) or reference.domain_size != layout.G:
        raise ValueError("expected a RailPlan matching the frame schedule domain size")
    copies = reference.experts_to_copy
    two_stage = reference.two_stage
    if (not isinstance(copies, torch.Tensor) or copies.dtype != torch.int32
            or tuple(copies.shape) != (layout.R, layout.slots)):
        raise ValueError(f"experts_to_copy must be an int32 [{layout.R}, {layout.slots}] tensor")
    if (not isinstance(two_stage, torch.Tensor) or two_stage.dtype != torch.int32
            or tuple(two_stage.shape) != (layout.E,)):
        raise ValueError(f"two_stage must be an int32 [{layout.E}] tensor")
    copies_cpu = copies.detach().cpu()
    two_stage_cpu = two_stage.detach().cpu()
    if ((copies_cpu < -1) | (copies_cpu >= layout.E)).any():
        raise ValueError("experts_to_copy entries must be -1 or in [0, E)")
    if ((two_stage_cpu != 0) & (two_stage_cpu != 1)).any():
        raise ValueError("two_stage entries must be 0 or 1")
    if layout.slots > 1 and ((copies_cpu[:, :-1] < 0) & (copies_cpu[:, 1:] >= 0)).any():
        raise ValueError("experts_to_copy rows must pack active slots before -1")
    ranks = torch.arange(layout.R, dtype=torch.int32)[:, None]
    valid = copies_cpu >= 0
    if (valid & (copies_cpu // layout.slots == ranks)).any():
        raise ValueError("experts_to_copy cannot replicate an expert onto its owner")
    for r in range(layout.R):
        row = copies_cpu[r]
        present = row[row >= 0]
        if present.numel() != present.unique().numel():
            raise ValueError(f"rank {r} has duplicate expert copies")
    valid_ranks, valid_slots = torch.where(valid)
    valid_experts = copies_cpu[valid_ranks, valid_slots].long()
    owner_domains = (valid_experts // layout.slots) // layout.G
    dest_domains = valid_ranks // layout.G
    cross_count = torch.bincount(
        valid_experts, weights=(dest_domains != owner_domains).to(torch.int64), minlength=layout.E
    )
    local_count = torch.bincount(
        valid_experts, weights=(dest_domains == owner_domains).to(torch.int64), minlength=layout.E
    )
    illegal = (two_stage_cpu != 0) & ((cross_count > 0) | (local_count <= 1))
    if illegal.any():
        bad = int(torch.where(illegal)[0][0])
        raise ValueError(f"two_stage=1 is only valid for local-only multi-recipient experts (expert {bad})")


def build_frame_tables(reference, layout, transport):
    """Build dispatch-format frame tables for explicit test placements."""
    _validate_reference(reference, layout)
    device = transport.device
    copies = reference.experts_to_copy.to(device=device, dtype=torch.int32).contiguous()
    two_stage = reference.two_stage.to(device=device, dtype=torch.int32).contiguous()
    topology = torch.zeros(layout.topology_words, dtype=torch.int32, device=device)
    table = torch.zeros(layout.words, dtype=torch.int32, device=device)
    scratch = torch.empty(layout.temp_words, dtype=torch.int32, device=device)
    barrier = torch.zeros(1, dtype=torch.int32, device=device)
    rail = RailPlan(reference.allocation, copies, two_stage, layout.G, topology=topology, topology_rank=transport.rank)
    native = _compiled_frame_tables(layout.R, layout.G, layout.E, layout.T, layout.blocks)
    ptrs = [
        make_ptr(Int32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
        for t in (copies, two_stage, table, topology, scratch, barrier)
    ]
    native(Int32(transport.rank), *ptrs, cuda.CUstream(torch.cuda.current_stream(device).cuda_stream))
    return rail, FrameTables(layout.G, {layout.T: table}, topology)


def make_plan(counts, allocation, domain, two_stage=None, capacity=None):
    """Reconstruct exact physical port loads from copies and the two mode rules."""
    ranks, experts = len(allocation), len(counts)
    if (type(ranks) is not int or type(domain) is not int or ranks < 1
            or domain < 1 or ranks % domain or not counts or len(counts) % ranks
            or any(type(n) is not int or n < 0 for n in counts)):
        raise ValueError('invalid integer counts or equal-size topology')
    if capacity is None:
        capacity = (sum(counts) + ranks - 1) // ranks
    if type(capacity) is not int or capacity < 1 or sum(counts) > ranks * capacity:
        raise ValueError('invalid rank capacity')
    epn = experts // ranks
    if (any(len(row) != experts for row in allocation)
            or any(type(n) is not int or n < 0 for row in allocation for n in row)
            or any(sum(row) > capacity for row in allocation)
            or [sum(row[e] for row in allocation) for e in range(experts)] != counts):
        raise ValueError('invalid allocation: shape, tokens, conservation or capacity')
    copies = [[e for e, n in enumerate(row) if n and e // epn != r]
              for r, row in enumerate(allocation)]
    if any(len(row) > epn for row in copies):
        raise ValueError('extra expert slots exceeded')
    two_stage = [False] * experts if two_stage is None else list(two_stage)
    if len(two_stage) != experts or any(type(t) is not bool for t in two_stage):
        raise ValueError('two_stage must have one boolean per expert')
    traffic = [[Fraction(0) for _ in range(ranks)] for _ in range(4)]

    def edge(kind, source, target, amount):
        if source != target:
            traffic[kind][source] += amount
            traffic[kind + 1][target] += amount

    for e in range(experts):
        owner, home = e // epn, e // epn // domain
        dst = [r for r in range(ranks) if r != owner and allocation[r][e]]
        foreign = sorted({r // domain for r in dst} - {home})
        if two_stage[e] and (foreign or len(dst) < 2):
            raise ValueError('two_stage requires at least two local-only recipients')
        if foreign:
            share = Fraction(1, domain)
            for rail in range(domain):
                source = home * domain + rail
                edge(0, owner, source, share)
                for dest in foreign:
                    edge(2, source, dest * domain + rail, share)
                for r in dst:
                    edge(0, r // domain * domain + rail, r, share)
        elif two_stage[e]:
            share = Fraction(1, len(dst))
            for relay in dst:
                edge(0, owner, relay, share)
                for r in dst:
                    edge(0, relay, r, share)
        else:
            for r in dst:
                edge(0, owner, r, Fraction(1))
    return dict(allocation=allocation, experts_to_copy=[row + [-1] * (epn - len(row)) for row in copies],
                two_stage=two_stage,
                traffic=[[[x.numerator, x.denominator] for x in row] for row in traffic])


def single_domain_regime_plans(world, epn):
    """Build deterministic D=1 plans covering every local scatter-broadcast regime."""
    from tests.rdma_planning_reference import plan_prefetch

    # Unicast (DIRECT_POOL): ring shift rank r's first expert to rank (r+1)%world.
    alloc_uni = torch.eye(world, dtype=torch.int64).repeat_interleave(epn, dim=1)
    for r in range(world):
        alloc_uni[(r + 1) % world, r * epn] = 1
    plan_uni = rail_plan_from_allocation(alloc_uni, world)
    plan_uni.two_stage.zero_()
    plan_empty = plan_prefetch([1] * (world * epn), world, world)
    if world < 3:
        # Multicast needs at least two recipients besides the owner.
        return [("unicast_fan1", plan_uni), ("empty", plan_empty)]

    # Broadcast rank 0's first expert to all peers, via relays or directly.
    alloc_fanout = torch.eye(world, dtype=torch.int64).repeat_interleave(epn, dim=1)
    alloc_fanout[1:, 0] = 1
    plan_ts1 = rail_plan_from_allocation(alloc_fanout, world)
    plan_ts1.two_stage[0] = 1
    plan_ts0 = rail_plan_from_allocation(alloc_fanout, world)
    plan_ts0.two_stage[0] = 0

    # Mix rank 0's two-stage broadcast, rank 1's direct broadcast and rank 2's unicast.
    alloc_mix = alloc_fanout.clone()
    alloc_mix[:, epn] = 1
    alloc_mix[0, 2 * epn] = 1
    plan_mix = rail_plan_from_allocation(alloc_mix, world)
    plan_mix.two_stage.zero_()
    plan_mix.two_stage[0] = 1

    return [
        ("two_stage_1", plan_ts1),
        ("two_stage_0", plan_ts0),
        ("unicast_fan1", plan_uni),
        ("mixed_dual_role", plan_mix),
        ("empty", plan_empty),
    ]
