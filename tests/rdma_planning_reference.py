"""Torch CPU oracle and host-side reference lowering for RDMA placement, prefetch and routing."""

from dataclasses import dataclass
from itertools import zip_longest

import torch
import torch.distributed as dist

from moonep.planning import FOREIGN, HOME, LOCAL_FORWARD, OWNER, REPLICA, RailPlan
from tests import prefetch_heuristic


def validate_allocation(counts, allocation, domain_size, capacity, *, quotas=None):
    counts = torch.as_tensor(counts, dtype=torch.int64, device='cpu')
    raw = torch.as_tensor(allocation, device='cpu')
    if raw.ndim != 2 or not torch.equal(raw, raw.round()):
        raise ValueError('allocation must be an integer [R, E] matrix')
    allocation = raw.to(torch.int64)
    R, E = allocation.shape
    if quotas is not None:
        cap_vec = torch.as_tensor(quotas, dtype=torch.int64, device='cpu')
        if cap_vec.shape != (R,) or (cap_vec < 0).any() or (cap_vec > capacity).any():
            raise ValueError('invalid per-rank quotas')
        cap_exceeded = (allocation.sum(1) > cap_vec).any()
    else:
        cap_exceeded = (allocation.sum(1) > capacity).any()
    if (E != counts.numel() or R < 1 or E % R or domain_size < 1
            or R % domain_size or capacity < 1 or (counts < 0).any()
            or (allocation < 0).any() or not torch.equal(allocation.sum(0), counts)
            or cap_exceeded):
        raise ValueError('invalid topology, token conservation or rank capacity')
    epn = E // R
    copies = torch.full((R, epn), -1, dtype=torch.int32, device=allocation.device)
    owners = torch.arange(E, device=allocation.device) // epn
    # nonzero returns row-major indices, so each rank's prefix is already in
    # expert ID order. Subtract the row's first index to get its pool slot.
    recipients, experts = torch.where((allocation > 0) & (torch.arange(R, device=allocation.device)[:, None] != owners))
    lengths = torch.bincount(recipients, minlength=R)
    if (lengths > epn).any():
        raise ValueError('extra expert slots exceeded')
    starts = lengths.cumsum(0) - lengths
    slots = torch.arange(len(experts), device=allocation.device) - starts[recipients]
    copies[recipients, slots] = experts.to(torch.int32)
    return copies


def plan_prefetch(counts, ranks, domain_size, capacity=None, *, quotas=None):
    """Build a CPU placement and local two-stage relay flags from global expert counts."""
    raw = torch.as_tensor(counts, device="cpu")
    if (type(ranks) is not int or type(domain_size) is not int or ranks < 1
            or domain_size < 1 or ranks % domain_size or raw.ndim != 1
            or not raw.numel() or raw.numel() % ranks):
        raise ValueError("expected equal-size expert groups and domains")
    if raw.is_complex() or raw.dtype == torch.bool:
        raise ValueError("counts must be nonnegative integers")
    counts = raw.long()
    if (counts < 0).any() or (raw.is_floating_point() and not torch.equal(raw, counts.to(raw.dtype))):
        raise ValueError("counts must be nonnegative integers")
    total = int(counts.sum())
    quota_vec = None
    if quotas is not None:
        q_raw = torch.as_tensor(quotas, device="cpu")
        if q_raw.is_complex() or q_raw.dtype == torch.bool or q_raw.ndim != 1 or q_raw.numel() != ranks:
            raise ValueError("quotas must be a 1D nonnegative integer vector of length ranks")
        quota_vec = q_raw.long()
        if (quota_vec < 0).any() or (q_raw.is_floating_point() and not torch.equal(q_raw, quota_vec.to(q_raw.dtype))):
            raise ValueError("quotas must be nonnegative integers")
        if capacity is None:
            capacity = max(1, int(quota_vec.max()))
        if type(capacity) is not int or capacity < 1 or (quota_vec > capacity).any() or total > int(quota_vec.sum()):
            raise ValueError("invalid per-rank quotas or capacity")
        if (ranks - 1) * int(quota_vec.max()) > int(quota_vec.sum()):
            raise ValueError(
                f"token quotas violate (R - 1) * max(quotas) <= sum(quotas): "
                f"{ranks - 1} * {int(quota_vec.max())} > {int(quota_vec.sum())}"
            )
    else:
        if capacity is None:
            capacity = max(1, (total + ranks - 1) // ranks)
        if type(capacity) is not int or capacity < 1 or total > capacity * ranks:
            raise ValueError("invalid rank capacity")

    with torch.device("cpu"):
        allocation = prefetch_heuristic.plan_allocation(
            counts.reshape(ranks, -1), domain_size, capacity, quotas=quota_vec,
        )
        copies = validate_allocation(counts, allocation, domain_size, capacity, quotas=quota_vec)
        two_stage = prefetch_heuristic.local_two_stage(copies, domain_size)
    return RailPlan(allocation, copies, two_stage, domain_size)


@dataclass
class TransferPlan:
    scatter: list[torch.Tensor]  # receiver-indexed logical edges: owner, src, dst, bytes
    put: list[torch.Tensor]      # sender-indexed RDMA edges: peer, src, dst, bytes
    gather: list[torch.Tensor]   # relay -> pool; src is in the relay pool for local-only frames, else scratch
    receive_counts: torch.Tensor
    scratch_bytes: int
    expert_bytes: int
    domain_size: int
    traffic_bytes: torch.Tensor
    frame_bytes: int
    frames: int
    frame_capacity: int
    relays: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    direct_peer: torch.Tensor  # local-only relay (owner for direct fanout), or -1 for scratch
    peer_ranks: torch.Tensor
    peer_counts: torch.Tensor
    direct: list[torch.Tensor]  # receiver-indexed owner -> final pool edges

    def schedule(self, rank):
        """Build immutable queues, interleaving each owner phase across rails.

        OWNER has a dense network prefix and a dense local suffix. Each phase
        interleaves its rails so strided CTAs can feed them concurrently. HOME
        and FOREIGN retain the frame order used by GIN submission and signals.
        """
        R, E, T, D = self.slots.shape[1], self.slots.shape[0], self.frames, self.relays.shape[1]
        N, home = E * T, torch.arange(E) // (E // R) // self.domain_size
        owner = torch.arange(E) // (E // R)
        domain = rank // self.domain_size
        relays = self.relays.reshape(E, T, D)
        source = relays.gather(2, home[:, None, None].expand(E, T, 1))[:, :, 0]
        here = relays[:, :, domain]
        direct = self.direct_peer.reshape(E, T)
        staged = direct < 0
        forward = (direct == rank) & (owner[:, None] != rank) & (self.peer_counts[:, domain, None] > 1)
        roles = ((HOME, (source == rank) & staged),
                 (FOREIGN, (here == rank) & (home[:, None] != domain)),
                 (LOCAL_FORWARD, forward),
                 (OWNER, (owner[:, None] == rank) & (source >= 0)))
        order = torch.arange(N).reshape(E, T).T.flatten()
        prefix = torch.zeros((5, N), dtype=torch.int64)
        queue = torch.zeros((5, N), dtype=torch.int32)
        for role, mask in roles:
            active = mask.reshape(N)[order]
            prefix[role] = active.cumsum(0, dtype=torch.int64)
            tasks = order[active]
            if role == OWNER and len(tasks):
                network = (self.relays[tasks] >= 0).sum(1) > 1
                owner_tasks = []
                for phase in (tasks[network], tasks[~network]):
                    buckets = {}
                    rails = source.reshape(-1)[phase] % self.domain_size
                    for task, rail in zip(phase.tolist(), rails.tolist()):
                        buckets.setdefault(rail, []).append(task)
                    for row in zip_longest(*(buckets[rail] for rail in sorted(buckets))):
                        owner_tasks.extend(task for task in row if task is not None)
                tasks = torch.tensor(owner_tasks, dtype=tasks.dtype)
            queue[role, :len(tasks)] = tasks.to(torch.int32)
        return dict(relays=self.relays, positions=self.positions, slots=self.slots,
                    direct_peer=self.direct_peer, peer_ranks=self.peer_ranks, peer_counts=self.peer_counts,
                    queue=queue, prefix=prefix, status=torch.zeros(1, dtype=torch.int32))


def _frame_end(index, frames, rail_count):
    """Round index * frames / rail_count to the nearest frame, ties to even."""
    whole, remainder = divmod(index * frames, rail_count)
    twice = 2 * remainder
    return whole + (twice > rail_count or (twice == rail_count and whole % 2 == 1))


def frame_routes(plan, expert_bytes, frame_bytes, alignment=16):
    """Common frame partition, replica slots and relay ranges for both directions."""
    plan = plan.cpu()
    allocation = plan.allocation
    R, E = allocation.shape
    L, epn = plan.domain_size, E // R
    D = R // L
    if expert_bytes < 1 or alignment != 16 or frame_bytes < 32 or frame_bytes % 16:
        raise ValueError('frame bytes must be a multiple of 16 and at least 32')
    copies = validate_allocation(allocation.sum(0), allocation, L,
                                 max(1, int(allocation.sum(1).max())))
    if not torch.equal(copies, plan.experts_to_copy):
        raise ValueError('copy table disagrees with allocation')
    if plan.two_stage.dtype != torch.int32 or plan.two_stage.shape != (E,):
        raise ValueError('two_stage must be an int32 [E] tensor')
    two_stage = plan.two_stage.tolist()
    T = (expert_bytes + frame_bytes - 1) // frame_bytes
    if E * T * D * 2 >= 2**31:
        raise ValueError('frame metadata exceeds int32 indexing')
    slots = torch.full((E, R), -1, dtype=torch.int32)
    targets_by_expert = [[] for _ in range(E)]
    for rank, slot in torch.nonzero(copies >= 0).tolist():
        expert = int(copies[rank, slot])
        slots[expert, rank] = slot
        targets_by_expert[expert].append((rank, slot))
    routes = []
    for expert, targets in enumerate(targets_by_expert):
        flag = two_stage[expert]
        if flag not in (0, 1):
            raise ValueError(f'invalid two_stage value {flag} for expert {expert}')
        if not targets:
            if flag != 0:
                raise ValueError(f'unused expert {expert} has two_stage={flag}')
            continue
        owner = expert // epn
        home = owner // L
        domains = sorted({r // L for r, _ in targets} | {home})
        if len(domains) > 1:
            if flag != 0:
                raise ValueError(f'cross-domain expert {expert} cannot set two_stage={flag}')
            rails = range(L)
        elif len(targets) == 1:
            if flag != 0:
                raise ValueError(f'single-recipient local expert {expert} cannot set two_stage={flag}')
            rails = (targets[0][0] % L,)
        elif flag:
            rails = sorted({rank % L for rank, _ in targets})
        else:
            rails = (owner % L,)
        ranges = []
        begin = 0
        for index, rail in enumerate(rails, start=1):
            end = _frame_end(index, T, len(rails))
            if end > begin:
                ranges.append((rail, begin, end))
            begin = end
        routes.append((expert, targets, domains, ranges))
    return T, slots, routes


def materialize_transfers(plan, expert_bytes, *, alignment=16, chunk_bytes=512 << 10):
    """Quantize the common partition to whole frames for the existing kernel."""
    R, epn = plan.experts_to_copy.shape
    E = R * epn
    L, frame_bytes = plan.domain_size, chunk_bytes
    D = R // L
    T, slots, routes = frame_routes(plan, expert_bytes, frame_bytes, alignment)
    relays = torch.full((E * T, D), -1, dtype=torch.int32)
    positions = torch.zeros((E * T, D, 2), dtype=torch.int32)
    peers = torch.full((E, R), -1, dtype=torch.int32)
    peer_counts = torch.zeros((E, D), dtype=torch.int32)
    direct_peer = torch.full((E * T,), -1, dtype=torch.int32)
    totals = [[0, 0] for _ in range(R)]
    for expert, targets, domains, ranges in routes:
        home = expert // epn // L
        for domain in domains:
            receivers = [r for r, _ in targets if r // L == domain]
            peer_counts[expert, domain] = len(receivers)
            peers[expert, domain * L:domain * L + len(receivers)] = torch.tensor(receivers, dtype=torch.int32)
        for rail, begin, end in ranges:
            ids = slice(expert * T + begin, expert * T + end)
            for domain in domains:
                rank = domain * L + rail
                foreign = int(domain != home)
                if len(domains) == 1:
                    direct_peer[ids] = rank
                    relays[ids, domain] = rank
                    positions[ids, domain, 0] = -1
                    continue
                relays[ids, domain] = rank
                positions[ids, domain, 0] = torch.arange(totals[rank][foreign], totals[rank][foreign] + end - begin)
                totals[rank][foreign] += end - begin
    frame_capacity = max(sum(t) for t in totals)
    scatter, put, gather = ([[] for _ in range(R)] for _ in range(3))
    direct = [[] for _ in range(R)]
    received = torch.zeros((R, D), dtype=torch.int32)
    traffic = torch.zeros((4, R), dtype=torch.int64)

    def edge(kind, source, dest, count):
        if source != dest:
            traffic[kind, source] += count
            traffic[kind + 1, dest] += count

    for expert, targets, domains, _ in routes:
        owner, home = expert // epn, expert // epn // L
        for frame in range(T):
            task = expert * T + frame
            begin = frame * frame_bytes
            count = min(frame_bytes, expert_bytes - begin)
            source = int(relays[task, home])
            if len(domains) == 1:
                src = (expert % epn) * expert_bytes + begin
                edges = direct
                if source != owner:
                    pool_src = int(slots[expert, source]) * expert_bytes + begin
                    direct[source].append([owner, src, pool_src, count])
                    edge(0, owner, source, count)
                    src, edges = pool_src, gather
                for rank, slot in targets:
                    if rank != source:
                        edges[rank].append([source, src, slot * expert_bytes + begin, count])
                        edge(0, source, rank, count)
                continue
            src = int(positions[task, home, 0]) * frame_bytes
            scatter[source].append([owner, (expert % epn) * expert_bytes + begin, src, count])
            edge(0, owner, source, count)
            for domain in domains:
                relay = int(relays[task, domain])
                dst = (int(positions[task, domain, 0]) + (frame_capacity if domain != home else 0)) * frame_bytes
                if domain != home:
                    assert source % L == relay % L
                    put[source].append([relay, src, dst, count])
                    received[relay, home] += 1
                    edge(2, source, relay, count)
                for rank, slot in targets:
                    if rank // L == domain:
                        gather[rank].append([relay, dst, slot * expert_bytes + begin, count])
                        edge(0, relay, rank, count)
    tensors = lambda rows: [torch.tensor(r, dtype=torch.int64).reshape(-1, 4) for r in rows]
    return TransferPlan(tensors(scatter), tensors(put), tensors(gather), received,
                        max(16, 2 * frame_capacity * frame_bytes), expert_bytes, L, traffic, frame_bytes, T, frame_capacity,
                        relays, positions, slots, direct_peer, peers, peer_counts, tensors(direct))


def planning_tables(allocation, copies, padding):
    R, E = allocation.shape
    epn = E // R
    offsets = torch.zeros((R, E), dtype=torch.int64)
    ends = torch.zeros((R, 2 * epn), dtype=torch.int32)
    zeros = torch.zeros((R, 2 * epn, 2), dtype=torch.int32)
    for r in range(R):
        start = 0
        for slot, e in enumerate(list(range(r * epn, (r + 1) * epn)) + copies[r].tolist()):
            count = int(allocation[r, e]) if e >= 0 else 0
            padded = (count + padding - 1) // padding * padding
            if e >= 0:
                offsets[r, e] = start
            if padded > count:
                zeros[r, slot] = torch.tensor([start + count, padded - count])
            start += padded
            ends[r, slot] = start
    return offsets, ends, zeros


def route_tokens(topk, counts_by_rank, allocation, offsets, rank, domain_size, slots):
    """Stable ordinal routing with the existing width-17 interleave."""
    flat = topk.cpu().flatten().long()
    R, E = allocation.shape
    if (flat < 0).any() or (flat >= E).any():
        raise ValueError('expert index out of range')
    local_counts = torch.bincount(flat, minlength=E)
    if not torch.equal(local_counts, counts_by_rank[rank]):
        raise ValueError('tokens_per_expert disagrees with routing')
    source_order = [d * domain_size + l for l in range(domain_size) for d in range(R // domain_size)]
    prefix = counts_by_rank[source_order].cumsum(0)
    position = source_order.index(rank)
    previous = prefix[position - 1] if position else torch.zeros(E, dtype=torch.int64)
    totals = prefix[-1]
    order = torch.argsort(flat, stable=True)
    starts = local_counts.cumsum(0) - local_counts
    ordinal = torch.empty_like(flat)
    ordinal[order] = torch.arange(len(flat)) - torch.repeat_interleave(starts, local_counts)
    ordinal += previous[flat]
    rows, tail = totals[flat] // 17, totals[flat] % 17
    column = ordinal % 17
    ordinal = column * rows + torch.minimum(column, tail) + ordinal // 17
    cumulative = allocation.cumsum(0).T.contiguous()
    raw = torch.empty_like(flat)
    for e in torch.where(local_counts > 0)[0].tolist():
        ids = order[int(starts[e]):int(starts[e] + local_counts[e])]
        dest = torch.searchsorted(cumulative[e], ordinal[ids], right=True)
        before = torch.where(dest > 0, cumulative[e, (dest - 1).clamp_min(0)], 0)
        raw[ids] = dest * slots + offsets[dest, e] + ordinal[ids] - before
    values = raw.reshape(topk.shape).clone()
    ranks = raw.reshape(topk.shape) // slots
    for k in range(1, topk.shape[-1]):
        duplicate = (ranks[:, :k] == ranks[:, k, None]).any(1)
        values[duplicate, k] = -values[duplicate, k] - 1
    return values.flatten().to(torch.int32)


def fill_dedup(plan, gathered_dst, rank):
    """Build destination-side duplicate groups from canonical source routes."""
    S, K, NvS = plan.N // plan.K, plan.K, plan.NvS
    groups, duplicates = [], []
    tail = 0
    for routes in gathered_dst:
        raw = torch.where(routes >= 0, routes, -routes - 1).reshape(S, K).long()
        hit = raw // NvS == rank
        count = hit.sum(1)
        first = hit.long().argmax(1)
        selected = count > 1
        n = count[selected] - 1
        primary = raw.gather(1, first[:, None])[:, 0][selected] % NvS
        starts = n.cumsum(0) - n + tail
        groups.append(torch.stack((primary, starts, n), dim=1))
        duplicate = hit & selected[:, None] & (torch.arange(K)[None] != first[:, None])
        duplicates.append(raw[duplicate] % NvS)
        tail += int(n.sum())
    g, d = torch.cat(groups).to(torch.int32), torch.cat(duplicates).to(torch.int32)
    plan.dup_groups.zero_()
    plan.dup_loffs.zero_()
    plan.dup_groups[:len(g)].copy_(g)
    plan.dup_loffs[:len(d)].copy_(d)
    plan.dup_counts.copy_(torch.tensor([len(g), len(d)], dtype=torch.int32))
    primary_loffs = torch.arange(NvS, dtype=torch.int32)
    primary_loffs[d.long()] = torch.repeat_interleave(g[:, 0], g[:, 2])
    plan.primary_loffs.copy_(primary_loffs)
    is_single = torch.ones(NvS, dtype=torch.bool)
    if len(g):
        is_single[g[:, 0].long()] = False
    if len(d):
        is_single[d.long()] = False
    singles = torch.nonzero(is_single, as_tuple=False).flatten().to(torch.int32)
    plan.singleton_loffs.zero_()
    plan.singleton_loffs[:len(singles)].copy_(singles)


def fill_rdma_routes(plan, gathered_dst, rank):
    rdma = plan.rdma
    if rdma is None:
        return
    L, C = rdma.ranks_per_domain, rdma.channels
    D, S, K = plan.R // L, plan.N // plan.K, plan.K
    T, home, rail = (S + C - 1) // C, rank // L, rank % L
    send_index = torch.full((D - 1, S), -1, dtype=rdma.send_index.dtype)
    recv_routes = torch.full((D - 1, C, T, K), -1, dtype=torch.int32)
    recv_counts = torch.zeros((D - 1, C), dtype=torch.int32)
    combine_counts = torch.zeros((D, C, T), dtype=torch.uint8)
    local = gathered_dst[rank].reshape(S, K)
    raw = torch.where(local >= 0, local, -local - 1)
    domains = raw // (plan.NvS * L)
    for channel in range(min(C, S)):
        tokens = torch.arange(channel, S, C)
        combine_counts[D - 1, channel, :len(tokens)] = ((local[tokens] >= 0) & (domains[tokens] == home)).sum(1)
        for peer in range(D):
            if peer == home:
                continue
            part = peer - int(peer > home)
            ids = tokens[(domains[tokens] == peer).any(1)]
            send_index[part, ids] = torch.arange(len(ids), dtype=rdma.send_index.dtype)
            routes = gathered_dst[peer * L + rail].reshape(S, K)
            peer_raw = torch.where(routes >= 0, routes, -routes - 1)
            peer_domains = peer_raw // (plan.NvS * L)
            ids = tokens[(peer_domains[tokens] == home).any(1)]
            recv_counts[part, channel] = len(ids)
            recv_routes[part, channel, :len(ids)] = routes[ids]
            combine_counts[part, channel, :len(ids)] = ((routes[ids] >= 0) & (peer_domains[ids] == home)).sum(1)
    for target, source in zip(rdma.tensors(), (send_index, recv_routes, recv_counts, combine_counts)):
        target.copy_(source)


def launch_planning(ctx, topk_experts_flat, tokens_per_expert, cu_seqlens, plan, *, rail=None):
    """Build the communication tables for explicit reference callers."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('generate the torch reference plan before CUDA Graph capture')
    from moonep.planning import _check_dedup_encoding_bounds, _check_planning_outputs

    _check_planning_outputs(ctx, cu_seqlens, plan)
    _check_dedup_encoding_bounds(ctx)
    R, rank = ctx['R'], ctx['rank']
    if rail is not None:
        rail = rail.cpu()
    tr = ctx.get('transport') or ctx.get('rdma')
    L = tr.lsa_size if tr is not None else R
    gathered = [torch.empty_like(tokens_per_expert) for _ in range(R)]
    if R > 1:
        dist.all_gather(gathered, tokens_per_expert, group=ctx.get('group'))
    else:
        gathered[0].copy_(tokens_per_expert)
    counts = torch.stack(gathered).cpu().long()
    if not (counts.sum(1) == ctx['N']).all():
        raise ValueError('each source rank must provide S*K routed entries')
    quotas = ctx.get('rank_token_quotas')
    quotas_cpu = quotas.cpu() if quotas is not None else None
    if rail is None:
        rail = plan_prefetch(counts.sum(0), R, L, ctx['NvS_capacity'], quotas=quotas_cpu)
    elif (rail.domain_size != L or rail.allocation.shape != counts.shape or
          not torch.equal(rail.experts_to_copy,
                          validate_allocation(counts.sum(0), rail.allocation, L, ctx['NvS_capacity']))):
        raise ValueError('offline placement differs from the routing workload')
    offsets, ends, zeros = planning_tables(rail.allocation, rail.experts_to_copy, ctx.get('token_padding', 1))
    plan.dst.copy_(route_tokens(topk_experts_flat.reshape(ctx['S'], ctx['K']), counts,
                                rail.allocation, offsets, rank, L, ctx['NvS']))
    destinations = [torch.empty_like(plan.dst) for _ in range(R)]
    if R > 1:
        dist.all_gather(destinations, plan.dst, group=ctx.get('group'))
    else:
        destinations[0].copy_(plan.dst)
    destinations = torch.stack(destinations).cpu()
    fill_dedup(plan, destinations, rank)
    fill_rdma_routes(plan, destinations, rank)
    plan.experts_to_copy.copy_(rail.experts_to_copy)
    cu_seqlens.copy_(ends[rank])
    plan.zero_fill_ranges.copy_(zeros[rank])
    object.__setattr__(plan, 'rail', rail)
