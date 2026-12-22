"""Build a prefetch placement from sorted integer supplies and deficits.

Commit domain quotas before choosing the receiving ranks. Reserve whole receipts
subject to the extra-slot limit, then partition the resulting weight copies
over the physical rails. Each stage consumes the preceding stage's decisions.
"""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate

import torch


@dataclass
class _Quota:
    """Reserve tokens between physical domains. Both endpoints share the bound expert ID."""

    source: int
    target: int
    expert: int
    amount: int


@dataclass
class _Domain:
    ranks: list[int]
    incoming: list[_Quota] = field(default_factory=list)
    outgoing: list[_Quota] = field(default_factory=list)


def _domain_quotas(counts, delta, targets, width):
    """Commit inter-domain token quotas using the Golden Relay Rule.

    - Each physical NVLink domain is one block (no domain splitting).
    - Normal transfers clamp ``amount <= -net[t]``, so deficit domains never
      flip into multi-expert exporters.
    - A 1-hop relay (``amount = net[s] > -net[t]`` or into a positive domain)
      is permitted only when a single expert on ``s`` covers ``net[s]`` and a
      single expert on ``t`` covers ``net[t] + net[s]``, with ``in[t] == out[t] == 0``.
    - Multi-expert domain surpluses ship their largest remaining expert first.
    """
    ranks, slots = counts.shape
    num_domains = ranks // width
    domains = [_Domain(list(range(d * width, (d + 1) * width))) for d in range(num_domains)]
    if num_domains == 1:
        return domains

    excess, caps = delta.tolist(), targets.tolist()
    stock = counts.flatten().tolist()
    net = [sum(excess[r] for r in dom.ranks) for dom in domains]
    room = [sum(caps[r] for r in dom.ranks) for dom in domains]
    dom_out = [0] * num_domains
    dom_in = [0] * num_domains
    exports = Counter()

    def dom_best(d):
        start = d * width * slots
        end = (d + 1) * width * slots
        best_e, best_v = start, -1
        for e in range(start, end):
            v = stock[e]
            if v > best_v:
                best_v, best_e = v, e
        return best_e, best_v

    dom_peak = [dom_best(d)[1] for d in range(num_domains)]
    # Transfers only subtract stock. The initial maximum stays an inclusive
    # upper bound for both descending scans across the full int32 range.
    max_peak = max(1, max(dom_peak))
    ports = 1
    for d in range(num_domains):
        if net[d] > 0:
            if dom_peak[d] < net[d]:
                start, end = d * width * slots, (d + 1) * width * slots
                psum, k = 0, 0
                prev_v, prev_e = max_peak, -1
                while psum < net[d]:
                    be, bv = -1, 0
                    for x in range(start, end):
                        v = stock[x]
                        if v > 0 and (v < prev_v or (v == prev_v and x > prev_e)):
                            if v > bv:
                                bv, be = v, x
                    if be < 0:
                        break
                    psum += bv
                    k += 1
                    prev_v, prev_e = bv, be
                ports = max(ports, k)
        elif net[d] < 0:
            ports = max(ports, (-net[d] + max_peak - 1) // max_peak)

    active = [d for d in range(num_domains) if net[d] != 0]
    continuation = None
    while active:
        sources = [d for d in active if net[d] > 0]
        if continuation is not None and net[continuation] > 0:
            s = continuation
        else:
            s = min(sources, key=lambda d: (dom_peak[d] < net[d], -net[d], d))
        continuation = None
        n = net[s]
        top_e, top_v = dom_best(s)
        sinks = [d for d in active if net[d] < 0 and room[d] > 0]

        if top_v >= n:
            start, end = s * width * slots, (s + 1) * width * slots
            e = min(
                (x for x in range(start, end) if stock[x] >= n),
                key=lambda x: (
                    exports[x // slots],
                    max(0, excess[x // slots] - n),
                    abs(excess[x // slots] - n),
                    -stock[x],
                    x,
                ),
            )
            exact = [d for d in sinks if room[d] >= n and net[d] + n == 0]
            if exact:
                t = min(exact, key=lambda d: (dom_in[d], d))
                amount = n
            else:
                single_srcs = sum(1 for d in sources if dom_peak[d] >= net[d])
                has_absorb = any(room[d] >= n and -net[d] >= n for d in sinks)
                relay = [
                    d for d in active
                    if d != s and dom_in[d] == 0 and dom_out[d] == 0
                    and room[d] >= n and 0 < net[d] + n <= dom_peak[d]
                ]
                if relay and (single_srcs >= 2 or not has_absorb):
                    t = min(relay, key=lambda d: (net[d] > 0, -abs(net[d]), net[d], d))
                    amount = n
                    continuation = t
                else:
                    t = min(
                        sinks,
                        key=lambda d: (
                            room[d] < min(n, -net[d]),
                            -net[d] < n,
                            dom_in[d],
                            abs(net[d] + n),
                            net[d],
                            d,
                        ),
                    )
                    amount = min(n, -net[t], room[t])
        else:
            start, end = s * width * slots, (s + 1) * width * slots
            free = max(1, ports - dom_out[s])
            psum, k = 0, 0
            prev_v, prev_e = max_peak, -1
            last_v, last_e = 0, end
            while k < free or psum < n:
                be, bv = -1, 0
                for x in range(start, end):
                    v = stock[x]
                    if v > 0 and (v < prev_v or (v == prev_v and x > prev_e)):
                        if v > bv:
                            bv, be = v, x
                if be < 0:
                    last_v, last_e = 0, end
                    break
                psum += bv
                k += 1
                prev_v, prev_e = bv, be
                last_v, last_e = bv, be
            cover_k = psum
            cover_k1 = psum - last_v
            best_pair = None
            for x in range(start, end):
                vx = stock[x]
                if vx <= 0:
                    continue
                in_top = vx > last_v or (vx == last_v and x < last_e)
                rest = (cover_k - vx) if in_top else cover_k1
                lo = max(1, n - rest)
                hi = min(n, vx)
                if lo > hi:
                    continue
                for d in sinks:
                    need_d = -net[d]
                    if lo <= need_d <= hi and room[d] >= need_d:
                        cand = (exports[x // slots], vx, dom_in[d], -need_d, x, d)
                        if best_pair is None or cand < best_pair:
                            best_pair = cand
            if best_pair is not None:
                e, t = best_pair[4], best_pair[5]
                amount = -net[t]
            else:
                e = top_e
                hi = min(n, top_v)
                t = min(
                    sinks,
                    key=lambda d: (
                        room[d] < min(hi, -net[d]),
                        -net[d] < hi,
                        dom_in[d],
                        abs(net[d] + hi),
                        net[d],
                        d,
                    ),
                )
                amount = min(hi, -net[t], room[t])

        q = _Quota(s, t, e, amount)
        domains[s].outgoing.append(q)
        domains[t].incoming.append(q)
        dom_out[s] += 1
        dom_in[t] += 1
        stock[e] -= amount
        exports[e // slots] += 1
        excess[e // slots] -= amount
        net[s] -= amount
        net[t] += amount
        room[t] -= amount
        dom_peak[s] = dom_best(s)[1]
        if net[s] == 0:
            active.remove(s)
        if net[t] == 0 and t in active:
            active.remove(t)
    return domains


def _carry_parcels(stock, ids, caps, cross, send):
    """Pass an incoming parcel onward using 1-to-1 chains over each producer's own labels."""
    width, slots = len(caps), len(stock[0])
    b = [sum(row) - (caps[r] if r < width else 0) for r, row in enumerate(stock)]
    order = torch.tensor(stock).argsort(dim=1, descending=True, stable=True).tolist()
    peak = [row[o[0]] for row, o in zip(stock, order)]
    total_stock = [sum(row) for row in stock]
    has_cross = [any(e in cross for e in row) for row in ids[:width]]
    if len(stock) == width + 1:
        boundary, slot = width, 0
    else:
        boundary, slot = next(((r, j) for r, row in enumerate(ids) for j, e in enumerate(row)
                               if e in cross), (-1, 0))
    donors = sorted((r for r in range(width) if b[r] > 0 and r != boundary),
                    key=lambda r: (peak[r] - b[r], -b[r]))
    scheduled = set(donors)
    held = [(-b[r], r) for r in range(width)
            if b[r] < 0 and r != boundary and r not in scheduled and has_cross[r]]
    leaves = sorted((-b[r], r) for r in range(width)
                    if b[r] < 0 and r != boundary and r not in scheduled and not has_cross[r])
    used = set()
    staged = []

    def pay(r, j, t, amount):
        staged.append((r, j, t, amount))
        used.add(ids[r][j])

    def distribute(r, j, amount):
        while amount:
            i = bisect_right(leaves, (amount, width)) - 1
            if i < 0:
                return r, j, amount
            for k in range(i, -1, -1):
                need, t = leaves[k]
                tail = amount - need
                if tail == 0 or (not has_cross[t] and tail <= min(peak[t], caps[t] - need)):
                    leaves.pop(k)
                    pay(r, j, t, amount)
                    return (t, order[t][0], tail) if tail else None
            need, t = leaves.pop(i)
            pay(r, j, t, need)
            amount -= need
        return None

    carry = None
    if boundary >= 0 and b[boundary] > 0:
        n = b[boundary]
        if n > stock[boundary][slot]:
            return False
        whole_leaf = any(need == n for need, _ in leaves)
        carry = distribute(boundary, slot, n) if whole_leaf or n > max(caps) else (boundary, slot, n)
    while donors:
        p = carry[2] if carry else 0
        incoming = ids[carry[0]][carry[1]] if carry else None
        multicast = incoming in used and incoming not in cross
        r = next((r for r in donors if p <= caps[r] and
                  b[r] + p <= (peak[r] if multicast else total_stock[r])), None)
        if r is None:
            return False
        donors.remove(r)
        if carry:
            pay(carry[0], carry[1], r, p)
        n = b[r] + p
        peel_idx = 1
        while n > peak[r]:
            if peel_idx >= slots:
                return False
            sj = order[r][peel_idx]
            budget = min(stock[r][sj], n)
            peel_idx += 1
            if budget <= 0:
                return False
            # Peel leaves only until n <= peak[r], preferring 1-hop backward
            # chains (fanout == 1) and falling back to direct leaf peels on sj.
            chain_sum = 0
            prev = -1
            rem_left = budget
            while n - chain_sum > peak[r] and rem_left > 0:
                best_k = -1
                for k in range(len(leaves) - 1, -1, -1):
                    need, t = leaves[k]
                    if need <= rem_left and chain_sum <= peak[t] and chain_sum + need <= caps[t]:
                        best_k = k
                        break
                if best_k >= 0:
                    need, t = leaves.pop(best_k)
                    if prev >= 0:
                        pay(t, order[t][0], prev, chain_sum)
                    prev = t
                    chain_sum += need
                    rem_left -= need
                else:
                    if prev >= 0:
                        pay(r, sj, prev, chain_sum)
                        n -= chain_sum
                        chain_sum = 0
                        prev = -1
                    k = bisect_right(leaves, (rem_left, width)) - 1
                    if k < 0:
                        break
                    need, t = leaves.pop(k)
                    pay(r, sj, t, need)
                    rem_left -= need
                    n -= need
            if prev >= 0:
                pay(r, sj, prev, chain_sum)
                n -= chain_sum
            if rem_left == budget:
                return False
        carry = distribute(r, order[r][0], n)
    if 0 <= boundary < width and b[boundary] < 0:
        leaves.append((-b[boundary], boundary))
    if held:
        leaves.extend(held)
    leaves.sort()
    while carry is not None and leaves:
        r_c, j_c, n_c = carry
        nxt = distribute(r_c, j_c, n_c)
        if nxt == carry:
            break
        carry = nxt
    if carry and sum(n for n, _ in leaves) == carry[2]:
        for n, t in leaves:
            pay(carry[0], carry[1], t, n)
        leaves.clear()
        carry = None
    if carry is not None or leaves or len(stock) > width + (1 if boundary == width else 0):
        return False
    for r, j, t, amount in staged:
        send(r, j, t, amount)
    return True


def _place_domain(stock, ids, caps, cross, can_carry):
    """Place whole incoming weights, then close each remaining receiver from one local owner."""
    width, slots = len(caps), len(stock[0])
    balance = [sum(row) - (caps[r] if r < width else 0) for r, row in enumerate(stock)]
    moves = []
    writes = [set(row) & cross for row in ids]
    receipts = [0] * width
    space = caps.copy()

    def send(r, j, t, n):
        moves.append((ids[r][j], t, n))
        stock[r][j] -= n
        balance[r] -= n
        balance[t] += n
        receipts[t] += 1
        space[t] -= n

    if can_carry and _carry_parcels(stock, ids, caps, cross, send):
        return moves

    for r in sorted(range(width, len(stock)), key=lambda r: -balance[r]):
        while balance[r]:
            n = balance[r]
            fit = [t for t in range(width) if space[t] >= n
                   and balance[t] + n <= (0 if writes[t] else max(stock[t]))]
            if fit:
                t = min(fit, key=lambda t: (receipts[t], balance[t] + n != 0, balance[t] >= 0, abs(balance[t] + n)))
            else:
                t = min((t for t in range(width) if balance[t] < 0), key=lambda t: (receipts[t], balance[t]))
                n = min(n, -balance[t])
            send(r, 0, t, n)

    while any(n < 0 for n in balance):
        t = min((t for t in range(width) if balance[t] < 0),
                key=lambda t: (-receipts[t], not writes[t], balance[t]))
        need = -balance[t]

        supplies = {}
        for r in range(width):
            if balance[r] <= 0:
                continue
            ordered = sorted(range(slots), key=stock[r].__getitem__, reverse=True)
            take = min(need, sum(stock[r]))
            end = bisect_left(list(accumulate(stock[r][j] for j in ordered)), take) + 1
            labels = ordered[:end]
            if end == 1:
                labels[0] = next((j for j in ordered if ids[r][j] in writes[r] and stock[r][j] >= take), labels[0])
            supplies[r] = labels, take

        def donor_order(r):
            labels, take = supplies[r]
            opened = sum(ids[r][j] not in writes[r] for j in labels)
            after = balance[r] - take
            return take < need, len(labels), len(writes[r]) + opened, after < 0 and receipts[r] > 0, abs(after), r

        r = min(supplies, key=donor_order)
        labels, take = supplies[r]
        for j in labels:
            n = min(take, stock[r][j])
            send(r, j, t, n)
            writes[r].add(ids[r][j])
            take -= n
    return moves


def _place_domains(counts, caps, width, domains):
    """Place exactly the committed quotas, resolving the receiving rank inside each domain."""
    slots = counts.shape[1]
    weights = counts.tolist()
    crossing = set()
    for dom in domains:
        for q in dom.outgoing:
            e = q.expert
            weights[e // slots][e % slots] -= q.amount
            crossing.add(e)
    moves = []
    for dom in domains:
        received = Counter()
        for q in dom.incoming:
            received[q.expert] += q.amount
        rows = dom.ranks
        stock = [weights[r] for r in rows] + [[n] + [0] * (slots - 1) for n in received.values()]
        ids = [list(range(r * slots, (r + 1) * slots)) for r in rows]
        ids.extend([e] * slots for e in received)
        local = _place_domain(stock, ids, [caps[r] for r in rows], crossing, len(received) <= 1)
        moves.extend((e, rows[t], n) for e, t, n in local)
    return moves


def _merge_receipts(counts, moves, width):
    """Consolidate a split receipt through an original owner in the same domain."""
    ranks, slots = counts.shape
    rows = [{} for _ in range(ranks)]
    kept = counts.tolist()
    for e, t, n in moves:
        rows[t][e] = rows[t].get(e, 0) + n
        kept[e // slots][e % slots] -= n
    fan = Counter(e for row in rows for e in row)
    cross = {e for t, row in enumerate(rows) for e in row if e // slots // width != t // width}
    for t in sorted(range(ranks), key=lambda t: -len(rows[t])):
        row = rows[t]
        pivots = list(row) if len(row) <= slots else sorted(row, key=row.__getitem__, reverse=True)[:slots]
        for e in sorted(row, key=lambda e: (e not in cross and fan[e] > 1, row[e])):
            if len(row) <= 1:
                break
            n, owner = row[e], e // slots
            eligible = []
            for p in pivots:
                if p not in row:
                    continue
                s, j = divmod(p, slots)
                if p == e or s // width != t // width or kept[s][j] < n:
                    continue
                new = s != owner and e not in rows[s]
                if (new and len(rows[s]) >= slots) or len(rows[s]) + new >= len(row):
                    continue
                if new and e not in cross and fan[e] > 1 and len(row) <= 2:
                    continue
                eligible.append((new, len(rows[s]), -kept[s][j], s, p))
            if eligible:
                _, _, _, s, p = min(eligible)
                del row[e]
                fan[e] -= 1
                row[p] += n
                kept[s][p % slots] -= n
                if s == owner:
                    kept[s][e % slots] += n
                else:
                    fan[e] += e not in rows[s]
                    rows[s][e] = rows[s].get(e, 0) + n
    return rows


def _pack_local_exports(counts, rows, width):
    """Cover each owner's fixed local shipments with its shortest sufficient prefix of weights."""
    slots = counts.shape[1]
    cross = {e for t, row in enumerate(rows) for e in row if t // width != e // slots // width}
    local = [{} for _ in rows]
    for t, row in enumerate(rows):
        for e in row:
            if e not in cross:
                local[e // slots].setdefault(t, []).append(e)

    for r, receivers in enumerate(local):
        opened = {e for es in receivers.values() for e in es}
        if len(opened) < 2:
            continue
        if all(len(rows[t]) <= 1 for t in receivers) and sum(len(es) for es in receivers.values()) == len(opened):
            continue
        amounts = {t: sum(rows[t][e] for e in es) for t, es in receivers.items()}
        stock = {r * slots + j: n for j, n in enumerate(counts[r].tolist()) if n and r * slots + j not in cross}
        ordered = sorted(stock, key=stock.__getitem__, reverse=True)
        end = bisect_left(list(accumulate(stock[e] for e in ordered)), sum(amounts.values())) + 1
        if end >= len(opened):
            continue
        bins = {e: stock[e] for e in ordered[:end]}
        for t in sorted(receivers, key=lambda t: (-len(rows[t]), -amounts[t], t)):
            for e in receivers[t]:
                del rows[t][e]
            left = amounts[t]
            while left:
                fit = [e for e, n in bins.items() if n >= left]
                e = min(fit, key=bins.__getitem__) if fit else max(bins, key=bins.__getitem__)
                n = min(left, bins[e])
                rows[t][e] = n
                bins[e] -= n
                left -= n


def local_two_stage(copies, width, *, two_stage=None):
    """Choose 0/1 two-stage forwarding for each local multi-recipient expert."""
    ranks, slots = copies.shape
    targets = {}
    for r, row in enumerate(copies.tolist()):
        for e in row:
            if e >= 0:
                targets.setdefault(e, []).append(r)

    flags = [0] * (ranks * slots)
    writes = [0] * ranks
    multicast = []
    for e, recipients in targets.items():
        owner = e // slots
        writes[owner] += 1
        if any(r // width != owner // width for r in recipients) or len(recipients) == 1:
            continue
        if two_stage is not None:
            flags[e] = int(bool(two_stage[e]))
        else:
            flags[e] = 1
            multicast.append((len(recipients), e))
            for r in recipients:
                writes[r] += 1

    for k, e in sorted(multicast):
        owner = e // slots
        loads = [writes[r] for r in targets[e]]
        peak = max(loads)
        owner_load = writes[owner] + k
        if owner_load < peak or (owner_load == peak and loads.count(peak) > 1):
            flags[e] = 0
            writes[owner] = owner_load
            for r in targets[e]:
                writes[r] -= 1
    return torch.tensor(flags, dtype=torch.int32, device=copies.device)


def resolve_targets(loads, quotas, width):
    """Trim slack from underfull ranks while minimizing cross-domain net imbalance.

    Only trims from domains with negative net balance ``sum(load - quota) < 0``,
    never raising a domain's net above 0, preferring smallest positive room first.
    """
    ranks = len(loads)
    targets = [int(x) for x in quotas.tolist()]
    loads_l = [int(x) for x in loads.tolist()]
    slack = sum(targets) - sum(loads_l)
    if slack < 0:
        raise ValueError("total tokens exceed sum of per-rank token quotas")
    if slack == 0:
        return torch.tensor(targets, dtype=loads.dtype)
    for start in range(0, ranks, width):
        if slack == 0:
            break
        dom = range(start, start + width)
        net_d = sum(loads_l[r] - targets[r] for r in dom)
        if net_d < 0:
            budget = min(slack, -net_d)
            under = sorted((targets[r] - loads_l[r], r) for r in dom if targets[r] > loads_l[r])
            for room, r in under:
                if budget == 0:
                    break
                take = min(room, budget)
                targets[r] -= take
                budget -= take
                slack -= take
    assert slack == 0
    return torch.tensor(targets, dtype=loads.dtype)


def _commit_receipts(counts, rows, targets, width):
    """Reserve complete receipts that fit, then settle outstanding balances in <= R - 1 rounds.

    Under (R - 1) * max(quotas) <= sum(quotas), rolling back the donor transitive closure
    of overflowing receivers preserves the single-donor induction invariant so every sink
    is filled from one overfull donor (at most ``slots`` remote experts).
    """
    ranks, slots = counts.shape
    pending = [r for r, row in enumerate(rows) if len(row) > slots]
    deferred = set(pending)
    while pending:
        for e in rows[pending.pop()]:
            owner = e // slots
            if owner not in deferred:
                deferred.add(owner)
                pending.append(owner)

    rank = torch.arange(ranks)
    allocation = counts.new_zeros((ranks, counts.numel()))
    owned = allocation.view(ranks, ranks, slots)
    owned[rank, rank] = counts
    moves = [(e, t, n) for t, row in enumerate(rows) if t not in deferred for e, n in row.items()]
    if moves:
        e, t, n = torch.tensor(moves).T
        allocation.index_put_((e // slots, e), -n, accumulate=True)
        allocation.index_put_((t, e), n, accumulate=True)

    balance = (allocation.sum(1) - targets).tolist()
    recv_used = [0 if r in deferred else len(rows[r]) for r in range(ranks)]
    while max(balance) > 0:
        stock_sums = [int(owned[r, r].sum()) for r in range(ranks)]
        r = max((x for x in range(ranks) if balance[x] > 0),
                key=lambda x: (stock_sums[x], balance[x], -x))
        t = min((x for x in range(ranks) if balance[x] < 0),
                key=lambda x: (x // width != r // width, balance[x], x))
        need = -balance[t]
        assert stock_sums[r] >= need and recv_used[t] == 0, (
            f"quota bound (R-1)*q_max <= sum(quotas) violated: src={r} stock={stock_sums[r]} < need={need} "
            f"or recv_used[{t}]={recv_used[t]}"
        )
        stock = owned[r, r]
        sizes, labels = stock.sort(descending=True, stable=True)
        take = torch.minimum(sizes, (need - sizes.cumsum(0) + sizes).clamp_min(0))
        stock[labels] -= take
        owned[t, r, labels] += take
        recv_used[t] += int((take > 0).sum())
        balance[r] -= need
        balance[t] = 0
    return allocation


def plan_allocation(counts, width, capacity, *, quotas=None):
    """Construct a placement from validated [rank, local expert] counts."""
    loads = counts.sum(1)
    ranks = len(loads)
    if quotas is None:
        quota_vec = torch.full_like(loads, int(capacity))
    else:
        quota_vec = torch.as_tensor(quotas, dtype=loads.dtype, device=loads.device)
        if quota_vec.shape != (ranks,):
            raise ValueError(f"quotas must have shape ({ranks},), got {tuple(quota_vec.shape)}")
        if (ranks - 1) * int(quota_vec.max()) > int(quota_vec.sum()):
            raise ValueError(
                f"quotas violate (R - 1) * max(quotas) <= sum(quotas): "
                f"{ranks - 1} * {int(quota_vec.max())} > {int(quota_vec.sum())}"
            )
    targets = resolve_targets(loads, quota_vec, width)
    domains = _domain_quotas(counts, loads - targets, targets, width)
    moves = _place_domains(counts, targets.tolist(), width, domains)
    rows = _merge_receipts(counts, moves, width)
    _pack_local_exports(counts, rows, width)
    return _commit_receipts(counts, rows, targets, width)
