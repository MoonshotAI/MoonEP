"""Place fixed inter-domain quotas and settle each physical NVLink domain in a warp."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32

from .dsl_common import (
    INF,
    CAP,
    DELTA,
    LENGTH,
    COUNT,
    SORTED,
    KEPT,
    CROSS,
    FAN,
    IN,
    OUT,
    SRC,
    DST,
    LABEL,
    AMOUNT,
    NQ,
    POST_NEEDED,
    matrix,
    key_min,
    warp_key,
    warp_sum,
    warp_min,
    warp_max,
)
from .dsl_quotas import QuotaStages
from .._common import atom_add_relaxed_gpu_s32, atom_or_relaxed_gpu_b32

STOCK, LABELS, CROSSES, INBOUND, PARCELS = range(5)
(
    BAL,
    SPACE,
    RECEIPTS,
    OPEN,
    INITIAL,
    TOP,
    SECOND,
    RCAP,
    FIRST_ID,
    FIRST_N,
    SIZE,
    CHOSEN,
) = range(12)


class PlacementStages(QuotaStages):
    @cute.jit
    def rank_labels(self, a, start, end):
        lane = cute.arch.lane_idx()
        for e in cutlass.range(start * self.S + lane, end * self.S, 32):
            first = e // self.S * self.S
            v = a[STOCK, e]
            pos = Int32(0)
            for j in cutlass.range(self.S, unroll=self.slot_unroll):
                x = a[STOCK, first + j]
                pos += Int32((x > v) | ((x == v) & (first + j < e)))
            a[LABELS, first + pos] = e
        cute.arch.sync_warp()

    @cute.jit
    def pay(self, a, rw, ids, amounts, e, t, n, foreign):
        # Called by the coordinator lane. Keep one-label receipts in shared memory.
        size = rw[SIZE, t]
        if size == 0:
            rw[FIRST_ID, t] = e
            rw[FIRST_N, t] = n
            rw[SIZE, t] = 1
        elif rw[FIRST_ID, t] == e:
            rw[FIRST_N, t] = rw[FIRST_N, t] + n
        else:
            pos = Int32(-1)
            for j in cutlass.range(1, size, unroll=1):
                if ids[t, j] == e:
                    pos = j
            if pos < 0:
                ids[t, size] = e
                amounts[t, size] = n
                rw[SIZE, t] = size + 1
            else:
                amounts[t, pos] = amounts[t, pos] + n
        if foreign:
            a[INBOUND, e] = a[INBOUND, e] - n
        else:
            a[STOCK, e] = a[STOCK, e] - n
            owner = e // self.S
            rw[BAL, owner] = rw[BAL, owner] - n
        rw[BAL, t] = rw[BAL, t] + n
        rw[RECEIPTS, t] = rw[RECEIPTS, t] + 1
        rw[SPACE, t] = rw[SPACE, t] - n

    @cute.jit
    def choose_leaf(self, need, limit, active, can_relay, n, relay: cutlass.Constexpr):
        lane = cute.arch.lane_idx()
        choice = Uint32(0)
        for j in cutlass.range_constexpr((self.L + 31) // 32):
            i = lane + 32 * j
            if (active[j] != 0) & (need[j] <= n):
                code = Uint32((need[j] - 1) * self.L + i + 1)
                if cutlass.const_expr(relay):
                    if (n <= limit[j]) & ((n == need[j]) | (can_relay[j] != 0)):
                        code |= Uint32(0x80000000)
                choice = max(choice, code)
        return cute.arch.warp_redux_sync(choice, "max")

    @cute.jit
    def carry_receipt(self, rw, e, t, n, foreign):
        if cute.arch.lane_idx() == 0:
            rw[FIRST_ID, t] = e
            rw[FIRST_N, t] = n
            rw[CHOSEN, t] = Int32(foreign)
            rw[SIZE, t] = 1

    @cute.jit
    def pass_leaves(self, a, rw, need, limit, active, can_relay, start, e, n, foreign):
        lane = cute.arch.lane_idx()
        done = cutlass.Boolean(False)
        paid = cutlass.Boolean(False)
        while (n > 0) & (not done):
            code = self.choose_leaf(need, limit, active, can_relay, n, True)
            if code == 0:
                done = cutlass.Boolean(True)
            else:
                v = Int32((code & Uint32(0x7FFFFFFF)) - Uint32(1))
                i = v % self.L
                amount = v // self.L + 1
                relay = (code & Uint32(0x80000000)) != 0
                for j in cutlass.range_constexpr((self.L + 31) // 32):
                    active[j] = active[j] & Int32(lane + 32 * j != i)
                t = start + i
                self.carry_receipt(rw, e, t, n if relay else amount, foreign)
                n -= amount
                paid = not relay
                if relay:
                    e = a[LABELS, t * self.S]
                    foreign = cutlass.Boolean(False)
                    done = cutlass.Boolean(True)
        return e, n, foreign, paid

    @cute.jit
    def carry_isolated(self, a, rw, start, np):
        # Build atomic 1-to-1 chains over local labels; roll back cleanly if not settled.
        lane = cute.arch.lane_idx()
        end = start + self.L
        boundary = Int32(-1)
        label = Int32(INF)
        if np == 1:
            boundary = Int32(self.R)
            label = a[PARCELS, 0]
        else:
            for e in cutlass.range(start * self.S + lane, end * self.S, 32):
                if a[CROSSES, e] != 0:
                    label = min(label, e)
            label = warp_min(label)
            if label < INF:
                boundary = label // self.S
        N = cutlass.const_expr((self.L + 31) // 32)
        reg = cute.make_rmem_tensor(cute.make_layout((6, N), stride=(N, 1)), Int32)
        need = cute.make_rmem_tensor(cute.make_layout(N), Int32)
        limit = cute.make_rmem_tensor(cute.make_layout(N), Int32)
        leaf = cute.make_rmem_tensor(cute.make_layout(N), Int32)
        held = cute.make_rmem_tensor(cute.make_layout(N), Int32)
        can_relay = cute.make_rmem_tensor(cute.make_layout(N), Int32)
        nd = Int32(0)
        maxcap = Int32(0)
        for j in cutlass.range_constexpr(N):
            i = lane + j * 32
            r = start + min(i, self.L - 1)
            member = i < self.L
            d = rw[INITIAL, r]
            top = rw[TOP, r]
            cap = rw[RCAP, r]
            has_cross = rw[OPEN, r] != 0
            donor = member & (r != boundary) & (d > 0)
            is_neg = member & (r != boundary) & (d < 0)
            reg[0, j] = Int32(donor)
            reg[1, j] = cap
            reg[2, j] = d
            reg[3, j] = top
            reg[4, j] = rw[SECOND, r]  # total remaining stock on r
            leaf[j] = Int32(is_neg & (not has_cross))
            held[j] = Int32(is_neg & has_cross)
            can_relay[j] = Int32(not has_cross)
            need[j] = abs(d) if d < 0 else Int32(0)
            limit[j] = min(cap, top + need[j])
            nd += Int32(donor)
            pos = Int32(0)
            if donor:
                for t in cutlass.range(start, end, unroll=1):
                    v = rw[INITIAL, t]
                    if (t != boundary) & (v > 0):
                        cost = rw[TOP, t] - v
                        pos += Int32(
                            (cost < top - d) | ((cost == top - d) & ((v > d) | ((v == d) & (t < r))))
                        )
            reg[5, j] = pos * self.L + i
            if member:
                maxcap = max(maxcap, cap)
        nd = warp_sum(nd)
        maxcap = warp_max(maxcap)
        e = Int32(0)
        n = Int32(0)
        foreign = cutlass.Boolean(False)
        good = cutlass.Boolean(True)
        paid = cutlass.Boolean(False)
        multi_ship = Int32(0)
        if boundary >= 0:
            e = label
            foreign = boundary == self.R
            if foreign:
                n = a[INBOUND, e]
            else:
                n = rw[INITIAL, boundary]
            if n > (a[INBOUND, e] if foreign else a[STOCK, e]):
                good = cutlass.Boolean(False)
            n = max(n, 0)
            if good & (n > 0):
                whole = Int32(0)
                for j in cutlass.range_constexpr(N):
                    whole |= leaf[j] & Int32(need[j] == n)
                if (warp_max(whole) != 0) | (n > maxcap):
                    e, n, foreign, paid = self.pass_leaves(
                        a, rw, need, limit, leaf, can_relay, start, e, n, foreign
                    )
        while good & (nd > 0):
            multicast = paid & (a[CROSSES, e] == 0)
            best = Int32(INF)
            for j in cutlass.range_constexpr(N):
                if (
                    (reg[0, j] != 0)
                    & (n <= reg[1, j])
                    & (reg[2, j] + n <= (reg[3, j] if multicast else reg[4, j]))
                ):
                    best = min(best, reg[5, j])
            best = warp_min(best)
            if best == INF:
                good = cutlass.Boolean(False)
            else:
                i = best % self.L
                r = start + i
                for j in cutlass.range_constexpr(N):
                    reg[0, j] = reg[0, j] & Int32(lane + 32 * j != i)
                if n > 0:
                    self.carry_receipt(rw, e, r, n, foreign)
                out = rw[INITIAL, r] + n
                peel_idx = Int32(1)
                while (out > rw[TOP, r]) & good:
                    multi_ship = Int32(1)
                    if peel_idx >= self.S:
                        good = cutlass.Boolean(False)
                    else:
                        peel_e = a[LABELS, r * self.S + peel_idx]
                        budget = min(a[STOCK, peel_e], out)
                        peel_idx += 1
                        if budget <= 0:
                            good = cutlass.Boolean(False)
                        else:
                            chain_sum = Int32(0)
                            prev = Int32(-1)
                            rem_left = budget
                            peeling = cutlass.Boolean(True)
                            while (out - chain_sum > rw[TOP, r]) & (rem_left > 0) & peeling:
                                choice = Uint32(0)
                                for j in cutlass.range_constexpr(N):
                                    li = lane + 32 * j
                                    if (
                                        (leaf[j] != 0)
                                        & (need[j] <= rem_left)
                                        & (chain_sum <= reg[3, j])
                                        & (chain_sum + need[j] <= reg[1, j])
                                    ):
                                        choice = max(choice, Uint32((need[j] - 1) * self.L + li + 1))
                                code = cute.arch.warp_redux_sync(choice, "max")
                                if code != 0:
                                    v = Int32(code - Uint32(1))
                                    sel = v % self.L
                                    amt = v // self.L + 1
                                    for j in cutlass.range_constexpr(N):
                                        leaf[j] = leaf[j] & Int32(lane + 32 * j != sel)
                                    t_rank = start + sel
                                    if prev >= 0:
                                        self.carry_receipt(rw, a[LABELS, t_rank * self.S], prev, chain_sum, False)
                                    prev = t_rank
                                    chain_sum += amt
                                    rem_left -= amt
                                else:
                                    if prev >= 0:
                                        self.carry_receipt(rw, peel_e, prev, chain_sum, False)
                                        out -= chain_sum
                                        chain_sum = Int32(0)
                                        prev = Int32(-1)
                                    code2 = self.choose_leaf(need, limit, leaf, can_relay, rem_left, False)
                                    if code2 == 0:
                                        peeling = cutlass.Boolean(False)
                                    else:
                                        v2 = Int32(code2 - Uint32(1))
                                        sel2 = v2 % self.L
                                        amt2 = v2 // self.L + 1
                                        for j in cutlass.range_constexpr(N):
                                            leaf[j] = leaf[j] & Int32(lane + 32 * j != sel2)
                                        self.carry_receipt(rw, peel_e, start + sel2, amt2, False)
                                        rem_left -= amt2
                                        out -= amt2
                            if prev >= 0:
                                self.carry_receipt(rw, peel_e, prev, chain_sum, False)
                                out -= chain_sum
                            if rem_left == budget:
                                good = cutlass.Boolean(False)
                if good:
                    e, n, foreign, paid = self.pass_leaves(
                        a, rw, need, limit, leaf, can_relay, start, a[LABELS, r * self.S], out, cutlass.Boolean(False)
                    )
            nd -= 1
        if good:
            for j in cutlass.range_constexpr(N):
                t = start + lane + 32 * j
                if (t == boundary) & (t < end) & (need[j] > 0):
                    leaf[j] = Int32(1)
                if held[j] != 0:
                    leaf[j] = Int32(1)
            progress = cutlass.Boolean(True)
            while (n > 0) & progress:
                prev_n = n
                e, n, foreign, paid = self.pass_leaves(
                    a, rw, need, limit, leaf, can_relay, start, e, n, foreign
                )
                progress = n < prev_n
        settled = cutlass.Boolean(False)
        if good:
            total = Int32(0)
            for j in cutlass.range_constexpr(N):
                if leaf[j] != 0:
                    total += need[j]
            if warp_sum(total) == n:
                settled = (np == 0) | ((np == 1) & (boundary == self.R))
                if settled:
                    for j in cutlass.range_constexpr(N):
                        t = start + lane + 32 * j
                        if leaf[j] != 0:
                            rw[FIRST_ID, t] = e
                            rw[FIRST_N, t] = need[j]
                            rw[CHOSEN, t] = Int32(foreign)
                            rw[SIZE, t] = 1
        cute.arch.sync_warp()
        if not settled:
            for t in cutlass.range(start + lane, end, 32):
                rw[SIZE, t] = 0
            cute.arch.sync_warp()
        return settled, multi_ship

    @cute.jit
    def place(self, sp, rd, ed, bd, qb, ctrl, ids, amounts, d):
        lane = cute.arch.lane_idx()
        start = d * self.L
        end = start + self.L
        nq = ctrl[NQ]
        a = matrix(sp, 0, 5, self.E)
        rw = matrix(sp, 5 * self.E, 12, self.R)
        for e in cutlass.range(start * self.S + lane, end * self.S, 32):
            a[STOCK, e] = ed[COUNT, e]
            a[LABELS, e] = ed[SORTED, e]
            a[CROSSES, e] = 0
        for r in cutlass.range(start + lane, end, 32):
            rw[SIZE, r] = 0
            rw[RECEIPTS, r] = 0
            rw[OPEN, r] = 0
            rw[RCAP, r] = rd[CAP, r]
            rw[SPACE, r] = rd[CAP, r]
            rw[BAL, r] = rd[DELTA, r]
            rw[INITIAL, r] = 0
            rw[TOP, r] = 0
        for i in cutlass.range(lane, nq, 32):
            e = qb[LABEL, i]
            a[INBOUND, e] = 0
            a[CROSSES, e] = 0
        cute.arch.sync_warp()
        np = Int32(0)
        if lane == 0:
            for i in cutlass.range(nq, unroll=1):
                src = qb[SRC, i]
                dst = qb[DST, i]
                e = qb[LABEL, i]
                n = qb[AMOUNT, i]
                if src == d:
                    a[STOCK, e] = a[STOCK, e] - n
                    rw[BAL, e // self.S] = rw[BAL, e // self.S] - n
                if dst == d:
                    if a[INBOUND, e] == 0:
                        a[PARCELS, np] = e
                        np += 1
                    a[INBOUND, e] = a[INBOUND, e] + n
                a[CROSSES, e] = 1
        np = cute.arch.shuffle_sync(np, 0)
        cute.arch.sync_warp()
        if bd[OUT, d] > self.L // 2:
            self.rank_labels(a, start, end)
        else:
            for i in cutlass.range(nq, unroll=1):
                if qb[SRC, i] == d:
                    owner = qb[LABEL, i] // self.S
                    self.rank_labels(a, owner, owner + 1)
        for r in cutlass.range(start + lane, end, 32):
            rw[INITIAL, r] = rw[BAL, r]
            rw[TOP, r] = a[STOCK, a[LABELS, r * self.S]]
            total_s = Int32(0)
            opened = Int32(0)
            for j in cutlass.range(self.S, unroll=self.slot_unroll):
                e = r * self.S + j
                total_s += a[STOCK, e]
                if a[CROSSES, e] != 0:
                    opened += 1
            rw[SECOND, r] = total_s
            rw[OPEN, r] = opened
        cute.arch.sync_warp()
        settled = cutlass.Boolean(False)
        multi_ship = Int32(0)
        if np <= 1:
            settled, multi_ship = self.carry_isolated(a, rw, start, np)
        if not settled:
            self.settle(a, rw, ids, amounts, start, np)
        cute.arch.sync_warp()
        need_post = multi_ship
        for r in cutlass.range(start + lane, end, 32):
            n = rw[SIZE, r]
            rd[LENGTH, r] = n
            need_post |= Int32((n > 1) | ((not settled) & (rw[OPEN, r] >= 2)))
            if n > 0:
                ids[r, 0] = rw[FIRST_ID, r]
                amounts[r, 0] = rw[FIRST_N, r]
        if (warp_max(need_post) == 0) & (not settled):
            for r in cutlass.range(start + lane, end, 32):
                shipped = Int32(0)
                for slot in cutlass.range(self.S, unroll=self.slot_unroll):
                    e = r * self.S + slot
                    shipped += Int32(a[STOCK, e] < ed[COUNT, e])
                need_post |= Int32(shipped >= 2)
        if (warp_max(need_post) != 0) & (lane == 0):
            atom_or_relaxed_gpu_b32((ctrl.iterator + POST_NEEDED).toint().ir_value(), Int32(1))
        cute.arch.sync_warp()

    @cute.jit
    def publish_receipts(self, rd, ed, ids, amounts, d):
        lane = cute.arch.lane_idx()
        start = d * self.L
        for r in cutlass.range(start + lane, start + self.L, 32):
            size = rd[LENGTH, r]
            for j in cutlass.range(size, unroll=1):
                e, amt = ids[r, j], amounts[r, j]
                atom_add_relaxed_gpu_s32((ed.iterator + KEPT * self.E + e).toint().ir_value(), -amt)
                atom_add_relaxed_gpu_s32((ed.iterator + FAN * self.E + e).toint().ir_value(), Int32(1))
                if e // self.S // self.L != r // self.L:
                    atom_or_relaxed_gpu_b32((ed.iterator + CROSS * self.E + e).toint().ir_value(), Int32(1))

    @cute.jit
    def settle_single_labels(self, a, rw, ids, amounts, start):
        # Equivalent register-resident fast path for single-label settle steps.
        lane = cute.arch.lane_idx()
        tiles = cutlass.const_expr((self.L + 31) // 32)
        stride = cutlass.const_expr(self.slot_mask + 1)
        balances = cute.make_rmem_tensor(tiles, Int32)
        receipts = cute.make_rmem_tensor(tiles, Int32)
        opened = cute.make_rmem_tensor(tiles, Int32)
        largest = cute.make_rmem_tensor(tiles, Int32)
        largest_open = cute.make_rmem_tensor(tiles, Int32)
        for j in cutlass.range_constexpr(tiles):
            i = 32 * j + lane
            r = start + min(i, self.L - 1)
            balances[j] = rw[BAL, r] if i < self.L else Int32(0)
            receipts[j], opened[j] = rw[RECEIPTS, r], rw[OPEN, r]
            top, used = Int32(-1), Int32(-1)
            for slot in cutlass.range(self.S, unroll=self.slot_unroll):
                e = r * self.S + slot
                key = a[STOCK, e] * stride + self.slot_mask - slot
                top = max(top, key)
                if a[CROSSES, e] != 0:
                    used = max(used, key)
            largest[j], largest_open[j] = top, used

        done = cutlass.Boolean(False)
        changed = cutlass.Boolean(False)
        active = cutlass.Boolean(True)
        while active:
            sink = (Int32(INF),) * 3
            for j in cutlass.range_constexpr(tiles):
                if balances[j] < 0:
                    sink = key_min((-2 * receipts[j] + Int32(opened[j] == 0), balances[j], 32 * j + lane), sink)
            sink = warp_key(sink)
            t = sink[2]
            if t == INF:
                done = cutlass.Boolean(True)
                active = cutlass.Boolean(False)
            else:
                need = -sink[1]
                donor = (Int32(INF),) * 3
                chosen = Int32(0)
                for j in cutlass.range_constexpr(tiles):
                    if (balances[j] > 0) & (largest[j] // stride >= need):
                        fresh = largest_open[j] < need * stride
                        after = balances[j] - need
                        priority = 2 * (opened[j] + Int32(fresh)) + Int32((after < 0) & (receipts[j] > 0))
                        i = 32 * j + lane
                        donor = key_min((priority, abs(after), i), donor)
                        if donor[2] == i:
                            chosen = largest[j] if fresh else largest_open[j]
                winner = warp_key(donor)[2]
                if winner == INF:
                    active = cutlass.Boolean(False)
                else:
                    changed = cutlass.Boolean(True)
                    chosen = cute.arch.shuffle_sync(chosen, winner % 32)
                    r = start + winner
                    e = r * self.S + self.slot_mask - (chosen & self.slot_mask)
                    cute.arch.sync_warp()
                    if lane == 0:
                        self.pay(a, rw, ids, amounts, e, start + t, need, False)
                        if a[CROSSES, e] == 0:
                            a[CROSSES, e] = 1
                            rw[OPEN, r] += 1
                    cute.arch.sync_warp()
                    top, used = Int32(-1), Int32(-1)
                    for slot in cutlass.range(lane, self.S, 32):
                        x = r * self.S + slot
                        key = a[STOCK, x] * stride + self.slot_mask - slot
                        top = max(top, key)
                        if a[CROSSES, x] != 0:
                            used = max(used, key)
                    top, used = warp_max(top), warp_max(used)
                    for j in cutlass.range_constexpr(tiles):
                        i = 32 * j + lane
                        if i == winner:
                            balances[j] -= need
                            opened[j] = rw[OPEN, r]
                            largest[j], largest_open[j] = top, used
                        if i == t:
                            balances[j] = 0
                            receipts[j] += 1
        if (not done) & changed:
            self.rank_labels(a, start, start + self.L)
        return done

    @cute.jit
    def settle(self, a, rw, ids, amounts, start, np):
        lane = cute.arch.lane_idx()
        end = start + self.L
        for _ in cutlass.range(np, unroll=1):
            best = (Int32(INF), Int32(INF))
            for i in cutlass.range(lane, np, 32):
                best = key_min((-a[INBOUND, a[PARCELS, i]], i), best)
            i = warp_key(best)[1]
            e = a[PARCELS, i]
            while a[INBOUND, e] > 0:
                n = a[INBOUND, e]
                key = (Int32(INF),) * 6
                for r in cutlass.range(start + lane, end, 32):
                    rest = rw[BAL, r] + n
                    top = a[STOCK, a[LABELS, r * self.S]] if rw[OPEN, r] == 0 else Int32(0)
                    fit = (rw[SPACE, r] >= n) & (rest <= top)
                    if fit | (rw[BAL, r] < 0):
                        key = key_min(
                            (
                                Int32(not fit),
                                rw[RECEIPTS, r],
                                Int32(fit & (rest != 0)),
                                Int32(fit & (rw[BAL, r] >= 0)),
                                abs(rest) if fit else rw[BAL, r],
                                r,
                            ),
                            key,
                        )
                win = warp_key(key)
                t = win[5]
                if win[0] != 0:
                    n = min(n, -rw[BAL, t])
                cute.arch.sync_warp()
                if lane == 0:
                    self.pay(a, rw, ids, amounts, e, t, n, True)
                cute.arch.sync_warp()
        active = cutlass.Boolean(True)
        if active & cutlass.const_expr(self.L <= 128 and self.R * self.capacity <= INF // (self.slot_mask + 1)):
            active = not self.settle_single_labels(a, rw, ids, amounts, start)
        while active:
            sink = (Int32(INF),) * 4
            for t in cutlass.range(start + lane, end, 32):
                if rw[BAL, t] < 0:
                    sink = key_min((-rw[RECEIPTS, t], Int32(rw[OPEN, t] == 0), rw[BAL, t], t), sink)
            t = warp_key(sink)[3]
            if t == INF:
                active = cutlass.Boolean(False)
            else:
                need = -rw[BAL, t]
                donor = (Int32(INF),) * 6
                for r in cutlass.range(start + lane, end, 32):
                    if rw[BAL, r] > 0:
                        total = Int32(0)
                        size = Int32(0)
                        opened = Int32(0)
                        for j in cutlass.range(self.S, unroll=self.slot_unroll):
                            e = a[LABELS, r * self.S + j]
                            v = a[STOCK, e]
                            if (total < need) & (v > 0):
                                total += v
                                size += 1
                                opened += Int32(a[CROSSES, e] == 0)
                        first = a[LABELS, r * self.S]
                        if (size == 1) & (opened != 0) & (rw[OPEN, r] != 0):
                            for k in cutlass.range(self.S, unroll=self.slot_unroll):
                                e = a[LABELS, r * self.S + (self.S - 1 - k)]
                                if (a[STOCK, e] >= min(need, total)) & (a[CROSSES, e] != 0):
                                    first = e
                                    opened = Int32(0)
                        rw[CHOSEN, r] = first
                        take = min(need, total)
                        after = rw[BAL, r] - take
                        donor = key_min(
                            (
                                Int32(take < need),
                                size,
                                rw[OPEN, r] + opened,
                                Int32((after < 0) & (rw[RECEIPTS, r] > 0)),
                                abs(after),
                                r,
                            ),
                            donor,
                        )
                win = warp_key(donor)
                r = win[5]
                cute.arch.sync_warp()
                if lane == 0:
                    left = need
                    for j in cutlass.range(win[1], unroll=1):
                        e = rw[CHOSEN, r] if j == 0 else a[LABELS, r * self.S + j]
                        n = min(left, a[STOCK, e])
                        self.pay(a, rw, ids, amounts, e, t, n, False)
                        if a[CROSSES, e] == 0:
                            a[CROSSES, e] = 1
                            rw[OPEN, r] = rw[OPEN, r] + 1
                        left -= n
                cute.arch.sync_warp()
                self.rank_labels(a, r, r + 1)
