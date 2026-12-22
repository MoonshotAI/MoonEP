"""Consolidate receipts, enforce copy capacity and construct sorted copy tables."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32

from cutlass.cute.experimental import iket

from .dsl_common import (
    INF,
    PLAN_SMEM_WORDS,
    CAP,
    LENGTH,
    COUNT,
    KEPT,
    ROOM,
    SORTED,
    CROSS,
    FAN,
    OVERFLOW,
    POST_NEEDED,
    matrix,
    index_of,
    remove_receipt,
    append_receipt,
    warp_max,
    warp_key,
    key_min,
)
from .dsl_place import PlacementStages
from .exchange import flush_rail_contexts
from .._common import atom_or_relaxed_gpu_b32, ctz_b32, device_trap, grid_sync


class ReceiptStages(PlacementStages):
    def __init__(self, *shape, gin_teams=0, smem_budget_words=PLAN_SMEM_WORDS, **kwargs):
        super().__init__(*shape, **kwargs)
        self.gin_teams = 0 if gin_teams is None else gin_teams
        max_gin_teams = min(self.W - 1, self.D - 1)
        if not 0 <= self.gin_teams <= max_gin_teams:
            raise ValueError(
                f"gin_teams ({gin_teams}) must be in [0, {max_gin_teams}] "
                f"(warps per CTA={self.W}, domains={self.D})"
            )
        ceil_d = (self.D + self.ctas - 1) // self.ctas
        self.dpb = min(
            ceil_d,
            max(1, smem_budget_words // self.domain_words),
            self.W - self.gin_teams,
        )
        self.smem_words = max(self.smem_words, self.dpb * self.domain_words)

    @cute.jit
    def merge(self, sp, rd, ed, ids, amounts, start):
        # A pivot never leaves its physical domain. Only purely local fan counts affect later decisions.
        end = start + self.L
        order = cute.make_tensor(sp, cute.make_layout(self.R))
        saved = cute.make_tensor(sp + self.R, cute.make_layout(self.E))
        piv = cute.make_tensor(sp + self.R + self.E, cute.make_layout(self.S))
        for i in cutlass.range(self.L, unroll=1):
            r = order[i]
            size = rd[LENGTH, r]
            if size > 1:
                num = min(size, self.S)
                for j in cutlass.range(size, unroll=1):
                    e = ids[r, j]
                    n = amounts[r, j]
                    order_key = Int32((ed[CROSS, e] == 0) & (ed[FAN, e] > 1))
                    pos = Int32(0)
                    pivot_pos = j
                    if size > self.S:
                        pivot_pos = Int32(0)
                    for k in cutlass.range(size, unroll=1):
                        z = ids[r, k]
                        v = amounts[r, k]
                        kkey = Int32((ed[CROSS, z] == 0) & (ed[FAN, z] > 1))
                        pos += Int32(
                            (kkey < order_key) | ((kkey == order_key) & ((v < n) | ((v == n) & (k < j))))
                        )
                        if size > self.S:
                            pivot_pos += Int32((v > n) | ((v == n) & (k < j)))
                    saved[pos] = e
                    if pivot_pos < num:
                        piv[pivot_pos] = e
                for j in cutlass.range(size, unroll=1):
                    if rd[LENGTH, r] > 1:
                        e = saved[j]
                        owner = e // self.S
                        idx = index_of(ids, r, rd[LENGTH, r], e)
                        n = amounts[r, idx]
                        best = (Int32(INF),) * 5
                        for k in cutlass.range(num, unroll=1):
                            p = piv[k]
                            s = p // self.S
                            local_p = max(start * self.S, min(end * self.S - 1, p))
                            if (
                                (s >= start)
                                & (s < end)
                                & (p != e)
                                & (ed[KEPT, local_p] >= n)
                                & (index_of(ids, r, rd[LENGTH, r], p) >= 0)
                            ):
                                fresh = (s != owner) & (index_of(ids, s, rd[LENGTH, s], e) < 0)
                                ok = ((not fresh) | (rd[LENGTH, s] < self.S)) & (
                                    rd[LENGTH, s] + Int32(fresh) < rd[LENGTH, r]
                                )
                                ok = ok & (
                                    not (
                                        fresh & (ed[CROSS, e] == 0) & (ed[FAN, e] > 1) & (rd[LENGTH, r] <= 2)
                                    )
                                )
                                if ok:
                                    best = key_min((Int32(fresh), rd[LENGTH, s], -ed[KEPT, p], s, p), best)
                        if best[0] != INF:
                            s = best[3]
                            p = best[4]
                            remove_receipt(rd, ids, amounts, r, idx)
                            k = index_of(ids, r, rd[LENGTH, r], p)
                            amounts[r, k] = amounts[r, k] + n
                            ed[KEPT, p] = ed[KEPT, p] - n
                            if ed[CROSS, e] == 0:
                                ed[FAN, e] = ed[FAN, e] + best[0] - 1
                            if s == owner:
                                ed[KEPT, e] = ed[KEPT, e] + n
                            else:
                                append_receipt(rd, ids, amounts, s, e, n)

    @cute.jit
    def pack(self, sp, rd, ed, ids, amounts, owner, start):
        lane = cute.arch.lane_idx()
        end = start + self.L
        tmp = matrix(sp, 0, 2, self.R)
        bins = matrix(sp, 2 * self.R, 2, self.S)
        total = Int32(0)
        for t in cutlass.range(start + lane, end, 32):
            size = rd[LENGTH, t]
            kept = Int32(0)
            amt = Int32(0)
            for j in cutlass.range(size, unroll=1):
                e = ids[t, j]
                n = amounts[t, j]
                if (e // self.S == owner) & (ed[CROSS, e] == 0):
                    amt += n
                else:
                    if j != kept:
                        ids[t, kept] = e
                        amounts[t, kept] = n
                    kept += 1
            tmp[0, t] = size
            tmp[1, t] = amt
            rd[LENGTH, t] = kept
            total += amt
        total = cute.arch.warp_redux_sync(total, "add")
        num = Int32(0)
        if lane == 0:
            remaining = total
            for j in cutlass.range(self.S, unroll=self.slot_unroll):
                e = ed[SORTED, owner * self.S + j]
                if (remaining > 0) & (ed[CROSS, e] == 0):
                    bins[0, num] = e
                    bins[1, num] = ed[COUNT, e]
                    remaining -= ed[COUNT, e]
                    num += 1
        num = cute.arch.shuffle_sync(num, 0)
        for tile in cutlass.range_constexpr((self.S + 31) // 32):
            slot = 32 * tile + lane
            if slot < self.S:
                e = owner * self.S + slot
                if ed[CROSS, e] == 0:
                    ed[KEPT, e] = ed[COUNT, e]
        cute.arch.sync_warp()
        while total > 0:
            key = (Int32(INF),) * 3
            for t in cutlass.range(start + lane, end, 32):
                if tmp[1, t] > 0:
                    key = key_min((-tmp[0, t], -tmp[1, t], t), key)
            win = warp_key(key)
            t = win[2]
            left = -win[1]
            total -= left
            cute.arch.sync_warp()
            if lane == 0:
                tmp[1, t] = 0
            while left > 0:
                key = (Int32(INF),) * 3
                for tile in cutlass.range_constexpr((self.S + 31) // 32):
                    slot = 32 * tile + lane
                    if slot < num:
                        room = bins[1, slot]
                        candidate = (Int32(room < left), -room if room < left else room, slot)
                        key = key_min(key, candidate) if cutlass.const_expr(tile > 0) else candidate
                j = warp_key(key)[2]
                room = bins[1, j]
                n = min(room, left)
                cute.arch.sync_warp()
                if lane == 0:
                    pos = rd[LENGTH, t]
                    ids[t, pos] = bins[0, j]
                    amounts[t, pos] = n
                    rd[LENGTH, t] = pos + 1
                    bins[1, j] = room - n
                left -= n
                cute.arch.sync_warp()
        for tile in cutlass.range_constexpr((self.S + 31) // 32):
            slot = 32 * tile + lane
            if slot < num:
                ed[KEPT, bins[0, slot]] = bins[1, slot]
        cute.arch.sync_warp()

    @cute.jit
    def _merge_domain_warp(self, sp, rd, ed, ids, amounts, start, end):
        lane = cute.arch.lane_idx()
        possible = Int32(0)
        for r in cutlass.range(start + lane, end, 32):
            size = rd[LENGTH, r]
            if size > 1:
                for i in cutlass.range(size, unroll=1):
                    e = ids[r, i]
                    n = amounts[r, i]
                    for j in cutlass.range(size, unroll=1):
                        p = ids[r, j]
                        s = p // self.S
                        local_p = max(start * self.S, min(end * self.S - 1, p))
                        if (p != e) & (s >= start) & (s < end) & (ed[KEPT, local_p] >= n):
                            fresh = (s != e // self.S) & (index_of(ids, s, rd[LENGTH, s], e) < 0)
                            allowed = ((not fresh) | (rd[LENGTH, s] < self.S)) & (
                                rd[LENGTH, s] + Int32(fresh) < size
                            )
                            possible |= Int32(
                                allowed
                                & (not (fresh & (ed[CROSS, e] == 0) & (ed[FAN, e] > 1) & (size <= 2)))
                            )
        if warp_max(possible) != 0:
            order = cute.make_tensor(sp, cute.make_layout(self.R))
            for r in cutlass.range(start + lane, end, 32):
                lr = rd[LENGTH, r]
                pos = Int32(0)
                for j in cutlass.range(start, end, unroll=1):
                    lj = rd[LENGTH, j]
                    pos += Int32((lj > lr) | ((lj == lr) & (j < r)))
                order[pos] = r
            cute.arch.sync_warp()
            if lane == 0:
                self.merge(sp, rd, ed, ids, amounts, start)
            cute.arch.sync_warp()

    @cute.jit
    def _rank_needs_pack(self, rd, ed, ids, r, start, end):
        lane = cute.arch.lane_idx()
        used, total, has_fan_gt1 = Int32(0), Int32(0), Int32(0)
        for tile in cutlass.range_constexpr((self.S + 31) // 32):
            slot = tile * 32 + lane
            e = r * self.S + min(slot, self.S - 1)
            shipped = ed[COUNT, e] - ed[KEPT, e] if (slot < self.S) & (ed[CROSS, e] == 0) else Int32(0)
            used += cute.arch.warp_redux_sync(Int32(shipped > 0), "add")
            total += cute.arch.warp_redux_sync(shipped, "add")
            has_fan_gt1 |= warp_max(Int32((shipped > 0) & (ed[FAN, e] > 1)))
        if used >= 2:
            eligible = Int32(0)
            for tile in cutlass.range_constexpr((self.S + 31) // 32):
                slot = tile * 32 + lane
                x = ed[SORTED, r * self.S + min(slot, self.S - 1)]
                ok = (slot < self.S) & (ed[CROSS, x] == 0)
                bits = Uint32(cute.arch.vote_ballot_sync(ok))
                pos = eligible + Int32(cute.arch.popc(bits & ((Uint32(1) << Uint32(lane)) - Uint32(1))))
                v = ed[COUNT, x] if ok & (pos < used - 1) else Int32(0)
                total -= cute.arch.warp_redux_sync(v, "add")
                eligible += Int32(cute.arch.popc(bits))
        need_pack = (used >= 2) & (total <= 0)
        if need_pack & (has_fan_gt1 == 0):
            has_multi_rx = Int32(0)
            for t in cutlass.range(start + lane, end, 32):
                sz = rd[LENGTH, t]
                if sz > 1:
                    for j in cutlass.range(sz, unroll=1):
                        ej = ids[t, j]
                        if (ej // self.S == r) & (ed[CROSS, ej] == 0):
                            has_multi_rx = Int32(1)
            need_pack = warp_max(has_multi_rx) != 0
        return Int32(need_pack)

    @cute.jit
    def _pack_pending_warp(self, sp, rd, ed, ids, amounts, ctrl, pending, start, end):
        lane = cute.arch.lane_idx()
        for base in cutlass.range(start, end, 32, unroll=1):
            r = base + lane
            bits = Uint32(cute.arch.vote_ballot_sync((r < end) & (pending[min(r, end - 1)] != 0)))
            while bits != 0:
                self.pack(sp, rd, ed, ids, amounts, base + ctz_b32(bits), start)
                bits &= bits - Uint32(1)
        over = Int32(0)
        for r in cutlass.range(start + lane, end, 32):
            over |= Int32(rd[LENGTH, r] > self.S)
        if (warp_max(over) != 0) & (lane == 0):
            atom_or_relaxed_gpu_b32((ctrl.iterator + OVERFLOW).toint().ir_value(), Int32(1))

    @cute.jit
    def merge_pack(self, sp, rd, ed, ids, amounts, ctrl, d):
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        start = d * self.L
        end = start + self.L
        if warp == 0:
            self._merge_domain_warp(sp, rd, ed, ids, amounts, start, end)
        cute.arch.sync_threads()
        pending = cute.make_tensor(sp + 2 * self.R + 2 * self.S, cute.make_layout(self.R))
        for r in cutlass.range(start + warp, end, self.W):
            need_pack = self._rank_needs_pack(rd, ed, ids, r, start, end)
            if lane == 0:
                pending[r] = need_pack
        cute.arch.sync_threads()
        if warp == 0:
            self._pack_pending_warp(sp, rd, ed, ids, amounts, ctrl, pending, start, end)
        cute.arch.sync_threads()

    @cute.jit
    def merge_pack_warp(self, sp, rd, ed, ids, amounts, ctrl, d):
        lane = cute.arch.lane_idx()
        start = d * self.L
        end = start + self.L
        self._merge_domain_warp(sp, rd, ed, ids, amounts, start, end)
        pending = cute.make_tensor(sp + 2 * self.R + 2 * self.S, cute.make_layout(self.R))
        for r in cutlass.range(start, end, unroll=1):
            need_pack = self._rank_needs_pack(rd, ed, ids, r, start, end)
            if lane == 0:
                pending[r] = need_pack
        cute.arch.sync_warp()
        self._pack_pending_warp(sp, rd, ed, ids, amounts, ctrl, pending, start, end)
        cute.arch.sync_warp()

    @cute.jit
    def finish_single_domain(self, sp, state):
        """Single-domain (D=1) fast path: run all placement stages on CTA 0 without grid_sync."""
        rd, ed, bd, q, ids, amounts, ctrl = state
        tid = cute.arch.thread_idx()[0]
        if cute.arch.warp_idx() == self.W - 1:
            if bd[ROOM, 0] != 0:
                self.place(sp, rd, ed, bd, q, ctrl, ids, amounts, Int32(0))
                self.publish_receipts(rd, ed, ids, amounts, Int32(0))
        cute.arch.sync_threads()
        if ctrl[POST_NEEDED] != 0:
            self.merge_pack(sp, rd, ed, ids, amounts, ctrl, Int32(0))
            if ctrl[OVERFLOW] != 0:
                if tid == 0:
                    self.commit(sp, rd, ed, ids, amounts)
                cute.arch.sync_threads()

    @cute.jit
    def finish_placement(self, sp, bar, state, rail_comm=None):
        """Resolve domain quotas and materialize the final allocations and copy slots."""
        rd, ed, bd, q, ids, amounts, ctrl = state
        bid, tid = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
        dpb = cutlass.const_expr(self.dpb)
        if cutlass.const_expr(self.D == 1):
            if bid == 0:
                self.finish_single_domain(sp, state)
            grid_sync(bar, Int32(self.ctas), tid)
        else:
            warp = cute.arch.warp_idx()
            if cutlass.const_expr(rail_comm is not None and self.gin_teams > 0):
                if bid == 0:
                    # Warps [0, gin_teams) issued the rail GIN puts; overlap their
                    # acquire flush with the placement warps [W - dpb, W).
                    flush_rail_contexts(rail_comm, self.gin_teams)
            if warp >= self.W - dpb:
                slot = warp - (self.W - dpb)
                slot_sp = sp + slot * self.domain_words
                phase = iket.range_start("plan.place")
                for d in cutlass.range(bid * dpb + slot, self.D, self.ctas * dpb):
                    if bd[ROOM, d] != 0:
                        self.place(slot_sp, rd, ed, bd, q, ctrl, ids, amounts, d)
                        self.publish_receipts(rd, ed, ids, amounts, d)
                iket.range_end(phase)
            grid_sync(bar, Int32(self.ctas), tid)
            if ctrl[POST_NEEDED] != 0:
                phase = iket.range_start("plan.merge")
                if cutlass.const_expr(dpb == 1):
                    for d in cutlass.range(bid, self.D, self.ctas):
                        self.merge_pack(sp, rd, ed, ids, amounts, ctrl, d)
                else:
                    if warp < dpb:
                        slot_sp = sp + warp * self.domain_words
                        for d in cutlass.range(bid * dpb + warp, self.D, self.ctas * dpb):
                            self.merge_pack_warp(slot_sp, rd, ed, ids, amounts, ctrl, d)
                iket.range_end(phase)
                grid_sync(bar, Int32(self.ctas), tid)
                if ctrl[OVERFLOW] != 0:
                    if (bid == 0) & (tid == 0):
                        self.commit(sp, rd, ed, ids, amounts)
                    grid_sync(bar, Int32(self.ctas), tid)

    @cute.jit
    def commit(self, sp, rd, ed, ids, amounts):
        # This exceptional path runs when packing still exceeded a receiver's slot budget.
        # Under (R - 1) * max(quotas) <= sum(quotas), rolling back the donor transitive
        # closure of overflowing receivers leaves every remaining sink fillable from a
        # single overfull donor (at most S remote experts) in at most R - 1 rounds.
        tmp = matrix(sp, 0, 2, self.R)
        for r in cutlass.range(self.R, unroll=1):
            tmp[0, r] = Int32(rd[LENGTH, r] > self.S)
        changed = cutlass.Boolean(True)
        while changed:
            changed = cutlass.Boolean(False)
            for t in cutlass.range(self.R, unroll=1):
                if tmp[0, t] != 0:
                    for j in cutlass.range(rd[LENGTH, t], unroll=1):
                        r = ids[t, j] // self.S
                        if tmp[0, r] == 0:
                            tmp[0, r] = 1
                            changed = cutlass.Boolean(True)
        for t in cutlass.range(self.R, unroll=1):
            if tmp[0, t] != 0:
                for j in cutlass.range(rd[LENGTH, t], unroll=1):
                    e = ids[t, j]
                    ed[KEPT, e] = ed[KEPT, e] + amounts[t, j]
                rd[LENGTH, t] = 0
        for r in cutlass.range(self.R, unroll=1):
            n = -rd[CAP, r]
            for j in cutlass.range(self.S, unroll=self.slot_unroll):
                n += ed[KEPT, r * self.S + j]
            for j in cutlass.range(rd[LENGTH, r], unroll=1):
                n += amounts[r, j]
            tmp[1, r] = n
        active = cutlass.Boolean(True)
        while active:
            best_src = (Int32(-INF), Int32(-INF), Int32(-INF))
            src = Int32(-1)
            src_stock = Int32(0)
            for r in cutlass.range(self.R, unroll=1):
                if tmp[1, r] > 0:
                    ss = Int32(0)
                    for j in cutlass.range(self.S, unroll=self.slot_unroll):
                        ss += ed[KEPT, r * self.S + j]
                    better = (ss > best_src[0]) | (
                        (ss == best_src[0]) & ((tmp[1, r] > best_src[1]) | ((tmp[1, r] == best_src[1]) & (-r > best_src[2])))
                    )
                    if (src < 0) | better:
                        best_src = (ss, tmp[1, r], -r)
                        src = r
                        src_stock = ss
            if src < 0:
                active = cutlass.Boolean(False)
            else:
                sink = (Int32(INF),) * 3
                for t in cutlass.range(self.R, unroll=1):
                    if tmp[1, t] < 0:
                        sink = key_min((Int32(t // self.L != src // self.L), tmp[1, t], t), sink)
                t = sink[2]
                need = -tmp[1, t]
                if (src_stock < need) | (rd[LENGTH, t] != 0):
                    device_trap()
                tmp[1, src] = tmp[1, src] - need
                tmp[1, t] = 0
                while need > 0:
                    e = src * self.S
                    for j in cutlass.range(self.S, unroll=self.slot_unroll):
                        z = src * self.S + j
                        if ed[KEPT, z] > ed[KEPT, e]:
                            e = z
                    take = min(need, ed[KEPT, e])
                    append_receipt(rd, ids, amounts, t, e, take)
                    ed[KEPT, e] = ed[KEPT, e] - take
                    need -= take
