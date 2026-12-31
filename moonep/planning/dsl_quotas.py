"""CuTe implementation of quota slack trimming and Golden-Relay inter-domain quotas."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from .dsl_common import (
    INF,
    CAP,
    DELTA,
    PEAK,
    LARGEST,
    LENGTH,
    INVALID,
    COUNT,
    SORTED,
    KEPT,
    NET,
    ROOM,
    IN,
    OUT,
    SRC,
    DST,
    LABEL,
    AMOUNT,
    NQ,
    OVERFLOW,
    POST_NEEDED,
    PlanShape,
    matrix,
    key_min,
    warp_key,
    warp_sum,
    warp_max,
    warp_prefix,
)
from .._common import device_trap


class QuotaStages(PlanShape):
    @cute.jit
    def owner_count(self, e, network, epoch, tag_base):
        n = self.read_count(tag_base, network, epoch, e)
        bad = Int32((n < 0) | (n > self.R * self.capacity))
        return n, bad

    @cute.jit
    def owner_stats(self, rd, ed, counts, r, network, epoch, tag_base, quotas=None):
        # A warp owns a row. Each lane holds slots lane, lane + 32, ... .
        lane = cute.arch.lane_idx()
        start = r * self.S
        tiles = cutlass.const_expr((self.S + 31) // 32)
        row = cute.make_rmem_tensor(tiles, Int32)
        q_r = Int32(self.capacity)
        if cutlass.const_expr(quotas is not None):
            q_r = quotas[r]
        subtotal, bad = Int64(0), Int32((q_r < 0) | (q_r > self.capacity))
        for tile in cutlass.range_constexpr(tiles):
            slot = tile * 32 + lane
            n = Int32(0)
            if slot < self.S:
                e = start + slot
                n, invalid = self.owner_count(e, network, epoch, tag_base)
                counts[e], ed[COUNT, e], ed[KEPT, e] = n, n, n
                bad |= invalid
            row[tile] = n
            subtotal += Int64(n)
        bad = warp_max(bad)
        if cutlass.const_expr(self.R * self.capacity * self.S <= INF):
            load = warp_sum(Int32(subtotal))
        else:
            wide = (Int64(warp_sum(Int32(subtotal >> 16))) << 16) + warp_sum(Int32(subtotal) & 65535)
            bad |= Int32((wide < 0) | (wide > self.R * self.capacity))
            load = Int32(wide)
        debt = load - q_r
        for tile in cutlass.range(tiles, unroll=1):
            slot = tile * 32 + lane
            n = row[tile]
            pos = Int32(0)
            for j in cutlass.range(self.S, unroll=self.slot_unroll):
                other = cute.arch.shuffle_sync(row[j // 32], j % 32)
                pos += Int32((other > n) | ((other == n) & (j < slot)))
            if slot < self.S:
                ed[SORTED, start + pos] = start + slot
                if pos == 0:
                    rd[LARGEST, r], rd[PEAK, r] = start + slot, n
        if lane == 0:
            rd[CAP, r] = q_r
            rd[INVALID, r] = bad | Int32(load > self.R * self.capacity)
            rd[DELTA, r] = debt
            rd[LENGTH, r] = 0

    @cute.jit
    def prepare(self, sp, rd, ed, bd, quota, ctrl, valid_prefix: cutlass.Constexpr = False):
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        rtab = matrix(sp, 0, 4, self.R)
        tiles = cutlass.const_expr((self.R + self.T - 1) // self.T)
        rank_warps = cutlass.const_expr((self.R + 31) // 32)
        pitch = cutlass.const_expr(max(self.W, rank_warps))
        scratch = cute.make_tensor(sp + 4 * self.R, cute.make_layout(6 * pitch + 8))
        for tile in cutlass.range_constexpr(tiles):
            r = tile * self.T + tid
            w = tile * self.W + warp
            load, q_r = Int32(0), Int32(0)
            if r < self.R:
                q_r = rd[CAP, r]
                load = rd[DELTA, r] + q_r
                rtab[0, r] = max(0, q_r - load)
                rtab[2, r] = q_r
                rtab[3, r] = load - q_r
            invalid = Int32(0)
            if r < self.R:
                invalid = rd[INVALID, r]
            if w < rank_warps:
                invalid = warp_max(invalid)
                total = warp_sum(load & 65535)
                high = warp_sum(load >> 16)
                q_lo = warp_sum(q_r & 65535)
                q_hi = warp_sum(q_r >> 16)
                q_max = warp_max(q_r)
                if lane == 0:
                    scratch[w] = total
                    scratch[pitch + w] = q_max
                    scratch[2 * pitch + w] = high
                    scratch[3 * pitch + w] = invalid
                    scratch[4 * pitch + w] = q_lo
                    scratch[5 * pitch + w] = q_hi
        cute.arch.sync_threads()
        wide_total = Int64(0)
        wide_quota = Int64(0)
        peak_quota = Int32(0)
        invalid = Int32(0)
        for w in cutlass.range_constexpr(rank_warps):
            wide_total += (Int64(scratch[2 * pitch + w]) << 16) + scratch[w]
            wide_quota += (Int64(scratch[5 * pitch + w]) << 16) + scratch[4 * pitch + w]
            peak_quota = max(peak_quota, scratch[pitch + w])
            invalid |= scratch[3 * pitch + w]
        # Per-dispatch quotas never go through the host-side replica bound check.
        if ((invalid != 0) | (wide_total > wide_quota) | (wide_quota > Int64(INF))
                | (Int64(peak_quota) * (self.R - 1) > wide_quota)):
            device_trap()
        if cutlass.const_expr(valid_prefix):
            # All ranks already know the sum of the live histograms. Bound the
            # load by its rounded-up mean and let the usual trim handle the remainder.
            target = Int32((wide_total + self.R - 1) // self.R)
            wide_quota = Int64(target) * self.R
            for tile in cutlass.range_constexpr(tiles):
                r = tile * self.T + tid
                if r < self.R:
                    delta = rtab[3, r] + rtab[2, r] - target
                    rtab[0, r] = max(0, -delta)
                    rtab[2, r], rtab[3, r] = target, delta
                    rd[CAP, r], rd[DELTA, r] = target, delta
        slack = Int32(wide_quota - wide_total)
        cute.arch.sync_threads()
        if slack > 0:
            # Domain-aware slack trim: only trim from domains with net < 0,
            # preferring smallest positive room first to eliminate tiny deficits.
            dom_avail = cute.make_tensor(sp + 4 * self.R, cute.make_layout(self.D))
            dom_budget = cute.make_tensor(sp + 4 * self.R + self.D, cute.make_layout(self.D))
            for d in cutlass.range(warp, self.D, self.W):
                start = d * self.L
                net_d = Int32(0)
                for r in cutlass.range(start + lane, start + self.L, 32):
                    net_d += rtab[3, r]
                net_d = warp_sum(net_d)
                if lane == 0:
                    dom_avail[d] = max(0, -net_d)
            cute.arch.sync_threads()
            if warp == 0:
                prefix = Int32(0)
                for base in cutlass.range(0, self.D, 32, unroll=1):
                    d = base + lane
                    av = dom_avail[min(d, self.D - 1)] if d < self.D else Int32(0)
                    inc = warp_prefix(av)
                    if d < self.D:
                        before = prefix + inc - av
                        dom_budget[d] = min(av, max(0, slack - before))
                    prefix += cute.arch.shuffle_sync(inc, 31)
            cute.arch.sync_threads()
            for d in cutlass.range(warp, self.D, self.W):
                budget = dom_budget[d]
                start = d * self.L
                while budget > 0:
                    best = (Int32(INF), Int32(INF))
                    for r in cutlass.range(start + lane, start + self.L, 32):
                        rm = rtab[0, r]
                        if rm > 0:
                            best = key_min((rm, r), best)
                    win = warp_key(best)
                    rm_w, r_w = win[0], win[1]
                    take = min(rm_w, budget)
                    cute.arch.sync_warp()
                    if lane == 0:
                        rtab[0, r_w] = rm_w - take
                        rtab[2, r_w] = rtab[2, r_w] - take
                        rtab[3, r_w] = rtab[3, r_w] + take
                    budget -= take
                    cute.arch.sync_warp()
            cute.arch.sync_threads()
            for tile in cutlass.range_constexpr(tiles):
                r = tile * self.T + tid
                if r < self.R:
                    rd[CAP, r] = rtab[2, r]
                    rd[DELTA, r] = rtab[3, r]
            cute.arch.sync_threads()
        for d in cutlass.range(warp, self.D, self.W):
            start = d * self.L
            net = Int32(0)
            room = Int32(0)
            for r in cutlass.range(start + lane, start + self.L, 32):
                net += rtab[3, r]
                room += rtab[2, r]
            net = warp_sum(net)
            room = warp_sum(room)
            if lane == 0:
                bd[NET, d] = net
                bd[ROOM, d] = room
                bd[IN, d] = 0
                bd[OUT, d] = 0
        cute.arch.sync_threads()
        if warp == 0:
            active = Int32(0)
            if cutlass.const_expr(self.D > 1):
                for d in cutlass.range(lane, self.D, 32):
                    active += Int32(bd[NET, d] != 0)
                active = warp_sum(active)
            if lane == 0:
                ctrl[NQ] = -1 if active != 0 else 0
                ctrl[OVERFLOW] = 0
                ctrl[POST_NEEDED] = 0
        cute.arch.sync_threads()

    @cute.jit
    def domain_quotas(self, sp, rd, ed, bd, quota, ctrl):
        """Golden-Relay inter-domain quota solver (B = D, warp 0)."""
        tid = cute.arch.thread_idx()[0]
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        stocks = cute.make_tensor(sp, cute.make_layout(self.E))
        rank_excess = cute.make_tensor(sp + self.E, cute.make_layout(self.R))
        rank_exports = cute.make_tensor(sp + self.E + self.R, cute.make_layout(self.R))
        dom = matrix(sp, self.E + 2 * self.R, 5, self.D)
        # dom columns: 0=net, 1=room, 2=in, 3=out, 4=peak
        for e in cutlass.range(tid, self.E, self.T):
            stocks[e] = ed[COUNT, e]
        for r in cutlass.range(tid, self.R, self.T):
            rank_excess[r] = rd[DELTA, r]
            rank_exports[r] = 0
        for d in cutlass.range(tid, self.D, self.T):
            dom[0, d] = bd[NET, d]
            dom[1, d] = bd[ROOM, d]
            dom[2, d] = 0
            dom[3, d] = 0
            dom[4, d] = 0
        cute.arch.sync_threads()
        dom_e = cutlass.const_expr(self.L * self.S)
        for d in cutlass.range(warp, self.D, self.W):
            peak = Int32(0)
            for e in cutlass.range(d * dom_e + lane, (d + 1) * dom_e, 32):
                peak = max(peak, stocks[e])
            peak = warp_max(peak)
            if lane == 0:
                dom[4, d] = peak
        cute.arch.sync_threads()
        if warp == 0:
            max_peak = Int32(1)
            for d in cutlass.range(lane, self.D, 32):
                max_peak = max(max_peak, dom[4, d])
            max_peak = warp_max(max_peak)
            ports = Int32(1)
            for d in cutlass.range(self.D, unroll=1):
                dn = dom[0, d]
                if dn > 0:
                    if dom[4, d] < dn:
                        d_beg = d * dom_e
                        d_end = d_beg + dom_e
                        psum = Int32(0)
                        k = Int32(0)
                        prev_v = Int32(INF)
                        prev_e = Int32(-1)
                        scanning = cutlass.Boolean(True)
                        while scanning & (psum < dn):
                            cand = (Int32(INF), Int32(INF))
                            for x in cutlass.range(d_beg + lane, d_end, 32):
                                sv = stocks[x]
                                if (sv > 0) & ((sv < prev_v) | ((sv == prev_v) & (x > prev_e))):
                                    cand = key_min((-sv, x), cand)
                            cwin = warp_key(cand)
                            if cwin[1] == INF:
                                scanning = cutlass.Boolean(False)
                            else:
                                bv = abs(cwin[0])
                                be = cwin[1]
                                psum += bv
                                k += 1
                                prev_v = bv
                                prev_e = be
                        ports = max(ports, k)
                elif dn < 0:
                    ports = max(ports, (abs(dn) + max_peak - 1) // max_peak)

            nq = Int32(0)
            continuation = Int32(-1)
            running = cutlass.Boolean(True)
            while running:
                src = continuation
                if src >= 0:
                    if dom[0, src] <= 0:
                        src = Int32(-1)
                if src < 0:
                    best = (Int32(INF), Int32(INF), Int32(INF))
                    for d in cutlass.range(lane, self.D, 32):
                        dn = dom[0, d]
                        if dn > 0:
                            best = key_min((Int32(dom[4, d] < dn), -dn, d), best)
                    src = warp_key(best)[2]
                continuation = Int32(-1)
                if src == INF:
                    running = cutlass.Boolean(False)
                else:
                    n = dom[0, src]
                    s_beg = src * dom_e
                    s_end = s_beg + dom_e
                    top = (Int32(INF), Int32(INF))
                    for e in cutlass.range(s_beg + lane, s_end, 32):
                        sv = stocks[e]
                        top = key_min((-sv, e), top)
                    top_win = warp_key(top)
                    top_v, top_e = abs(top_win[0]), top_win[1]
                    chosen_e = top_e
                    dst = Int32(-1)
                    ship = Int32(0)
                    if top_v >= n:
                        writer = (Int32(INF),) * 5
                        for e in cutlass.range(s_beg + lane, s_end, 32):
                            v = stocks[e]
                            if v >= n:
                                owner = e // self.S
                                debt = rank_excess[owner] - n
                                writer = key_min(
                                    (rank_exports[owner], max(0, debt), abs(debt), -v, e),
                                    writer,
                                )
                        chosen_e = warp_key(writer)[4]
                        # 1. Exact sink close
                        exact = (Int32(INF), Int32(INF))
                        for d in cutlass.range(lane, self.D, 32):
                            dn = dom[0, d]
                            if (dn < 0) & (dom[1, d] >= n) & (dn + n == 0):
                                exact = key_min((dom[2, d], d), exact)
                        ex_win = warp_key(exact)
                        if ex_win[1] != INF:
                            dst = ex_win[1]
                            ship = n
                        else:
                            # 2. Golden 1-hop relay when >=2 single-expert sources
                            # remain or no absorbing sink exists.
                            single_srcs = Int32(0)
                            has_absorb = Int32(0)
                            relay = (Int32(INF),) * 4
                            for d in cutlass.range(lane, self.D, 32):
                                dn = dom[0, d]
                                rm = dom[1, d]
                                single_srcs += Int32((dn > 0) & (dom[4, d] >= dn))
                                if dn < 0:
                                    has_absorb |= Int32((rm >= n) & (abs(dn) >= n))
                                if (
                                    (d != src)
                                    & (dn != 0)
                                    & (dom[2, d] == 0)
                                    & (dom[3, d] == 0)
                                    & (rm >= n)
                                    & (dn + n > 0)
                                    & (dn + n <= dom[4, d])
                                ):
                                    relay = key_min((Int32(dn > 0), -abs(dn), dn, d), relay)
                            single_srcs = warp_sum(single_srcs)
                            has_absorb = warp_max(has_absorb)
                            rl_win = warp_key(relay)
                            if (rl_win[3] != INF) & ((single_srcs >= 2) | (has_absorb == 0)):
                                dst = rl_win[3]
                                ship = n
                                continuation = dst
                            else:
                                # 3. Non-overshooting sink
                                sink = (Int32(INF),) * 6
                                for d in cutlass.range(lane, self.D, 32):
                                    dn = dom[0, d]
                                    rm = dom[1, d]
                                    if (dn < 0) & (rm > 0):
                                        need_d = abs(dn)
                                        sink = key_min(
                                            (
                                                Int32(rm < min(n, need_d)),
                                                Int32(need_d < n),
                                                dom[2, d],
                                                abs(dn + n),
                                                dn,
                                                d,
                                            ),
                                            sink,
                                        )
                                dst = warp_key(sink)[5]
                                d0 = dom[0, dst]
                                need_t = abs(d0)
                                room_t = dom[1, dst]
                                ship = min(min(n, need_t), room_t)
                    else:
                        free = max(Int32(1), ports - dom[3, src])
                        psum = Int32(0)
                        k = Int32(0)
                        prev_v = Int32(INF)
                        prev_e = Int32(-1)
                        last_v = Int32(0)
                        last_e = Int32(INF)
                        scanning = cutlass.Boolean(True)
                        while scanning & ((k < free) | (psum < n)):
                            cand = (Int32(INF), Int32(INF))
                            for x in cutlass.range(s_beg + lane, s_end, 32):
                                sv = stocks[x]
                                if (sv > 0) & ((sv < prev_v) | ((sv == prev_v) & (x > prev_e))):
                                    cand = key_min((-sv, x), cand)
                            cwin = warp_key(cand)
                            if cwin[1] == INF:
                                scanning = cutlass.Boolean(False)
                                last_v = Int32(0)
                                last_e = Int32(INF)
                            else:
                                bv = abs(cwin[0])
                                be = cwin[1]
                                psum += bv
                                k += 1
                                prev_v = bv
                                prev_e = be
                                last_v = bv
                                last_e = be
                        cover_k = psum
                        cover_k1 = psum - last_v
                        best_pair = (Int32(INF),) * 6
                        for x in cutlass.range(s_beg + lane, s_end, 32):
                            vx = stocks[x]
                            if vx > 0:
                                in_top = (vx > last_v) | ((vx == last_v) & (x < last_e))
                                rest = (cover_k - vx) if in_top else cover_k1
                                lo = max(Int32(1), n - rest)
                                hi_x = min(n, vx)
                                if lo <= hi_x:
                                    oexp = rank_exports[x // self.S]
                                    for d in cutlass.range(self.D, unroll=1):
                                        dn = dom[0, d]
                                        if dn < 0:
                                            need_d = abs(dn)
                                            if (need_d >= lo) & (need_d <= hi_x) & (dom[1, d] >= need_d):
                                                best_pair = key_min(
                                                    (oexp, vx, dom[2, d], dn, x, d), best_pair
                                                )
                        bp_win = warp_key(best_pair)
                        if bp_win[5] != INF:
                            chosen_e = bp_win[4]
                            dst = bp_win[5]
                            ship = abs(dom[0, dst])
                        else:
                            hi = min(n, top_v)
                            sink = (Int32(INF),) * 6
                            for d in cutlass.range(lane, self.D, 32):
                                dn = dom[0, d]
                                rm = dom[1, d]
                                if (dn < 0) & (rm > 0):
                                    need_d = abs(dn)
                                    sink = key_min(
                                        (
                                            Int32(rm < min(hi, need_d)),
                                            Int32(need_d < hi),
                                            dom[2, d],
                                            abs(dn + hi),
                                            dn,
                                            d,
                                        ),
                                        sink,
                                    )
                            dst = warp_key(sink)[5]
                            d0 = dom[0, dst]
                            need_t = abs(d0)
                            room_t = dom[1, dst]
                            ship = min(min(hi, need_t), room_t)
                    owner = chosen_e // self.S
                    cute.arch.sync_warp()
                    if lane == 0:
                        quota[SRC, nq] = src
                        quota[DST, nq] = dst
                        quota[LABEL, nq] = chosen_e
                        quota[AMOUNT, nq] = ship
                        dom[3, src] = dom[3, src] + 1
                        dom[2, dst] = dom[2, dst] + 1
                        dom[0, src] = n - ship
                        dom[0, dst] = dom[0, dst] + ship
                        dom[1, dst] = dom[1, dst] - ship
                        rank_excess[owner] = rank_excess[owner] - ship
                        rank_exports[owner] = rank_exports[owner] + 1
                        stocks[chosen_e] = stocks[chosen_e] - ship
                    cute.arch.sync_warp()
                    peak_s = Int32(0)
                    for e in cutlass.range(s_beg + lane, s_end, 32):
                        peak_s = max(peak_s, stocks[e])
                    peak_s = warp_max(peak_s)
                    if lane == 0:
                        dom[4, src] = peak_s
                    nq += 1
                    cute.arch.sync_warp()
            for d in cutlass.range(lane, self.D, 32):
                bd[OUT, d] = dom[3, d]
                bd[IN, d] = dom[2, d]
            if lane == 0:
                ctrl[NQ] = nq
