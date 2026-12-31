"""Stable token ordinals and destinations for RDMA dispatch and standalone planning."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from .._common import canonical_destination, ctz_b32, device_trap, grid_sync, match_any_b32
from .exchange import ExchangeLayout
from .dsl_common import KEPT, LENGTH, matrix, pop_count, warp_prefix, write_rank_slots


class TokenRoutes:
    def __init__(self, ranks, width, experts, plan_blocks, plan_threads, routing, shards, valid_prefix=False):
        self.R, self.L, self.E = ranks, width, experts
        self.S, self.D = experts // ranks, ranks // width
        if plan_blocks < 4:
            raise ValueError(f"RDMA planning requires at least 4 CTAs, got {plan_blocks}")
        self.ctas, self.T, self.W = plan_blocks, plan_threads, plan_threads // 32
        self.N, self.K, self.NvS, self.padding = routing[:4]
        self.valid_prefix = valid_prefix
        self.expert_bits = (experts - 1).bit_length()
        self.expert_mask = (1 << self.expert_bits) - 1
        self.shards = shards
        rank_warps = (ranks + self.W - 1) // self.W
        cap = max(2, plan_blocks // 3)
        rank_waves = (rank_warps + cap - 1) // cap
        dom_waves = (self.D + cap - 1) // cap
        # Use the fewest solver CTAs that preserve both wave counts.
        self.solver_blocks = max(
            2,
            (rank_warps + rank_waves - 1) // rank_waves,
            (self.D + dom_waves - 1) // dom_waves,
        )
        token_blocks = plan_blocks - self.solver_blocks
        per_wave = token_blocks * plan_threads
        if self.N >= 16384:
            waves = (self.N + 16 * per_wave - 1) // (16 * per_wave)
            self.items = max(1, (self.N + waves * per_wave - 1) // (waves * per_wave))
        else:
            self.items = min(16, max(1, (self.N + per_wave - 1) // per_wave))
        self.tile = self.items * plan_threads
        self.tiles = (self.N + self.tile - 1) // self.tile
        # Four expert descriptors, rank masks, two compact interval arrays and their cursor.
        self.mask_words = (ranks + 31) // 32
        self.intervals = (self.tiles + 4 + self.mask_words) * experts
        self.cursor = self.intervals + 2 * experts
        self.words = self.cursor + 1
        self.exchange = ExchangeLayout(ranks, width, experts)

    @cute.jit
    def local_ordinals(self, sp, route, topk, dst, blocks: cutlass.Constexpr, reserved: cutlass.Constexpr,
                       num_routes):
        bid, tid = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
        warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
        hist = matrix(sp, 0, self.W, self.E + 1)
        tiles = matrix(route[2], 0, self.tiles, self.E)
        # Empty tiles must still publish zero counts for the shared prefix scan.
        limit = num_routes if cutlass.const_expr(self.valid_prefix) else self.N
        for tile in cutlass.range(bid - reserved, self.tiles, blocks - reserved):
            for e in cutlass.range(lane, self.E, 32):
                hist[warp, e] = 0
            cute.arch.sync_warp()
            labels = cute.make_rmem_tensor(self.items, Int32)
            within = cute.make_rmem_tensor(self.items, Int32)
            for j in cutlass.range_constexpr(self.items):
                i = tile * self.tile + (warp * self.items + j) * 32 + lane
                e = Int32(self.E)
                if i < limit:
                    expert = topk[i]
                    if Uint32(expert) >= Uint32(self.shards.experts):
                        device_trap()
                    e = self.shards.slot(expert)
                labels[j] = e
                peers = match_any_b32(e)
                n = Int32(0)
                if e < self.E:
                    n = hist[warp, e]
                within[j] = n + pop_count(peers & ((Uint32(1) << lane) - Uint32(1)))
                cute.arch.sync_warp()
                if (e < self.E) & (lane == ctz_b32(peers)):
                    hist[warp, e] = n + pop_count(peers)
                cute.arch.sync_warp()
            cute.arch.sync_threads()
            for e in cutlass.range(tid, self.E, self.T):
                n = Int32(0)
                for w in cutlass.range_constexpr(self.W):
                    amount = hist[w, e]
                    hist[w, e] = n
                    n += amount
                tiles[tile, e] = n
            cute.arch.sync_threads()
            for j in cutlass.range_constexpr(self.items):
                i = tile * self.tile + (warp * self.items + j) * 32 + lane
                if i < limit:
                    ordinal = within[j] + hist[warp, labels[j]]
                    dst[i] = (ordinal << self.expert_bits) | labels[j]
            cute.arch.sync_threads()

    @cute.jit
    def source_prefix(self, sp, route, comm, window, epoch, blocks: cutlass.Constexpr,
                      threads: cutlass.Constexpr, reserved: cutlass.Constexpr, base_off=Int64(0)):
        bid = cute.arch.block_idx()[0]
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        bank = Int32(epoch & Int64(1))
        base = cute.make_ptr(Int32, window.local_pointer(base_off), cute.AddressSpace.gmem, assumed_align=16)
        rows = cute.make_tensor(base, cute.make_layout(self.exchange.words))
        warps = cutlass.const_expr(threads // 32)
        rail = comm.lsa_rank
        stride = cutlass.const_expr(self.exchange.stride)
        # Every rail already has the global count and its own rail total.
        # Compute the exclusive prefix from the nearer end of the LSA domain.
        suffix = 2 * rail >= self.L
        first_peer = rail + 1 if suffix else Int32(0)
        peer_count = self.L - rail - 1 if suffix else rail
        max_peers = cutlass.const_expr((self.L - 1) // 2)
        result = self.exchange.results + 3 * bank * stride
        if cutlass.const_expr(self.D == 1):
            scratch_off = base_off + Int64(self.exchange.scratch + 2 * bank * stride) * 4
        else:
            scratch_off = base_off + Int64(result + 2 * stride) * 4
        tiles = matrix(route[2], 0, self.tiles, self.E)
        sums = matrix(sp, 0, warps, 32)
        peer_sums = matrix(sp, threads, warps, 32)
        segment = cutlass.const_expr((self.tiles + warps - 1) // warps)
        for group in cutlass.range(bid - reserved, (self.E + 31) // 32, blocks - reserved):
            e = group * 32 + lane
            n = Int32(0)
            if e < self.E:
                for t in cutlass.range(warp * segment, min((warp + 1) * segment, self.tiles)):
                    n += tiles[t, e]
            partial = Int32(0)
            if e < self.E:
                for chunk in cutlass.range_constexpr((max_peers + warps - 1) // warps):
                    offset = chunk * warps + warp
                    if offset < peer_count:
                        peer = first_peer + offset
                        address = window.lsa_pointer(scratch_off, peer)
                        row = cute.make_tensor(cute.make_ptr(Int32, address, cute.AddressSpace.gmem),
                                               cute.make_layout(stride))
                        partial += row[e]
            peer_sums[warp, lane] = partial
            sums[warp, lane] = n
            cute.arch.sync_threads()
            if e < self.E:
                previous = Int32(0)
                for w in cutlass.range_constexpr(warps):
                    previous += peer_sums[w, lane]
                if suffix:
                    previous = rows[result + e] - rows[result + 2 * stride + e] - previous
                previous += rows[result + stride + e]
                prior = Int32(0)
                for w in cutlass.range(warp):
                    prior += sums[w, lane]
                if (warp == warps - 1) & (prior + n != rows[bank * self.exchange.packet + e]):
                    device_trap()
                cursor = previous + prior
                for t in cutlass.range(warp * segment, min((warp + 1) * segment, self.tiles)):
                    count = tiles[t, e]
                    tiles[t, e] = cursor
                    cursor += count
            cute.arch.sync_threads()

    @cute.jit
    def _stripe_entry(self, counts, tile_offsets, entry):
        e = entry & self.expert_mask
        ordinal = (entry >> self.expert_bits) + tile_offsets[e]
        column = ordinal % 17
        n = counts[e]
        striped = column * (n // 17) + min(column, n % 17) + ordinal // 17
        # The tile pass already fetched the (possibly strided) top-k. Keep
        # its label in the temporary word unless a very hot expert needs
        # all 31 ordinal bits. The negative escape holds that exact ordinal.
        value = (striped << self.expert_bits) | e
        return value if striped <= 0x7fffffff >> self.expert_bits else ~striped

    @cute.jit
    def _stripe_batch(self, s_counts, s_tiles, dst, base, stride: cutlass.Constexpr, count: cutlass.Constexpr):
        entries = cute.make_rmem_tensor(count, Int32)
        out = cute.make_rmem_tensor(count, Int32)
        for k in cutlass.range_constexpr(count):
            entries[k] = dst[base + k * stride]
        for k in cutlass.range_constexpr(count):
            out[k] = self._stripe_entry(s_counts, s_tiles, entries[k])
        for k in cutlass.range_constexpr(count):
            dst[base + k * stride] = out[k]

    @cute.jit
    def _stripe_rounds(self, s_counts, s_tiles, dst, base, tid, rounds: cutlass.Constexpr):
        quads = cutlass.const_expr(rounds // 4)
        rem = cutlass.const_expr(rounds % 4)
        for q in cutlass.range_constexpr(quads):
            self._stripe_batch(s_counts, s_tiles, dst, base + q * 4 * self.T + tid, self.T, 4)
        if cutlass.const_expr(rem > 0):
            self._stripe_batch(s_counts, s_tiles, dst, base + quads * 4 * self.T + tid, self.T, rem)

    @cute.jit
    def stripe(self, sp, counts, workspace, dst, blocks: cutlass.Constexpr, reserved: cutlass.Constexpr,
               num_routes):
        bid, tid = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
        # At four or more items, tile sizing already fills over 3/4 of a wave.
        # The unrolled vector path assumes the whole tile was initialized.
        use_smem = cutlass.const_expr(not self.valid_prefix and (self.tiles >= blocks - reserved or self.items >= 4))
        if cutlass.const_expr(use_smem):
            if bid - reserved < self.tiles:
                tiles = matrix(workspace, 0, self.tiles, self.E)
                s_counts = cute.make_tensor(sp, cute.make_layout(self.E))
                s_tiles = cute.make_tensor(sp + self.E, cute.make_layout(self.E))
                for e in cutlass.range(tid, self.E, self.T):
                    s_counts[e] = counts[e]
                cute.arch.sync_threads()
                for tile in cutlass.range(bid - reserved, self.tiles, blocks - reserved):
                    for e in cutlass.range(tid, self.E, self.T):
                        s_tiles[e] = tiles[tile, e]
                    cute.arch.sync_threads()
                    tile_base = tile * self.tile
                    if cutlass.const_expr(self.N % self.tile == 0):
                        self._stripe_rounds(s_counts, s_tiles, dst, tile_base, tid, self.items)
                    else:
                        if tile < self.tiles - 1:
                            self._stripe_rounds(s_counts, s_tiles, dst, tile_base, tid, self.items)
                        else:
                            rem_n = cutlass.const_expr(self.N % self.tile)
                            tail_rounds = cutlass.const_expr(rem_n // self.T)
                            if cutlass.const_expr(tail_rounds > 0):
                                self._stripe_rounds(s_counts, s_tiles, dst, tile_base, tid, tail_rounds)
                            if cutlass.const_expr(rem_n % self.T != 0):
                                i = tile_base + tail_rounds * self.T + tid
                                if i < self.N:
                                    dst[i] = self._stripe_entry(s_counts, s_tiles, dst[i])
                    cute.arch.sync_threads()
        else:
            limit = num_routes if cutlass.const_expr(self.valid_prefix) else self.N
            for i in cutlass.range((bid - reserved) * self.T + tid, limit, (blocks - reserved) * self.T):
                tile_row = cute.make_tensor(workspace + (i // self.tile) * self.E, cute.make_layout(self.E))
                dst[i] = self._stripe_entry(counts, tile_row, dst[i])

    @cute.jit
    def rank_layout(self, sp, r, rank, rd, ed, ids, amounts, slots, copies, desc, masks, cu, zeros):
        lane = cute.arch.lane_idx()
        # This warp reads back the sorted row to produce all padded offsets.
        # Stage the permutation here and publish the completed row only once.
        row = sp + cute.arch.warp_idx() * 3 * self.S
        sizes = cute.make_tensor(row, cute.make_layout(2 * self.S))
        labels = cute.make_tensor(row + 2 * self.S, cute.make_layout(self.S))
        write_rank_slots(rd, ed, ids, amounts, sizes, labels, r, lane, self.S)
        cute.arch.sync_warp()
        total = Int32(0)
        for base in cutlass.range(0, 2 * self.S, 32, unroll=1):
            slot = base + lane
            n = Int32(0)
            if slot < 2 * self.S:
                n = sizes[slot]
                slots[r, slot] = n
                if slot >= self.S:
                    copies[r, slot - self.S] = labels[slot - self.S]
            padded = (n + self.padding - 1) // self.padding * self.padding
            end = total + warp_prefix(padded)
            total = cute.arch.shuffle_sync(end, 31)
            address = r * self.NvS + end - padded
            if slot < self.S:
                desc[0, r * self.S + slot] = address
            elif slot < self.S + rd[LENGTH, r]:
                j = slot - self.S
                e = labels[j]
                # Placement's receipt row has been consumed by this warp.
                # Reuse it as an expert-indexed lookup for the next phase.
                ids[r, e], amounts[r, e] = n, address
                cute.arch.atomic_or(masks.iterator + e * self.mask_words + r // 32,
                                    Uint32(1) << Uint32(r % 32), scope="gpu")
            if (r == rank) & (slot < 2 * self.S):
                gap = padded - n
                self.shards.write_seqlen(cu, rank, slot, end)
                zeros[slot, 0], zeros[slot, 1] = end - gap if gap > 0 else Int32(0), gap

    @cute.jit
    def layout(self, sp, bar, state, slots, copies, rank, route, blocks: cutlass.Constexpr):
        """Write VM slots and absolute row offsets in the same sparse pass."""
        rd, ed, _, _, ids, amounts, _ = state
        tid, bid = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        p = route[2] + self.tiles * self.E
        desc = matrix(p, 0, 4, self.E)
        masks = matrix(p, 4*self.E, self.E, self.mask_words)
        groups = self.shards.local_count(rank) + self.S
        cu = cute.make_tensor(route[3], cute.make_layout(groups))
        zeros = matrix(route[4], 0, 2*self.S, 2)
        links = cute.make_tensor(route[5], cute.make_layout(self.NvS))
        for r in cutlass.range(bid*self.W+warp, self.R, blocks*self.W):
            self.rank_layout(sp, r, rank, rd, ed, ids, amounts, slots, copies, desc, masks, cu, zeros)
            if cutlass.const_expr(self.R > blocks * self.W):
                cute.arch.sync_warp()
        if (bid==0)&(tid<2):
            dup_counts=cute.make_tensor(route[6],cute.make_layout(2))
            dup_counts[tid]=0
        grid_sync(bar,Int32(blocks),tid)
        # All VM ranges are now published. Split the padding stores across the
        # solver CTAs; a single owner warp would serialize up to padding-1 rows.
        if cutlass.const_expr(self.padding > 1):
            for slot in cutlass.range(bid * self.W + warp, 2 * self.S, blocks * self.W):
                begin, length = zeros[slot, 0], zeros[slot, 1]
                for j in cutlass.range(lane, length, 32):
                    links[begin + j] = 0
        tail_begin = cu[groups - 1]
        for j in cutlass.range(tail_begin + bid * self.T + tid, self.NvS, blocks * self.T):
            links[j] = 0

        ends, biases = self.interval_tables(route[2])
        # Read adjacent experts together. Only experts with several replicas
        # require a cooperative walk through their destination ranks.
        for group in cutlass.range(bid * self.W + warp, (self.E + 31) // 32, blocks * self.W):
            expert = group * 32 + lane
            fan, receiver = Int32(0), Int32(0)
            if expert < self.E:
                for w in cutlass.range_constexpr(self.mask_words):
                    bits = Uint32(masks[expert, w])
                    fan += pop_count(bits)
                    if bits != 0:
                        receiver = w * 32 + ctz_b32(bits)
                if fan <= 1:
                    owner = expert // self.S
                    kept = ed[KEPT, expert]
                    lower, alternate = Int32(0), Int32(0)
                    if fan == 1:
                        if receiver < owner:
                            lower = ids[receiver, expert]
                        alternate = amounts[receiver, expert] - (kept if receiver > owner else Int32(0))
                        if kept == 0:
                            desc[0, expert] = alternate
                        else:
                            desc[0, expert] = ~(desc[0, expert] - lower)
                            desc[1, expert], desc[2, expert], desc[3, expert] = lower, lower + kept, alternate
            multiple = Uint32(cute.arch.vote_ballot_sync(fan > 1))
            while multiple != 0:
                chosen = ctz_b32(multiple)
                e = group * 32 + chosen
                size = cute.arch.shuffle_sync(fan, chosen)
                head = Int32(0)
                if lane == 0:
                    head = cute.arch.atomic_add(route[2] + self.cursor, size, scope="gpu")
                head = cute.arch.shuffle_sync(head, 0)
                owner = e // self.S
                cursor, carried, earlier = head, Int32(0), Int32(0)
                for w in cutlass.range_constexpr(self.mask_words):
                    mask = Uint32(masks[e, w])
                    if mask != 0:
                        r = w * 32 + lane
                        hit = (mask & (Uint32(1) << Uint32(lane))) != 0
                        n, address = Int32(0), Int32(0)
                        if hit:
                            n, address = ids[r, e], amounts[r, e]
                        interval_end = carried + warp_prefix(n)
                        if hit:
                            index = cursor + pop_count(mask & ((Uint32(1) << Uint32(lane)) - Uint32(1)))
                            ends[index], biases[index] = interval_end, address - interval_end + n
                        earlier += cute.arch.warp_redux_sync(n if r < owner else Int32(0), "add")
                        carried = cute.arch.shuffle_sync(interval_end, 31)
                        cursor += pop_count(mask)
                if lane == 0:
                    desc[0, e] = ~(desc[0, e] - earlier)
                    desc[1, e], desc[2, e] = -earlier - 1, earlier + ed[KEPT, e]
                    desc[3, e] = head * (self.R + 1) + size
                multiple &= multiple - Uint32(1)

    @cute.jit
    def interval_tables(self, workspace):
        p = workspace + self.intervals
        return (cute.make_tensor(p, cute.make_layout(self.E)),
                cute.make_tensor(p + self.E, cute.make_layout(self.E)))

    @cute.jit
    def dest_slot(self, desc, ends, biases, topk, value, i):
        e, v = value & self.expert_mask, value >> self.expert_bits
        if value < 0:
            e, v = self.shards.slot(topk[i]), ~value
        bias = desc[0, e]
        raw = v + bias
        if bias < 0:
            raw = v + ~bias
            lower, hi = desc[1, e], desc[2, e]
            lo = lower if lower >= 0 else -lower - 1
            if (v < lo) | (v >= hi):
                alt = desc[3, e]
                if lower >= 0:
                    raw = v + alt
                else:
                    u = v - (hi - lo if v >= hi else Int32(0))
                    a = alt // (self.R + 1)
                    b = a + alt % (self.R + 1) - 1
                    while a < b:
                        mid = (a + b) // 2
                        if ends[mid] > u:
                            b = mid
                        else:
                            a = mid + 1
                    raw = u + biases[a]
        return raw

    @cute.jit
    def _dest_batch(self, desc, ends, biases, topk, dst, base, stride: cutlass.Constexpr,
                    lane, group_size: cutlass.Constexpr, count: cutlass.Constexpr):
        values = cute.make_rmem_tensor(count, Int32)
        slots = cute.make_rmem_tensor(count, Int32)
        for k in cutlass.range_constexpr(count):
            values[k] = dst[base + k * stride]
        for k in cutlass.range_constexpr(count):
            slots[k] = self.dest_slot(desc, ends, biases, topk, values[k], base + k * stride)
        for k in cutlass.range_constexpr(count):
            raw = slots[k]
            dst[base + k * stride] = canonical_destination(raw, raw // self.NvS, lane, group_size, self.R)

    @cute.jit
    def destinations(self, sp, workspace, topk, dst, num_routes):
        tid, bid = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        p = workspace + self.tiles * self.E
        desc = matrix(sp, 0, 4, self.E)
        ends = cute.make_tensor(sp + 4 * self.E, cute.make_layout(self.E))
        biases = cute.make_tensor(sp + 5 * self.E, cute.make_layout(self.E))
        gd = matrix(p, 0, 4, self.E)
        for e in cutlass.range(tid, self.E, self.T):
            bias = gd[0, e]
            desc[0, e] = bias
            if bias < 0:
                for j in cutlass.range_constexpr(1, 4):
                    desc[j, e] = gd[j, e]
        used = cute.make_tensor(workspace + self.cursor, cute.make_layout(1))[0]
        global_ends, global_biases = self.interval_tables(workspace)
        for i in cutlass.range(tid, used, self.T):
            ends[i], biases[i] = global_ends[i], global_biases[i]
        cute.arch.sync_threads()
        group_size = cutlass.const_expr(1 << (self.K - 1).bit_length())
        per_warp = cutlass.const_expr(32 // group_size)
        choice = lane % group_size
        if cutlass.const_expr(not self.valid_prefix and self.K == group_size and group_size <= 32):
            stride = cutlass.const_expr(self.ctas * self.T)
            full_rounds = cutlass.const_expr(self.N // stride)
            quads = cutlass.const_expr(full_rounds // 4)
            rem = cutlass.const_expr(full_rounds % 4)
            has_tail = cutlass.const_expr(self.N % stride != 0)
            # Four independent loads give each warp enough outstanding work
            # while the interval lookup for a split expert is in flight.
            for j in cutlass.range(quads):
                i = bid * self.T + tid + j * 4 * stride
                self._dest_batch(desc, ends, biases, topk, dst, i, stride, lane, group_size, 4)
            if cutlass.const_expr(rem > 0):
                i = bid * self.T + tid + quads * 4 * stride
                self._dest_batch(desc, ends, biases, topk, dst, i, stride, lane, group_size, rem)
            if cutlass.const_expr(has_tail):
                i = bid * self.T + tid + full_rounds * stride
                active = i < self.N
                peer, raw = Int32(-1), Int32(0)
                if active:
                    raw = self.dest_slot(desc, ends, biases, topk, dst[i], i)
                    peer = raw // self.NvS
                encoded = canonical_destination(raw, peer, lane, group_size, self.R)
                if active:
                    dst[i] = encoded
        else:
            tokens = num_routes // self.K if cutlass.const_expr(self.valid_prefix) else self.N // self.K
            for base in cutlass.range((bid * self.W + warp) * per_warp, tokens, self.ctas * self.W * per_warp):
                token = base + lane // group_size
                active = (choice < self.K) & (token < tokens)
                peer, raw = Int32(-1), Int32(0)
                if active:
                    i = token * self.K + choice
                    raw = self.dest_slot(desc, ends, biases, topk, dst[i], i)
                    peer = raw // self.NvS
                encoded = canonical_destination(raw, peer, lane, group_size, self.R)
                if active:
                    dst[token * self.K + choice] = encoded
