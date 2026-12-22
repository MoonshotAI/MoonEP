"""Compact, rank-local frame queues for RDMA prefetch."""

from dataclasses import dataclass

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32

from .._common import cross_warp_sync, ctz_b32, grid_sync
from .dsl_common import pop_count, rail_scratch_words, warp_prefix
from .rail_plan import HOME, FOREIGN, LOCAL_FORWARD, OWNER, RailPlan, rail_topology_fields


@cute.jit
def frame_end(index, frames: cutlass.Constexpr, stripes):
    # The allocation guard bounds 2*E*frames*domains below INT32_MAX.
    p = index * frames
    q, rem = p // stripes, 2 * (p % stripes)
    return q + Int32((rem > stripes) | ((rem == stripes) & ((q & 1) != 0)))


@cute.jit
def pool_slot(copies, r, e, slots: cutlass.Constexpr):
    result = Int32(-1)
    for i in cutlass.range(slots, unroll=min(slots, 16)):
        if copies[r * slots + i] == e:
            result = Int32(i)
    return result


class FrameSchedule:
    first_warp = 0

    def __init__(self, r, g, e, t, blocks, threads, *, first_warp=0):
        if t < 1 or 2 * e * t * (r // g) >= 2**31:
            raise ValueError("frame metadata exceeds int32 indexing")
        self.first_warp = first_warp
        self.R, self.G, self.E, self.T = r, g, e, t
        self.D, self.N = r // g, e * t
        self.slots = e // r
        self.slot_bits = self.slots.bit_length()
        self.rail_bits = g.bit_length()
        self.blocks, self.warps = blocks, threads // 32
        epn = e // r
        striped = g * epn * ((t + g - 1) // g)
        self.frame_capacity = self.foreign_capacity = striped
        # Limit staging by the number of replica slots and domains.
        # Reuse the slots one page at a time when more transfers are needed.
        self.staging_slots = min(g * epn, 2 * self.D)
        self.staging_cells = self.staging_slots * ((t + g - 1) // g) if self.D > 1 else 0
        self.queue_offsets = (0, self.frame_capacity, 0,
                              self.frame_capacity + self.foreign_capacity, self.frame_capacity + self.foreign_capacity + epn * t)
        # A domain key names its first destination pool slot. All peers in
        # this rank's domain together have exactly G*epn available slots.
        self.fields = (('queue', 3 * (self.queue_offsets[OWNER] + epn * t)), ('totals', 5))
        self.topology = rail_topology_fields(r, g, e)
        self.words = sum(n for _, n in self.fields)
        self.topology_words = sum(n for _, n in self.topology)
        self.temp_fields = (('ranges', 3 * e), ('lengths', 5 * e))
        self.temp_words = sum(n for _, n in self.temp_fields)
        self.prefetch_scratch_words = max(self.temp_words, self.D * rail_scratch_words(g, epn))

    @classmethod
    def for_payload(cls, ctx, payload, blocks, threads, chunk_bytes, *, scale_payload=None):
        if type(chunk_bytes) is not int or not 32 <= chunk_bytes < 2**31 or chunk_bytes % 16:
            raise ValueError("frame length must be an int32 multiple of 16 and at least 32 bytes")
        row_bytes = sum(payload._row_bytes)
        if scale_payload is not None:
            row_bytes += sum(scale_payload._row_bytes)
        frame = min(chunk_bytes, max(32, (row_bytes + 15) // 16 * 16))
        t = ctx.get('transport') or ctx['rdma']
        layout = cls(t.world_size, t.lsa_size, ctx['E'], (row_bytes + frame - 1) // frame, blocks, threads)
        return layout, frame

    def table(self, rail, plan, transport):
        """Validate the dispatch-owned queue and topology using tensor metadata only."""
        plan_domain = getattr(plan, 'ranks_per_domain', rail.domain_size) if plan is not None else None
        if (not isinstance(rail, RailPlan) or plan is None or rail.domain_size != self.G
                or plan_domain != self.G or rail.topology_rank != transport.rank
                or rail.topology is None or plan.frame_targets is not rail.topology):
            raise ValueError("expected this rank's dispatch plan with shared frame topology")
        table = plan.frames.get(self.T)
        if table is None:
            raise ValueError(f"dispatch plan is missing the configured frame count T={self.T}")
        for tensor, shape in ((table, (self.words,)), (rail.topology, (self.topology_words,)),
                              (rail.experts_to_copy, (self.R, self.slots)), (rail.two_stage, (self.E,))):
            if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32 or tensor.device.type != "cuda"
                    or tensor.device.index != transport.device or tuple(tensor.shape) != shape
                    or not tensor.is_contiguous()):
                raise ValueError("invalid dispatch frame queue or topology tensor")
        return table

    def views(self, storage, topology):
        fields = {}
        for tensor, layout in ((storage, self.fields), (topology, self.topology)):
            fields.update(zip((name for name, _ in layout), tensor.split([n for _, n in layout]), strict=True))
        return fields

    def prefetch_fields(self, paged):
        fields = dict(self.topology + self.fields)
        names = ("domain_keys", "spans", "peers", "queue")
        if paged:
            names += ("return_offsets",)
        return tuple((name, fields[name]) for name in (*names, "totals"))

    @cute.jit
    def lower(self, rank, cp, tsp, storage, topology, tmp, bar, first: cutlass.Constexpr, final: cutlass.Constexpr):
        outputs = ()
        offset = cutlass.const_expr(0)
        for j in cutlass.range_constexpr(len(self.fields)):
            size = cutlass.const_expr(self.fields[j][1])
            outputs += (cute.make_tensor(storage + offset, cute.make_layout(size)),)
            offset += size
        offset = cutlass.const_expr(0)
        for j in cutlass.range_constexpr(len(self.topology)):
            size = cutlass.const_expr(self.topology[j][1])
            outputs += (cute.make_tensor(topology + offset, cute.make_layout(size)),)
            offset += size
        scratch = ()
        offset = cutlass.const_expr(0)
        for j in cutlass.range_constexpr(len(self.temp_fields)):
            size = cutlass.const_expr(self.temp_fields[j][1])
            scratch += (cute.make_tensor(tmp + offset, cute.make_layout(size)),)
            offset += size
        copies = cute.make_tensor(cp, cute.make_layout(self.E))
        two_stage = cute.make_tensor(tsp, cute.make_layout(self.E))
        self.build_schedule(rank, copies, two_stage, outputs, scratch, bar, first, final)

    @cute.jit
    def experts(self, rank, copies, two_stage, keys, spans, ranges, lengths, reverse=()):
        block = cute.arch.block_idx()[0]
        warp, lane = cute.arch.warp_idx() - self.first_warp, cute.arch.lane_idx()
        epn = cutlass.const_expr(self.E // self.R)
        words = cutlass.const_expr((self.G + 31) // 32)
        domain, local = rank // self.G, rank % self.G
        for e in cutlass.range(block * self.warps + warp, self.E, self.blocks * self.warps):
            if lane < 5:
                lengths[lane * self.E + e] = 0
            if lane == 0:
                spans[e] = 0
                ranges[3 * e], ranges[3 * e + 1], ranges[3 * e + 2] = 0, 0, 0
                if cutlass.const_expr(len(reverse) != 0):
                    reverse[0][e], reverse[1][e] = 0, 0
            cute.arch.sync_warp()
            bits = cute.make_rmem_tensor(words, Uint32)
            bits.fill(0)
            home = e // epn // self.G
            cross, here, mine, replicas = Int32(0), Int32(0), Int32(-1), Int32(0)
            for d in cutlass.range(self.D, unroll=1):
                n, first = Int32(0), Int32(-1)
                for w in cutlass.range_constexpr(words):
                    l = w * 32 + lane
                    slot = Int32(-1)
                    if l < self.G:
                        slot = pool_slot(copies, d * self.G + l, e, self.slots)
                    ballot = cute.arch.vote_ballot_sync(slot >= 0)
                    if d == domain:
                        bits[w] = ballot
                    key = cute.arch.shuffle_sync(l * epn + slot, min(31, ctz_b32(ballot)))
                    if ballot != 0:
                        if n == 0:
                            first = key
                    if (d == domain) & (local // 32 == w):
                        mine = cute.arch.shuffle_sync(slot, local % 32)
                    n += pop_count(ballot)
                if lane == 0:
                    keys[e * self.D + d] = first
                if d == domain:
                    here = n
                cross += Int32((d != home) & (n > 0))
                replicas += n
            if replicas > 0:
                earlier, stripes, on = Int32(0), Int32(1), Int32(0)
                if cross != 0:
                    earlier, stripes, on = local, Int32(self.G), Int32(1)
                elif here > 1 and two_stage[e] != 0:
                    stripes = here
                    for w in cutlass.range_constexpr(words):
                        l = w * 32 + lane
                        earlier += pop_count(bits[w] & cute.arch.vote_ballot_sync(l < local))
                    on = Int32(mine >= 0)
                elif here == 1:
                    on = Int32(mine >= 0)
                else:
                    on = Int32(rank == e // epn)
                begin, end = frame_end(earlier, self.T, stripes), frame_end(earlier + on, self.T, stripes)
                if lane == 0:
                    spans[e] = (Int32(cross != 0) << 31) | (here << self.slot_bits) | (mine + 1)
                    if cutlass.const_expr(len(reverse) != 0):
                        # Shape-independent stripe and reverse inbox address.
                        reverse[0][e] = (Int32(replicas > 1) << 31) | ((earlier * (self.G + 1) + stripes) << 1) | on
                        reverse[1][e] = cross
                    ranges[3 * e], ranges[3 * e + 1], ranges[3 * e + 2] = begin, end, stripes
                    if (home == domain) & (cross != 0):
                        lengths[HOME * self.E + e] = end - begin
                    if home != domain and here > 0:
                        lengths[FOREIGN * self.E + e] = end - begin
                    if (cross == 0) & (here > 1) & (mine >= 0) & (rank != e // epn):
                        lengths[LOCAL_FORWARD * self.E + e] = end - begin
                    if rank == e // epn:
                        lengths[OWNER * self.E + e] = self.T

    @cute.jit
    def frame_lengths(self, rank, keys, spans, stripes_table, ranges, lengths):
        """Repartition the same target set for another projection frame count."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx() - self.first_warp
        tid = (cute.arch.block_idx()[0] * self.warps + warp) * 32 + lane
        domain = rank // self.G
        for e in cutlass.range(tid, self.E, self.blocks * self.warps * 32):
            for role in cutlass.range_constexpr(5):
                lengths[role * self.E + e] = 0
            packed = stripes_table[e] & 0x7FFFFFFF
            if packed != 0:
                earlier = (packed >> 1) // (self.G + 1)
                stripes = (packed >> 1) % (self.G + 1)
                on = packed & 1
                begin = frame_end(earlier, self.T, stripes)
                end = frame_end(earlier + on, self.T, stripes)
                ranges[3 * e], ranges[3 * e + 1], ranges[3 * e + 2] = begin, end, stripes
                own_domain = e // self.slots // self.G == domain
                span = spans[e]
                if own_domain and span < 0:
                    lengths[HOME * self.E + e] = end - begin
                if not own_domain and keys[e * self.D + domain] >= 0:
                    lengths[FOREIGN * self.E + e] = end - begin
                here = (span >> self.slot_bits) & ((1 << self.rail_bits) - 1)
                has_slot = (span & ((1 << self.slot_bits) - 1)) != 0
                if (span >= 0) & (here > 1) & has_slot & (rank != e // self.slots):
                    lengths[LOCAL_FORWARD * self.E + e] = end - begin
                if e // self.slots == rank:
                    lengths[OWNER * self.E + e] = self.T

    @cute.jit
    def offsets(self, spans, lengths, totals, first: cutlass.Constexpr, reverse=()):
        warp, lane = cute.arch.warp_idx() - self.first_warp, cute.arch.lane_idx()
        team = cute.arch.block_idx()[0] * self.warps + warp
        shift = self.slot_bits
        end_row = cutlass.const_expr((6 + int(len(reverse) != 0)) if first else 5)
        for row in cutlass.range(team, end_row, self.blocks * self.warps):
            start, multi = Int32(0), Int32(0)
            for begin in cutlass.range(0, self.E, 32):
                e = begin + lane
                n = Int32(0)
                if e < self.E:
                    if row == 5:
                        n = (spans[e] >> shift) & ((1 << self.rail_bits) - 1)
                    elif row == 6:
                        if cutlass.const_expr(len(reverse) != 0):
                            n = reverse[1][e]
                    else:
                        n = lengths[row*self.E+e]
                if cutlass.const_expr(len(reverse)!=0):
                    if row==6:
                        many = cutlass.Boolean(False)
                        if e<self.E:
                            many = reverse[0][e]<0
                        multi |= Int32(cute.arch.vote_ballot_sync(many)!=0)
                end = warp_prefix(n)
                if e < self.E:
                    if row == 5:
                        spans[e] = spans[e] | ((start + end - n) << (shift + self.rail_bits))
                    elif row == 6:
                        if cutlass.const_expr(len(reverse) != 0):
                            reverse[1][e] = start+end-n
                    else:
                        lengths[row*self.E+e] = start+end-n
                start += cute.arch.shuffle_sync(end, 31)
            if (row < 5) & (lane == 0):
                totals[row] = start
            if cutlass.const_expr(len(reverse) != 0):
                if (row == 6) & (lane == 0):
                    reverse[1][self.E] = start
                    reverse[1][self.E+1] = multi

    @cute.jit
    def record(self, queue, role: cutlass.Constexpr, index, task, home_cell, cell, rail_slot):
        off = 3 * (self.queue_offsets[role] + index)
        queue[off] = task
        if cutlass.const_expr(role == LOCAL_FORWARD or role == OWNER):
            queue[off+1], queue[off+2] = home_cell, rail_slot
        else:
            queue[off+1], queue[off+2] = home_cell, cell

    @cute.jit
    def write_peers(self, e, domain, copies, peers, here, head):
        lane = cute.arch.lane_idx()
        epn = cutlass.const_expr(self.E//self.R)
        if here >= 0:
            before = Int32(0)
            for w in cutlass.range_constexpr((self.G+31)//32):
                l = 32 * w + lane
                s = Int32(-1)
                if l < self.G:
                    s = pool_slot(copies, domain * self.G + l, e, self.slots)
                mask = cute.arch.vote_ballot_sync(s >= 0)
                if s >= 0:
                    peers[head + before + pop_count(mask & ((Uint32(1) << lane) - Uint32(1)))] = l*epn+s
                before += pop_count(mask)

    @cute.jit
    def frames(self, rank, copies, two_stage, keys, spans, peers, stripes_table, ranges, lengths, queue, first: cutlass.Constexpr):
        block = cute.arch.block_idx()[0]
        warp, lane = cute.arch.warp_idx() - self.first_warp, cute.arch.lane_idx()
        epn = cutlass.const_expr(self.E // self.R)
        foreign_stride = cutlass.const_expr((self.T + self.G - 1) // self.G)
        domain, local = rank // self.G, rank % self.G
        for e in cutlass.range(block * self.warps + warp, self.E, self.blocks * self.warps):
            if (stripes_table[e] & 0x7FFFFFFF) != 0:
                span = spans[e]
                mine = (span & ((1 << self.slot_bits) - 1)) - 1
                head = (span & 0x7fffffff) >> (self.slot_bits + self.rail_bits)
                here = keys[e * self.D + domain]
                if cutlass.const_expr(first):
                    self.write_peers(e, domain, copies, peers, here, head)
                    cute.arch.sync_warp()
                owner, home = e // epn, e // epn // self.G
                begin_here, end_here, stripes = ranges[3*e], ranges[3*e+1], ranges[3*e+2]
                if (owner == rank) | (mine >= 0) | (((home == domain) | (here >= 0)) & (begin_here < end_here)):
                    cross = span < 0
                    fan = (span >> self.slot_bits) & ((1 << self.rail_bits) - 1)
                    use_recipients = (not cross) and ((fan == 1) | (two_stage[e] != 0))
                    for frame in cutlass.range(lane, self.T, 32):
                        stripe = ((2*frame+1)*stripes - (frame & 1)) // (2*self.T)
                        rail, slot = stripe, Int32(-1)
                        if use_recipients:
                            key = peers[head + stripe]
                            rail, slot = key // epn, key % epn
                        elif not cross:
                            rail = owner % self.G
                        begin = frame_end(stripe, self.T, stripes)
                        delta = frame - begin
                        source = home*self.G + rail
                        task = e * self.T + frame
                        # Cross-domain frames use scratch. A local forwarder
                        # publishes readiness for a unique final (slot, frame).
                        cell = (e % (self.G*epn)) * foreign_stride + delta
                        if not cross:
                            cell = max(slot, 0) * self.T + frame
                        here_cell = here * foreign_stride + delta
                        rail_slot = rail * epn + max(slot, 0)
                        if (rank == source) & cross:
                            self.record(queue, HOME, lengths[HOME*self.E+e]+delta, task, cell, delta, rail_slot)
                        if (home != domain) & (here >= 0) & (local == rail):
                            self.record(queue, FOREIGN, lengths[FOREIGN*self.E+e]+delta, task, cell, here_cell, rail_slot)
                        if not cross and (rank == source) & (rank != owner) & (fan > 1):
                            self.record(queue, LOCAL_FORWARD, lengths[LOCAL_FORWARD*self.E+e]+delta,
                                        task, cell, 0, rail_slot)
                        if rank == owner:
                            rounds = self.T // stripes
                            pos = delta*stripes + stripe
                            if delta == rounds:
                                pos = rounds*stripes + begin - stripe*rounds
                            self.record(queue, OWNER, lengths[OWNER*self.E+e]+pos, task, cell, 0, rail_slot)

    @cute.jit
    def join(self, bar, tid):
        if cutlass.const_expr(self.first_warp):
            leader = (cute.arch.block_idx()[0] == 0) & (cute.arch.warp_idx() == self.first_warp)
            cross_warp_sync(bar, self.blocks * self.warps, Int32(leader))
        else:
            grid_sync(bar, Int32(self.blocks), tid)

    @cute.jit
    def build_schedule(self, rank, copies, two_stage, outputs, scratch, bar, first: cutlass.Constexpr = True, final: cutlass.Constexpr = False):
        queue, totals, keys, spans, peers = outputs[:5]
        reverse = outputs[5:]
        ranges, lengths = scratch
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(first):
            self.experts(rank, copies, two_stage, keys, spans, ranges, lengths, reverse)
        else:
            self.frame_lengths(rank, keys, spans, reverse[0], ranges, lengths)
        self.join(bar, tid)
        self.offsets(spans, lengths, totals, first, reverse)
        self.join(bar, tid)
        self.frames(rank, copies, two_stage, keys, spans, peers, reverse[0], ranges, lengths, queue, first)
        if cutlass.const_expr(not final):
            self.join(bar, tid)


@dataclass(frozen=True)
class BoundFrames:
    tensors: tuple
    geometry: tuple[int, int, int, int]
    device: int


def validate_bound_frames(frames, expected_type, layout, device, expected_shapes, label):
    expected_geometry = (layout.R, layout.G, layout.E, layout.T)
    if (not isinstance(frames, expected_type)
            or frames.geometry != expected_geometry
            or frames.device != device):
        raise ValueError(
            f"{label} frames must be bound for geometry {expected_geometry} on cuda:{device}"
        )
    if len(frames.tensors) != len(expected_shapes):
        raise ValueError(f"{label} frames have invalid tensor metadata")
    for tensor, shape in zip(frames.tensors, expected_shapes):
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32
                or tensor.device.type != "cuda" or tensor.device.index != device
                or tuple(tensor.shape) != shape or not tensor.is_contiguous()):
            raise ValueError(f"{label} frames have invalid queue or topology tensor")
