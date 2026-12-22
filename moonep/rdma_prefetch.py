"""Scatter for RDMA, remaining local transfers, then gather through one ring.

Every CTA runs up to two independent TMA payload warps (plus independent GIN
submit/drain/receive warps for multi-domain transfers). Network roles never
allocate shared payload.
"""
import functools
import weakref
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import nccl.core.device.cute as nccl_cute
import torch
from cutlass import Int32, Int64, Uint8
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.experimental import iket
from cutlass.cutlass_dsl import T, dsl_user_op
from cuda.bindings import driver as cuda

from ._common import (
    atom_add_relaxed_gpu_s32, bulk_load_stage, cp_async_bulk_s2g,
    grid_sync, ld_acquire_gpu_s32, ld_acquire_sys_s32, ld_relaxed_gpu_s32,
    st_release_sys_s32,
)
from ._launch import compile_kernel, fake_tensor, small_grid_cluster
from .constants import DEFAULT_COMM_SMS
from .nccl_ffi import as_comm, as_window, check_dynamic_smem, fake_comm
from .transport import WindowTensor
from .planning import FOREIGN, HOME, LOCAL_FORWARD, OWNER
from .planning.frame_schedule import BoundFrames, FrameSchedule, validate_bound_frames


# Control flags, publication and rank synchronization.
HEADER = 128
# Per-invocation rail rendezvous, in the otherwise unused control header.
RAIL_READY_OFFSET = 68
PRODUCED, POSTED, RECEIVED = 1, 2, 4
MAX_PAYLOAD_WARPS = 2


@cute.jit
def trace_start(name: cutlass.Constexpr, active=None):
    # Reuse the original frame profiler's fixed lane. Independent thread
    # scheduling can split a warp at a marker after a wait, causing duplicate
    # START events when every active-lane group elects a different issuer.
    token = iket.sentinel_token(name)
    if cutlass.const_expr(active is None):
        if cute.arch.lane_idx() == 0:
            token = iket.range_start(name)
    else:
        if active and cute.arch.lane_idx() == 0:
            token = iket.range_start(name)
    return token


@cute.jit
def trace_end(token, active=None):
    if cutlass.const_expr(active is None):
        iket.range_end(token)
    else:
        if active:
            iket.range_end(token)


@cute.jit
def lsa_join(comm, coop, multicast: cutlass.Constexpr):
    session = nccl_cute.lsa_default(coop, comm, index=0, multimem=multicast,
                                    mm_handle=comm.lsa_multimem)
    session.sync(coop, nccl_cute.MemoryOrder.ACQ_REL)
    session.destroy()


@cute.jit
def leader_rail(comm, coop, gin):
    # LSA rank zero from each physical domain belongs to the same NCCL rail.
    if comm.lsa_rank == 0:
        rail = nccl_cute.rail_gin(coop, gin, comm, index=0)
        rail.sync(coop, nccl_cute.MemoryOrder.ACQ_REL, nccl_cute.GinFenceLevel.NONE)
        rail.destroy()


@cute.jit
def sync_domain_at_entry(comm, barrier, blocks: cutlass.Constexpr, multicast: cutlass.Constexpr):
    tid = cute.arch.thread_idx()[0]
    grid_sync(barrier, Int32(blocks), tid)
    if cute.arch.block_idx()[0] == 0 and cute.arch.warp_idx() == 0:
        lsa_join(comm, nccl_cute.warp(), multicast)
    # All local CTAs use the published headers and tickets after entry.
    grid_sync(barrier, Int32(blocks), tid)


@dsl_user_op
def _relaxed(ptr, *, loc=None, ip=None):
    return Int32(llvm.inline_asm(T.i32(), [ptr], 'ld.relaxed.sys.global.s32 $0, [$1];',
        '=r,l', has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip))


@dsl_user_op
def release_gpu(pointer, value, *, loc=None, ip=None):
    llvm.inline_asm(None,[pointer,Int32(value).ir_value()],
        'st.release.gpu.global.s32 [$0], $1;', 'l,r',has_side_effects=True,
        is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)


@cute.jit
def _acquire_flag(pointer, least, system: cutlass.Constexpr):
    address = pointer.toint().ir_value()
    if cutlass.const_expr(system):
        value = _relaxed(address)
        while value < least:
            value = _relaxed(address)
        ld_acquire_sys_s32(address)
    else:
        value = ld_relaxed_gpu_s32(address)
        while value < least:
            value = ld_relaxed_gpu_s32(address)
        ld_acquire_gpu_s32(address)


@cute.jit
def wait_word(pointer, least):
    if cute.arch.lane_idx() == 0:
        _acquire_flag(pointer, least, True)
    cute.arch.sync_warp()


@cute.jit
def wait_local_word(pointer, least):
    if cute.arch.lane_idx() == 0:
        _acquire_flag(pointer, least, False)
    cute.arch.sync_warp()


@cute.jit
def publish_local_word(pointer, value, bridge_alias: cutlass.Constexpr = False):
    cute.arch.sync_warp()
    if cute.arch.lane_idx() == 0:
        if cutlass.const_expr(bridge_alias):
            cute.arch.fence_proxy('alias')
        release_gpu(pointer.toint().ir_value(), value)


# Ready-flag notification queue.


@cute.jit
def notification_word(notes, slot, ack: cutlass.Constexpr):
    return (notes.iterator+slot*2+1).toint()+Int64(4 if ack else 0)


@cute.jit
def enqueue_ready(notes, producer, sequence, address):
    slot = producer * 2 + sequence % 2
    if sequence >= 2:
        consumed = notification_word(notes, slot, True)
        value = ld_relaxed_gpu_s32(consumed.ir_value())
        while value < sequence - 1:
            value = ld_relaxed_gpu_s32(consumed.ir_value())
        value = ld_acquire_gpu_s32(consumed.ir_value())
    notes[slot * 2] = address
    release_gpu(notification_word(notes, slot, False).ir_value(), sequence + 1)


@cute.jit
def drain_ready(notes, producer, sequence):
    if sequence > 0:
        slot = producer * 2 + (sequence - 1) % 2
        consumed = notification_word(notes, slot, True)
        value = ld_relaxed_gpu_s32(consumed.ir_value())
        while value < sequence:
            value = ld_relaxed_gpu_s32(consumed.ir_value())
        value = ld_acquire_gpu_s32(consumed.ir_value())


@cute.jit
def publish_ready(notes, producers: cutlass.Constexpr):
    # One lane per producer warp. Acquire every available completed-frame
    # notification, bridge the cohort once, then publish its READY flags.
    lane = cute.arch.lane_idx()
    rounds = cutlass.const_expr((producers + 31) // 32)
    sequences = cute.make_rmem_tensor(rounds, Int32)
    finished = cute.make_rmem_tensor(rounds, Int32)
    sequences.fill(0)
    finished.fill(0)
    remaining = Int32((producers + 31 - lane) // 32)
    active = cute.arch.warp_redux_sync(remaining, "max")
    while active > 0:
        for turn in cutlass.range_constexpr(rounds):
            producer = lane + turn * 32
            sequence = sequences[turn]
            slot = producer * 2 + sequence % 2
            address = Int64(0)
            available = Int32(0)
            if producer < producers and finished[turn] == 0:
                value = ld_relaxed_gpu_s32(notification_word(notes, slot, False).ir_value())
                if value >= sequence + 1:
                    # Acquire only an available record. Polling unavailable
                    # records must not repeatedly invalidate this SM's L1.
                    value = ld_acquire_gpu_s32(notification_word(notes, slot, False).ir_value())
                    if value >= sequence + 1:
                        address = notes[slot * 2]
                        available = Int32(1)
            cohort = cute.arch.warp_redux_sync(available, "max")
            if cohort != 0:
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.fence_proxy('alias')
                cute.arch.sync_warp()
                if available != 0:
                    if address != 0:
                        st_release_sys_s32(address.ir_value(), Int32(1))
                    else:
                        finished[turn] = 1
                        remaining -= 1
                    release_gpu(notification_word(notes, slot, True).ir_value(), sequence + 1)
                    sequences[turn] = sequence + 1
        active = cute.arch.warp_redux_sync(remaining, "max")
    cute.arch.sync_warp()


# Kernel scheduling and GIN transport.

POOL_READY = 7


def _control_layout(layout, groups):
    words = (8 * MAX_PAYLOAD_WARPS * layout.blocks + layout.frame_capacity + layout.foreign_capacity
             + layout.slots * layout.T + groups)
    offsets_start = (HEADER + words * 4 + 127) // 128 * 128
    return words, offsets_start


def _base_words(width, projections):
    # Per peer, store the control, scratch and destination pool addresses.
    return (2 + projections) * width


def _pipeline_layout(ranks, width, sizes, frame_bytes, capacity, slots, blocks):
    if capacity is None:
        capacity = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    # Partition SMEM into up to two independent payload-warp pipelines of
    # `stages` 16 KiB tiles + `stages` mbarriers, matching SmemAllocator order.
    # Use two payload warps on wide domains when the producers fit in one
    # publish_ready round. Otherwise keep a deeper ring for a single warp.
    tile = min(16384, frame_bytes)
    bases = _base_words(width, len(sizes)) * 8
    row_table_words = (3 * slots + 2) if 0 < slots <= 256 else 0
    desc = 128 if ranks > width else 0
    use_dual = ranks == width or (blocks <= 16 and width > 16)
    candidates = (MAX_PAYLOAD_WARPS, 1) if use_dual else (1,)
    for payload_warps in candidates:
        max_stages = 7 if payload_warps == 2 else 13
        for stages in range(max_stages, 0, -1):
            total_stages = payload_warps * stages
            header = (desc + bases + total_stages * 8 + row_table_words * 4 + 127) // 128 * 128
            smem = header + total_stages * tile
            if smem <= capacity:
                return stages, tile, desc, payload_warps, row_table_words, smem
    raise ValueError(f"One RDMA prefetch tile exceeds the {capacity}-byte shared-memory budget")


class RdmaPrefetchKernel(FrameSchedule):
    THREADS = 192

    def __init__(self, R, G, E, T, sizes, frame_bytes, blocks, signal_base, groups, multicast,
                 paged=False, *, ring=None):
        self.threads = 96 if R == G else self.THREADS
        super().__init__(R, G, E, T, blocks, self.threads)
        self.multicast = multicast
        self.cluster = small_grid_cluster(blocks)
        self.paged = paged
        self.sizes, self.frame_bytes, self.signal_base = sizes, frame_bytes, signal_base
        self.groups = groups
        self.projections = len(sizes)
        self.base_words = _base_words(G, self.projections)
        self.rail_stride = (self.T + self.G - 1) // self.G
        self.control_words, self.offsets_start = _control_layout(self, groups)
        if ring is None:
            ring = _pipeline_layout(R, G, sizes, frame_bytes, None, self.slots, self.blocks)
        self.stages, self.tile, self.descriptor_bytes, self.payload_warps, self.row_table_words, self.smem = ring
        self.producers = self.blocks * self.payload_warps

    @cute.jit
    def init_bases(self, bases, pools, scratch, control, tid,
                   scratch_offset=Int64(0), control_offset=Int64(0)):
        for peer in cutlass.range(tid, self.G, self.threads):
            base = cute.make_ptr(Int64, control.lsa_pointer(control_offset, peer))
            bases[peer] = base.toint()
            bases[self.G + peer] = cute.make_ptr(Uint8, scratch.lsa_pointer(scratch_offset, peer)).toint()
            peer_offsets = control.tensor(Int64, cute.make_layout(self.projections),
                                          offset=control_offset + Int64(self.offsets_start) + Int64(peer)*self.projections*8)
            for p in cutlass.range_constexpr(self.projections):
                address = pools[p].lsa_pointer(peer_offsets[p], peer)
                bases[(2 + p) * self.G + peer] = cute.make_ptr(Uint8, address).toint()

    @cute.jit
    def entry(self, queue, role: cutlass.Constexpr, i):
        # FrameSchedule.record stores (task, home cell, role-specific value).
        table, starts = queue
        offset = 3 * (self.queue_offsets[role] + starts[role] + i)
        return table[offset], table[offset + 1], table[offset + 2]

    @cute.jit
    def staging_cell(self, task, cell, edges, receive: cutlass.Constexpr = False):
        # Every rail uses the same page slot for this expert. Logical send
        # and receive cells still select their original flags and GIN teams.
        if cutlass.const_expr(not self.paged):
            return cell + (self.frame_capacity if cutlass.const_expr(receive) else 0)
        return (edges[task // self.T] % self.staging_slots) * self.rail_stride + cell % self.rail_stride

    @cute.jit
    def page_boundary(self, table, role: cutlass.Constexpr, count, edges, first_slot):
        # All four populated queues are sorted by expert.
        lo, hi = Int32(0), count
        while lo < hi:
            mid = lo + (hi - lo) // 2
            task = table[3 * (self.queue_offsets[role] + mid)]
            if edges[task // self.T] < first_slot:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @cute.jit
    def flag_index(self, kind: cutlass.Constexpr, task, cell):
        notify = cutlass.const_expr(8 * MAX_PAYLOAD_WARPS * self.blocks)
        if cutlass.const_expr(kind == PRODUCED):
            return notify + cell
        if cutlass.const_expr(kind == RECEIVED):
            return notify + self.frame_capacity + cell
        local_bank = cutlass.const_expr(notify + self.frame_capacity + self.foreign_capacity)
        if cutlass.const_expr(kind == POOL_READY):
            return local_bank + cell
        return local_bank + self.slots * self.T + task

    @cute.jit
    def ready(self, bases, peer, kind: cutlass.Constexpr, task, cell):
        index = self.flag_index(kind, task, cell)
        return cute.make_ptr(Int32, bases[peer%self.G] + HEADER + Int64(index)*4,
                             cute.AddressSpace.gmem, assumed_align=4)

    @cute.jit
    def __call__(self, comm, local, pools, scratch, scratch_offset: Int64, control, control_offset: Int64,
                 offsets, schedule, barrier: cute.Tensor, stream: cuda.CUstream):
        self.kernel(as_comm(comm), tuple(t.iterator.toint() for t in local),
                    tuple(as_window(w) for w in pools), as_window(scratch), scratch_offset,
                    as_window(control), control_offset,
                    offsets, tuple(t.iterator for t in schedule), barrier.iterator).launch(
            grid=(self.blocks, 1, 1), block=(self.threads, 1, 1), smem=self.smem,
            stream=stream, cooperative=True, cluster=self.cluster)

    @cute.kernel
    def kernel(self, comm, local, pools, scratch, scratch_offset, control, control_offset, offsets, schedule, barrier):
        table = cute.make_tensor(schedule[3], cute.make_layout(3*(self.queue_offsets[OWNER]+self.slots*self.T)))
        if cutlass.const_expr(self.paged):
            edges = cute.make_tensor(schedule[4], cute.make_layout(self.E + 2))
        else:
            edges = None
        totals = cute.make_tensor(schedule[-1], cute.make_layout(5))
        allocator = utils.SmemAllocator()
        descriptor = Int64(0)
        if cutlass.const_expr(self.descriptor_bytes != 0):
            desc_buf = allocator.allocate(self.descriptor_bytes, byte_alignment=64)
            descriptor = llvm.addrspacecast(ir.Type.parse("!llvm.ptr"), desc_buf.to_llvm_ptr())
        bases = allocator.allocate_tensor(Int64, cute.make_layout(self.base_words), byte_alignment=16)
        bars = allocator.allocate_array(Int64, num_elems=self.payload_warps * self.stages)
        row_table = None
        if cutlass.const_expr(self.row_table_words != 0):
            row_table = allocator.allocate_tensor(Int32, cute.make_layout(self.row_table_words), byte_alignment=4)
        storage = allocator.allocate_tensor(Uint8, cute.make_layout(self.payload_warps * self.stages * self.tile), byte_alignment=128)
        shared = (bases, bars, storage, descriptor, row_table)
        if cutlass.const_expr(not self.paged):
            self.transfer_page(comm, local, pools, scratch, scratch_offset, control, control_offset,
                               offsets, schedule, barrier, (table, (0,)*5), totals, edges, shared, False)
        elif edges[self.E] <= self.staging_slots:
            self.transfer_page(comm, local, pools, scratch, scratch_offset, control, control_offset,
                               offsets, schedule, barrier, (table, (0,)*5), totals, edges, shared, False)
        else:
            pages = cutlass.max(Int32(1), (edges[self.E] + self.staging_slots - 1) // self.staging_slots)
            for page in cutlass.range(pages, unroll=1):
                starts, counts = (), ()
                for role in cutlass.range_constexpr(5):
                    lo, hi = Int32(0), totals[role]
                    if page > 0:
                        lo = self.page_boundary(table, role, hi, edges, page*self.staging_slots)
                    if page + 1 < pages:
                        hi = self.page_boundary(table, role, hi, edges, (page+1)*self.staging_slots)
                    starts += (lo,)
                    counts += (hi-lo,)
                self.transfer_page(comm, local, pools, scratch, scratch_offset, control, control_offset,
                                   offsets, schedule, barrier, (table, starts), counts, edges, shared,
                                   page + 1 < pages)

    @cute.jit
    def local_fanout(self, span):
        return (span >> self.slot_bits) & ((1 << self.rail_bits) - 1)

    @cute.jit
    def local_peer_start(self, span):
        return (span & 0x7fffffff) >> (self.slot_bits + self.rail_bits)

    @cute.jit
    def copy_span(self, shared, sequence, source, destination, length, targets=(), projection: cutlass.Constexpr = 0,
                  row_offset=0, skip_local: cutlass.Constexpr = False, first_tile=0, stop_tile=None):
        """Each issuing lane owns a tile and tracks its own TMA load phase."""
        storage_ptr, bars = shared
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(stop_tile is None):
            stop_tile = Int32((length + self.tile - 1) // self.tile)
        if lane < self.stages:
            tile = storage_ptr + lane * self.tile
            full = bars + lane
            for index in cutlass.range(first_tile + lane, stop_tile, self.stages, unroll=1):
                offset = Int64(index) * self.tile
                nbytes = Int32(cutlass.min(Int64(self.tile), length - offset))
                # The load may overwrite this lane's tile as soon as its previous
                # stores have consumed it. READY below waits for destination completion.
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                bulk_load_stage(tile, source + offset, nbytes, full)
                cute.arch.mbarrier_wait(full, sequence & 1)
                if cutlass.const_expr(len(targets) != 0):
                    bases, peers, first, count, local_rank = targets
                    for i in cutlass.range(count, unroll=1):
                        target = peers[first + i]
                        peer, slot = target // self.slots, target % self.slots
                        if not skip_local or peer != local_rank:
                            pool = bases[(2 + projection) * self.G + peer]
                            addr = pool + Int64(slot) * self.sizes[projection] + row_offset + offset
                            cp_async_bulk_s2g(tile.toint().ir_value(), addr.ir_value(), nbytes.ir_value())
                else:
                    cp_async_bulk_s2g(tile.toint().ir_value(), (destination + offset).ir_value(), nbytes.ir_value())
                cute.arch.cp_async_bulk_commit_group()
                sequence += 1
        return sequence

    @cute.jit
    def frame_projection(self, frame, p: cutlass.Constexpr):
        projection_start = cutlass.const_expr(sum(self.sizes[:p]))
        frame_start = Int64(frame) * self.frame_bytes
        begin = cutlass.max(Int64(projection_start), frame_start)
        end = cutlass.min(Int64(projection_start + self.sizes[p]), frame_start + self.frame_bytes)
        return begin - projection_start, begin - frame_start, end - begin

    @cute.jit
    def _steal_next(self, cursor):
        idx = Int32(0)
        if cute.arch.lane_idx() == 0:
            idx = atom_add_relaxed_gpu_s32(cursor, Int32(1))
        return cute.arch.shuffle_sync(idx, 0)

    @cute.jit
    def fanout_frame(self, shared, sequence, frame, source, targets, from_scratch: cutlass.Constexpr,
                     piece_idx, piece_bytes):
        frame_start = Int64(frame) * self.frame_bytes
        piece_start = frame_start + Int64(piece_idx) * Int64(piece_bytes)
        piece_end = cutlass.min(frame_start + self.frame_bytes, piece_start + Int64(piece_bytes))
        for p in cutlass.range_constexpr(self.projections):
            projection_start = cutlass.const_expr(sum(self.sizes[:p]))
            begin = cutlass.max(Int64(projection_start), piece_start)
            end = cutlass.min(Int64(projection_start + self.sizes[p]), piece_end)
            within_row, within_frame, length = begin - projection_start, begin - frame_start, end - begin
            if length > 0:
                if cutlass.const_expr(from_scratch):
                    addr = source + within_frame
                else:
                    addr = source[p] + within_row
                sequence = self.copy_span(shared, sequence, addr, Int64(0), length, targets,
                                          p, within_row, skip_local=not from_scratch)
        return sequence

    @cute.jit
    def _wait_forward_row(self, bases, spans, task, cell, packed, local_rank):
        wait_word(self.ready(bases, local_rank, POOL_READY, task, cell), 1)
        cute.arch.fence_proxy('async.global')
        span = spans[task // self.T]
        return task % self.T, self.local_peer_start(span), self.local_fanout(span), packed % self.slots

    @cute.jit
    def _wait_gather_row(self, bases, queue, spans, edges, role: cutlass.Constexpr, row, local_rank):
        rec = self.entry(queue, role, row)
        task, span = rec[0], spans[rec[0] // self.T]
        fan = self.local_fanout(span)
        src = Int64(0)
        if fan > 0:
            if cutlass.const_expr(role == HOME):
                cell = rec[1]
                wait_word(self.ready(bases, local_rank, PRODUCED, task, cell), 1)
            else:
                cell = rec[2]
                wait_local_word(self.ready(bases, local_rank, RECEIVED, task, cell), 1)
            cute.arch.fence_proxy('async.global')
            index = self.staging_cell(task, cell, edges, receive=role == FOREIGN)
            src = bases[self.G + local_rank] + Int64(index) * self.frame_bytes
        return task % self.T, self.local_peer_start(span), fan, src

    @cute.jit
    def _exec_direct_chunk(self, shared, sequence, local, bases, queue, spans, peers, row_table,
                           n_own, local_rank, idx):
        proj_tiles = tuple((s + self.tile - 1) // self.tile for s in self.sizes)
        proj_chunks = tuple((t + self.stages - 1) // self.stages for t in proj_tiles)
        chunks_per_expert = cutlass.const_expr(sum(proj_chunks))
        target_ord = idx // chunks_per_expert
        rem = idx % chunks_per_expert
        owner, is_leaf, extra = Int32(-1), cutlass.Boolean(False), Int32(0)
        if cutlass.const_expr(self.row_table_words != 0):
            d0 = row_table[2 + self.slots + 2 * target_ord]
            extra = row_table[2 + self.slots + 2 * target_ord + 1]
            owner = d0 >> 1
            is_leaf = (d0 & 1) != 0
        else:
            ord_i = Int32(0)
            for row in cutlass.range(n_own, unroll=1):
                item0 = self.entry(queue, OWNER, row * self.T)
                expert = item0[0] // self.T
                span = spans[expert]
                if span >= 0:
                    fan = self.local_fanout(span)
                    peer = item0[2] // self.slots
                    leaf = fan == 1 and peer != local_rank
                    bcast = fan > 1 and peer == local_rank
                    if leaf or bcast:
                        if ord_i == target_ord:
                            owner = expert % self.slots
                            is_leaf = leaf
                            extra = item0[2] if leaf else span
                        ord_i += Int32(1)
        if owner >= 0:
            for p in cutlass.range_constexpr(self.projections):
                c_off = cutlass.const_expr(sum(proj_chunks[:p]))
                c_cnt = cutlass.const_expr(proj_chunks[p])
                if rem >= c_off and rem < c_off + c_cnt:
                    size = cutlass.const_expr(self.sizes[p])
                    tiles = cutlass.const_expr(proj_tiles[p])
                    first = (rem - c_off) * self.stages
                    limit = cutlass.min(Int32(tiles), first + self.stages)
                    src = local[p] + Int64(owner) * size
                    if is_leaf:
                        peer, slot = extra // self.slots, extra % self.slots
                        dst = bases[(2 + p) * self.G + peer] + Int64(slot) * size
                        sequence = self.copy_span(shared, sequence, src, dst, Int64(size),
                                                  first_tile=first, stop_tile=limit)
                    else:
                        fan = self.local_fanout(extra)
                        targets = (bases, peers, self.local_peer_start(extra), fan, local_rank)
                        sequence = self.copy_span(shared, sequence, src, Int64(0), Int64(size),
                                                  targets, p, Int64(0), skip_local=True,
                                                  first_tile=first, stop_tile=limit)
        return sequence

    @cute.jit
    def complete_frame(self, notes, producer, ticket, ready):
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            enqueue_ready(notes, producer, ticket, ready)
        return ticket + 1

    @cute.jit
    def lane_payload(self, local, bases, storage, bars, row_table, queue, counts, spans, peers, edges, rank, notes, cursors):
        block, warp = cute.arch.block_idx()[0], cute.arch.warp_idx()
        local_rank = rank % self.G
        pid = block * self.payload_warps + warp
        n_workers = cutlass.const_expr(self.producers)
        is_w0 = warp == 0
        warp_storage = storage.iterator + warp * (self.stages * self.tile)
        warp_bars = bars + warp * self.stages
        shared = (warp_storage, warp_bars)
        sequence, ticket = Int32(0), Int32(0)
        n_own = counts[OWNER] // self.T
        start_cta = cutlass.const_expr(
            self.groups if self.groups < self.blocks - 1 else (1 if self.blocks > 1 else 0)
        )
        start_worker = cutlass.const_expr(start_cta * self.payload_warps)
        gather_piece = cutlass.const_expr(min(self.frame_bytes, self.stages * self.tile))
        gather_pieces = cutlass.const_expr((self.frame_bytes + gather_piece - 1) // gather_piece)
        coarse_piece = cutlass.const_expr(min(self.frame_bytes, 2 * gather_piece))
        coarse_pieces = cutlass.const_expr((self.frame_bytes + coarse_piece - 1) // coarse_piece)
        cute.arch.fence_proxy('alias')
        cute.arch.fence_proxy('async.global')
        # Phase 0: Every owner publishes its outgoing cross-domain frames first
        # in exact expert-major order across all payload warps.
        if cutlass.const_expr(self.D > 1):
            timer = trace_start("prefetch.scatter", is_w0)
            scatter_cursor = Int32(start_worker)
            for row in cutlass.range(n_own, unroll=1):
                item = self.entry(queue, OWNER, row * self.T)
                expert = item[0] // self.T
                span = spans[expert]
                if span < 0:
                    owner = expert % self.slots
                    sources = tuple(local[p] + Int64(owner) * self.sizes[p] for p in range(self.projections))
                    first_j = (pid - scatter_cursor + n_workers) % n_workers
                    for j in cutlass.range(first_j, self.T, n_workers, unroll=1):
                        task, cell, packed = self.entry(queue, OWNER, row * self.T + j)
                        frame, relay = task % self.T, packed // self.slots
                        for p in cutlass.range_constexpr(self.projections):
                            within_row, within_frame, length = self.frame_projection(frame, p)
                            if length > 0:
                                src = sources[p] + within_row
                                index = self.staging_cell(task, cell, edges)
                                dst = bases[self.G + relay] + Int64(index) * self.frame_bytes + within_frame
                                sequence = self.copy_span(shared, sequence, src, dst, length)
                        ticket = self.complete_frame(
                            notes, pid, ticket, self.ready(bases, relay, PRODUCED, task, cell).toint()
                        )
                    scatter_cursor = (scatter_cursor + self.T) % n_workers
            trace_end(timer, is_w0)
        # Phase 1: Dynamically stolen wave-interleaved local two-stage relays
        # (fan > 1, relay != local_rank), then dynamically stolen leaf unicasts
        # (fan == 1) and direct fanouts (two_stage == 0), then dynamic LOCAL_FORWARD.
        timer = trace_start("prefetch.local", is_w0)
        if cutlass.const_expr(self.row_table_words != 0):
            n_multi = row_table[0]
            n_direct = row_table[1]
        else:
            n_multi, n_direct = Int32(0), Int32(0)
            for row in cutlass.range(n_own, unroll=1):
                item0 = self.entry(queue, OWNER, row * self.T)
                sp = spans[item0[0] // self.T]
                if sp >= 0:
                    fan = self.local_fanout(sp)
                    peer = item0[2] // self.slots
                    if fan > 1 and peer != local_rank:
                        n_multi += Int32(1)
                    elif (fan == 1 and peer != local_rank) or (fan > 1 and peer == local_rank):
                        n_direct += Int32(1)
        if n_multi > 0:
            total_multi = n_multi * Int32(self.T)
            multi_cursor = (cursors + 3).toint().ir_value()
            claiming = cutlass.Boolean(True)
            while claiming:
                idx = self._steal_next(multi_cursor)
                if idx >= total_multi:
                    claiming = cutlass.Boolean(False)
                else:
                    j = idx // n_multi
                    target_ord = idx % n_multi
                    target_row, owner = Int32(-1), Int32(0)
                    if cutlass.const_expr(self.row_table_words != 0):
                        info = row_table[2 + target_ord]
                        target_row, owner = info >> 16, info & 0xFFFF
                    else:
                        ord_i = Int32(0)
                        for row in cutlass.range(n_own, unroll=1):
                            item0 = self.entry(queue, OWNER, row * self.T)
                            expert = item0[0] // self.T
                            span = spans[expert]
                            if span >= 0 and self.local_fanout(span) > 1 and item0[2] // self.slots != local_rank:
                                if ord_i == target_ord:
                                    target_row, owner = row, expert % self.slots
                                ord_i += Int32(1)
                    if target_row >= 0:
                        sources = tuple(local[p] + Int64(owner) * self.sizes[p] for p in range(self.projections))
                        task, cell, packed = self.entry(queue, OWNER, target_row * self.T + j)
                        frame, relay, slot = task % self.T, packed // self.slots, packed % self.slots
                        if relay != local_rank:
                            for p in cutlass.range_constexpr(self.projections):
                                within_row, _, length = self.frame_projection(frame, p)
                                if length > 0:
                                    src = sources[p] + within_row
                                    dst = bases[(2 + p) * self.G + relay] + Int64(slot) * self.sizes[p] + within_row
                                    sequence = self.copy_span(shared, sequence, src, dst, length)
                            ticket = self.complete_frame(
                                notes, pid, ticket, self.ready(bases, relay, POOL_READY, task, cell).toint()
                            )
        if n_direct > 0:
            proj_tiles = tuple((s + self.tile - 1) // self.tile for s in self.sizes)
            proj_chunks = tuple((t + self.stages - 1) // self.stages for t in proj_tiles)
            chunks_per_expert = cutlass.const_expr(sum(proj_chunks))
            total_chunks = n_direct * Int32(chunks_per_expert)
            direct_cursor = (cursors + 4).toint().ir_value()
            claiming = cutlass.Boolean(True)
            while claiming:
                idx = self._steal_next(direct_cursor)
                if idx >= total_chunks:
                    claiming = cutlass.Boolean(False)
                else:
                    sequence = self._exec_direct_chunk(
                        shared, sequence, local, bases, queue, spans, peers, row_table,
                        n_own, local_rank, idx
                    )
        n_fwd = counts[LOCAL_FORWARD]
        if n_fwd > 0:
            if cutlass.const_expr(gather_pieces > 1 and self.D == 1):
                fine = n_fwd * Int32(coarse_pieces) < Int32(n_workers)
                pieces = Int32(gather_pieces) if fine else Int32(coarse_pieces)
                pbytes = Int32(gather_piece) if fine else Int32(coarse_piece)
            else:
                split = cutlass.const_expr(gather_pieces > 1) and n_fwd * 2 <= n_workers
                pieces = Int32(gather_pieces) if split else Int32(1)
                pbytes = Int32(gather_piece) if split else Int32(self.frame_bytes)
            total_pieces = Int32(n_fwd) * pieces
            fwd_cursor = cursors.toint().ir_value()
            prev_row = Int32(-1)
            f_frame, f_head, f_fan, f_slot = Int32(0), Int32(0), Int32(0), Int32(0)
            claiming = cutlass.Boolean(True)
            while claiming:
                idx = self._steal_next(fwd_cursor)
                if idx >= total_pieces:
                    claiming = cutlass.Boolean(False)
                else:
                    row = idx // pieces
                    if row != prev_row:
                        task, cell, packed = self.entry(queue, LOCAL_FORWARD, row)
                        f_frame, f_head, f_fan, f_slot = self._wait_forward_row(
                            bases, spans, task, cell, packed, local_rank
                        )
                        prev_row = row
                    sources = tuple(
                        bases[(2 + p) * self.G + local_rank] + Int64(f_slot) * self.sizes[p]
                        for p in range(self.projections)
                    )
                    targets = (bases, peers, f_head, f_fan, local_rank)
                    sequence = self.fanout_frame(
                        shared, sequence, f_frame, sources, targets, False, idx % pieces, pbytes
                    )
        trace_end(timer, is_w0)
        if cutlass.const_expr(self.D > 1):
            for role in cutlass.range_constexpr(2):
                timer = trace_start(
                    "prefetch.gather.home" if cutlass.const_expr(role == HOME) else "prefetch.gather.foreign",
                    is_w0,
                )
                n_rows = counts[role]
                if n_rows > 0:
                    if cutlass.const_expr(self.G >= 32):
                        split = cutlass.const_expr(gather_pieces > 1) and n_rows <= n_workers
                    else:
                        split = cutlass.const_expr(gather_pieces > 1) and n_rows * 2 <= n_workers
                    pieces = Int32(gather_pieces) if split else Int32(1)
                    pbytes = Int32(gather_piece) if split else Int32(self.frame_bytes)
                    role_cursor = (cursors + (1 + role)).toint().ir_value()
                    total_pieces = Int32(n_rows) * pieces
                    prev_row = Int32(-1)
                    g_frame, g_head, g_fan, g_src = Int32(0), Int32(0), Int32(0), Int64(0)
                    claiming = cutlass.Boolean(True)
                    while claiming:
                        idx = self._steal_next(role_cursor)
                        if idx >= total_pieces:
                            claiming = cutlass.Boolean(False)
                        else:
                            row = idx // pieces
                            if row != prev_row:
                                g_frame, g_head, g_fan, g_src = self._wait_gather_row(
                                    bases, queue, spans, edges, role, row, local_rank
                                )
                                prev_row = row
                            if g_fan > 0:
                                targets = (bases, peers, g_head, g_fan, local_rank)
                                sequence = self.fanout_frame(
                                    shared, sequence, g_frame, g_src, targets, True, idx % pieces, pbytes
                                )
                trace_end(timer, is_w0)
        ticket = self.complete_frame(notes, pid, ticket, Int64(0))
        if cute.arch.lane_idx() == 0:
            drain_ready(notes, pid, ticket)

    @cute.jit
    def transfer_page(self, comm, local, pools, scratch, scratch_offset, control, control_offset,
                      offsets, schedule, barrier, queue, prefix, edges, shared, reuse):
        tensor = lambda ptr, count: cute.make_tensor(ptr, cute.make_layout(count))
        positions = tensor(schedule[0], self.E*self.D)
        peer_counts = tensor(schedule[1], self.E)
        peers = tensor(schedule[2], self.G*self.slots)
        prefetch_iket_token = trace_start("prefetch")
        entry_iket_token = trace_start("prefetch.entry")
        reset_iket_token = trace_start("prefetch.entry.reset")
        tid,block = cute.arch.thread_idx()[0],cute.arch.block_idx()[0]
        warp,lane = cute.arch.warp_idx(),cute.arch.lane_idx()
        rank,domain = comm.rank,comm.rank//self.G
        nhome, nforeign = prefix[HOME], prefix[FOREIGN]
        nowner, nforward = prefix[OWNER], prefix[LOCAL_FORWARD]
        reset_words = cutlass.const_expr(self.control_words)
        reset = control.tensor(Int32,cute.make_layout(reset_words),offset=control_offset+Int64(HEADER))
        if tid < self.payload_warps:
            notifications = control.tensor(Int64, cute.make_layout(self.producers * 4), offset=control_offset + Int64(HEADER))
            producer = block * self.payload_warps + tid
            notifications[producer * 4 + 1] = 0
            notifications[producer * 4 + 3] = 0
        # Only these prepared queues have live flag readers in this invocation.
        # The entry LSA publishes these flag resets to their in-domain peers.
        if cutlass.const_expr(self.D > 1):
            for role in cutlass.range_constexpr(2):
                count = nhome if role == 0 else nforeign
                queue_role = cutlass.const_expr(HOME if role == 0 else FOREIGN)
                kind = cutlass.const_expr(PRODUCED if role == 0 else RECEIVED)
                for i in cutlass.range(block * self.threads + tid, count, self.blocks * self.threads):
                    rec = self.entry(queue, queue_role, i)
                    cell = rec[1] if cutlass.const_expr(role == 0) else rec[2]
                    reset[self.flag_index(kind, rec[0], cell)] = 0
            if block < self.groups and tid == 0:
                reset[self.flag_index(POSTED, block, block)] = 0
        for i in cutlass.range(block * self.threads + tid, nforward, self.blocks * self.threads):
            rec = self.entry(queue, LOCAL_FORWARD, i)
            reset[self.flag_index(POOL_READY, rec[0], rec[1])] = 0
        # Push one contiguous offset row to each in-domain peer so all its CTAs
        # initialize pool bases from local memory instead of remote NVLink loads.
        offset_row = control_offset + Int64(self.offsets_start) + Int64(rank % self.G)*self.projections*8
        for offset_peer in cutlass.range(block, self.G, self.blocks):
            ptr = cute.make_ptr(Int64, control.lsa_pointer(offset_row, offset_peer))
            peer_offsets = cute.make_tensor(ptr, cute.make_layout(self.projections))
            for p in cutlass.range_constexpr(self.projections):
                if tid == p:
                    peer_offsets[p] = offsets[p]
        if block == 0:
            if tid < 5:
                control.tensor(Int32, cute.make_layout(5), offset=control_offset)[tid] = 0
            if cutlass.const_expr(self.D > 1):
                if tid == 7:
                    control.tensor(Int32,cute.make_layout(1),offset=control_offset+Int64(RAIL_READY_OFFSET))[0]=0
        if block < self.groups:
            if cutlass.const_expr(self.D>1):
                if warp == 2:
                    gin = comm.gin(nccl_cute.GinBackendMask.ALL, block)
                    if lane == 0:
                        gin.reset_counter(counter=0)
                    for home in cutlass.range(lane, self.D, 32):
                        gin.reset_signal(signal=self.signal_base + home)
        cute.arch.fence_proxy('alias')
        trace_end(reset_iket_token)
        sync_iket_token = trace_start("prefetch.entry.sync")
        # Headers, produced/received flags and notification tickets are local
        # to an LSA domain. Only network submission needs the far rail's reset.
        sync_domain_at_entry(comm, barrier, self.blocks, self.multicast)
        trace_end(sync_iket_token)
        bases_iket_token = trace_start("prefetch.entry.bases")
        bases, bars, storage, descriptor, row_table = shared
        ready_addresses = control.tensor(Int64, cute.make_layout(self.producers * 4), offset=control_offset + Int64(HEADER))
        self.init_bases(bases, pools, scratch, control, tid, scratch_offset, control_offset)
        if tid < self.payload_warps * self.stages:
            cute.arch.mbarrier_init(bars + tid, 1)
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.row_table_words != 0):
            if tid == 0:
                n_own = nowner // self.T
                local_rank = rank % self.G
                nm, nd = Int32(0), Int32(0)
                for row in cutlass.range(n_own, unroll=1):
                    item0 = self.entry(queue, OWNER, row * self.T)
                    expert = item0[0] // self.T
                    sp = peer_counts[expert]
                    if sp >= 0:
                        fan = self.local_fanout(sp)
                        packed = item0[2]
                        peer = packed // self.slots
                        owner = expert % self.slots
                        if fan > 1 and peer != local_rank:
                            row_table[2 + nm] = (row << 16) | owner
                            nm += Int32(1)
                        elif (fan == 1 and peer != local_rank) or (fan > 1 and peer == local_rank):
                            is_leaf = Int32(1) if fan == 1 else Int32(0)
                            row_table[2 + self.slots + 2 * nd] = (owner << 1) | is_leaf
                            row_table[2 + self.slots + 2 * nd + 1] = packed if is_leaf != 0 else sp
                            nd += Int32(1)
                row_table[0] = nm
                row_table[1] = nd
        cute.arch.barrier()
        trace_end(bases_iket_token)
        cursors = cute.make_ptr(Int32, control.local_pointer(control_offset))
        trace_end(entry_iket_token)
        if warp < self.payload_warps:
            self.lane_payload(
                local, bases, storage, bars, row_table, queue, prefix, peer_counts, peers, edges, rank,
                ready_addresses, cursors,
            )
        elif warp == cutlass.const_expr(2 if self.D == 1 else 5):
            publish_iket_token = trace_start("prefetch.publish")
            if block == self.blocks - 1:
                publish_ready(ready_addresses, self.producers)
            trace_end(publish_iket_token)
        elif block < self.groups:
            if cutlass.const_expr(self.D>1):
                if warp == 2:
                    send_iket_token = trace_start("prefetch.send")
                    gin = comm.gin(nccl_cute.GinBackendMask.ALL, block)
                    coop=nccl_cute.warp()
                    completed=Int32(0)
                    rail_ready = cute.make_ptr(Int32, control.local_pointer(control_offset + Int64(RAIL_READY_OFFSET)))
                    wait_local_word(rail_ready, 1)
                    first_ready_iket_token = trace_start("prefetch.send.first_ready")
                    first_put_iket_token = iket.sentinel_token("prefetch.send.first_put")
                    for i in cutlass.range(nhome):
                        task, cell, delta = self.entry(queue, HOME, i)
                        # Local-only frames never block an outgoing network FIFO.
                        if cell % self.groups == block:
                            wait_word(self.ready(bases,rank,PRODUCED,task,cell), 1)
                            if completed == 0:
                                trace_end(first_ready_iket_token)
                            remaining = Int64(sum(self.sizes)) - Int64(task % self.T) * self.frame_bytes
                            count = Int32(cutlass.min(Int64(self.frame_bytes), remaining))
                            slot = self.staging_cell(task, cell, edges)
                            buf = scratch.tensor(Uint8, cute.make_layout(count),
                                                 offset=scratch_offset + Int64(slot) * self.frame_bytes)
                            for step in cutlass.range(1, self.D):
                                d = (domain + step) % self.D
                                key = positions[(task // self.T) * self.D + d]
                                if key >= 0:
                                    dest = buf
                                    if cutlass.const_expr(not self.paged):
                                        # Match FOREIGN's destination cell in FrameSchedule.frames.
                                        receive_cell = key * self.rail_stride + delta
                                        dest = scratch.tensor(
                                            Uint8, cute.make_layout(count),
                                            offset=scratch_offset + Int64(self.frame_capacity + receive_cell) * self.frame_bytes,
                                        )
                                    if completed == 0:
                                        first_put_iket_token = trace_start("prefetch.send.first_put")
                                    gin.put(comm.team_rail,d,scratch,dest,scratch,buf,coop,
                                        is_signal=True,signal_id=self.signal_base+domain,
                                        is_counter=True,counter_id=0, is_descriptor=self.descriptor_bytes != 0,
                                        descriptor_ptr=descriptor)
                                    if completed == 0:
                                        trace_end(first_put_iket_token)
                                    completed+=1
                    if completed == 0:
                        trace_end(first_ready_iket_token)
                        first_put_iket_token = trace_start("prefetch.send.first_put")
                        trace_end(first_put_iket_token)
                    publish_local_word(self.ready(bases,rank,POSTED,block,block), completed+1)
                    trace_end(send_iket_token)
                elif warp == 3:
                    drain_iket_token = trace_start("prefetch.drain")
                    gin = comm.gin(nccl_cute.GinBackendMask.ALL, block)
                    coop=nccl_cute.warp()
                    if block == 0:
                        # While owners scatter, one warp per rank distributes
                        # the leaders' handshake, including on empty plans.
                        rail_iket_token = trace_start("prefetch.entry.rail")
                        leader_rail(comm, coop, gin)
                        lsa_join(comm, coop, self.multicast)
                        trace_end(rail_iket_token)
                        if lane == 0:
                            ready = cute.make_ptr(Int32, control.local_pointer(control_offset + Int64(RAIL_READY_OFFSET)))
                            release_gpu(ready.toint().ir_value(), Int32(1))
                        # Only leaders send uncounted rail signals. Drain those
                        # requests after releasing the payload senders.
                        if comm.lsa_rank == 0:
                            gin.flush(coop, nccl_cute.MemoryOrder.ACQUIRE)
                    posted=self.ready(bases,rank,POSTED,block,block)
                    wait_local_word(posted, 1)
                    count=cute.make_tensor(posted,cute.make_layout(1))[0]-1
                    gin.wait_counter(coop,counter=0,least=count,ord=nccl_cute.MemoryOrder.ACQUIRE)
                    trace_end(drain_iket_token)
                elif warp == 4:
                    receive_iket_token = trace_start("prefetch.receive")
                    # HOME and FOREIGN queues agree on (expert, frame) order and
                    # the source cell. One context drains that FIFO for each
                    # same-rail source, regardless of its destination cell.
                    gin = comm.gin(nccl_cute.GinBackendMask.ALL, block)
                    received = cute.make_rmem_tensor(self.D, Int32)
                    received.fill(0)
                    coop = nccl_cute.warp()
                    for i in cutlass.range(nforeign):
                        task, source_cell, cell = self.entry(queue, FOREIGN, i)
                        if source_cell % self.groups == block:
                            home = task // self.T // (self.E // self.R) // self.G
                            received[home] += 1
                            gin.wait_signal(coop, signal=self.signal_base + home, least=received[home])
                            # The GIN wait acquires the remote PUT. Bridge its
                            # window alias before waking this GPU's TMA readers.
                            publish_local_word(self.ready(bases,rank,RECEIVED,task,cell), Int32(1), True)
                    trace_end(receive_iket_token)
        exit_iket_token = trace_start("prefetch.exit")
        # Counters retire all local PUT sources; signals cover all incoming
        # frames. END drains stores and ACKs each producer's alias bridge.
        # Only peers in this physical LSA can access our final pools/scratch
        # through NVLink, so a domain join completes the handoff to consumers.
        grid_sync(barrier, Int32(self.blocks), tid)
        if block == 0 and warp == 0:
            lsa_join(comm, nccl_cute.warp(), self.multicast)
        if reuse:
            # All CTAs must inherit the page's LSA drain before recycling its
            # scratch or reinitializing the shared barriers.
            grid_sync(barrier, Int32(self.blocks), tid)
            if tid < self.payload_warps * self.stages:
                nvvm.mbarrier_inval((bars + tid).to_llvm_ptr())
            cute.arch.barrier()
        trace_end(exit_iket_token)
        trace_end(prefetch_iket_token)


def compiled_prefetch(ranks, width, experts, frames, sizes, frame_bytes, blocks, signal_base, groups, multicast,
                      paged=False, *, capacity=None):
    ring = _pipeline_layout(ranks, width, sizes, frame_bytes, capacity, experts // ranks, blocks)
    return _compile_prefetch(ring, paged, ranks, width, experts, frames, sizes, frame_bytes,
                             blocks, signal_base, groups, multicast)


@functools.lru_cache(None)
def _compile_prefetch(ring, paged, *kernel_args):
    kernel = RdmaPrefetchKernel(*kernel_args, paged=paged, ring=ring)
    sources = tuple(fake_tensor(Uint8, (cute.sym_int(), n)) for n in kernel.sizes)
    schedule = tuple(fake_tensor(Int32, (n,), assumed_align=4) for _, n in kernel.prefetch_fields(paged))
    compiled = compile_kernel(kernel, fake_comm(), sources, (Int64(0),) * kernel.projections,
                              Int64(0), Int64(0), Int64(0), Int64(0),
                              (Int64(0),) * kernel.projections, schedule, fake_tensor(Int32, (1,), assumed_align=4))
    check_dynamic_smem(compiled, kernel.smem, "RDMA prefetch")
    return compiled


THREADS = RdmaPrefetchKernel.THREADS


@dataclass(frozen=True)
class PrefetchFrames(BoundFrames):
    pass


class RdmaPrefetch:
    """A lazily compiled payload and its symmetric workspace, shared across fresh plans."""

    @staticmethod
    def _plan_workspace(ctx, payload, *, chunk_bytes=None, scale_payload=None):
        t = ctx.get("transport") or ctx["rdma"]
        properties = torch.cuda.get_device_properties(t.device)
        blocks = int(ctx.get("num_sms", min(DEFAULT_COMM_SMS, properties.multi_processor_count)))
        if not 1 <= blocks <= properties.multi_processor_count:
            raise ValueError("prefetch CTA count must fit the GPU")
        sizes = payload._row_bytes + (scale_payload._row_bytes if scale_payload is not None else ())
        if any(n % 16 for n in sizes):
            raise ValueError("RDMA prefetch rows must be 16-byte aligned")
        if chunk_bytes is None:
            quantized = scale_payload is not None and payload.dtype != torch.bfloat16
            chunk_bytes = (256 if (quantized or t.num_domains == 1) else 512) << 10
            # Larger frames amortize per-frame release and GIN submission
            # when enough rail frames remain to keep GIN senders saturated.
            if t.num_domains == 1 and max(sizes) >= (4 << 20):
                chunk_bytes = 512 << 10
            elif t.num_domains > 1 and t.lsa_size >= 8 and max(sizes) >= (8 << 20):
                doubled = chunk_bytes * 2
                frames_doubled = (sum(sizes) + doubled - 1) // doubled
                rail_frames_doubled = (frames_doubled + t.lsa_size - 1) // t.lsa_size
                if t.num_domains == 2 or rail_frames_doubled >= 16:
                    chunk_bytes = doubled
            if t.num_domains > 1 and max(sizes) >= (4 << 20):
                total = sum(sizes)
                frames = (total + chunk_bytes - 1) // chunk_bytes
                rem = frames % t.lsa_size
                if frames > t.lsa_size and 0 < rem <= max(2, t.lsa_size // 16):
                    target = frames - rem
                    bumped = (((total + target - 1) // target) + 127) // 128 * 128
                    if bumped * 10 <= chunk_bytes * 11:
                        chunk_bytes = bumped
        # Frames index a single logical row, in weight-then-scale order. Only
        # intersections of a frame with a projection touch that allocation.
        layout, frame_bytes = FrameSchedule.for_payload(
            ctx, payload, blocks, THREADS, chunk_bytes, scale_payload=scale_payload)
        frames = layout.T
        rail_frames = (frames + layout.G - 1) // layout.G
        groups = min(blocks, max(1, t._prefetch_contexts), rail_frames)
        scratch_bytes = max(16, layout.staging_cells * frame_bytes)
        words, offsets_start = _control_layout(layout, groups)
        control_bytes = HEADER + words * 4
        total_control_bytes = offsets_start + layout.G * len(sizes) * 8
        return (
            blocks, properties, sizes, layout, frame_bytes, groups,
            scratch_bytes, control_bytes, total_control_bytes,
        )

    @classmethod
    def workspace_sizes(cls, ctx, payload, *, chunk_bytes=None, scale_payload=None) -> tuple[int, int]:
        _, _, _, _, _, _, scratch_bytes, _, total_control_bytes = cls._plan_workspace(
            ctx, payload, chunk_bytes=chunk_bytes, scale_payload=scale_payload,
        )
        return scratch_bytes, total_control_bytes

    def __init__(self, ctx, payload, *, role="weight", chunk_bytes=None, scale_payload=None,
                 scratch: WindowTensor | None = None, control: WindowTensor | None = None):
        self.transport = ctx.get("transport") or ctx["rdma"]
        self.comm_arg = ctx.get("comm_arg", self.transport.comm_arg)
        self.payload, self.scale_payload = payload, scale_payload
        self.role = role
        t = self.transport
        (self.blocks, properties, sizes, layout, self.frame_bytes,
         self.groups, size, control_bytes, total_control_bytes) = self._plan_workspace(
            ctx, payload, chunk_bytes=chunk_bytes, scale_payload=scale_payload,
        )
        self.frame_layout = layout
        cells = layout.frame_capacity + layout.foreign_capacity
        if scratch is not None:
            if (not isinstance(scratch, WindowTensor) or scratch.window._owner is not t
                    or not scratch.window.is_valid or scratch.offset % 16
                    or scratch.nbytes < size):
                raise ValueError("prefetch scratch must be a live 16-byte aligned window binding with sufficient size")
            storage = scratch
            owns_storage = False
        else:
            storage = None
            for name in ("reduce_scratch", "prefetch_weight_scratch"):
                candidate = ctx["comm_windows"].get(name)
                if candidate is not None and candidate.offset % 16 == 0 and candidate.nbytes >= size:
                    storage = candidate
                    break
            owns_storage = storage is None
            if owns_storage:
                storage = t.allocate((size,), torch.uint8)
        try:
            full_size = cells * self.frame_bytes
            available = storage.window.backing.nbytes if owns_storage else storage.nbytes
            self.paged = layout.D > 1 and full_size > available
            data_bytes = size if (layout.D == 1 or self.paged) else full_size
            source_tensor = (
                storage.window.backing if owns_storage else storage.tensor
            ).reshape(-1).view(torch.uint8)
            self.scratch = storage.window.bind(source_tensor[:data_bytes])
            self._sizes = sizes
            self._capacity = properties.shared_memory_per_block_optin
            self._native = None
            self.barrier = torch.zeros(1, dtype=torch.int32, device=t.device)
            if control is None:
                control_region = t.allocate((total_control_bytes,), torch.uint8)
            else:
                if (not isinstance(control, WindowTensor) or control.window._owner is not t
                        or not control.window.is_valid or control.nbytes < total_control_bytes
                        or control.offset % 16):
                    raise ValueError("prefetch control must be a live 16-byte aligned window binding")
                control_bytes_view = control.tensor.reshape(-1).view(torch.uint8)
                control_region = control.window.bind(control_bytes_view[:total_control_bytes])
            # Expose only the local control prefix; the trailing peer-offset
            # table is written by peers before entry sync.
            self.control = control_region.window.bind(control_region.tensor[:control_bytes])
        except BaseException:
            if owns_storage:
                t.unregister([storage.window])
            raise
        ctx["comm_windows"][f"prefetch_{role}_scratch"] = self.scratch
        ctx["comm_windows"][f"prefetch_{role}_control"] = control_region
        self._prepared = weakref.WeakKeyDictionary()
        self._captured = ctx.get("captured_frames", {})

    @property
    def native(self):
        if self._native is None:
            layout, t = self.frame_layout, self.transport
            with torch.cuda.device(t.device):
                self._native = compiled_prefetch(
                    layout.R, layout.G, layout.E, layout.T, self._sizes, self.frame_bytes, self.blocks,
                    t._prefetch_signal_base, self.groups, t.lsa_multimem_enabled, self.paged,
                    capacity=self._capacity,
                )
        return self._native

    @native.setter
    def native(self, value):
        self._native = value

    @functools.cached_property
    def _plan_fields(self):
        return self.frame_layout.prefetch_fields(self.paged)

    def bind(self, reference, rdma_plan):
        table = self.frame_layout.table(reference, rdma_plan, self.transport)
        key = (table.data_ptr(), reference.topology.data_ptr())
        cache = self._prepared.setdefault(reference, {})
        if key not in cache:
            layout = self.frame_layout
            parts = layout.views(table, reference.topology)
            tensors = tuple(parts[name] for name, _ in self._plan_fields)
            cache[key] = PrefetchFrames(
                tensors,
                (layout.R, layout.G, layout.E, layout.T),
                self.transport.device,
            )
        return cache[key]

    def _validate_frames(self, frames):
        layout = self.frame_layout
        shapes = tuple((length,) for _, length in self._plan_fields)
        validate_bound_frames(frames, PrefetchFrames, layout, self.transport.device, shapes, "prefetch")

    def launch(self, frames, local, pools):
        self._validate_frames(frames)
        slots = self.frame_layout.slots
        if self.scale_payload is None:
            sources = self.payload._rdma_sources(self.transport, local, pools, slots, self.role)
        else:
            if len(local) != 6 or len(pools) != 6:
                raise ValueError("provide three weights, three scales and their pools together")
            sources = (self.payload._rdma_sources(self.transport, local[:3], pools[:3], slots, "weight")
                       + self.scale_payload._rdma_sources(self.transport, local[3:], pools[3:], slots, "scale"))
        self._launch_validated(frames, sources, pools, validate=False)

    def _launch_validated(self, frames, sources, pools, *, validate=True):
        if validate:
            self._validate_frames(frames)
        if self.scale_payload is not None:
            # Shared read-only sources are valid. The two formerly sequential
            # transfers must not write into each other's inputs or outputs.
            spans = [(x.data_ptr(), x.nbytes, False) for x in sources]
            spans.extend((p.tensor.data_ptr(), p.nbytes, True) for p in pools)
            last_end = last_write_end = 0
            for start, length, writes in sorted(spans):
                if start < (last_end if writes else last_write_end):
                    raise ValueError("weight and scale bindings must not overlap a prefetch destination")
                last_end = max(last_end, start + length)
                if writes:
                    last_write_end = start + length
        if torch.cuda.is_current_stream_capturing():
            self._captured[id(frames)] = frames
        # Transfer raw bytes for every supported weight/scale dtype, including packed formats.
        sources = tuple(x.flatten(1).view(torch.uint8) for x in sources)
        self.native(self.comm_arg, sources, tuple(p.window_handle for p in pools),
                    self.scratch.window_handle, int(self.scratch.offset),
                    self.control.window_handle, int(self.control.offset),
                    tuple(p.offset for p in pools), frames.tensors, self.barrier)

    def prefetch(self, reference, local, pools, *, rdma_plan):
        self.launch(self.bind(reference, rdma_plan), local, pools)
