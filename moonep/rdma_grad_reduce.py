"""Hierarchical FP32 gradient reduction on the reverse of a prefetch rail plan."""

import functools
import weakref
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import nccl.core.device.cute as nccl_cute
import torch
from cuda.bindings import driver as cuda
from cutlass import Float32, Int16, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from ._common import (
    atom_add_relaxed_gpu_s32,
    bulk_load_stage,
    cp_async_bulk_s2g,
    cp_reduce_async_bulk_add_f32,
    grid_sync,
    named_barrier_sync,
    popc_b32,
    st_release_sys_s32,
)
from ._launch import compile_kernel, fake_tensor, small_grid_cluster, supports_wide_ops
from .constants import DEFAULT_COMM_SMS
from .nccl_ffi import as_comm, as_window, fake_comm
from .transport import REDUCE_SIGNALS, WindowTensor
from .rdma_prefetch import _acquire_flag, sync_domain_at_entry, wait_word
from .planning.frame_schedule import BoundFrames, FrameSchedule, frame_end, pool_slot, validate_bound_frames
from .planning import HOME, FOREIGN as TX, LOCAL_FORWARD, OWNER


ACC_THREADS = 256
THREADS = ACC_THREADS + 32
BLOCK_THREADS = THREADS + 32
MAX_LOAD_STAGES = 5
MAX_BULK_STAGES = 13
BULK_READ_DEPTH = 3  # Retire the oldest shared slot after three committed reads.
MAX_GIN_PUT_BYTES = 1 << 20
TILE_BYTES = 32 << 10
BULK_TILE_BYTES = 16 << 10
LOCAL, IMPORT, FINISH = 1, 2, 3
LOCAL_BULK = 4  # count of LOCAL spans eligible for in-place ordered bulk add

# Work performed inside each prefetch frame span. The first three kinds
# add a peer's partial into a local owner gradient.
DIRECT_POOL, INBOX_RETURN, LOCAL_RETURN = 0, 1, 2
OWNER_LOCAL, RELAY_LOCAL = 3, 4
STAGE, EARLY_LOCAL, EARLY_PULL = 0, 4, 5
LOCAL_WORDS = 6
FINISH_WORDS = 2
IMPORT_WORDS = 2
LOCAL_LANES = 4
MAX_FINISH_LANES = 32
WC_STAGE_OFF = 0
WC_IMPORT_OFF = WC_STAGE_OFF + 1
WC_LOCAL_OFF = WC_IMPORT_OFF + 1
WC_EARLY_LOCAL_OFF = WC_LOCAL_OFF + LOCAL_LANES
WC_FINISH_OFF = WC_EARLY_LOCAL_OFF + LOCAL_LANES
WC_EARLY_PULL_OFF = WC_FINISH_OFF + MAX_FINISH_LANES
WORK_COUNTERS_PER_WAVE = WC_EARLY_PULL_OFF + MAX_FINISH_LANES
WORK_COUNTERS = REDUCE_SIGNALS * WORK_COUNTERS_PER_WAVE
# Bytes [0, 64) are unused header padding; peer projection offsets are pushed
# into a 128-byte aligned trailing table before entry sync.
READ_DONE, EARLY_READY, PARTIAL_READY = 64, 96, 128
REDUCE_OFFSETS_START = (PARTIAL_READY + 4 * REDUCE_SIGNALS + 127) // 128 * 128


@dsl_user_op
def _gin_descriptor_pointer(pointer, *, loc=None, ip=None):
    # The NCCL device ABI takes a generic pointer to ncclGinDescriptorSmem.
    return llvm.addrspacecast(ir.Type.parse("!llvm.ptr"), pointer, loc=loc, ip=ip)


@dsl_user_op
def _zero_16_bytes(address, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [address], "{ .reg .b64 z; mov.b64 z, 0; st.global.cs.v2.b64 [$0], {z,z}; }", "l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _zero_32_bytes(address, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [address], "{ .reg .b64 z; mov.b64 z, 0; st.global.cs.v4.b64 [$0], {z,z,z,z}; }", "l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@cute.jit
def _zero_parallel(address, length, worker, workers, wide: cutlass.Constexpr = True):
    width = cutlass.const_expr(32 if wide else 16)
    head = cutlass.min(Int64((-address) & (width - 1)), length)
    words = cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.gmem), cute.make_layout(length // 4))
    if worker < head // 4:
        words[worker] = Float32(0)
    lines = (length - head) // width
    trips = Int32((cutlass.max(Int64(0), lines - worker) + workers - 1) // workers)
    for j in cutlass.range(trips, unroll=8):
        line = Int64(worker) + Int64(j) * workers
        if cutlass.const_expr(wide):
            _zero_32_bytes((address + head + line * 32).ir_value())
        else:
            _zero_16_bytes((address + head + line * 16).ir_value())
    tail = (length - head) % width
    if worker < tail // 4:
        words[(length - tail) // 4 + worker] = Float32(0)


@cute.jit
def _address(bases, sources, index, offset):
    return bases[sources[2 * index]] + sources[2 * index + 1] + offset


@cute.jit
def _scalar_tile(bases, sources, out, inputs, delta, count):
    tid = cute.arch.thread_idx()[0]
    dst = cute.make_tensor(cute.make_ptr(Float32, out, cute.AddressSpace.gmem), cute.make_layout(count))
    for i in cutlass.range(tid, count, THREADS):
        value = Float32(0)
        for j in cutlass.range(inputs):
            address = _address(bases, sources, j, delta)
            src = cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.gmem), cute.make_layout(count))
            if j == 0:
                value = src[i]
            else:
                value += src[i]
        dst[i] = value


@cute.jit
def _sum_range(
    bases,
    sources,
    db,
    dst,
    inputs,
    length,
    rotation,
    blocks: cutlass.Constexpr,
    storage,
    bars,
    sequence,
    stages: cutlass.Constexpr,
    aligned,
):
    tid, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    words = cutlass.const_expr(TILE_BYTES // 4)
    vectors = cutlass.const_expr(words // (ACC_THREADS * 4))
    full_tiles = Int32((length + TILE_BYTES - 1) // TILE_BYTES)
    stripe = (block - rotation % blocks + blocks) % blocks
    for tile in cutlass.range(stripe, full_tiles, blocks):
        delta = Int64(tile) * TILE_BYTES
        count = Int32(cutlass.min(Int64(TILE_BYTES), length - delta) // 4)
        out = bases[db] + dst + delta
        if not aligned:
            _scalar_tile(bases, sources, out, inputs, delta, count)
        else:
            inplace = cutlass.Boolean(False)
            if inputs > 1:
                inplace = out == _address(bases, sources, 0, delta)
            acc = cute.make_rmem_tensor(cute.make_layout((vectors, 4), stride=(4, 1)), Float32)
            layout = cute.make_layout((vectors, 4), stride=(ACC_THREADS * 4, 1))
            per_thread = (tid - 32) * 4
            target = cute.make_tensor(
                cute.make_ptr(Float32, out + Int64(per_thread) * 4, cute.AddressSpace.gmem, assumed_align=16), layout
            )
            if count != words:
                acc.fill(Float32(0))
            if warp != 0 and inplace:
                if count == words:
                    cute.autovec_copy(target, acc)
                else:
                    for v in cutlass.range_constexpr(vectors):
                        if per_thread + v * ACC_THREADS * 4 < count:
                            for k in cutlass.range_constexpr(4):
                                acc[v, k] = target[v, k]
            for j in cutlass.range(Int32(inplace), inputs):
                stage = sequence % stages
                parity = (sequence // stages) & 1
                payload = storage + stage * words
                if warp == 0:
                    if lane == 0:
                        cute.arch.mbarrier_wait(bars + stages + stage, parity ^ 1)
                        address = _address(bases, sources, j, delta)
                        full = bars + stage
                        bulk_load_stage(payload, address, count * 4, full)
                else:
                    cute.arch.mbarrier_wait(bars + stage, parity)
                    if inputs == 1:
                        if tid == 32:
                            cp_async_bulk_s2g(payload.toint().ir_value(), out.ir_value(), (count * 4).ir_value())
                            cute.arch.cp_async_bulk_commit_group()
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                    else:
                        stage_view = cute.make_tensor(
                            cute.make_ptr(
                                Float32, (payload + per_thread).toint(), cute.AddressSpace.smem, assumed_align=16
                            ),
                            layout,
                        )
                        part = cute.make_rmem_tensor_like(acc)
                        if count == words:
                            cute.autovec_copy(stage_view, part)
                        else:
                            part.fill(Float32(0))
                            for v in cutlass.range_constexpr(vectors):
                                if per_thread + v * ACC_THREADS * 4 < count:
                                    for k in cutlass.range_constexpr(4):
                                        part[v, k] = stage_view[v, k]
                        if j == 0:
                            acc.store(part.load())
                        else:
                            acc.store(acc.load() + part.load())
                        cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(bars + stages + stage)
                sequence += 1
            if warp != 0 and inputs > 1:
                if count == words:
                    cute.autovec_copy(acc, target)
                else:
                    for v in cutlass.range_constexpr(vectors):
                        if per_thread + v * ACC_THREADS * 4 < count:
                            for k in cutlass.range_constexpr(4):
                                target[v, k] = acc[v, k]
        # Empty arrivals retire shared reads. Drain destination writes before
        # the enclosing wave can publish a staged PUT or a return to its peer.
    if tid == 32:
        cute.arch.cp_async_bulk_wait_group(0)
    return sequence


@cute.jit
def _add_range(
    out,
    src,
    nbytes,
    cta,
    nctas,
    storage,
    bars,
    sequence,
    aligned,
    published,
    epoch,
    returns: cutlass.Constexpr,
    stages: cutlass.Constexpr,
    source_first=False,
):
    tid = cute.arch.thread_idx()[0]
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    words = cutlass.const_expr(TILE_BYTES // 4)
    vectors = cutlass.const_expr(words // (ACC_THREADS * 4))
    layout = cute.make_layout((vectors, 4), stride=(ACC_THREADS * 4, 1))
    registers = cute.make_layout((vectors, 4), stride=(4, 1))
    length = nbytes // 4
    full = length // words if aligned else Int64(0)
    # Continue the CTA stripe across span boundaries. On wide fabrics a
    # rail often supplies fewer than one tile per CTA in a wave.
    stripe = cta
    tail_start = full * words + stripe * THREADS
    tiles = Int32((full + nctas - 1 - stripe) // nctas)
    pos = sequence
    if cutlass.const_expr(returns):
        if epoch >= 0 and warp == 0 and (stripe < full or tail_start < length):
            wait_word(published, 1)
            if lane == 0:
                cute.arch.fence_proxy("async.global")
    if warp == 0:
        if lane == 0:
            for j in cutlass.range(tiles):
                tile = stripe + j * nctas
                stage, parity = pos % stages, (pos // stages) & 1
                cute.arch.mbarrier_wait(bars + stages + stage, parity ^ 1)
                ready = bars + stage
                bulk_load_stage(storage + stage * words, src + Int64(tile) * TILE_BYTES, Int32(TILE_BYTES), ready)
                pos += 1
    else:
        for j in cutlass.range(tiles):
            tile = stripe + j * nctas
            addr = out + Int64(tile) * TILE_BYTES + Int64(tid - 32) * 16
            target = cute.make_tensor(cute.make_ptr(Float32, addr, cute.AddressSpace.gmem, assumed_align=16), layout)
            a, b = cute.make_rmem_tensor(registers, Float32), cute.make_rmem_tensor(registers, Float32)
            cute.autovec_copy(target, a)
            stage, parity = pos % stages, (pos // stages) & 1
            cute.arch.mbarrier_wait(bars + stage, parity)
            pointer = storage + stage * words + (tid - 32) * 4
            view = cute.make_tensor(
                cute.make_ptr(Float32, pointer.toint(), cute.AddressSpace.smem, assumed_align=16), layout
            )
            cute.autovec_copy(view, b)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(bars + stages + stage)
            if source_first:
                a.store(b.load() + a.load())
            else:
                a.store(a.load() + b.load())
            cute.autovec_copy(a, target)
            pos += 1
    sequence += tiles
    if cutlass.const_expr(returns):
        if epoch >= 0 and tail_start < length:
            # The scalar tail's generic readers inherit the loader's acquire.
            named_barrier_sync(4, THREADS)
    start = tail_start + tid
    for position in cutlass.range(
        Int32((cutlass.max(Int64(0), length - start) + THREADS * nctas - 1) // (THREADS * nctas))
    ):
        i = start + Int64(position) * (THREADS * nctas)
        target = cute.make_tensor(cute.make_ptr(Float32, out, cute.AddressSpace.gmem), cute.make_layout(length))
        source = cute.make_tensor(cute.make_ptr(Float32, src, cute.AddressSpace.gmem), cute.make_layout(length))
        target[i] = source[i] + target[i] if source_first else target[i] + source[i]
    return sequence


@cute.jit
def _bulk_push_tile(
    storage,
    bulk_bars,
    bulk_dst,
    bulk_meta,
    bulk_seq,
    src_addr,
    dst_addr,
    nbytes,
    is_reduce,
    dest_wait,
    bulk_stages: cutlass.Constexpr,
):
    """Issue one 16 KiB TMA G2S tile and enqueue its metadata for the tid=32 consumer."""
    words = cutlass.const_expr(BULK_TILE_BYTES // 4)
    stage = bulk_seq % bulk_stages
    parity = (bulk_seq // bulk_stages) & 1
    if bulk_seq >= bulk_stages:
        cute.arch.mbarrier_wait(bulk_bars + bulk_stages + stage, parity ^ 1)
    bulk_dst[stage] = dst_addr
    bulk_meta[stage] = (nbytes << Int32(3)) | (dest_wait << Int32(1)) | is_reduce
    bulk_load_stage(storage + stage * words, src_addr, nbytes, bulk_bars + stage)
    return bulk_seq + Int32(1)


@cute.jit
def _bulk_push_sentinel(
    bulk_bars,
    bulk_meta,
    bulk_seq,
    bulk_stages: cutlass.Constexpr,
):
    """Signal end-of-pass to the tid=32 consumer so it drains and retires empty slots."""
    stage = bulk_seq % bulk_stages
    parity = (bulk_seq // bulk_stages) & 1
    if bulk_seq >= bulk_stages:
        cute.arch.mbarrier_wait(bulk_bars + bulk_stages + stage, parity ^ 1)
    bulk_meta[stage] = Int32(0)
    cute.arch.mbarrier_arrive(bulk_bars + stage)
    return bulk_seq + Int32(1)


@cute.jit
def _bulk_consumer_loop(
    storage,
    bulk_bars,
    bulk_dst,
    bulk_meta,
    bulk_seq,
    bulk_stages: cutlass.Constexpr,
):
    """Drain tiles pushed by tid=0 via S2G / UBLKRED until the meta==0 sentinel."""
    words = cutlass.const_expr(BULK_TILE_BYTES // 4)
    # Each pass retires every slot, including its sentinel.
    pos = bulk_seq
    bulk_rel = bulk_seq
    issued = cutlass.Boolean(False)
    done = cutlass.Boolean(False)
    while not done:
        stage = pos % bulk_stages
        parity = (pos // bulk_stages) & 1
        cute.arch.mbarrier_wait(bulk_bars + stage, parity)
        meta = bulk_meta[stage]
        if meta == Int32(0):
            bulk_seq = pos + Int32(1)
            done = cutlass.Boolean(True)
        else:
            dst = bulk_dst[stage]
            n = meta >> Int32(3)
            dest_wait = (meta >> Int32(1)) & Int32(3)
            is_red = meta & Int32(1)
            if dest_wait == Int32(1):
                cute.arch.cp_async_bulk_wait_group(3, read=False)
            elif dest_wait == Int32(2):
                cute.arch.cp_async_bulk_wait_group(0, read=False)
            if is_red != Int32(0):
                cp_reduce_async_bulk_add_f32(
                    (storage + stage * words).toint().ir_value(),
                    dst.ir_value(),
                    n.ir_value(),
                )
            else:
                cp_async_bulk_s2g(
                    (storage + stage * words).toint().ir_value(),
                    dst.ir_value(),
                    n.ir_value(),
                )
            cute.arch.cp_async_bulk_commit_group()
            issued = cutlass.Boolean(True)
            if pos - bulk_rel + Int32(1) >= Int32(BULK_READ_DEPTH):
                cute.arch.cp_async_bulk_wait_group(BULK_READ_DEPTH - 1, read=True)
                cute.arch.mbarrier_arrive(bulk_bars + bulk_stages + bulk_rel % bulk_stages)
                bulk_rel += Int32(1)
            pos += Int32(1)
    if issued:
        cute.arch.cp_async_bulk_wait_group(0, read=False)
        cute.arch.fence_proxy("async.global")
    for _ in cutlass.range(bulk_seq - bulk_rel):
        cute.arch.mbarrier_arrive(bulk_bars + bulk_stages + bulk_rel % bulk_stages)
        bulk_rel += Int32(1)
    return bulk_seq


@cute.jit
def _bulk_push_span(
    storage,
    bulk_bars,
    bulk_dst,
    bulk_meta,
    bulk_seq,
    src_base,
    dst_base,
    length,
    a,
    b,
    bulk_stages: cutlass.Constexpr,
    repeated=False,
    add=True,
):
    """Enqueue one source's tiles [a, b), in the same order for each source."""
    for t in cutlass.range(a, b):
        toff = Int64(t) * BULK_TILE_BYTES
        n = Int32(cutlass.min(Int64(BULK_TILE_BYTES), length - toff))
        # A repeated destination's previous write is b-a groups old. Wait
        # for that write, retaining three newer groups when possible. For
        # a shorter stripe a single drain covers the entire previous source.
        dest_wait = Int32(0)
        if repeated:
            if b - a >= Int32(4):
                dest_wait = Int32(1)
            elif t == a:
                dest_wait = Int32(2)
        bulk_seq = _bulk_push_tile(
            storage,
            bulk_bars,
            bulk_dst,
            bulk_meta,
            bulk_seq,
            src_base + toff,
            dst_base + toff,
            n,
            Int32(add),
            dest_wait,
            bulk_stages,
        )
    return bulk_seq


@cute.jit
def _wait_peer_once(progress, peer, flag_off, w, waited_lo, waited_hi, bridge_async: cutlass.Constexpr):
    """Wait once per peer per wave for a remote sys-release flag (deduped up to 128 peers)."""
    need_wait = cutlass.Boolean(True)
    if peer < Int32(64):
        need_wait = ((waited_lo >> Uint64(peer)) & Uint64(1)) == Uint64(0)
    elif peer < Int32(128):
        need_wait = ((waited_hi >> Uint64(peer - Int32(64))) & Uint64(1)) == Uint64(0)
    if need_wait:
        ready = cute.make_ptr(Int32, progress[peer] + flag_off + Int64(w) * 4, cute.AddressSpace.gmem)
        if cutlass.const_expr(bridge_async):
            _acquire_flag(ready, 1, True)
            cute.arch.fence_proxy("async.global")
        else:
            wait_word(ready, 1)
            cute.arch.fence_proxy("alias")
        if peer < Int32(64):
            waited_lo |= Uint64(1) << Uint64(peer)
        elif peer < Int32(128):
            waited_hi |= Uint64(1) << Uint64(peer - Int32(64))
    return waited_lo, waited_hi


@cute.jit
def _relay_copy(
    out, src, length, rot, blocks: cutlass.Constexpr, storage, bars, sequence, stages: cutlass.Constexpr, aligned
):
    tid, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    stripe = (block - rot + blocks) % blocks
    words = cutlass.const_expr(TILE_BYTES // 4)
    if aligned:
        tiles = Int32((length + TILE_BYTES - 1) // TILE_BYTES)
        count = (tiles + blocks - 1 - stripe) // blocks
        if tid == 0:
            for j in cutlass.range(count):
                pos = sequence + j
                stage, parity = pos % stages, (pos // stages) & 1
                off = Int64(stripe + j * blocks) * TILE_BYTES
                n = Int32(cutlass.min(Int64(TILE_BYTES), length - off))
                cute.arch.mbarrier_wait(bars + stages + stage, parity ^ 1)
                full = bars + stage
                bulk_load_stage(storage + stage * words, src + off, n, full)
        elif tid == 32:
            for j in cutlass.range(count):
                pos = sequence + j
                stage, parity = pos % stages, (pos // stages) & 1
                off = Int64(stripe + j * blocks) * TILE_BYTES
                n = Int32(cutlass.min(Int64(TILE_BYTES), length - off))
                cute.arch.mbarrier_wait(bars + stage, parity)
                cp_async_bulk_s2g((storage + stage * words).toint().ir_value(), (out + off).ir_value(), n.ir_value())
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                # This copy has one shared-payload consumer. Retire all
                # arrivals belonging to the ordinary eight-warp accumulation.
                cute.arch.mbarrier_arrive(bars + stages + stage, arrive_count=ACC_THREADS // 32)
            cute.arch.cp_async_bulk_wait_group(0)
        sequence += count
    else:
        dst = cute.make_tensor(cute.make_ptr(Float32, out, cute.AddressSpace.gmem), cute.make_layout(length // 4))
        org = cute.make_tensor(cute.make_ptr(Float32, src, cute.AddressSpace.gmem), cute.make_layout(length // 4))
        for i in cutlass.range(stripe * THREADS + tid, length // 4, blocks * THREADS):
            dst[i] = org[i]
    return sequence


@dataclass(frozen=True)
class _RailSchedule:
    contexts: int
    cohorts: int
    rounds: int
    singleton_rounds: int
    pipelined: bool
    short_rails: bool = False


def _rail_schedule(width, size, frame, blocks, context_budget, domains=2):
    if domains == 1:
        pipelined = size >= (8 << 20)
        # On wide NVLink teams with up to 32 SMs the wave barriers dominate
        # short relay stripes. Larger projections still need the overlap.
        rounds = 4 if pipelined else 1
        if width > 16 and blocks <= 32 and size <= (96 << 20):
            rounds = min(rounds, 2)
        return _RailSchedule(1, 1, rounds, rounds, pipelined)
    frames = (size + frame - 1) // frame
    rail_frames = (frames + width - 1) // width
    share = rail_frames * frame
    wave_bytes = 2 << 20
    # Long stripes can overlap local staging and imported reductions even
    # when the transport could post all their packets in a single batch.
    pipelined = share > min(context_budget * MAX_GIN_PUT_BYTES, 2 * wave_bytes)
    short_rails = domains == 2 and width == 64 and 16 <= blocks <= 32 and share < wave_bytes and not pipelined
    if short_rails:
        # Below one full wave, group 32 peers at a time to amortize barriers.
        # Full stripes keep the balanced peer assignment below.
        cohorts = 2
    else:
        cohorts = min(REDUCE_SIGNALS, max(1, width // 16))
        # Keep the cohort peer count dividing the CTA count to balance long returns.
        while cohorts * 2 <= min(REDUCE_SIGNALS, width) and blocks % ((width + cohorts - 1) // cohorts) != 0:
            cohorts *= 2
    turns = (share + wave_bytes - 1) // wave_bytes if pipelined else 1
    turns = min(turns, REDUCE_SIGNALS // cohorts)
    # On eight-rank rails keep short transfers large enough to amortize
    # the ordered merge. Long stripes retain their additional turns.
    if width == 8 and blocks <= 32 and share <= (16 << 20):
        turns = min(turns, 4)
    singleton_turns = turns
    if size <= max(blocks, 32) * (4 << 20):
        singleton_turns = min(turns, max(1, 4 // cohorts))
    # A singleton can use fewer turns, so it has the largest packet batch.
    # Rotate short batches across cohorts and parallelize longer batches up
    # to one issuer per packet. Extra CTAs would scan the same ready queues.
    batch_frames = (rail_frames + singleton_turns - 1) // singleton_turns
    packets = (batch_frames * frame + MAX_GIN_PUT_BYTES - 1) // MAX_GIN_PUT_BYTES
    contexts = min(context_budget, max(cohorts, packets))
    return _RailSchedule(contexts, cohorts, cohorts * turns, cohorts * singleton_turns, pipelined, short_rails)


class RdmaGradReduceKernel(FrameSchedule):
    """Reverse the producer's expert/frame queues in one cooperative launch."""

    def __init__(
        self,
        ranks,
        width,
        experts,
        sizes,
        frame,
        blocks,
        groups,
        signal,
        multicast,
    ):
        self.sizes, self.frame = sizes, frame
        self.use_wide_ops = supports_wide_ops()
        self.cluster = small_grid_cluster(blocks)
        frames = (sum(sizes) + frame - 1) // frame
        super().__init__(ranks, width, experts, frames, blocks, BLOCK_THREADS)
        network = _rail_schedule(width, sum(sizes), frame, blocks, groups, self.D)
        self.groups, self.signal = network.contexts, signal
        self.cohorts, self.rounds = network.cohorts, network.rounds
        self.pipeline_waves, self.singleton_rounds = network.pipelined, network.singleton_rounds
        self.short_rails = network.short_rails
        self.multicast = multicast
        self.nbase = 4 * width + 3
        self.local_cap = 2 * self.slots
        self.domain_slots = width * self.slots
        self.holder_dtype = Int16 if self.domain_slots <= 32767 else Int32
        capacity_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
        smem_budget = capacity_bytes - 1024
        stages = 0
        for s in range(MAX_LOAD_STAGES, 1, -1):
            if self._calc_smem_bytes(s, 0, True) <= smem_budget:
                stages = s
                break
        self.buffered = stages >= 2
        if self.buffered:
            self.stages = stages
        else:
            stages = 0
            for s in range(MAX_LOAD_STAGES, 0, -1):
                if self._calc_smem_bytes(s, 0, False) <= smem_budget:
                    stages = s
                    break
            if stages == 0:
                raise ValueError(f"RDMA grad reduce exceeds the {smem_budget}-byte shared-memory budget")
            self.stages = stages
        bulk_stages = 0
        if self.use_wide_ops and self.buffered and self.frame % 16 == 0:
            for bs in range(MAX_BULK_STAGES, BULK_READ_DEPTH, -1):
                if self._calc_smem_bytes(self.stages, bs, True) <= smem_budget:
                    bulk_stages = bs
                    break
        self.bulk_stages = bulk_stages

    @property
    def bulk_add(self):
        # The bulk ring needs cached routes. Keep the launch and allocator in
        # sync even when a caller forces the unbuffered specialization.
        return self.buffered and self.bulk_stages > BULK_READ_DEPTH

    @property
    def private_bars(self):
        return 2 * self.bulk_stages if self.bulk_add else 0

    @property
    def storage_bytes(self):
        return max(self.stages * TILE_BYTES, self.bulk_stages * BULK_TILE_BYTES if self.bulk_add else 0)

    def _calc_smem_bytes(self, stages, bulk_stages, buffered):
        # Mirror SmemAllocator order and alignments in kernel().
        def _align(n, a):
            return (n + a - 1) // a * a

        use_bulk = buffered and bulk_stages > BULK_READ_DEPTH
        private_bars = 2 * bulk_stages if use_bulk else 0
        # 8-byte aligned arrays first (zero internal padding).
        offset = (2 * stages + private_bars) * 8                # bars: Int64[...]
        offset += self.nbase * 8                                # bases: Int64[nbase]
        offset += 2 * (self.G + self.D + 1) * 8                 # inputs: Int64[...]
        if buffered:
            offset += self.G * 8                                # progress: Int64[G]
            if use_bulk:
                offset += bulk_stages * 8                       # bulk_dst: Int64[bulk_stages]
        # 4-byte aligned arrays next (zero internal padding).
        offset += REDUCE_SIGNALS * 4                            # flags: Int32[REDUCE_SIGNALS]
        offset += 3 * 4                                         # aligned: Int32[3] (flag + 2-slot fallback ping-pong)
        if buffered:
            offset += 5 * 4                                     # nroute: Int32[5]
            offset += self.G * 4                                # busy: Int32[G]
            offset += self.local_cap * LOCAL_WORDS * 4          # local_routes
            offset += self.slots * FINISH_WORDS * 4             # finish_routes
            if self.D > 1:
                offset += self.domain_slots * 4                 # stage_routes
                offset += self.domain_slots * IMPORT_WORDS * 4  # import_routes
            if use_bulk:
                offset += bulk_stages * 4                       # bulk_meta: Int32[bulk_stages]
            if self.D > 1:
                holder_elem = 2 if self.holder_dtype is Int16 else 4
                offset = _align(offset, holder_elem) + self.domain_slots * holder_elem
        offset = _align(offset, 64) + 128                       # desc: Uint8[128] (align 64)
        storage_bytes = max(stages * TILE_BYTES, bulk_stages * BULK_TILE_BYTES if use_bulk else 0)
        return _align(offset, 128) + storage_bytes              # storage (align 128)

    def _smem_bytes(self):
        return self._calc_smem_bytes(self.stages, self.bulk_stages if self.bulk_add else 0, self.buffered)

    @cute.jit
    def domain_key(self, topology, expert, domain):
        return topology[0][expert * self.D + domain]

    @cute.jit
    def _decode_span(self, span):
        here = (span >> self.slot_bits) & ((1 << self.rail_bits) - 1)
        head = (span & 0x7FFFFFFF) >> (self.slot_bits + self.rail_bits)
        return here, head

    @cute.jit
    def local_count(self, topology, expert):
        here, _ = self._decode_span(topology[1][expert])
        return here

    @cute.jit
    def local_peer(self, topology, expert, index):
        _, head = self._decode_span(topology[1][expert])
        return topology[2][head + index]

    @cute.jit
    def partial_key(self, topology, copies, e, domain, rail):
        slot = pool_slot(copies, domain * self.G + rail, e, self.slots)
        key = rail * self.slots + slot
        if slot < 0:
            key = self.domain_key(topology, e, domain)
        return key

    @cute.jit
    def stripe(self, topology, two_stage, expert, local_rail):
        earlier, count, on = Int32(0), Int32(1), cutlass.Boolean(False)
        if topology[1][expert] < 0:
            earlier, count, on = local_rail, Int32(self.G), cutlass.Boolean(True)
        else:
            here = self.local_count(topology, expert)
            if here > 1 and two_stage != 0:
                value = topology[3][expert] & 0x7FFFFFFF
                earlier, count, on = (value >> 1) // (self.G + 1), (value >> 1) % (self.G + 1), (value & 1) != 0
            else:
                on = local_rail == (expert // self.slots) % self.G
        return earlier, count, on

    @cute.jit
    def inbox(self, topology, expert):
        base, nf = Int32(0), Int32(0)
        if topology[1][expert] < 0:
            base = topology[4][expert]
            nf = topology[4][expert + 1] - base
        return base, nf

    @cute.jit
    def my_slot(self, topology, e):
        return (topology[1][e] & ((1 << self.slot_bits) - 1)) - 1

    @cute.jit
    def projection(self, p):
        if cutlass.const_expr(self.sizes[0] == self.sizes[1] == self.sizes[2]):
            return Int64(p) * self.sizes[0], Int64(self.sizes[0])
        origin, size = Int64(0), Int64(self.sizes[0])
        if p == 1:
            origin, size = Int64(self.sizes[0]), Int64(self.sizes[1])
        elif p == 2:
            origin, size = Int64(self.sizes[0] + self.sizes[1]), Int64(self.sizes[2])
        return origin, size

    @cute.jit
    def expert(self, queue, role, index):
        offset = Int32(0)
        if role == TX:
            offset = self.frame_capacity
        elif role == LOCAL_FORWARD:
            offset = self.frame_capacity + self.foreign_capacity
        elif role == OWNER:
            offset = self.queue_offsets[OWNER]
        return queue[3 * (offset + index)] // self.T

    @cute.jit
    def advance(self, role, first, last):
        return Int32(self.T) if role == OWNER else cutlass.max(Int32(1), last - first)

    @cute.jit
    def wave_count(self, network, pool_returns):
        if cutlass.const_expr(self.D == 1):
            if cutlass.const_expr(
                self.buffered
                and self.pipeline_waves
                and self.blocks > 16
                and self.frame % TILE_BYTES == 0
                and all(v % self.frame == 0 for v in self.sizes)
                and sum(self.sizes) >= (192 << 20)
            ):
                # Large D==1 singleton workloads at >16 SM benefit from 4-wave
                # overlapped pool zeroing; smaller payloads or 16 SM stay 1-wave
                # to avoid extra wave-barrier overhead.
                return Int32(self.rounds)
            return Int32(self.rounds) if pool_returns else Int32(1)
        waves = Int32(self.rounds) if network else Int32(1)
        if cutlass.const_expr(self.singleton_rounds != self.rounds):
            if network and not pool_returns:
                waves = Int32(self.singleton_rounds)
        return waves

    @cute.jit
    def _in_cohort(self, rail, expert, w):
        if cutlass.const_expr(self.cohorts == 1):
            return cutlass.Boolean(True)
        return (rail * self.cohorts // self.G + expert) % self.cohorts == w % self.cohorts

    @cute.jit
    def _cohort_peers(self, expert, w):
        # Invert _in_cohort for the owner pulling this wave's contiguous peer range.
        cohort = (w % self.cohorts + self.cohorts - expert % self.cohorts) % self.cohorts
        first = (cohort * self.G + self.cohorts - 1) // self.cohorts
        end = ((cohort + 1) * self.G + self.cohorts - 1) // self.cohorts
        return first, end - first

    @cute.jit
    def _wave_bounds(self, begin, end, w, waves):
        frames = Int32((cutlass.max(Int64(0), end - begin) + self.frame - 1) // self.frame)
        lo = begin + Int64(frames * w // waves) * self.frame
        hi = cutlass.min(end, begin + Int64(frames * (w + 1) // waves) * self.frame)
        return lo, hi

    @cute.jit
    def interval(self, expert, rail, first, last, nf, page, unit, w, waves):
        start = Int64(first) * self.frame
        end = cutlass.min(Int64(sum(self.sizes)), Int64(last) * self.frame)
        frag = start
        if nf != 0:
            frag += Int64(page) * unit
            end = cutlass.min(end, frag + Int64(unit))
        elif page != 0:
            end = start
        cohort, round_id = Int32(1), w
        if cutlass.const_expr(self.cohorts > 1):
            if nf != 0:
                cohort = self.cohorts
                round_id = w // cohort
                if not self._in_cohort(rail, expert, w):
                    end = frag
        rounds = cutlass.max(Int32(1), waves // cohort)
        lo, hi = self._wave_bounds(frag, end, round_id, rounds)
        return frag, lo, hi

    @cute.jit
    def payload(
        self,
        rank,
        topology,
        copies,
        two_stage,
        queue,
        totals,
        step,
        page,
        unit,
        w,
        waves,
        bases,
        inputs,
        storage,
        bars,
        sequence,
        aligned,
        control,
        ctrl_off,
    ):
        tid, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        domain = rank // self.G
        rotation = Int32(0)
        for visit in cutlass.range(1 + Int32(step == LOCAL)):
            role = Int32(TX)
            if step == LOCAL:
                role = Int32(OWNER) if visit == 0 else Int32(LOCAL_FORWARD)
            elif step == IMPORT:
                role = Int32(HOME)
            elif step == FINISH:
                role = Int32(OWNER)
            index = Int32(0)
            while index < totals[role]:
                e = self.expert(queue, role, index)
                advance = Int32(1)
                if (topology[3][e] & 0x7FFFFFFF) != 0:
                    ts = two_stage[e]
                    owner, here = e // self.slots, self.local_count(topology, e)
                    home = owner // self.G
                    local_rail = rank % self.G
                    prior, stripes, assigned = self.stripe(topology, ts, e, local_rail)
                    first, last = frame_end(prior, self.T, stripes), frame_end(prior + Int32(assigned), self.T, stripes)
                    advance = self.advance(role, first, last)
                    base, nf = self.inbox(topology, e)
                    mine = self.my_slot(topology, e)
                    # Direct single-replica reads collapse all owner queue frames.
                    # A sole import with no home copies is already the rail's final partial.
                    direct = step == LOCAL and role == OWNER and nf == 0 and here == 1 and page == 0
                    pull_import = nf > 0
                    local_return = step == FINISH and nf == 0 and here > 1 and ts != 0 and page == 0
                    is_return = (step == FINISH and pull_import) or local_return
                    calculate = cutlass.Boolean(False)
                    if step == STAGE:
                        calculate = domain != home and here > 0 and assigned
                    elif step == IMPORT:
                        calculate = domain == home and nf > 0 and assigned and (rank == owner or here > 0 or nf > 1)
                    elif step == LOCAL:
                        if role == LOCAL_FORWARD:
                            calculate = (
                                nf == 0 and domain == home and rank != owner and here > 1 and mine >= 0 and assigned
                            )
                        elif nf == 0 and here > 1:
                            calculate = ts == 0 and rank == owner
                    iterations = here if local_return else (Int32(self.G) if is_return else Int32(1))
                    offset, limit = Int32(0), iterations
                    first_job, stride = Int32(0), Int32(1)
                    if is_return:
                        if cutlass.const_expr(self.cohorts > 1):
                            if pull_import:
                                offset, limit = self._cohort_peers(e, w)
                        first_job = block % limit
                        stride = Int32(self.blocks)
                    if direct or calculate or is_return:
                        for j in cutlass.range(first_job, limit, stride):
                            rail, lo_f, hi_f = local_rail, first, last
                            valid = cutlass.Boolean(True)
                            source_slot = Int32(-1)
                            if local_return:
                                key = self.local_peer(topology, e, j)
                                rail, source_slot = key // self.slots, key % self.slots
                                lo_f, hi_f = frame_end(j, self.T, here), frame_end(j + 1, self.T, here)
                                valid = rail != local_rail
                            elif is_return:
                                rail = j + offset
                                lo_f = frame_end(rail, self.T, Int32(self.G))
                                hi_f = frame_end(rail + 1, self.T, Int32(self.G))
                                valid = rail != local_rail
                            elif step == LOCAL and role == OWNER:
                                lo_f, hi_f = Int32(0), Int32(self.T)
                            frag, lo, hi = self.interval(e, rail, lo_f, hi_f, nf, page, unit, w, waves)
                            for p in cutlass.range(3, unroll=1):
                                proj, size = self.projection(p)
                                start = cutlass.max(lo, Int64(proj))
                                end = cutlass.min(hi, Int64(proj + size))
                                if direct:
                                    tiles = Int32((size + TILE_BYTES - 1) // TILE_BYTES)
                                    start = proj + cutlass.min(Int64(size), Int64(tiles * w // waves) * TILE_BYTES)
                                    end = proj + cutlass.min(Int64(size), Int64(tiles * (w + 1) // waves) * TILE_BYTES)
                                if valid and start < end:
                                    length, row = end - start, start - proj
                                    original = Int64(e % self.slots) * size + row
                                    rotation = Int32((original // TILE_BYTES) % self.blocks)
                                    cell = Int64(base) * unit + start - frag
                                    if direct or is_return:
                                        out = bases[4 * self.G + p] + original
                                        src = bases[3 * self.G + rail] + cell
                                        if is_return and nf > 0 and here > 0:
                                            holder = self.partial_key(topology, copies, e, domain, rail)
                                            src = (
                                                bases[p * self.G + holder // self.slots]
                                                + Int64(holder % self.slots) * size
                                                + row
                                            )
                                        if local_return:
                                            src = bases[p * self.G + rail] + Int64(source_slot) * size + row
                                        if direct:
                                            key = self.local_peer(topology, e, 0)
                                            src = (
                                                bases[p * self.G + key // self.slots]
                                                + Int64(key % self.slots) * size
                                                + row
                                            )
                                        ready = cute.make_ptr(
                                            Int32, control.lsa_pointer(ctrl_off + Int64(PARTIAL_READY) + Int64(w) * 4, rail)
                                        )
                                        epoch = w if is_return else Int32(-1)
                                        cta = (block - rotation % self.blocks + self.blocks) % self.blocks
                                        nctas = Int32(self.blocks)
                                        if is_return:
                                            cta = block // limit
                                            nctas = (self.blocks - 1 - first_job) // limit + 1
                                        sequence = _add_range(
                                            out,
                                            src,
                                            length,
                                            cta,
                                            nctas,
                                            storage,
                                            bars,
                                            sequence,
                                            aligned,
                                            ready,
                                            epoch,
                                            True,
                                            self.stages,
                                        )
                                    else:
                                        inplace = step != 0 and rank == owner
                                        dest_bank = Int32(3 * self.G + local_rail)
                                        dst = cell
                                        if inplace:
                                            dest_bank, dst = Int32(4 * self.G + p), original
                                        elif step != 0 and here > 0:
                                            holder = self.partial_key(topology, copies, e, domain, local_rail)
                                            dest_bank = p * self.G + holder // self.slots
                                            dst = Int64(holder % self.slots) * size + row
                                        # Without a home copy, several foreign partials merge
                                        # into the first received RDMA packet in place.
                                        if inplace and tid == 0:
                                            inputs[0], inputs[1] = Int64(dest_bank), original
                                        for i in cutlass.range(tid, here, THREADS):
                                            key = self.local_peer(topology, e, i)
                                            ix = 2 * (Int32(inplace) + i)
                                            inputs[ix], inputs[ix + 1] = (
                                                Int64(p * self.G + key // self.slots),
                                                Int64(key % self.slots) * size + row,
                                            )
                                        nsrc = here + Int32(inplace)
                                        if step == IMPORT:
                                            for d in cutlass.range(self.D):
                                                if d != home and self.domain_key(topology, e, d) >= 0:
                                                    if tid == 0:
                                                        inputs[2 * nsrc] = Int64(3 * self.G + local_rail)
                                                        inputs[2 * nsrc + 1] = (
                                                            cell + Int64(nsrc - here - Int32(inplace)) * unit
                                                        )
                                                    nsrc += 1
                                        named_barrier_sync(4, THREADS)
                                        sequence = _sum_range(
                                            bases,
                                            inputs,
                                            dest_bank,
                                            dst,
                                            nsrc,
                                            length,
                                            rotation,
                                            self.blocks,
                                            storage,
                                            bars,
                                            sequence,
                                            self.stages,
                                            aligned,
                                        )
                                        named_barrier_sync(4, THREADS)
                index += advance
        return sequence

    @cute.jit
    def cache_routes(self, rank, fields, copies, two_stage, queue, totals, routes, counts):
        tid = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
        domain, rail = rank // self.G, rank % self.G
        first = frame_end(rail, self.T, Int32(self.G))
        stop = frame_end(rail + 1, self.T, Int32(self.G))
        width = cutlass.max(Int32(1), stop - first)
        ntx = Int32(totals[TX]) // width if cutlass.const_expr(self.D > 1) else Int32(0)
        nhome = Int32(totals[HOME]) // width if cutlass.const_expr(self.D > 1) else Int32(0)
        nowner = Int32(totals[OWNER]) // self.T
        local_routes = routes[0]
        finish_routes = routes[1]
        # Deterministic order-preserving compaction across all CTAs so cross-CTA
        # global work_counters map every CTA to the exact same tile indices:
        #   warp 0: IMPORT (0..nhome-1)
        #   warp 1: LOCAL (0..nowner-1 then 0..slots-1) and FINISH (0..nowner-1)
        #   warp >= 2: STAGE (unfiltered 0..ntx-1, direct index write)
        if warp == Int32(0):
            if cutlass.const_expr(self.D > 1):
                n_imp = Int32(0)
                for base_idx in cutlass.range(Int32(0), nhome, 32):
                    idx = base_idx + lane
                    keep = cutlass.Boolean(False)
                    e = Int32(0)
                    holder = Int32(-1)
                    if idx < nhome:
                        e = queue[3 * (idx * width)] // self.T
                        base = Int32(fields[4][e])
                        nf = Int32(fields[4][e + 1]) - base
                        here = self.local_count(fields, e)
                        if rank == e // self.slots or here > Int32(0) or nf > Int32(1):
                            keep = cutlass.Boolean(True)
                            if here > Int32(0):
                                holder = self.partial_key(fields, copies, e, domain, rail)
                    mask = Uint32(cute.arch.vote_ballot_sync(keep))
                    if keep:
                        pos = n_imp + popc_b32(mask & lane_mask)
                        routes[3][pos * IMPORT_WORDS] = e
                        routes[3][pos * IMPORT_WORDS + 1] = holder
                    n_imp += popc_b32(mask)
                if lane == Int32(0):
                    counts[IMPORT] = n_imp
            else:
                if lane == Int32(0):
                    counts[STAGE] = Int32(0)
                    counts[IMPORT] = Int32(0)
        elif warp == Int32(1):
            n_loc = Int32(0)
            n_fin = Int32(0)
            for base_idx in cutlass.range(Int32(0), nowner, 32):
                idx = base_idx + lane
                emit_loc = cutlass.Boolean(False)
                emit_fin = cutlass.Boolean(False)
                loc_kind = Int32(0)
                loc_rail = Int32(0)
                loc_key = Int32(-1)
                fin_kind = Int32(0)
                e = Int32(0)
                if idx < nowner:
                    e = queue[3 * (self.queue_offsets[OWNER] + idx * self.T)] // self.T
                    span = Int32(fields[1][e])
                    here, head = self._decode_span(span)
                    ts = Int32(two_stage[e])
                    if span >= Int32(0) and here == Int32(1):
                        key = Int32(fields[2][head])
                        emit_loc = cutlass.Boolean(True)
                        loc_kind = Int32(DIRECT_POOL)
                        loc_rail = key // self.slots
                        loc_key = key
                    elif span >= Int32(0) and ts == Int32(0):
                        emit_loc = cutlass.Boolean(True)
                        loc_kind = Int32(OWNER_LOCAL)
                        loc_rail = rail
                        loc_key = Int32(-1)
                    elif span < Int32(0):
                        if cutlass.const_expr(self.D > 1):
                            emit_fin = cutlass.Boolean(True)
                            fin_kind = Int32(INBOX_RETURN)
                    elif span >= Int32(0) and here > Int32(1) and ts != Int32(0):
                        emit_fin = cutlass.Boolean(True)
                        fin_kind = Int32(LOCAL_RETURN)
                loc_mask = Uint32(cute.arch.vote_ballot_sync(emit_loc))
                if emit_loc:
                    row = (n_loc + popc_b32(loc_mask & lane_mask)) * LOCAL_WORDS
                    local_routes[row] = loc_kind
                    local_routes[row + 1] = e
                    local_routes[row + 2] = loc_rail
                    local_routes[row + 3] = Int32(0)
                    local_routes[row + 4] = Int32(self.T)
                    local_routes[row + 5] = loc_key
                n_loc += popc_b32(loc_mask)
                fin_mask = Uint32(cute.arch.vote_ballot_sync(emit_fin))
                if emit_fin:
                    row = (n_fin + popc_b32(fin_mask & lane_mask)) * FINISH_WORDS
                    finish_routes[row] = fin_kind
                    finish_routes[row + 1] = e
                n_fin += popc_b32(fin_mask)
            n_bulk = n_loc
            for base_idx in cutlass.range(0, self.slots, 32):
                slot = base_idx + lane
                emit_rel = cutlass.Boolean(False)
                e = Int32(0)
                rel_first = Int32(0)
                rel_stop = Int32(0)
                ordinal = Int32(0)
                if slot < Int32(self.slots):
                    e = Int32(copies[rank * self.slots + slot])
                    if e >= Int32(0) and e // (self.slots * self.G) == domain:
                        span = Int32(fields[1][e])
                        here, _ = self._decode_span(span)
                        if span >= Int32(0) and here > Int32(1) and Int32(two_stage[e]) != Int32(0):
                            packed = Int32(fields[3][e]) & 0x7FFFFFFF
                            stripes = (packed >> 1) % (self.G + 1)
                            ordinal = (packed >> 1) // (self.G + 1)
                            emit_rel = cutlass.Boolean(True)
                            rel_first = frame_end(ordinal, self.T, stripes)
                            rel_stop = frame_end(ordinal + 1, self.T, stripes)
                rel_mask = Uint32(cute.arch.vote_ballot_sync(emit_rel))
                n_bulk += popc_b32(cute.arch.vote_ballot_sync(emit_rel & (ordinal < Int32(2))))
                if emit_rel:
                    row = (n_loc + popc_b32(rel_mask & lane_mask)) * LOCAL_WORDS
                    local_routes[row] = Int32(RELAY_LOCAL)
                    local_routes[row + 1] = e
                    # The local relay's own rail is implicit. Cache its position
                    # in the ordered replica list instead of scanning peer IDs.
                    local_routes[row + 2] = ordinal
                    local_routes[row + 3] = rel_first
                    local_routes[row + 4] = rel_stop
                    local_routes[row + 5] = slot
                n_loc += popc_b32(rel_mask)
            if lane == Int32(0):
                counts[LOCAL] = n_loc
                counts[FINISH] = n_fin
                counts[LOCAL_BULK] = n_bulk
        else:
            if cutlass.const_expr(self.D > 1):
                for idx in cutlass.range(tid - Int32(64), ntx, BLOCK_THREADS - 64):
                    routes[2][idx] = queue[3 * (self.frame_capacity + idx * width)] // self.T
                if tid == Int32(64):
                    counts[STAGE] = ntx
        cute.arch.barrier()
        if cutlass.const_expr(self.D > 1):
            nfin = counts[FINISH]
            for idx in cutlass.range(tid, nfin * self.G, BLOCK_THREADS):
                r_idx = idx // self.G
                peer = idx % self.G
                if finish_routes[r_idx * FINISH_WORDS] == Int32(INBOX_RETURN):
                    e = finish_routes[r_idx * FINISH_WORDS + 1]
                    here = self.local_count(fields, e)
                    holder = Int32(-1)
                    if here > 0:
                        holder = self.partial_key(fields, copies, e, domain, peer)
                    routes[4][idx] = self.holder_dtype(holder)
            cute.arch.barrier()

    @cute.jit
    def _stage_import_window(self, rail0, page, unit, w, waves):
        first_f = frame_end(rail0, self.T, Int32(self.G))
        stop_f = frame_end(rail0 + Int32(1), self.T, Int32(self.G))
        start_f = Int64(first_f) * self.frame
        end_f = cutlass.min(Int64(sum(self.sizes)), Int64(stop_f) * self.frame)
        frag = start_f + Int64(page) * unit
        end_p = cutlass.min(end_f, frag + unit)
        rounds = cutlass.max(Int32(1), waves // Int32(self.cohorts))
        round_id = w // Int32(self.cohorts)
        lo, hi = self._wave_bounds(frag, end_p, round_id, rounds)
        return frag, lo, hi

    @cute.jit
    def _import_seed(self, fields, head, here, nf, inplace, holder, rail):
        # Source list = local replicas in rank order, then packets in domain
        # order. The owner starts with its gradient and consumes every source.
        # Other rails start with packet 0 (no home replica) or a pool slot.
        # A negative seed selects the register sum, keeping one remote store
        # and preserving rank order when the holder is later in the tree.
        seed = here + nf if inplace else Int32(0)
        if not inplace and here > Int32(0) and here + nf > Int32(2):
            if holder // self.slots != rail:
                seed = Int32(-1)
            elif here > Int32(1):
                if holder != Int32(fields[2][head]):
                    seed = Int32(1) if holder == Int32(fields[2][head + 1]) else Int32(-1)
        return seed

    @cute.jit
    def _local_route_info(self, local_routes, i, rail0, page, w, waves, pool_returns, n_finish, busy, step):
        row = i * LOCAL_WORDS
        kind = local_routes[row]
        e = local_routes[row + 1]
        peer_or_ordinal = local_routes[row + 2]
        first_f = local_routes[row + 3]
        stop_f = local_routes[row + 4]
        key = local_routes[row + 5]
        valid = page == Int32(0)
        prefix = cutlass.Boolean(False)
        if cutlass.const_expr(self.pipeline_waves):
            advance = (
                page == Int32(0)
                and waves > Int32(1)
                and w < waves - Int32(1)
                and (busy[rail0] & (Int32(1) << w)) == Int32(0)
            )
            prefix = advance
            if cutlass.const_expr(self.D == 1):
                prefix = advance and pool_returns and n_finish > Int32(0)
            if step == Int32(EARLY_LOCAL):
                valid = valid and (
                    (kind == Int32(RELAY_LOCAL) and advance)
                    or (kind == Int32(DIRECT_POOL) and prefix)
                )
            else:
                valid = valid and not (kind == Int32(RELAY_LOCAL) and advance)
        lo = Int64(0)
        hi = Int64(0)
        if valid:
            start_f = Int64(first_f) * self.frame
            end_f = cutlass.min(Int64(sum(self.sizes)), Int64(stop_f) * self.frame)
            lo, hi = self._wave_bounds(start_f, end_f, w, waves)
            valid = lo < hi or kind == Int32(DIRECT_POOL)
        return kind, e, peer_or_ordinal, key, valid, prefix, lo, hi

    @cute.jit
    def _local_proj_slice(self, kind, proj, size, lo, hi, w, waves, prefix, step):
        begin = cutlass.max(proj, lo)
        finish = cutlass.min(proj + size, hi)
        if kind == Int32(DIRECT_POOL):
            tiles_p = Int32((size + TILE_BYTES - 1) // TILE_BYTES)
            begin = proj + cutlass.min(size, Int64(tiles_p * w // waves) * TILE_BYTES)
            finish = proj + cutlass.min(size, Int64(tiles_p * (w + 1) // waves) * TILE_BYTES)
            if prefix:
                cut = begin + (finish - begin) // (2 * TILE_BYTES) * TILE_BYTES
                if step == Int32(EARLY_LOCAL):
                    finish = cut
                else:
                    begin = cut
        return begin, finish

    @cute.jit
    def _finish_run_peers(self, fields, kind, e, step, w):
        is_inbox = cutlass.Boolean(False)
        if cutlass.const_expr(self.D > 1):
            is_inbox = kind == Int32(INBOX_RETURN)
        offset = Int32(0)
        n_peers = Int32(0)
        base = Int32(0)
        here = Int32(0)
        head = Int32(0)
        if not (step == Int32(EARLY_PULL) and is_inbox):
            if cutlass.const_expr(self.D > 1):
                if is_inbox:
                    n_peers = Int32(self.G)
                    if cutlass.const_expr(self.cohorts > 1):
                        offset, n_peers = self._cohort_peers(e, w)
                    base = Int32(fields[4][e])
            if not is_inbox:
                here, head = self._decode_span(fields[1][e])
                n_peers = here
        return is_inbox, offset, n_peers, base, here, head

    @cute.jit
    def _finish_peer_window(
        self, routes, fields, is_inbox, r_idx, offset, here, head, pos, rail0, page, unit, w, waves, busy, step
    ):
        peer = Int32(0)
        first_f = Int32(0)
        stop_f = Int32(0)
        src_key = Int32(-1)
        valid = cutlass.Boolean(False)
        if cutlass.const_expr(self.D > 1):
            if is_inbox:
                peer = offset + pos
                valid = peer != rail0
                first_f = frame_end(peer, self.T, Int32(self.G))
                stop_f = frame_end(peer + Int32(1), self.T, Int32(self.G))
                src_key = Int32(routes[4][r_idx * self.G + peer])
        if not is_inbox:
            src_key = Int32(fields[2][head + pos])
            peer = src_key // self.slots
            valid = (page == Int32(0)) and (peer != rail0)
            if cutlass.const_expr(self.pipeline_waves):
                advance = (
                    page == Int32(0)
                    and waves > Int32(1)
                    and w < waves - Int32(1)
                    and (busy[peer] & (Int32(1) << w)) == Int32(0)
                )
                if step == Int32(EARLY_PULL):
                    valid = valid and advance
                else:
                    valid = valid and (not advance)
            first_f = frame_end(pos, self.T, here)
            stop_f = frame_end(pos + Int32(1), self.T, here)
        frag = Int64(0)
        lo = Int64(0)
        hi = Int64(0)
        if valid:
            start_f = Int64(first_f) * self.frame
            end_f = cutlass.min(Int64(sum(self.sizes)), Int64(stop_f) * self.frame)
            frag = start_f
            rounds = waves
            round_id = w
            if is_inbox:
                frag += Int64(page) * unit
                end_f = cutlass.min(end_f, frag + unit)
                if cutlass.const_expr(self.cohorts > 1):
                    rounds = cutlass.max(Int32(1), waves // Int32(self.cohorts))
                    round_id = w // Int32(self.cohorts)
            lo, hi = self._wave_bounds(frag, end_f, round_id, rounds)
            valid = lo < hi
        return peer, src_key, frag, lo, hi, valid

    @cute.jit
    def _finish_src_addr(self, bases, is_inbox, peer, src_key, base, unit, begin, frag, p, size, off):
        src = bases[p * self.G + peer] + Int64(src_key % self.slots) * size + off
        if is_inbox:
            if src_key < Int32(0):
                src = bases[3 * self.G + peer] + Int64(base) * unit + begin - frag
            else:
                src = bases[p * self.G + src_key // self.slots] + Int64(src_key % self.slots) * size + off
        return src

    @cute.jit
    def _consume_bulk_producer(
        self,
        rank,
        fields,
        step,
        route_step,
        page,
        unit,
        w,
        waves,
        pool_returns,
        bases,
        storage,
        bulk_bars,
        bulk_ring,
        bulk_seq,
        routes,
        counts,
        progress,
        busy,
        work_counters,
        aligned,
        bulk_parity,
    ):
        """Dynamic work-stealing G2S producer (tid == 0) for bulk-eligible spans."""
        block = cute.arch.block_idx()[0]
        rail0 = rank % self.G
        local_routes = routes[0]
        finish_routes = routes[1]
        bulk_dst = bulk_ring[0]
        bulk_meta = bulk_ring[1]
        nruns = Int32(counts[route_step])

        # 64 KiB chunks (4 tiles) align with STAGE chunk-outer C=4 and give
        # fine-grained tail stealing; large LOCAL spans use 128 KiB (8 tiles).
        chunk = Int32(8) if (route_step == Int32(LOCAL) and cutlass.const_expr(sum(self.sizes) >= (128 << 20))) else Int32(4)

        step_base = Int32(w * WORK_COUNTERS_PER_WAVE)
        if step == Int32(IMPORT):
            step_base += Int32(WC_IMPORT_OFF)
        elif step == Int32(LOCAL):
            step_base += Int32(WC_LOCAL_OFF)
        elif step == Int32(EARLY_LOCAL):
            step_base += Int32(WC_EARLY_LOCAL_OFF)
        elif step == Int32(FINISH):
            step_base += Int32(WC_FINISH_OFF)
        elif step == Int32(EARLY_PULL):
            step_base += Int32(WC_EARLY_PULL_OFF)
        waited_lo = Uint64(0)
        waited_hi = Uint64(0)
        saw_fallback = cutlass.Boolean(False)

        if cutlass.const_expr(self.D > 1):
            if route_step == Int32(STAGE) or route_step == Int32(IMPORT):
                counter_ptr = (work_counters.iterator + step_base).toint().ir_value()
                cursor = Int32(0)
                claim = atom_add_relaxed_gpu_s32(counter_ptr, chunk)
                claim_end = claim + chunk
                frag, lo, hi = self._stage_import_window(rail0, page, unit, w, waves)
                if lo < hi:
                    if route_step == Int32(STAGE):
                        stage_routes = routes[2]
                        for i in cutlass.range(nruns):
                            e = stage_routes[i]
                            if self._in_cohort(rail0, e, w):
                                base = Int32(fields[4][e])
                                here, head = self._decode_span(fields[1][e])
                                for p in cutlass.range(3, unroll=1):
                                    proj, size = self.projection(p)
                                    begin = cutlass.max(proj, lo)
                                    finish = cutlass.min(proj + size, hi)
                                    if begin < finish:
                                        length = finish - begin
                                        nt = Int32((length + BULK_TILE_BYTES - 1) // BULK_TILE_BYTES)
                                        while claim < cursor + nt:
                                            a = claim - cursor
                                            b = cutlass.min(claim_end, cursor + nt) - cursor
                                            off = begin - proj
                                            dst_base = bases[3 * self.G + rail0] + Int64(base) * unit + begin - frag
                                            # Seed the staging buffer with an exact S2G copy.
                                            for j in cutlass.range(here):
                                                k = Int32(fields[2][head + j])
                                                src_base = (
                                                    bases[p * self.G + k // self.slots]
                                                    + Int64(k % self.slots) * size
                                                    + off
                                                )
                                                bulk_seq = _bulk_push_span(
                                                    storage, bulk_bars, bulk_dst, bulk_meta, bulk_seq,
                                                    src_base, dst_base, length, a, b, self.bulk_stages,
                                                    repeated=j > Int32(0), add=j > Int32(0),
                                                )
                                            claim += b - a
                                            if claim >= claim_end:
                                                claim = atom_add_relaxed_gpu_s32(counter_ptr, chunk)
                                                claim_end = claim + chunk
                                        cursor += nt
                    else:
                        import_routes = routes[3]
                        for i in cutlass.range(nruns):
                            e = import_routes[i * IMPORT_WORDS]
                            holder = import_routes[i * IMPORT_WORDS + 1]
                            if self._in_cohort(rail0, e, w):
                                base = Int32(fields[4][e])
                                nf = Int32(fields[4][e + 1]) - base
                                here, head = self._decode_span(fields[1][e])
                                inplace = rank == e // self.slots
                                seed = self._import_seed(fields, head, here, nf, inplace, holder, rail0)
                                if seed < Int32(0):
                                    saw_fallback = cutlass.Boolean(True)
                                else:
                                    adds = here + nf - Int32(not inplace)
                                    for p in cutlass.range(3, unroll=1):
                                        proj, size = self.projection(p)
                                        begin = cutlass.max(proj, lo)
                                        finish = cutlass.min(proj + size, hi)
                                        if begin < finish:
                                            length = finish - begin
                                            nt = Int32((length + BULK_TILE_BYTES - 1) // BULK_TILE_BYTES)
                                            while claim < cursor + nt:
                                                a = claim - cursor
                                                b = cutlass.min(claim_end, cursor + nt) - cursor
                                                off = begin - proj
                                                cell = Int64(base) * unit + begin - frag
                                                dst_base = bases[3 * self.G + rail0] + cell
                                                if inplace:
                                                    dst_base = (
                                                        bases[4 * self.G + p] + Int64(e % self.slots) * size + off
                                                    )
                                                elif here > Int32(0):
                                                    dst_base = (
                                                        bases[p * self.G + holder // self.slots]
                                                        + Int64(holder % self.slots) * size
                                                        + off
                                                    )
                                                for j in cutlass.range(adds):
                                                    idx = j + Int32(j >= seed)
                                                    src_base = Int64(0)
                                                    if idx < here:
                                                        k = Int32(fields[2][head + idx])
                                                        src_base = (
                                                            bases[p * self.G + k // self.slots]
                                                            + Int64(k % self.slots) * size + off
                                                        )
                                                    else:
                                                        src_base = (
                                                            bases[3 * self.G + rail0] + cell + Int64(idx - here) * unit
                                                        )
                                                    bulk_seq = _bulk_push_span(
                                                        storage, bulk_bars, bulk_dst, bulk_meta, bulk_seq,
                                                        src_base, dst_base, length, a, b, self.bulk_stages,
                                                        repeated=j > Int32(0),
                                                    )
                                                claim += b - a
                                                if claim >= claim_end:
                                                    claim = atom_add_relaxed_gpu_s32(counter_ptr, chunk)
                                                    claim_end = claim + chunk
                                            cursor += nt

        if route_step == Int32(LOCAL):
            local_lanes = cutlass.min(nruns, Int32(min(LOCAL_LANES, self.blocks)))
            local_first = block % local_lanes
            for lane_pass in cutlass.range(local_lanes):
                lane_id = (local_first + lane_pass) % local_lanes
                counter_ptr = (work_counters.iterator + step_base + lane_id).toint().ir_value()
                cursor = Int32(0)
                claim = atom_add_relaxed_gpu_s32(counter_ptr, chunk)
                claim_end = claim + chunk
                for i in cutlass.range(lane_id, nruns, local_lanes):
                    kind, e, peer_or_ordinal, key, valid, prefix, lo, hi = self._local_route_info(
                        local_routes, i, rail0, page, w, waves, pool_returns, counts[FINISH], busy, step
                    )
                    relay = kind == Int32(RELAY_LOCAL)
                    if valid and relay and peer_or_ordinal >= Int32(2):
                        # Every CTA scans every route before claiming its tiles.
                        # The ordered pass must include all CTAs, even idle ones.
                        saw_fallback = cutlass.Boolean(True)
                        valid = cutlass.Boolean(False)
                    if valid:
                        # An owner starts with its own gradient. For either of the
                        # first two relay ranks the first add combines ranks 0 and
                        # 1 of the replica list, then adds each later rank in order.
                        here, head = self._decode_span(fields[1][e])
                        skip = peer_or_ordinal if relay else here
                        for p in cutlass.range(3, unroll=1):
                            proj, size = self.projection(p)
                            begin, finish = self._local_proj_slice(kind, proj, size, lo, hi, w, waves, prefix, step)
                            if begin < finish:
                                length = finish - begin
                                nt = Int32((length + BULK_TILE_BYTES - 1) // BULK_TILE_BYTES)
                                while claim < cursor + nt:
                                    a = claim - cursor
                                    b = cutlass.min(claim_end, cursor + nt) - cursor
                                    off = begin - proj
                                    dst_base = bases[4 * self.G + p] + Int64(e % self.slots) * size + off
                                    if relay:
                                        dst_base = bases[p * self.G + rail0] + Int64(key) * size + off
                                    if kind == Int32(DIRECT_POOL):
                                        src_base = (
                                            bases[p * self.G + peer_or_ordinal] + Int64(key % self.slots) * size + off
                                        )
                                        bulk_seq = _bulk_push_span(
                                            storage, bulk_bars, bulk_dst, bulk_meta, bulk_seq,
                                            src_base, dst_base, length, a, b, self.bulk_stages,
                                        )
                                    else:
                                        for j in cutlass.range(here - Int32(relay)):
                                            k = Int32(fields[2][head + j + Int32(j >= skip)])
                                            src_base = (
                                                bases[p * self.G + k // self.slots]
                                                + Int64(k % self.slots) * size + off
                                            )
                                            bulk_seq = _bulk_push_span(
                                                storage, bulk_bars, bulk_dst, bulk_meta, bulk_seq,
                                                src_base, dst_base, length, a, b, self.bulk_stages,
                                                repeated=j > Int32(0),
                                            )
                                    claim += b - a
                                    if claim >= claim_end:
                                        claim = atom_add_relaxed_gpu_s32(counter_ptr, chunk)
                                        claim_end = claim + chunk
                                cursor += nt
        elif route_step == Int32(FINISH):
            flag_off = (
                Int64(EARLY_READY)
                if (self.pipeline_waves and step == Int32(EARLY_PULL))
                else Int64(PARTIAL_READY)
            )
            # Spread CTAs across up to min(max_peers, self.blocks, MAX_FINISH_LANES)
            # peer-partitioned queues in both FINISH and EARLY_PULL so all active
            # peers are pulled concurrently without HoL blocking, then steal on tail.
            max_peers = Int32(0)
            for r_idx in cutlass.range(nruns):
                kind = finish_routes[r_idx * FINISH_WORDS]
                e = finish_routes[r_idx * FINISH_WORDS + 1]
                _, _, np_r, _, _, _ = self._finish_run_peers(fields, kind, e, step, w)
                max_peers = cutlass.max(max_peers, np_r)
            if max_peers > Int32(0):
                fin_lanes = cutlass.min(max_peers, Int32(min(self.blocks, MAX_FINISH_LANES)))
                fin_first = block % fin_lanes
                passes = fin_lanes
                if cutlass.const_expr(self.short_rails):
                    # Each queue has a first-pass CTA because fin_lanes <= blocks.
                    # Single-copy experts have no local relay tails to steal.
                    if not pool_returns:
                        passes = Int32(1)
                for lane_pass in cutlass.range(passes):
                    lane_id = (fin_first + lane_pass) % fin_lanes
                    counter_ptr = (work_counters.iterator + step_base + lane_id).toint().ir_value()
                    cursor = Int32(0)
                    claim = atom_add_relaxed_gpu_s32(counter_ptr, chunk)
                    claim_end = claim + chunk
                    for r_idx in cutlass.range(nruns):
                        kind = finish_routes[r_idx * FINISH_WORDS]
                        e = finish_routes[r_idx * FINISH_WORDS + 1]
                        is_inbox, offset, n_peers, base, here, head = self._finish_run_peers(
                            fields, kind, e, step, w
                        )
                        if n_peers > Int32(0):
                            for pi in cutlass.range(lane_id, n_peers, fin_lanes):
                                pos = (pi + rank) % n_peers
                                peer, src_key, frag, lo, hi, valid = self._finish_peer_window(
                                    routes, fields, is_inbox, r_idx, offset, here, head, pos,
                                    rail0, page, unit, w, waves, busy, step,
                                )
                                if valid:
                                    for p in cutlass.range(3, unroll=1):
                                        proj, size = self.projection(p)
                                        begin = cutlass.max(proj, lo)
                                        finish = cutlass.min(proj + size, hi)
                                        if begin < finish:
                                            length = finish - begin
                                            nt = Int32((length + BULK_TILE_BYTES - 1) // BULK_TILE_BYTES)
                                            while claim < cursor + nt:
                                                waited_lo, waited_hi = _wait_peer_once(
                                                    progress, peer, flag_off, w, waited_lo, waited_hi, True
                                                )
                                                a = claim - cursor
                                                b = cutlass.min(claim_end, cursor + nt) - cursor
                                                off = begin - proj
                                                dst_base = (
                                                    bases[4 * self.G + p] + Int64(e % self.slots) * size + off
                                                )
                                                src_base = self._finish_src_addr(
                                                    bases, is_inbox, peer, src_key, base, unit, begin, frag, p, size, off
                                                )
                                                bulk_seq = _bulk_push_span(
                                                    storage, bulk_bars, bulk_dst, bulk_meta, bulk_seq,
                                                    src_base, dst_base, length, a, b, self.bulk_stages,
                                                )
                                                claim += b - a
                                                if claim >= claim_end:
                                                    claim = atom_add_relaxed_gpu_s32(counter_ptr, chunk)
                                                    claim_end = claim + chunk
                                            cursor += nt

        aligned[Int32(1) + bulk_parity] = Int32(saw_fallback)
        bulk_seq = _bulk_push_sentinel(bulk_bars, bulk_meta, bulk_seq, self.bulk_stages)
        return bulk_seq

    @cute.jit
    def _consume_fallback(
        self,
        rank,
        fields,
        step,
        route_step,
        page,
        unit,
        w,
        waves,
        pool_returns,
        bases,
        inputs,
        storage,
        bars,
        sequence,
        aligned,
        routes,
        counts,
        progress,
        busy,
        only_ordered,
    ):
        """Warp-level FP32 fallback for unaligned views and ordered multi-source sums."""
        tid, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        rail0 = rank % self.G
        local_routes = routes[0]
        finish_routes = routes[1]
        nruns = Int32(counts[route_step])

        if cutlass.const_expr(self.D > 1):
            if route_step == Int32(STAGE) or route_step == Int32(IMPORT):
                frag, lo, hi = self._stage_import_window(rail0, page, unit, w, waves)
                if lo < hi:
                    if route_step == Int32(STAGE):
                        stage_routes = routes[2]
                        for i in cutlass.range(nruns):
                            e = stage_routes[i]
                            if self._in_cohort(rail0, e, w):
                                base = Int32(fields[4][e])
                                here, head = self._decode_span(fields[1][e])
                                for p in cutlass.range(3, unroll=1):
                                    proj, size = self.projection(p)
                                    begin = cutlass.max(proj, lo)
                                    finish = cutlass.min(proj + size, hi)
                                    if begin < finish:
                                        length = finish - begin
                                        off = begin - proj
                                        dst = Int64(e % self.slots) * size + off
                                        cell = Int64(base) * unit + begin - frag
                                        rot = Int32((dst // TILE_BYTES) % self.blocks)
                                        target = Int32(3 * self.G + rail0)
                                        if here == Int32(1):
                                            k = Int32(fields[2][head])
                                            source = (
                                                bases[p * self.G + k // self.slots]
                                                + Int64(k % self.slots) * size
                                                + off
                                            )
                                            sequence = _relay_copy(
                                                bases[target] + cell,
                                                source,
                                                length,
                                                rot,
                                                self.blocks,
                                                storage,
                                                bars,
                                                sequence,
                                                self.stages,
                                                aligned,
                                            )
                                        else:
                                            for j in cutlass.range(tid, here, THREADS):
                                                k = Int32(fields[2][head + j])
                                                ix = 2 * j
                                                inputs[ix], inputs[ix + 1] = (
                                                    Int64(p * self.G + k // self.slots),
                                                    Int64(k % self.slots) * size + off,
                                                )
                                            named_barrier_sync(4, THREADS)
                                            sequence = _sum_range(
                                                bases,
                                                inputs,
                                                target,
                                                cell,
                                                here,
                                                length,
                                                rot,
                                                self.blocks,
                                                storage,
                                                bars,
                                                sequence,
                                                self.stages,
                                                aligned,
                                            )
                                            named_barrier_sync(4, THREADS)
                    else:
                        import_routes = routes[3]
                        for i in cutlass.range(nruns):
                            e = import_routes[i * IMPORT_WORDS]
                            holder = import_routes[i * IMPORT_WORDS + 1]
                            if self._in_cohort(rail0, e, w):
                                base = Int32(fields[4][e])
                                nf = Int32(fields[4][e + 1]) - base
                                here, head = self._decode_span(fields[1][e])
                                inplace = rank == e // self.slots
                                if (not only_ordered) or self._import_seed(
                                    fields, head, here, nf, inplace, holder, rail0
                                ) < Int32(0):
                                    for p in cutlass.range(3, unroll=1):
                                        proj, size = self.projection(p)
                                        begin = cutlass.max(proj, lo)
                                        finish = cutlass.min(proj + size, hi)
                                        if begin < finish:
                                            length = finish - begin
                                            off = begin - proj
                                            dst = Int64(e % self.slots) * size + off
                                            cell = Int64(base) * unit + begin - frag
                                            rot = Int32((dst // TILE_BYTES) % self.blocks)
                                            target = Int32(3 * self.G + rail0)
                                            target_offset = cell
                                            if inplace:
                                                target, target_offset = Int32(4 * self.G + p), dst
                                            elif holder >= Int32(0):
                                                target = Int32(p * self.G + holder // self.slots)
                                                target_offset = Int64(holder % self.slots) * size + off
                                            one = here + nf == Int32(1)
                                            local_pair = (not inplace) and here == Int32(1) and nf == Int32(1)
                                            inbox_pair = (not inplace) and here == Int32(0) and nf == Int32(2)
                                            if (one and inplace) or local_pair or inbox_pair:
                                                source = bases[3 * self.G + rail0] + cell
                                                if inbox_pair:
                                                    source = bases[3 * self.G + rail0] + cell + unit
                                                ready = cute.make_ptr(Int32, progress[rail0], cute.AddressSpace.gmem)
                                                cta_rot = (block - rot + self.blocks) % self.blocks
                                                sequence = _add_range(
                                                    bases[target] + target_offset,
                                                    source,
                                                    length,
                                                    cta_rot,
                                                    Int32(self.blocks),
                                                    storage,
                                                    bars,
                                                    sequence,
                                                    aligned,
                                                    ready,
                                                    Int32(-1),
                                                    False,
                                                    self.stages,
                                                    False,
                                                )
                                            else:
                                                if inplace and tid == 0:
                                                    inputs[0], inputs[1] = Int64(target), target_offset
                                                for j in cutlass.range(tid, here, THREADS):
                                                    k = Int32(fields[2][head + j])
                                                    ix = 2 * (j + Int32(inplace))
                                                    inputs[ix], inputs[ix + 1] = (
                                                        Int64(p * self.G + k // self.slots),
                                                        Int64(k % self.slots) * size + off,
                                                    )
                                                nsrc = here + Int32(inplace)
                                                for j in cutlass.range(tid, nf, THREADS):
                                                    ix = 2 * (nsrc + j)
                                                    inputs[ix], inputs[ix + 1] = (
                                                        Int64(3 * self.G + rail0),
                                                        cell + Int64(j) * unit,
                                                    )
                                                nsrc += nf
                                                named_barrier_sync(4, THREADS)
                                                sequence = _sum_range(
                                                    bases,
                                                    inputs,
                                                    target,
                                                    target_offset,
                                                    nsrc,
                                                    length,
                                                    rot,
                                                    self.blocks,
                                                    storage,
                                                    bars,
                                                    sequence,
                                                    self.stages,
                                                    aligned,
                                                )
                                                named_barrier_sync(4, THREADS)

        if route_step == Int32(LOCAL):
            for i in cutlass.range(nruns):
                kind, e, peer_or_ordinal, key, valid, prefix, lo, hi = self._local_route_info(
                    local_routes, i, rail0, page, w, waves, pool_returns, counts[FINISH], busy, step
                )
                if only_ordered:
                    valid = valid and kind == Int32(RELAY_LOCAL) and peer_or_ordinal >= Int32(2)
                if valid:
                    here, head = self._decode_span(fields[1][e])
                    for p in cutlass.range(3, unroll=1):
                        proj, size = self.projection(p)
                        begin, finish = self._local_proj_slice(kind, proj, size, lo, hi, w, waves, prefix, step)
                        if begin < finish:
                            length = finish - begin
                            off = begin - proj
                            dst = Int64(e % self.slots) * size + off
                            rot = Int32((dst // TILE_BYTES) % self.blocks)
                            cta_rot = (block - rot + self.blocks) % self.blocks
                            if kind == Int32(DIRECT_POOL):
                                src = bases[p * self.G + peer_or_ordinal] + Int64(key % self.slots) * size + off
                                ready = cute.make_ptr(Int32, progress[peer_or_ordinal], cute.AddressSpace.gmem)
                                sequence = _add_range(
                                    bases[4 * self.G + p] + dst,
                                    src,
                                    length,
                                    cta_rot,
                                    Int32(self.blocks),
                                    storage,
                                    bars,
                                    sequence,
                                    aligned,
                                    ready,
                                    Int32(-1),
                                    True,
                                    self.stages,
                                )
                            else:
                                inplace = kind == Int32(OWNER_LOCAL)
                                target = Int32(4 * self.G + p) if inplace else Int32(p * self.G + rail0)
                                target_offset = dst if inplace else Int64(key) * size + off
                                local_pair = (not inplace) and here == Int32(2)
                                if (inplace and here == Int32(1)) or local_pair:
                                    k = Int32(fields[2][head])
                                    second = cutlass.Boolean(False)
                                    if local_pair:
                                        left, right = Int32(fields[2][head]), Int32(fields[2][head + 1])
                                        second = target == Int32(p * self.G) + right // self.slots
                                        k = left if second else right
                                    source = (
                                        bases[p * self.G + k // self.slots] + Int64(k % self.slots) * size + off
                                    )
                                    ready = cute.make_ptr(Int32, progress[rail0], cute.AddressSpace.gmem)
                                    sequence = _add_range(
                                        bases[target] + target_offset,
                                        source,
                                        length,
                                        cta_rot,
                                        Int32(self.blocks),
                                        storage,
                                        bars,
                                        sequence,
                                        aligned,
                                        ready,
                                        Int32(-1),
                                        False,
                                        self.stages,
                                        second,
                                    )
                                else:
                                    if inplace and tid == 0:
                                        inputs[0], inputs[1] = Int64(target), target_offset
                                    for j in cutlass.range(tid, here, THREADS):
                                        k = Int32(fields[2][head + j])
                                        ix = 2 * (j + Int32(inplace))
                                        inputs[ix], inputs[ix + 1] = (
                                            Int64(p * self.G + k // self.slots),
                                            Int64(k % self.slots) * size + off,
                                        )
                                    nsrc = here + Int32(inplace)
                                    named_barrier_sync(4, THREADS)
                                    sequence = _sum_range(
                                        bases,
                                        inputs,
                                        target,
                                        target_offset,
                                        nsrc,
                                        length,
                                        rot,
                                        self.blocks,
                                        storage,
                                        bars,
                                        sequence,
                                        self.stages,
                                        aligned,
                                    )
                                    named_barrier_sync(4, THREADS)
        elif route_step == Int32(FINISH):
            flag_off = (
                Int64(EARLY_READY)
                if (self.pipeline_waves and step == Int32(EARLY_PULL))
                else Int64(PARTIAL_READY)
            )
            # Statically stripe each (expert, peer, proj) flatly across all self.blocks CTAs
            # to avoid a 2:1 load imbalance on the fallback path.
            for r_idx in cutlass.range(nruns):
                kind = finish_routes[r_idx * FINISH_WORDS]
                e = finish_routes[r_idx * FINISH_WORDS + 1]
                is_inbox, offset, n_peers, base, here, head = self._finish_run_peers(fields, kind, e, step, w)
                if n_peers > Int32(0):
                    for pi in cutlass.range(n_peers):
                        pos = (pi + rank) % n_peers
                        peer, src_key, frag, lo, hi, valid = self._finish_peer_window(
                            routes, fields, is_inbox, r_idx, offset, here, head, pos,
                            rail0, page, unit, w, waves, busy, step,
                        )
                        if valid:
                            ready = cute.make_ptr(
                                Int32, progress[peer] + flag_off + Int64(w) * 4, cute.AddressSpace.gmem
                            )
                            for p in cutlass.range(3, unroll=1):
                                proj, size = self.projection(p)
                                begin = cutlass.max(proj, lo)
                                finish = cutlass.min(proj + size, hi)
                                if begin < finish:
                                    length = finish - begin
                                    off = begin - proj
                                    dst = Int64(e % self.slots) * size + off
                                    rot = Int32((dst // TILE_BYTES) % self.blocks)
                                    cta = (block - rot + self.blocks) % self.blocks
                                    src = self._finish_src_addr(
                                        bases, is_inbox, peer, src_key, base, unit, begin, frag, p, size, off
                                    )
                                    sequence = _add_range(
                                        bases[4 * self.G + p] + dst,
                                        src,
                                        length,
                                        cta,
                                        Int32(self.blocks),
                                        storage,
                                        bars,
                                        sequence,
                                        aligned,
                                        ready,
                                        w,
                                        True,
                                        self.stages,
                                    )
        return sequence

    @cute.jit
    def consume_runs(
        self,
        rank,
        fields,
        step,
        page,
        unit,
        w,
        waves,
        pool_returns,
        bases,
        inputs,
        storage,
        bars,
        sequence,
        bulk_seq,
        bulk_parity,
        aligned_buf,
        routes,
        counts,
        progress,
        busy,
        work_counters,
        bulk_ring,
    ):
        tid = cute.arch.thread_idx()[0]
        aligned = aligned_buf[0] != Int32(0)
        route_step = step
        if cutlass.const_expr(self.pipeline_waves):
            if step == Int32(EARLY_LOCAL):
                route_step = Int32(LOCAL)
            elif step == Int32(EARLY_PULL):
                route_step = Int32(FINISH)
        if counts[route_step] > Int32(0):
            ran_bulk = cutlass.Boolean(False)
            run_fallback = cutlass.Boolean(True)
            if cutlass.const_expr(self.bulk_add):
                if aligned and (route_step != Int32(LOCAL) or counts[LOCAL_BULK] > Int32(0)):
                    ran_bulk = cutlass.Boolean(True)
                    bulk_bars = bars + 2 * self.stages
                    if tid == Int32(0):
                        bulk_seq = self._consume_bulk_producer(
                            rank, fields, step, route_step, page, unit, w, waves, pool_returns,
                            bases, storage, bulk_bars, bulk_ring, bulk_seq, routes, counts,
                            progress, busy, work_counters, aligned_buf, bulk_parity,
                        )
                    elif tid == Int32(32):
                        bulk_seq = _bulk_consumer_loop(
                            storage, bulk_bars, bulk_ring[0], bulk_ring[1], bulk_seq, self.bulk_stages,
                        )
                    named_barrier_sync(4, THREADS)
                    run_fallback = aligned_buf[Int32(1) + bulk_parity] != Int32(0)
                    bulk_parity ^= Int32(1)
            if run_fallback:
                sequence = self._consume_fallback(
                    rank, fields, step, route_step, page, unit, w, waves, pool_returns,
                    bases, inputs, storage, bars, sequence, aligned, routes, counts,
                    progress, busy, ran_bulk,
                )
                if cutlass.const_expr(self.bulk_add):
                    named_barrier_sync(4, THREADS)
                    if tid == Int32(0) or tid == Int32(32):
                        cute.arch.fence_proxy("async.global")
        return sequence, bulk_seq, bulk_parity

    @cute.jit
    def credits(self, comm, make_gin, topology, queue, totals):
        # The same column of the two domains sees the same expert interval.
        # Signal every actual sender before waiting for grants for our writes.
        rank, lane = comm.rank, cute.arch.lane_idx()
        domain, rail = rank // self.G, rank % self.G
        gin = make_gin(nccl_cute.GinBackendMask.ALL, 0)
        coop = nccl_cute.warp()
        base = cutlass.const_expr(self.signal + REDUCE_SIGNALS)
        first = frame_end(rail, self.T, Int32(self.G))
        last = frame_end(rail + 1, self.T, Int32(self.G))
        for grant in cutlass.range_constexpr(2):
            role = cutlass.const_expr(HOME if grant == 0 else TX)
            take = self.advance(Int32(role), first, last)
            for group in cutlass.range_constexpr((self.D + 31) // 32):
                d = group * 32 + lane
                active = cutlass.Boolean(False)
                i = Int32(0)
                while i < totals[role]:
                    e = self.expert(queue, Int32(role), i)
                    if (topology[3][e] & 0x7FFFFFFF) != 0:
                        home = e // self.slots // self.G
                        if d < self.D and last > first:
                            if cutlass.const_expr(grant == 0):
                                active = active or (
                                    home == domain and d != home and self.domain_key(topology, e, d) >= 0
                                )
                            else:
                                active = active or (
                                    home == d and home != domain and self.domain_key(topology, e, domain) >= 0
                                )
                    i += take
                mask = cute.arch.vote_ballot_sync(active)
                for bit in cutlass.range(min(32, self.D - group * 32)):
                    if (mask & (Uint32(1) << Uint32(bit))) != 0:
                        peer = group * 32 + bit
                        if cutlass.const_expr(grant == 0):
                            gin.signal(comm.team_rail, peer, True, base + domain, 0, Int64(1), coop)
                        else:
                            shadow = cute.make_tensor(
                                gin.signal_shadow_pointer(signal=base + peer), cute.make_layout(1)
                            )
                            next_epoch = Int64(shadow[0]) + 1
                            cute.arch.sync_warp()
                            gin.wait_signal(coop, signal=base + peer, least=next_epoch)
                            if lane == 0:
                                shadow[0] = Uint64(next_epoch)

    @cute.jit
    def transfers(
        self,
        send: cutlass.Constexpr,
        comm,
        make_gin,
        scratch,
        scratch_off,
        topology,
        queue,
        totals,
        page,
        unit,
        w,
        waves,
        signal,
        descriptor,
    ):
        rank = comm.rank
        domain, rail = rank // self.G, rank % self.G
        team = cute.arch.block_idx()[0]
        role = cutlass.const_expr(TX if send else HOME)
        gin = make_gin(nccl_cute.GinBackendMask.ALL, team)
        coop = nccl_cute.warp()
        count, index = Int32(0), Int32(0)
        begin = frame_end(rail, self.T, Int32(self.G))
        end = frame_end(rail + 1, self.T, Int32(self.G))
        take = self.advance(Int32(role), begin, end)
        while index < totals[role]:
            e = self.expert(queue, Int32(role), index)
            if (topology[3][e] & 0x7FFFFFFF) != 0:
                base = topology[4][e]
                nf = topology[4][e + 1] - base
                home = e // self.slots // self.G
                if end > begin and nf != 0:
                    frag, lo, hi = self.interval(e, rail, begin, end, nf, page, unit, w, waves)
                    ordinal = Int32(0)
                    for local in cutlass.range(1 if self.D == 2 else self.D, unroll=1):
                        d = 1 - home if cutlass.const_expr(self.D == 2) else local
                        if d != home and self.domain_key(topology, e, d) >= 0:
                            if (not send or d == domain) and lo < hi:
                                # Each interval stays within one expert, rail and scratch
                                # page. GIN can post contiguous frames in a single PUT.
                                packet = cutlass.const_expr(MAX_GIN_PUT_BYTES)
                                packets = Int32((hi - lo + packet - 1) // packet)
                                first_packet = (team - (e + d + home + w) % self.groups + self.groups) % self.groups
                                if cutlass.const_expr(send):
                                    for i in cutlass.range(first_packet, packets, self.groups):
                                        off = lo + Int64(i) * packet
                                        size = cutlass.min(Int64(packet), hi - off)
                                        src = scratch_off + Int64(base) * unit + off - frag
                                        layout = cute.make_layout(size)
                                        source = scratch.tensor(Uint8, layout, offset=src)
                                        dest = scratch.tensor(Uint8, layout, offset=src + Int64(ordinal) * unit)
                                        gin.put(comm.team_rail, home, scratch, dest, scratch, source, coop,
                                                is_signal=True, signal_id=signal + w,
                                                is_descriptor=True, descriptor_ptr=descriptor)
                                else:
                                    count += (packets + self.groups - 1 - first_packet) // self.groups
                            ordinal += 1
            index += take
        return count

    @cute.jit
    def retire_pool_wave(
        self, rank, fields, copies, two_stage, bases, progress, read, waves, unit, final: cutlass.Constexpr,
    ):
        """Zero the projection intervals retired by the indicated wave."""
        tid, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        domain, local = rank // self.G, rank % self.G
        waited_lo = Uint64(0)
        waited_hi = Uint64(0)
        for slot in cutlass.range(self.slots):
            e = Int32(copies[rank * self.slots + slot])
            if e >= 0:
                span = Int32(fields[1][e])
                cross = span < 0
                here, head = self._decode_span(span)
                ts = two_stage[e]
                owner = e // self.slots
                home = owner // self.G
                direct = not cross and here == 1
                total = Int32(self.G) if cross else (here if (here > 1 and ts != 0) else Int32(1))
                offset, active = Int32(0), total
                if cutlass.const_expr(self.cohorts > 1):
                    if cross:
                        offset, active = self._cohort_peers(e, read)
                # After the last domain barrier, stripe each slice across the
                # full grid. Earlier clears assign peers to CTAs so a GIN warp
                # waits only for its own readers' READ_DONE flags.
                first_job = Int32(0) if cutlass.const_expr(final) else (block % active)
                job_stride = Int32(1) if cutlass.const_expr(final) else Int32(self.blocks)
                cta = block if cutlass.const_expr(final) else (block // active)
                team = Int32(self.blocks) if cutlass.const_expr(final) else ((self.blocks - 1 - first_job) // active + 1)
                for job in cutlass.range(first_job, active, job_stride):
                    j = offset + job
                    rail = owner % self.G
                    if cross:
                        rail = j
                    elif here > 1 and ts != 0:
                        rail = Int32(fields[2][head + j]) // self.slots
                    begin = frame_end(j, self.T, total)
                    end = frame_end(j + 1, self.T, total)
                    _, lo, hi = self.interval(
                        e, rail, begin, end, Int32(cross), 0, unit, read, waves
                    )
                    if not final and (lo < hi or direct):
                        reader = domain * self.G + rail
                        if direct:
                            reader = owner
                        elif domain == home and reader != owner:
                            holder = self.partial_key(fields, copies, e, domain, rail)
                            if local == holder // self.slots:
                                reader = owner
                        if reader != rank:
                            waited_lo, waited_hi = _wait_peer_once(
                                progress, reader % self.G, Int64(READ_DONE), read, waited_lo, waited_hi, False
                            )
                    for p in cutlass.range(3, unroll=1):
                        proj, size = self.projection(p)
                        first, last = cutlass.max(proj, lo), cutlass.min(proj + size, hi)
                        if direct:
                            tiles = Int32(size // TILE_BYTES)
                            first = proj + Int64(tiles * read // waves) * TILE_BYTES
                            last = proj + Int64(tiles * (read + 1) // waves) * TILE_BYTES
                        if first < last:
                            addr = bases[p * self.G + local] + Int64(slot) * size + first - proj
                            if cutlass.const_expr(final):
                                worker = block * BLOCK_THREADS + tid
                                _zero_parallel(addr, last - first, worker, self.blocks * BLOCK_THREADS, self.use_wide_ops)
                            else:
                                worker = cta * 32 + cute.arch.lane_idx()
                                _zero_parallel(addr, last - first, worker, team * 32, self.use_wide_ops)

    @cute.jit
    def clear_all(self, bases, copies, rank):
        worker = cute.arch.block_idx()[0] * BLOCK_THREADS + cute.arch.thread_idx()[0]
        occupied = Int32(0)
        for slot in cutlass.range_constexpr(self.slots):
            occupied += Int32(copies[rank * self.slots + slot] >= 0)
        if occupied > 0:
            for p in cutlass.range_constexpr(3):
                base = bases[p * self.G + rank % self.G]
                _zero_parallel(base, Int64(occupied) * self.sizes[p], worker, self.blocks * BLOCK_THREADS, self.use_wide_ops)

    @cute.jit
    def __call__(
        self,
        comm,
        grads,
        pools,
        scratch,
        control,
        offsets,
        copies,
        two_stage,
        topology,
        queue,
        totals,
        barrier,
        work_counters,
        stream: cuda.CUstream,
    ):
        # Prefixes and peer slot IDs come from Planning. Only the source
        # addresses for the run being consumed are shared by the compute warps.
        self.kernel(
            as_comm(comm), tuple(t.iterator.toint() for t in grads), tuple(as_window(w) for w in pools),
            as_window(scratch), as_window(control), offsets, copies.iterator, two_stage.iterator,
            topology.iterator, queue.iterator, totals.iterator, barrier.iterator, work_counters.iterator,
        ).launch(
            grid=(self.blocks, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            cooperative=True,
            stream=stream,
            smem=self._smem_bytes(),
            min_blocks_per_mp=1,
            cluster=self.cluster,
        )

    @cute.kernel
    def kernel(self, comm, grads, pools, scratch, control, offsets, cp, tsp, topo, qp, tp, barrier, wcp):
        tid, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
        # Bind the factory to the kernel argument before entering dynamic page/wave loops.
        make_gin = comm.gin
        rank = comm.rank
        copies = cute.make_tensor(cp, cute.make_layout(self.E))
        two_stage = cute.make_tensor(tsp, cute.make_layout(self.E))
        fields = ()
        start = cutlass.const_expr(0)
        for j in cutlass.range_constexpr(len(self.topology)):
            n = cutlass.const_expr(self.topology[j][1])
            fields += (cute.make_tensor(topo + start, cute.make_layout(n)),)
            start += n
        units = fields[4][self.E]
        queue = cute.make_tensor(qp, cute.make_layout(3 * (self.queue_offsets[OWNER] + self.slots * self.T)))
        totals = cute.make_tensor(tp, cute.make_layout(5))
        work_counters = cute.make_tensor(wcp, cute.make_layout(WORK_COUNTERS))
        network = units > 0
        nominal = cutlass.const_expr(((self.T + self.G - 1) // self.G) * self.frame)
        unit = cutlass.min(Int64(nominal), offsets[3] // cutlass.max(Int32(1), units) // 16 * 16)
        pages = Int32((nominal + unit - 1) // unit) if network else Int32(1)
        pool_returns = fields[4][self.E + 1] != 0
        waves = self.wave_count(network, pool_returns)
        interleave = cutlass.Boolean(False)
        if cutlass.const_expr(
            self.buffered
            and self.pipeline_waves
            and self.frame % TILE_BYTES == 0
            and all(v % self.frame == 0 for v in self.sizes)
        ):
            if cutlass.const_expr(self.D == 1):
                interleave = pages == 1 and waves >= 3 and sum(self.sizes) >= (32 << 20)
            else:
                interleave = network and pages == 1 and waves >= 3 and sum(self.sizes) >= (48 << 20)
        has_return_barrier = pool_returns or interleave
        use_bulk = cutlass.const_expr(self.bulk_add)
        smem = utils.SmemAllocator()
        # 8-byte aligned arrays first (mirrors _calc_smem_bytes).
        bars = smem.allocate_array(Int64, num_elems=2 * self.stages + self.private_bars)
        bases = smem.allocate_tensor(Int64, cute.make_layout(self.nbase))
        inputs = smem.allocate_tensor(Int64, cute.make_layout(2 * (self.G + self.D + 1)))
        routes = ()
        bulk_ring = ()
        if cutlass.const_expr(self.buffered):
            progress = smem.allocate_tensor(Int64, cute.make_layout(self.G))
            if cutlass.const_expr(use_bulk):
                bulk_dst = smem.allocate_tensor(Int64, cute.make_layout(self.bulk_stages))
        # 4-byte aligned arrays next.
        flags = smem.allocate_tensor(Int32, cute.make_layout(REDUCE_SIGNALS))
        aligned = smem.allocate_tensor(Int32, cute.make_layout(3))
        if cutlass.const_expr(self.buffered):
            nroute = smem.allocate_tensor(Int32, cute.make_layout(5))
            busy = smem.allocate_tensor(Int32, cute.make_layout(self.G))
            local_routes = smem.allocate_tensor(Int32, cute.make_layout(self.local_cap * LOCAL_WORDS))
            finish_routes = smem.allocate_tensor(Int32, cute.make_layout(self.slots * FINISH_WORDS))
            if cutlass.const_expr(self.D > 1):
                stage_routes = smem.allocate_tensor(Int32, cute.make_layout(self.domain_slots))
                import_routes = smem.allocate_tensor(Int32, cute.make_layout(self.domain_slots * IMPORT_WORDS))
            if cutlass.const_expr(use_bulk):
                bulk_meta = smem.allocate_tensor(Int32, cute.make_layout(self.bulk_stages))
                bulk_ring = (bulk_dst, bulk_meta)
            if cutlass.const_expr(self.D > 1):
                finish_holders = smem.allocate_tensor(self.holder_dtype, cute.make_layout(self.domain_slots))
                routes = (local_routes, finish_routes, stage_routes, import_routes, finish_holders)
            else:
                routes = (local_routes, finish_routes)
            self.cache_routes(rank, fields, copies, two_stage, queue, totals, routes, nroute)
        desc = smem.allocate_tensor(Uint8, cute.make_layout(128), byte_alignment=64)
        descriptor = _gin_descriptor_pointer(desc.iterator.llvm_ptr)
        storage = smem.allocate_tensor(
            Float32, cute.make_layout(self.storage_bytes // 4), byte_alignment=128
        )
        if tid < self.stages:
            cute.arch.mbarrier_init(bars + tid, 1)
            cute.arch.mbarrier_init(bars + self.stages + tid, ACC_THREADS // 32)
        if cutlass.const_expr(use_bulk):
            if tid < self.bulk_stages:
                cute.arch.mbarrier_init(bars + 2 * self.stages + tid, 1)
                cute.arch.mbarrier_init(bars + 2 * self.stages + self.bulk_stages + tid, 1)
        cute.arch.mbarrier_init_fence()
        ctrl_off = offsets[4]
        scratch_off = offsets[5]
        # Push this rank's three pool offsets into every in-domain peer's local
        # control table so all CTAs initialize pool bases from local L2/HBM.
        offset_row = ctrl_off + Int64(REDUCE_OFFSETS_START) + Int64(rank % self.G) * 24
        for offset_peer in cutlass.range(block, self.G, self.blocks):
            ptr = cute.make_ptr(Int64, control.lsa_pointer(offset_row, offset_peer))
            peer_offsets = cute.make_tensor(ptr, cute.make_layout(3))
            for p in cutlass.range_constexpr(3):
                if tid == p:
                    peer_offsets[p] = offsets[p]
        sequence = Int32(0)
        bulk_seq = Int32(0)
        bulk_parity = Int32(0)
        for page in cutlass.range(pages):
            if cutlass.const_expr(use_bulk):
                if block == 0:
                    for wc_i in cutlass.range(tid, WORK_COUNTERS, BLOCK_THREADS):
                        work_counters[wc_i] = Int32(0)
            if block == 0 and tid < REDUCE_SIGNALS:
                control.tensor(Int32, cute.make_layout(REDUCE_SIGNALS), offset=ctrl_off + Int64(PARTIAL_READY))[tid] = 0
                if cutlass.const_expr(self.pipeline_waves):
                    control.tensor(Int32, cute.make_layout(REDUCE_SIGNALS), offset=ctrl_off + Int64(EARLY_READY))[tid] = 0
                    control.tensor(Int32, cute.make_layout(REDUCE_SIGNALS), offset=ctrl_off + Int64(READ_DONE))[tid] = 0
            if cutlass.const_expr(self.D > 1):
                if network and block < self.groups and tid < waves:
                    gin = make_gin(nccl_cute.GinBackendMask.ALL, block)
                    gin.reset_signal(signal=self.signal + tid)
            signal = Int32(self.signal)
            cute.arch.fence_proxy("alias")
            sync_domain_at_entry(comm, barrier, self.blocks, self.multicast)
            if cutlass.const_expr(self.D > 1):
                if network and block == 0 and warp == THREADS // 32:
                    self.credits(comm, make_gin, fields, queue, totals)
            for r in cutlass.range(tid, self.G, BLOCK_THREADS):
                if cutlass.const_expr(self.buffered):
                    progress[r] = cute.make_ptr(Int64, control.lsa_pointer(ctrl_off, r)).toint()
                header = control.tensor(
                    Int64, cute.make_layout(3), offset=ctrl_off + Int64(REDUCE_OFFSETS_START) + Int64(r) * 24
                )
                for p in cutlass.range_constexpr(3):
                    bases[p * self.G + r] = cute.make_ptr(Float32, pools[p].lsa_pointer(header[p], r)).toint()
                bases[3 * self.G + r] = cute.make_ptr(Float32, scratch.lsa_pointer(scratch_off, r)).toint()
            for p in cutlass.range_constexpr(3):
                if tid == p:
                    bases[4 * self.G + p] = grads[p]
            cute.arch.barrier()
            if warp == 0:
                bad = cutlass.Boolean(False)
                for i in cutlass.range(lane, self.nbase, 32):
                    bad = bad or ((bases[i] & 15) != 0)
                mask = cute.arch.vote_ballot_sync(bad)
                if lane == 0:
                    aligned[0] = Int32(all(n % 16 == 0 for n in self.sizes)) & Int32(mask == 0)
            cute.arch.barrier()
            if cutlass.const_expr(self.buffered and self.pipeline_waves):
                for peer in cutlass.range(tid, self.G, BLOCK_THREADS):
                    # All local rails see the same cross-domain expert set
                    # when each of them has a frame. Derive this peer's busy
                    # waves from the existing outgoing queue, without polling.
                    mask = Int32(-1)
                    if not network:
                        mask = Int32(0)
                    elif cutlass.const_expr(self.T >= self.G):
                        mask = Int32(0)
                        if page == 0 and pages == 1:
                            lo_f = frame_end(peer, self.T, Int32(self.G))
                            hi_f = frame_end(peer + 1, self.T, Int32(self.G))
                            here = rank % self.G
                            size = frame_end(here + 1, self.T, Int32(self.G)) - frame_end(here, self.T, Int32(self.G))
                            for j in cutlass.range(Int32(totals[TX]) // size):
                                e = self.expert(queue, Int32(TX), j * size)
                                for rw in cutlass.range(waves):
                                    _, l, h = self.interval(
                                        e, peer, lo_f, hi_f, Int32(1), page, unit, rw, waves
                                    )
                                    if l < h:
                                        mask |= Int32(1) << rw
                        else:
                            mask = Int32(-1)
                    busy[peer] = mask
                cute.arch.barrier()
            if tid < waves:
                staged = cutlass.Boolean(False)
                inbound = cutlass.Boolean(False)
                publish = cutlass.Boolean(False)
                late = cutlass.Boolean(False)
                rail = rank % self.G
                first = frame_end(rail, self.T, Int32(self.G))
                end = frame_end(rail + 1, self.T, Int32(self.G))
                width = cutlass.max(Int32(1), end - first)
                for role in cutlass.range_constexpr(2):
                    rid = cutlass.const_expr(TX if role == 0 else HOME)
                    for j in cutlass.range(Int32(totals[rid]) // width):
                        e = self.expert(queue, Int32(rid), j * width)
                        _, lo, hi = self.interval(
                            e, rail, first, end, Int32(1), page, unit, tid, waves
                        )
                        if lo < hi:
                            if cutlass.const_expr(role == 0):
                                staged = cutlass.Boolean(True)
                            else:
                                inbound = cutlass.Boolean(True)
                                publish = publish or e // self.slots != rank
                                here = self.local_count(fields, e)
                                late = late or (
                                    e // self.slots != rank and (here > 0 or fields[4][e + 1] - fields[4][e] > 1)
                                )
                early_local = cutlass.Boolean(False)
                if cutlass.const_expr(self.buffered and self.pipeline_waves):
                    early_local = (
                        totals[LOCAL_FORWARD] != 0
                        and waves > 1
                        and tid < waves - 1
                        and (busy[rank % self.G] & (1 << tid)) == 0
                    )
                publish = publish or (totals[LOCAL_FORWARD] != 0 and page == 0 and not early_local)
                staged = staged or early_local
                flags[tid] = (
                    Int32(staged or (network and tid == 0))
                    + 2 * Int32(inbound or (network and tid == waves - 1))
                    + 4 * Int32(publish and not late)
                    + 8 * Int32(publish and late)
                )
            cute.arch.barrier()
            for tick in cutlass.range(waves + 1):
                for step in cutlass.range(4):
                    w = tick - Int32(step != 0)
                    if interleave and step == LOCAL and tick >= 2:
                        # All reads for tick-2 have completed on this rank.
                        # Publish before the clear warp can wait for any peer.
                        cute.arch.fence_proxy("alias")
                        grid_sync(barrier, Int32(self.blocks), tid)
                        if block == 0 and tid == 0:
                            word = cute.make_ptr(
                                Int32, control.local_pointer(ctrl_off + Int64(READ_DONE) + Int64(tick - 2) * 4)
                            )
                            st_release_sys_s32(word.toint().ir_value(), Int32(1))
                    if step == LOCAL and tick < waves:
                        if network or (self.buffered and self.pipeline_waves and waves > 1):
                            staged = (flags[tick] & 1) != 0
                            if staged and not (interleave and tick >= 2):
                                cute.arch.fence_proxy("alias")
                                grid_sync(barrier, Int32(self.blocks), tid)
                            if cutlass.const_expr(self.buffered and self.pipeline_waves):
                                if (
                                    block == 0
                                    and tid == 0
                                    and totals[LOCAL_FORWARD] != 0
                                    and tick < waves - 1
                                    and (busy[rank % self.G] & (1 << tick)) == 0
                                ):
                                    ptr = cute.make_ptr(
                                        Int32, control.local_pointer(ctrl_off + Int64(EARLY_READY) + Int64(tick) * 4)
                                    )
                                    st_release_sys_s32(ptr.toint().ir_value(), Int32(1))
                        if cutlass.const_expr(self.D > 1):
                            if network and block < self.groups and warp == THREADS // 32:
                                self.transfers(
                                    True,
                                    comm,
                                    make_gin,
                                    scratch,
                                    scratch_off,
                                    fields,
                                    queue,
                                    totals,
                                    page,
                                    unit,
                                    tick,
                                    waves,
                                    signal,
                                    descriptor,
                                )
                    if w >= 0 and w < waves:
                        if cutlass.const_expr(self.D > 1):
                            if network and step == LOCAL and block < self.groups and warp == THREADS // 32:
                                incoming = self.transfers(
                                    False,
                                    comm,
                                    make_gin,
                                    scratch,
                                    scratch_off,
                                    fields,
                                    queue,
                                    totals,
                                    page,
                                    unit,
                                    w,
                                    waves,
                                    signal,
                                    descriptor,
                                )
                                gin = make_gin(nccl_cute.GinBackendMask.ALL, block)
                                gin.wait_signal(nccl_cute.warp(), signal=signal + w, least=incoming)
                                if w == waves - 1:
                                    gin.flush(nccl_cute.warp(), nccl_cute.MemoryOrder.ACQUIRE)
                                cute.arch.fence_proxy("alias")
                        if step == IMPORT:
                            flag = Int32(flags[w])
                            if (network and (flag & 2) != 0) or (flag & 4) != 0:
                                cute.arch.fence_proxy("alias")
                                grid_sync(barrier, Int32(self.blocks), tid)
                                if (flag & 4) != 0 and block == 0 and tid == 0:
                                    ptr = cute.make_ptr(
                                        Int32, control.local_pointer(ctrl_off + Int64(PARTIAL_READY) + Int64(w) * 4)
                                    )
                                    st_release_sys_s32(ptr.toint().ir_value(), Int32(1))
                        if step == FINISH:
                            if (Int32(flags[w]) & 8) != 0:
                                # Imported partial is now in the selected pool
                                # shard or in the first incoming scratch packet.
                                cute.arch.fence_proxy("alias")
                                grid_sync(barrier, Int32(self.blocks), tid)
                                if block == 0 and tid == 0:
                                    ptr = cute.make_ptr(
                                        Int32, control.local_pointer(ctrl_off + Int64(PARTIAL_READY) + Int64(w) * 4)
                                    )
                                    st_release_sys_s32(ptr.toint().ir_value(), Int32(1))
                            if w == waves - 1 and not has_return_barrier:
                                cute.arch.fence_proxy("alias")
                                sync_domain_at_entry(comm, barrier, self.blocks, self.multicast)
                        if tid == 0 or tid == 32:
                            cute.arch.fence_proxy("async.global")
                        if tid < THREADS:
                            if cutlass.const_expr(self.buffered):
                                extra = cutlass.Boolean(False)
                                if cutlass.const_expr(self.pipeline_waves):
                                    if step == STAGE:
                                        extra = (
                                            waves > 1
                                            and w < waves - 1
                                            and (network or pool_returns)
                                        )
                                    elif step == LOCAL:
                                        extra = waves > 1 and w < waves - 1
                                for pass_id in cutlass.range(1 + Int32(extra)):
                                    work = step
                                    if pass_id != 0:
                                        work = Int32(EARLY_LOCAL) if step == STAGE else Int32(EARLY_PULL)
                                    sequence, bulk_seq, bulk_parity = self.consume_runs(
                                        rank,
                                        fields,
                                        work,
                                        page,
                                        unit,
                                        w,
                                        waves,
                                        pool_returns,
                                        bases,
                                        inputs,
                                        storage.iterator,
                                        bars,
                                        sequence,
                                        bulk_seq,
                                        bulk_parity,
                                        aligned,
                                        routes,
                                        nroute,
                                        progress,
                                        busy,
                                        work_counters,
                                        bulk_ring,
                                    )
                            else:
                                sequence = self.payload(
                                    rank,
                                    fields,
                                    copies,
                                    two_stage,
                                    queue,
                                    totals,
                                    step,
                                    page,
                                    unit,
                                    w,
                                    waves,
                                    bases,
                                    inputs,
                                    storage.iterator,
                                    bars,
                                    sequence,
                                    aligned[0] != 0,
                                    control,
                                    ctrl_off,
                                )
                        if cutlass.const_expr(self.buffered):
                            if interleave and w > 0 and step == LOCAL and warp == THREADS // 32 and aligned[0] != 0:
                                self.retire_pool_wave(
                                    rank,
                                    fields,
                                    copies,
                                    two_stage,
                                    bases,
                                    progress,
                                    w - 1,
                                    waves,
                                    unit,
                                    False,
                                )
                        if step == FINISH and w == waves - 1:
                            if has_return_barrier:
                                cute.arch.fence_proxy("alias")
                                sync_domain_at_entry(comm, barrier, self.blocks, self.multicast)
                            if page == pages - 1:
                                if not has_return_barrier:
                                    cute.arch.barrier()
                                if cutlass.const_expr(self.buffered):
                                    if interleave and aligned[0] != 0:
                                        self.retire_pool_wave(
                                            rank,
                                            fields,
                                            copies,
                                            two_stage,
                                            bases,
                                            progress,
                                            w,
                                            waves,
                                            unit,
                                            True,
                                        )
                                    else:
                                        self.clear_all(bases, copies, rank)
                                else:
                                    self.clear_all(bases, copies, rank)
            if not has_return_barrier and network:
                # Singleton owners can pull the last inbox while the GIN warps
                # clear retired originals. All remote flag/inbox readers must
                # leave before a fast peer resets the next epoch or unregisters.
                cute.arch.fence_proxy("alias")
                sync_domain_at_entry(comm, barrier, self.blocks, self.multicast)
            cute.arch.fence_proxy("alias")


@functools.lru_cache(None)
def _compile(r, g, e, sizes, frame, blocks, groups, signal, multicast, device):
    with torch.cuda.device(device):
        kernel = RdmaGradReduceKernel(r, g, e, sizes, frame, blocks, groups, signal, multicast)
        grads = tuple(fake_tensor(Float32, (cute.sym_int(), n // 4), assumed_align=4) for n in sizes)
        shapes = ((r, kernel.slots), (e,), (kernel.topology_words,), (kernel.words - 5,), (5,), (1,), (WORK_COUNTERS,))
        return compile_kernel(
            kernel, fake_comm(), grads, (Int64(0),) * 3, Int64(0), Int64(0), (Int64(0),) * 6,
            *(fake_tensor(Int32, shape, assumed_align=4) for shape in shapes),
        )


@dataclass(frozen=True)
class ReduceFrames(BoundFrames):
    pass


class RdmaGradReduce:
    @staticmethod
    def _plan_workspace(ctx, payload, *, chunk_bytes=512 << 10):
        if payload.dtype != torch.float32:
            raise ValueError("RDMA Reduce requires an FP32 gradient layout")
        t = ctx.get("transport") or ctx["rdma"]
        available = torch.cuda.get_device_properties(t.device).multi_processor_count
        blocks = int(ctx.get("num_sms", min(DEFAULT_COMM_SMS, available)))
        if not 1 <= blocks <= available:
            raise ValueError("reduce CTA count must fit the GPU")
        frame_layout, frame_bytes = FrameSchedule.for_payload(ctx, payload, blocks, BLOCK_THREADS, chunk_bytes)
        size = 32
        if t.num_domains > 1:
            limit = min(256, max(4, t.world_size * (t.num_domains - 1))) << 20
            # Each cross-domain edge consumes at least one replica slot.
            # The existing paging kernel needs 16 bytes per live edge.
            size = max(16 * frame_layout.E, min(limit, frame_layout.staging_cells * frame_bytes))
        control_bytes = REDUCE_OFFSETS_START + t.lsa_size * 3 * 8
        return blocks, frame_layout, frame_bytes, size, control_bytes

    @classmethod
    def workspace_sizes(cls, ctx, payload, *, chunk_bytes=512 << 10) -> tuple[int, int]:
        _, _, _, scratch_bytes, control_bytes = cls._plan_workspace(ctx, payload, chunk_bytes=chunk_bytes)
        return scratch_bytes, control_bytes

    def __init__(self, ctx, payload, *, chunk_bytes=512 << 10,
                 scratch: WindowTensor | None = None, control: WindowTensor | None = None):
        self.transport = ctx.get("transport") or ctx["rdma"]
        self.comm_arg = ctx.get("comm_arg", self.transport.comm_arg)
        t = self.transport
        self.blocks, self.frame_layout, self.frame_bytes, size, control_bytes = self._plan_workspace(
            ctx, payload, chunk_bytes=chunk_bytes,
        )
        self.payload = payload
        sizes = payload._row_bytes
        self._context_budget = min(self.blocks, max(1, t.num_contexts))
        self.groups = _rail_schedule(
            t.lsa_size, sum(sizes), self.frame_bytes, self.blocks, self._context_budget, t.num_domains
        ).contexts
        self._experts = ctx["E"]
        self._sizes = sizes
        self._native = None
        self._prepared = weakref.WeakKeyDictionary()
        self._captured = ctx.get("captured_frames", {})
        owns_scratch = scratch is None
        if owns_scratch:
            self._scratch = t.allocate((size,), torch.uint8)
        else:
            if (not isinstance(scratch, WindowTensor) or scratch.window._owner is not t
                    or not scratch.window.is_valid or scratch.offset % 16
                    or scratch.nbytes < size):
                raise ValueError("reduce scratch must be a live 16-byte aligned window binding with sufficient size")
            self._scratch = scratch.window.bind(scratch.tensor.reshape(-1).view(torch.uint8)[:size])
        try:
            if control is None:
                self._control = t.allocate((control_bytes,), torch.uint8)
            else:
                if (not isinstance(control, WindowTensor) or control.window._owner is not t
                        or not control.window.is_valid or control.nbytes < control_bytes
                        or control.offset % 16):
                    raise ValueError("reduce control must be a live 16-byte aligned window binding")
                self._control = control.window.bind(control.tensor.reshape(-1).view(torch.uint8)[:control_bytes])
        except BaseException:
            if owns_scratch:
                t.unregister([self._scratch.window])
            raise
        ctx["comm_windows"]["reduce_scratch"] = self._scratch
        ctx["comm_windows"]["reduce_control"] = self._control
        self._page_bytes = self._scratch.nbytes
        self._barrier = torch.zeros(1, dtype=torch.int32, device=t.device)
        self._work_counters = torch.zeros(WORK_COUNTERS, dtype=torch.int32, device=t.device)

    @property
    def native(self):
        if self._native is None:
            t = self.transport
            self._native = _compile(
                t.world_size, t.lsa_size, self._experts, self._sizes, self.frame_bytes, self.blocks, self._context_budget,
                t._reduce_signal_base, t.lsa_multimem_enabled, t.device,
            )
        return self._native

    @native.setter
    def native(self, value):
        self._native = value

    def bind(self, reference, rdma_plan):
        table = self.frame_layout.table(reference, rdma_plan, self.transport)
        inputs = (reference.experts_to_copy, reference.two_stage, reference.topology)
        key = tuple(t.data_ptr() for t in (*inputs, table))
        cache = self._prepared.setdefault(reference, {})
        if key not in cache:
            layout = self.frame_layout
            tensors = (*inputs, table[:-5], table[-5:])
            cache[key] = ReduceFrames(
                tensors, (layout.R, layout.G, layout.E, layout.T), self.transport.device
            )
        return cache[key]

    def _validate_frames(self, prepared):
        layout = self.frame_layout
        expected_shapes = (
            (layout.R, layout.slots),
            (layout.E,),
            (layout.topology_words,),
            (layout.words - 5,),
            (5,),
        )
        validate_bound_frames(prepared, ReduceFrames, layout, self.transport.device, expected_shapes, "reduce")

    def reduce(self, reference, grads, pools, *, rdma_plan):
        sources = self.payload._rdma_sources(self.transport, grads, pools, self.frame_layout.slots, "gradient")
        self._launch_validated(self.bind(reference, rdma_plan), sources, pools)

    def _launch_validated(self, prepared, tensors, pools):
        self._validate_frames(prepared)
        if torch.cuda.is_current_stream_capturing():
            self._captured[id(prepared)] = prepared
        offsets = tuple(x.offset for x in pools) + (self._page_bytes, self._control.offset, self._scratch.offset)
        self.native(
            self.comm_arg, tuple(t.flatten(1) for t in tensors),
            tuple(b.window_handle for b in pools), self._scratch.window_handle, self._control.window_handle,
            offsets, *prepared.tensors, self._barrier, self._work_counters,
        )
