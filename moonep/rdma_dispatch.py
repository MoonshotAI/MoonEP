import functools
from dataclasses import replace

import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.experimental import iket
import nccl.core.device.cute as nccl_cute

from . import mxfp8
from ._common import (
    atom_add_relaxed_gpu_s32,
    atom_cas_relaxed_gpu_s32,
    cp_async_bulk_g2s,
    cp_async_bulk_s2g,
    cross_warp_sync,
    ctz_b32,
    grid_sync,
    griddepcontrol_wait,
    ld_relaxed_gpu_s32,
    match_any_b32,
)
from ._launch import compile_kernel, fake_tensor, is_pdl_supported, small_grid_cluster
from .nccl_ffi import as_comm, as_window, check_dynamic_smem, fake_comm
from .transport import WindowTensor
from .constants import KIDX_BITS, RDMA_CHANNELS_PER_SM
from .planning.dsl_common import rail_scratch_words, warp_prefix
from .planning.dsl_rails import local_two_stage
from .planning.frame_schedule import FrameSchedule
from .rdma_common import channel_index_types, channel_table_signature, remote_peer_domain
from .planning import RdmaPlan


@dsl_user_op
def _copy_global_16(dst, src, *, loc=None, ip=None):
    """One aligned 128-bit load/store through four registers; no shared payload."""
    llvm.inline_asm(
        None, [dst, src],
        "{ .reg .b32 x0, x1, x2, x3; "
        "ld.global.v4.b32 {x0,x1,x2,x3}, [$1]; "
        "st.global.v4.b32 [$0], {x0,x1,x2,x3}; }",
        "l,l", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _copy_global_vectors(dst, src, vectors: int, *, loc=None, ip=None):
    """Issue independent striped vectors before consuming their registers."""
    registers = ", ".join(f"x{i}" for i in range(4 * vectors))
    instructions = ["{ .reg .b32 " + registers + ";"]
    for i in range(vectors):
        values = ",".join(f"x{j}" for j in range(4 * i, 4 * i + 4))
        instructions.append(f"ld.global.v4.b32 {{{values}}}, [$1+{512 * i}];")
    for i in range(vectors):
        values = ",".join(f"x{j}" for j in range(4 * i, 4 * i + 4))
        instructions.append(f"st.global.v4.b32 [$0+{512 * i}], {{{values}}};")
    instructions.append("}")
    llvm.inline_asm(
        None, [dst, src], " ".join(instructions), "l,l",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@cute.jit
def _store_record(src, dst, nbytes: cutlass.Constexpr):
    cp_async_bulk_s2g(src.toint().ir_value(), dst.toint().ir_value(), Int32(nbytes).ir_value())


def _output_pointers(arg):
    """Lower the selected builder, padding and frame outputs while tracing the launch."""
    if isinstance(arg, tuple):
        return tuple(_output_pointers(child) for child in arg)
    return arg.iterator if isinstance(arg, cute.Tensor) else arg


def _record_bytes(payload_bytes, choices):
    # One route index and one FP32 weight per choice.
    return (payload_bytes + 8 * choices + 127) // 128 * 128


class RdmaDispatchKernel:
    """Local-first NVLink pipeline with independent register RDMA packing.

    With ``pairs == 1``, a single (Loader, Scatter) warp pair per CTA owns
    static channel-strided local tokens and remote receive channels; with
    ``pairs == 2`` (two-domain wide-NVLink high-fanout at <= 16 SM), two warp
    pairs per CTA dynamically steal local chunks and remote receive streams
    across disjoint slices of the shared ring. Four
    register packers pack one channel each through registers; four GIN senders
    submit those channels' GIN requests. Optional weight warps scatter local
    and incoming weights. The register packers coalesce outgoing routes and
    weights directly behind each hidden vector and its optional scales. MXFP8
    sources stay separate until the shared or GIN record. Every CTA owns four
    channels.
    Scatter lanes fence route reads and wait for S2G source reads before stage
    reuse. They drain destination writes before per-CTA signal reset, CTA 0's
    work_state reset after the grid join (when ``pairs > 1``), and the final
    LSA/rail rendezvous.
    Cached kernels also join the rail at exit for back-to-back launches. RDMA
    batches have one-shot barriers.
    """

    WARPS = RDMA_CHANNELS_PER_SM
    BATCH = 16
    RECV_CHUNK = 8
    MIN_STAGES = 2
    MAX_STAGES = 16

    @classmethod
    def _pairs_and_stages(cls, stages, sms, K, R, L):
        # Dual (Loader, Scatter) pairs + cross-CTA work stealing when a single
        # pair per CTA is bottlenecked by two-domain wide-NVLink fanout scatter
        # (D == 2, L > 16, K > 8 and at most 16 communication SMs).
        pairs = 2 if (stages >= 4 and sms <= 16 and K > 8 and L > 16 and R // L == 2) else 1
        return pairs, (stages // pairs) * pairs

    def __init__(self, H, S, K, NvS, R, L, channels, contexts, with_weights, build_plan, stages,
                 padding_groups=0, prefetch=(), mx_alignment=None, *, event_batch=None, use_pdl=False):
        self.use_pdl = use_pdl
        if stages < self.MIN_STAGES:
            raise ValueError(f"RDMA dispatch requires at least {self.MIN_STAGES} NVLink pipeline stages")
        self.H, self.S, self.K, self.NvS = H, S, K, NvS
        self.R, self.L, self.D = R, L, R // L
        self.C = channels
        self.T = (S + channels - 1) // channels
        self.contexts = contexts
        self.with_weights = with_weights
        self.build_plan = build_plan
        self.padding_groups = padding_groups
        self.sms = (channels + self.WARPS - 1) // self.WARPS
        self.is_mxfp8 = mx_alignment is not None
        self.bulk_load = mx_alignment != 4
        self.data_words = H // 4 if mx_alignment else H // 2
        self.payload_words = mxfp8.payload_bytes(H) // 4 if mx_alignment else self.data_words
        self.pairs, self.stages = self._pairs_and_stages(stages, self.sms, K, R, L)
        self.depth = self.stages // self.pairs
        self.pending_groups = min(self.depth - 1, 7)
        # Dual-pair CTAs use cross-CTA stealing; symmetric 4-CTA cluster
        # placement is kept when single-pair CTAs statically own their channels.
        self.cluster = small_grid_cluster(self.sms) if self.pairs == 1 else None
        # (Loader, Scatter) pairs, four register packers, four GIN senders, and optional weight warps.
        self.pack_warp = 2 * self.pairs
        self.send_warp = self.pack_warp + self.WARPS
        self.meta_warp_base = self.send_warp + self.WARPS
        # Use extra weight-scatter warps for large S*K to overlap random
        # peer weight stores with payload scatter.
        self.meta_warps = (4 if S * K >= 131072 else 2) if with_weights else 0
        self.num_warps = self.meta_warp_base + self.meta_warps
        # Count 32-bit words. Only data_words come from the contiguous input;
        # the rest of the payload holds the gathered scales and their padding.
        self.pack_vectors = min(self.data_words // 128, 32)
        self.pack_chunks = self.data_words // (128 * self.pack_vectors) if self.pack_vectors else 0
        self.record_bytes = _record_bytes(self.payload_words * 4, K)
        self.chunk = min(8, max(1, S // max(1, self.sms * self.pairs * 4)))
        # Amortize GIN requests and signals on compact MXFP8 records.
        # Target 256 KiB on D==2 and 64 KiB on D>2. A larger event batch
        # bounds the one-shot table on long channels. Receivers still poll
        # in BATCH-sized chunks since signals carry cumulative row counts.
        event_batch = self.BATCH if event_batch is None else event_batch
        self.send_batch = event_batch
        if self.is_mxfp8:
            if self.D == 2:
                self.send_batch = max(event_batch, (256 * 1024) // self.record_bytes)
            elif self.record_bytes <= 2048:
                self.send_batch = max(event_batch, (64 * 1024) // self.record_bytes)
        # Only the actual PUT batches publish events. The receiver's polling
        # granularity does not consume slots in the sender's table.
        self.batch_slots, self.ready_slots, self.smem_bytes = self._smem_layout(
            self.record_bytes, self.T, self.D, L, self.stages, self.send_batch,
        )
        if build_plan:
            if not prefetch or not prefetch[1]:
                raise ValueError("fresh RDMA dispatch needs the configured expert frame queues")
            self.experts, frame_counts = prefetch
            self.first_builder = self.meta_warp_base if self.with_weights else self.pack_warp
            self.builders = self.meta_warps if self.with_weights else self.WARPS
            self.frame_plans = tuple(FrameSchedule(R, L, self.experts, t, self.sms, self.builders * 32,
                                                   first_warp=self.first_builder) for t in frame_counts)

    @classmethod
    def _smem_layout(cls, record_bytes, tokens_per_channel, domains, L, stages, batch):
        # One terminal event per stream, even when the last full PUT had no tail.
        batch_slots = tokens_per_channel // batch + 1
        ready_slots = (domains - 1) * cls.WARPS * batch_slots
        offset = stages * 16 + ready_slots * 8              # full, empty, ready (Int64)
        offset += (ready_slots + stages) * 4                # batch_info, tags (Int32)
        offset = (offset + 7) // 8 * 8 + L * 16             # hidden_bases, meta_bases (Int64)
        offset = (offset + 127) // 128 * 128                # records (align 128)
        return batch_slots, ready_slots, offset + stages * record_bytes

    @cute.jit
    def _scatter(self, record, hidden_bases, domain):
        lane = cute.arch.lane_idx()
        if lane < self.K:
            value = record[self.payload_words + lane]
            raw = value if value >= 0 else -value - 1
            peer = raw // self.NvS
            slot = raw % self.NvS
            if peer // self.L == domain:
                if value >= 0:
                    pointer = cute.make_ptr(Int32,
                        hidden_bases[peer - domain * self.L] + Int64(slot) * (self.payload_words * 4),
                        cute.AddressSpace.gmem, assumed_align=16)
                    _store_record(record.iterator, pointer, self.payload_words * 4)
            # Order the route read before the next bulk G2S overwrites the stage,
            # including when this lane skipped the hidden S2G.
            cute.arch.fence_view_async_shared()

    @cute.jit
    def _submit_event(self, gin, rail_team, coop, send_window, recv_window, send_offset, recv_offset,
                      domain, part, channel, batch, count):
        terminal = count < 0
        if terminal:
            count = -count - 1
            gin = self._put_batch(gin, rail_team, coop, send_window, recv_window,
                                  send_offset, recv_offset,
                                  domain, part, channel, batch * self.send_batch, count, True)
        else:
            gin = self._put_batch(gin, rail_team, coop, send_window, recv_window,
                                  send_offset, recv_offset,
                                  domain, part, channel, batch * self.send_batch, count, False)
        return gin, count, terminal

    @cute.jit
    def _put_batch(self, gin, rail_team, coop, send_window, recv_window, send_offset, recv_offset,
                   domain, part, channel, begin, count, finished: cutlass.Constexpr):
        put_work_iket_token = iket.range_start('put.work')
        peer_domain = part + Int32(part >= domain)
        remote_part = domain - Int32(domain > peer_domain)
        src_record = (part * self.C + channel) * self.T + begin
        dst_record = (remote_part * self.C + channel) * self.T + begin
        signal = remote_part * self.C + channel
        increment = Int64(count)
        if cutlass.const_expr(finished):
            increment += Int64(1) << 32
        if count > 0:
            layout = cute.make_layout(Int64(count) * (self.record_bytes // 4))
            src = send_window.tensor(Int32, layout, offset=send_offset + Int64(src_record) * self.record_bytes)
            dst = recv_window.tensor(Int32, layout, offset=recv_offset + Int64(dst_record) * self.record_bytes)
            gin.put(rail_team, peer_domain, recv_window, dst, send_window, src, coop,
                    is_signal=True, signal_id=signal, signal_op=1, signal_op_arg=increment,
                    is_counter=True, counter_id=channel)
        else:
            gin.signal(rail_team, peer_domain, True, signal, 1, increment, coop)
        iket.range_end(put_work_iket_token)
        return gin

    @cute.jit
    def __call__(self, comm, send_window, recv_window, send_offset: Int64, recv_offset: Int64,
                 hidden_window, meta_window,
                 hidden, weights, dst, send_index, recv_routes, recv_counts, combine_counts,
                 work_state, outputs, stream: cuda.CUstream):
        if cutlass.const_expr(self.is_mxfp8):
            hidden, scales = hidden
        else:
            scales = None
        self.kernel(
            as_comm(comm), as_window(send_window), as_window(recv_window), send_offset, recv_offset,
            as_window(hidden_window), as_window(meta_window),
            cute.make_tensor(cute.recast_ptr(hidden.iterator, dtype=Int32), cute.make_layout(self.S * self.data_words)),
            scales,
            cute.make_tensor(cute.recast_ptr(weights.iterator, dtype=Int32), cute.make_layout(self.S * self.K)),
            dst, cute.make_tensor(send_index.iterator, cute.make_layout((self.D - 1) * self.S)),
            cute.make_tensor(recv_routes.iterator, cute.make_layout((self.D - 1) * self.C * self.T * self.K)),
            cute.make_tensor(recv_counts.iterator, cute.make_layout((self.D - 1) * self.C)),
            cute.make_tensor(combine_counts.iterator, cute.make_layout(self.D * self.C * self.T)),
            cute.make_tensor(work_state.iterator, cute.make_layout(2 + (self.D - 1) * self.C)),
            _output_pointers(outputs),
        ).launch(grid=(self.sms, 1, 1), block=(self.num_warps * 32, 1, 1),
                 smem=self.smem_bytes, stream=stream, cooperative=True,
                 min_blocks_per_mp=1, cluster=self.cluster, use_pdl=self.use_pdl)

    @cute.jit
    def _prefetch_plan(self, rank, args):
        copies_p, two_stage_p, tmp, bar, frames = args
        slots = cutlass.const_expr(self.experts // self.R)
        words = cutlass.const_expr(rail_scratch_words(self.L, slots))
        team = cute.arch.block_idx()[0] * self.builders + cute.arch.warp_idx() - self.first_builder
        teams = cutlass.const_expr(self.sms * self.builders)
        copies = cute.make_tensor(copies_p, cute.make_layout((self.R, slots), stride=(slots, 1)))
        two_stage = cute.make_tensor(two_stage_p, cute.make_layout(self.experts))
        phase = iket.range_start('dispatch.prefetch_plan')
        if team < self.D:
            local_two_stage(tmp + team * words, copies, two_stage, team, cute.arch.lane_idx(),
                            teams, 32, self.D, self.L, slots)
        cross_warp_sync(bar, teams, Int32(team == 0))
        for j in cutlass.range_constexpr(len(self.frame_plans)):
            self.frame_plans[j].lower(rank, copies_p, two_stage_p, frames[j + 1], frames[0], tmp, bar,
                                      j == 0, j + 1 == len(self.frame_plans))
        iket.range_end(phase)

    @cute.jit
    def _gin(self, comm, channel):
        context = Int32(0)
        if cutlass.const_expr(self.contexts > 1):
            context = 1 + channel % (self.contexts - 1)
        return comm.gin(nccl_cute.GinBackendMask.ALL, context)

    @cute.jit
    def _poll_signal(self, comm, channel, part, consumed):
        # Relaxed polling avoids invalidating L1 while idle. Lane 0 acquires
        # new rows or the terminal signal before broadcasting the progress.
        gin = self._gin(comm, channel)
        signal = part * self.C + channel
        status = Int64(0)
        if cute.arch.lane_idx() == 0:
            status = gin.read_signal(signal=signal, ord=nccl_cute.MemoryOrder.RELAXED)
            if Int32(status & Int64(0xFFFFFFFF)) > consumed or Int32(status >> 32) != 0:
                status = gin.read_signal(signal=signal, ord=nccl_cute.MemoryOrder.ACQUIRE)
        tail = cute.arch.shuffle_sync(Int32(status & Int64(0xFFFFFFFF)), 0)
        finished = cute.arch.shuffle_sync(Int32(status >> 32), 0) != 0
        return tail, finished

    @cute.jit
    def _load_local_token(self, hidden, scales, dst, full, empty, tags, records, ring_base, token, produced):
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.is_mxfp8):
            scale_words = mxfp8.load_scale_words(scales, token, self.H)
        stage = ring_base + produced % self.depth
        phase = (produced // self.depth) & 1
        acquire_token = iket.range_start('load.wait_empty')
        cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
        iket.range_end(acquire_token)
        record = cute.make_tensor(records.iterator + stage * (self.record_bytes // 4),
                                  cute.make_layout(self.record_bytes // 4))
        if lane < self.K:
            record[self.payload_words + lane] = dst[token * self.K + lane]
        if cutlass.const_expr(self.is_mxfp8):
            if cutlass.const_expr(not self.bulk_load):
                mxfp8.load_data_words(hidden, token, record, self.H)
            mxfp8.store_scale_words(scale_words, record, self.H)
        # All writers bridge shared scales to S2G before arriving.
        # A later remote G2S can also overwrite the metadata.
        cute.arch.fence_view_async_shared()
        if lane == 0:
            tags[stage] = -1
            if cutlass.const_expr(self.bulk_load):
                cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.data_words * 4)
                cp_async_bulk_g2s(record.iterator.toint().ir_value(),
                    (hidden.iterator + Int64(token) * self.data_words).toint().ir_value(),
                    Int32(self.data_words * 4).ir_value(), (full + stage).toint().ir_value())
            else:
                cute.arch.mbarrier_arrive(full + stage)
        else:
            cute.arch.mbarrier_arrive(full + stage)
        return produced + 1

    @cute.jit
    def _load_remote_span(self, recv_window, recv_offset, full, empty, tags, records, ring_base, s, begin, end, produced):
        lane = cute.arch.lane_idx()
        for index in cutlass.range(begin, end):
            stage = ring_base + produced % self.depth
            phase = (produced // self.depth) & 1
            acquire_token = iket.range_start('load.wait_empty')
            cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
            iket.range_end(acquire_token)
            slot = s * self.T + index
            source = recv_window.tensor(Int32, cute.make_layout(self.record_bytes // 4),
                                        offset=recv_offset + Int64(slot) * self.record_bytes)
            if lane == 0:
                tags[stage] = slot
                cute.arch.mbarrier_arrive_and_expect_tx(full + stage, self.record_bytes)
                cp_async_bulk_g2s(
                    (records.iterator + stage * (self.record_bytes // 4)).toint().ir_value(),
                    source.iterator.toint().ir_value(),
                    Int32(self.record_bytes).ir_value(),
                    (full + stage).toint().ir_value(),
                )
            else:
                cute.arch.mbarrier_arrive(full + stage)
            produced += 1
        return produced

    @cute.jit
    def _try_claim_stream(self, comm, recv_window, recv_offset, work_state, recv_counts,
                          full, empty, tags, records, ring_base, s, produced, poll_token):
        lane = cute.arch.lane_idx()
        claimed = Int32(0)
        cur = Int32(0)
        end = Int32(0)
        closed = Int32(0)
        tail = Int32(0)
        if lane == 0:
            ws_s = (work_state.iterator + (Int32(2) + s)).toint().ir_value()
            cur = ld_relaxed_gpu_s32(ws_s)
            if cur >= 0:
                gin = self._gin(comm, s % self.C)
                # Poll relaxed first so unready steals do not invalidate SM L1.
                status = gin.read_signal(signal=s, ord=nccl_cute.MemoryOrder.RELAXED)
                tail = Int32(status & Int64(0xFFFFFFFF))
                fin = Int32(status >> 32) != Int32(0)
                end = min(tail, cur + self.RECV_CHUNK)
                is_close = fin and (end == tail) and (tail >= cur)
                if (end > cur) or is_close:
                    status = gin.read_signal(signal=s, ord=nccl_cute.MemoryOrder.ACQUIRE)
                    tail = Int32(status & Int64(0xFFFFFFFF))
                    fin = Int32(status >> 32) != Int32(0)
                    end = min(tail, cur + self.RECV_CHUNK)
                    is_close = fin and (end == tail) and (tail >= cur)
                    new_val = Int32(-1) if is_close else Int32(end)
                    prev = atom_cas_relaxed_gpu_s32(ws_s, cur, new_val)
                    if prev == cur:
                        claimed = Int32(1)
                        if end > cur:
                            # The actual G2S issuer acquired the signal.
                            cute.arch.fence_proxy('async.global')
                        if is_close:
                            closed = Int32(1)
        claimed = cute.arch.shuffle_sync(claimed, 0)
        if claimed != 0:
            iket.range_end(poll_token)
            cur = cute.arch.shuffle_sync(cur, 0)
            end = cute.arch.shuffle_sync(end, 0)
            produced = self._load_remote_span(
                recv_window, recv_offset, full, empty, tags, records, ring_base, s, cur, end, produced
            )
            if lane == 0 and closed != 0:
                if cutlass.const_expr(self.build_plan):
                    recv_counts[s] = tail
                atom_add_relaxed_gpu_s32((work_state.iterator + Int32(1)).toint().ir_value(), Int32(1))
            poll_token = iket.range_start('recv.poll_signal')
        return claimed, produced, poll_token

    @cute.kernel
    def kernel(self, comm, send_window, recv_window, send_offset, recv_offset, hidden_window, meta_window,
               hidden, scales, weights, dst, send_index, recv_routes, recv_counts, combine_counts,
               work_state, sync_bar):
        dispatch_token = iket.range_start('dispatch')
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.build_plan):
            sync_bar, prefetch_args = sync_bar
        if cutlass.const_expr(self.padding_groups):
            sync_bar, ranges_p = sync_bar
        if cutlass.const_expr(self.build_plan):
            sync_bar, groups_p, loffs_p, counts_p, primary_p, singles_p, single_cursor_p, links_off = sync_bar
            groups = cute.make_tensor(groups_p, cute.make_layout(self.NvS * 3))
            loffs = cute.make_tensor(loffs_p, cute.make_layout(self.NvS))
            dup_counts = cute.make_tensor(counts_p, cute.make_layout(2))
            primary_loffs = cute.make_tensor(primary_p, cute.make_layout(self.NvS))
            singleton_loffs = cute.make_tensor(singles_p, cute.make_layout(self.NvS))
            single_cursor = cute.make_tensor(single_cursor_p, cute.make_layout(1))
        bidx = cute.arch.block_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        domain = comm.rank // self.L
        rail_team = comm.team_rail
        coop = nccl_cute.warp()
        allocator = utils.SmemAllocator()
        full = allocator.allocate_array(Int64, num_elems=self.stages)
        empty = allocator.allocate_array(Int64, num_elems=self.stages)
        ready = allocator.allocate_array(Int64, num_elems=self.ready_slots)
        batch_info = allocator.allocate_tensor(Int32, cute.make_layout(self.ready_slots))
        tags = allocator.allocate_tensor(Int32, cute.make_layout(self.stages))
        hidden_bases = allocator.allocate_tensor(Int64, cute.make_layout(self.L))
        meta_bases = allocator.allocate_tensor(Int64, cute.make_layout(self.L))
        records = allocator.allocate_tensor(Int32, cute.make_layout(self.stages * (self.record_bytes // 4)),
                                            byte_alignment=128)
        for peer in cutlass.range(tid, self.L, self.num_warps * 32):
            hidden_bases[peer] = cute.make_ptr(Int32, hidden_window.lsa_pointer(Int64(0), peer)).toint()
            if cutlass.const_expr(self.build_plan or self.with_weights):
                meta_bases[peer] = cute.make_ptr(Int32, meta_window.lsa_pointer(Int64(0), peer)).toint()
        for i in cutlass.range(tid, self.stages, self.num_warps * 32):
            cute.arch.mbarrier_init(full + i, 32)
            cute.arch.mbarrier_init(empty + i, 32)
        for i in cutlass.range(tid, self.ready_slots, self.num_warps * 32):
            cute.arch.mbarrier_init(ready + i, 32)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
            # Bridge generic->async.global once per local G2S loader before TMA
            # reads hidden when launched directly after a generic producer.
            if cutlass.const_expr(self.bulk_load):
                if warp < self.pack_warp and warp % 2 == 0 and lane == 0:
                    cute.arch.fence_proxy("async.global")
        if cutlass.const_expr(self.padding_groups):
            ranges = cute.make_tensor(ranges_p, cute.make_layout(2 * self.padding_groups))
            output = hidden_window.tensor(Int32, cute.make_layout(Int64(self.NvS) * self.payload_words))
            weight_output = meta_window.tensor(Int32, cute.make_layout(self.NvS))
            for group in cutlass.range(bidx, self.padding_groups, self.sms):
                start, count = ranges[group * 2], ranges[group * 2 + 1]
                for word in cutlass.range(tid, Int64(count) * self.payload_words, self.num_warps * 32):
                    output[Int64(start) * self.payload_words + word] = 0
                if cutlass.const_expr(self.with_weights):
                    for j in cutlass.range(tid, count, self.num_warps * 32):
                        weight_output[start + j] = 0

        if warp < self.pack_warp and warp % 2 == 0:
            pair = warp // 2
            ring_base = pair * self.depth
            produced = Int32(0)
            local_token = iket.range_start('phase.local')
            if cutlass.const_expr(self.pairs == 1):
                for channel in cutlass.range(bidx * self.WARPS, min((bidx + 1) * self.WARPS, self.C)):
                    for token in cutlass.range(channel, self.S, self.C):
                        produced = self._load_local_token(
                            hidden, scales, dst, full, empty, tags, records, ring_base, token, produced
                        )
            else:
                work_local_ptr = work_state.iterator.toint().ir_value()
                claiming = cutlass.Boolean(True)
                while claiming:
                    base = Int32(0)
                    if lane == 0:
                        base = atom_add_relaxed_gpu_s32(work_local_ptr, Int32(self.chunk))
                    base = cute.arch.shuffle_sync(base, 0)
                    if base >= self.S:
                        claiming = cutlass.Boolean(False)
                    else:
                        end = min(base + self.chunk, self.S)
                        for token in cutlass.range(base, end):
                            produced = self._load_local_token(
                                hidden, scales, dst, full, empty, tags, records, ring_base, token, produced
                            )
            iket.range_end(local_token)
            remote_token = iket.range_start('phase.recv')
            # Keep one interval open across unsuccessful polls. The number
            # of IKET timestamps then tracks payload batches, not peer skew.
            poll_token = iket.range_start('recv.poll_signal')
            if cutlass.const_expr(self.pairs == 1):
                consumed_channels = cute.make_rmem_tensor((self.D - 1) * self.WARPS, Int32)
                finished_channels = cute.make_rmem_tensor((self.D - 1) * self.WARPS, Int32)
                consumed_channels.fill(0)
                finished_channels.fill(0)
                remaining = (min((bidx + 1) * self.WARPS, self.C) - bidx * self.WARPS) * (self.D - 1)
                # A slow channel must not block ready records in the other channels.
                # All stages, including tags, still publish in one producer order.
                while remaining > 0:
                    for part in cutlass.range(self.D - 1):
                        for local_channel in cutlass.range(self.WARPS):
                            channel = bidx * self.WARPS + local_channel
                            state = part * self.WARPS + local_channel
                            if channel < self.C and finished_channels[state] == 0:
                                consumed = consumed_channels[state]
                                tail, finished = self._poll_signal(comm, channel, part, consumed)
                                end = min(tail, consumed + self.BATCH)
                                if end > consumed:
                                    iket.range_end(poll_token)
                                    # The actual G2S issuer acquired the signal.
                                    if lane == 0:
                                        cute.arch.fence_proxy('async.global')
                                    produced = self._load_remote_span(
                                        recv_window, recv_offset, full, empty, tags, records,
                                        ring_base, part * self.C + channel, consumed, end, produced,
                                    )
                                    consumed_channels[state] = end
                                    poll_token = iket.range_start('recv.poll_signal')
                                if finished and end == tail:
                                    finished_channels[state] = 1
                                    remaining -= 1
                                    if cutlass.const_expr(self.build_plan):
                                        if lane == 0:
                                            recv_counts[part * self.C + channel] = tail
            else:
                work_done_ptr = (work_state.iterator + Int32(1)).toint().ir_value()
                n_streams = cutlass.const_expr((self.D - 1) * self.C)
                steal_stride = cutlass.const_expr(max(1, n_streams // max(1, self.sms * self.pairs)))
                steal_cursor = ((bidx * self.pairs + pair + 1) * steal_stride) % n_streams
                done_count = Int32(0)
                if lane == 0:
                    done_count = ld_relaxed_gpu_s32(work_done_ptr)
                done_count = cute.arch.shuffle_sync(done_count, 0)
                # Home-first, steal-when-idle across all remote receive streams.
                while done_count < n_streams:
                    made_progress = Int32(0)
                    for part in cutlass.range(self.D - 1):
                        for local_channel in cutlass.range(pair, self.WARPS, self.pairs):
                            channel = bidx * self.WARPS + local_channel
                            if channel < self.C:
                                s = part * self.C + channel
                                claimed, produced, poll_token = self._try_claim_stream(
                                    comm, recv_window, recv_offset, work_state, recv_counts,
                                    full, empty, tags, records, ring_base, s, produced, poll_token,
                                )
                                if claimed != 0:
                                    made_progress = Int32(1)
                    if made_progress == 0:
                        checked = Int32(0)
                        while made_progress == 0 and checked < n_streams:
                            s = steal_cursor
                            steal_cursor += 1
                            if steal_cursor == n_streams:
                                steal_cursor = Int32(0)
                            claimed, produced, poll_token = self._try_claim_stream(
                                comm, recv_window, recv_offset, work_state, recv_counts,
                                full, empty, tags, records, ring_base, s, produced, poll_token,
                            )
                            if claimed != 0:
                                made_progress = Int32(1)
                            else:
                                if lane == 0:
                                    done_count = ld_relaxed_gpu_s32(work_done_ptr)
                                done_count = cute.arch.shuffle_sync(done_count, 0)
                                if done_count >= n_streams:
                                    checked = Int32(n_streams)
                            checked += 1
                    if lane == 0:
                        done_count = ld_relaxed_gpu_s32(work_done_ptr)
                    done_count = cute.arch.shuffle_sync(done_count, 0)
            iket.range_end(poll_token)
            iket.range_end(remote_token)
            # Terminal descriptor uses the same acquire/publication protocol.
            stage = ring_base + produced % self.depth
            phase = (produced // self.depth) & 1
            cute.arch.mbarrier_wait(empty + stage, phase ^ 1)
            if lane == 0:
                tags[stage] = -2
            cute.arch.mbarrier_arrive(full + stage)

        elif warp < self.pack_warp:
            pair = warp // 2
            ring_base = pair * self.depth
            scatter_token = iket.range_start('phase.scatter')
            consumed = Int32(0)
            released = Int32(0)
            finished = cutlass.Boolean(False)
            while not finished:
                stage = ring_base + consumed % self.depth
                phase = (consumed // self.depth) & 1
                wait_token = iket.range_start('scatter.wait_input')
                cute.arch.mbarrier_wait(full + stage, phase)
                iket.range_end(wait_token)
                slot = tags[stage]
                finished = slot == -2
                if not finished:
                    record = cute.make_tensor(records.iterator + stage * (self.record_bytes // 4),
                                              cute.make_layout(self.record_bytes // 4))
                    if cutlass.const_expr(self.build_plan):
                        if slot >= 0:
                            active = cutlass.Boolean(False)
                            if lane < self.K:
                                route = record[self.payload_words + lane]
                                recv_routes[slot * self.K + lane] = route
                                active = route >= 0 and Uint32(route) // (self.NvS * self.L) == Uint32(domain)
                            remote_count = cute.arch.popc(cute.arch.vote_ballot_sync(active))
                            if lane == 0:
                                combine_counts[slot] = Uint8(remote_count)
                    if cutlass.const_expr(self.build_plan):
                        # The relay sees all K routes of this token. Link its
                        # same-rank slots directly in original top-k order.
                        route = Int32(0)
                        target = Int32(-1)
                        offset = Int32(0)
                        if lane < self.K:
                            route = record[self.payload_words + lane]
                            raw = route if route >= 0 else -route - 1
                            target, offset = raw // self.NvS, raw % self.NvS
                        peers = match_any_b32(target)
                        higher = peers & (Uint32(0xfffffffe) << lane)
                        following = cute.arch.shuffle_sync(offset, min(ctz_b32(higher), 31))
                        if (lane < self.K) & (target // self.L == domain):
                            value = -following - 1
                            if route >= 0:
                                n = Int32(cute.arch.popc(peers)) - 1
                                value = ((following << KIDX_BITS) | n) if n > 0 else Int32(0)
                            address = meta_bases[target % self.L] + Int64(links_off + offset) * 4
                            link = cute.make_ptr(Int32, address, cute.AddressSpace.gmem)
                            cute.arch.store(link, value)
                    issue_token = iket.range_start('scatter.issue')
                    self._scatter(record, hidden_bases, domain)
                    cute.arch.cp_async_bulk_commit_group()
                    iket.range_end(issue_token)
                    consumed += 1
                    if consumed - released > self.pending_groups:
                        wait_token = iket.range_start('scatter.wait_read')
                        cute.arch.cp_async_bulk_wait_group(self.pending_groups, read=True)
                        cute.arch.mbarrier_arrive(empty + ring_base + released % self.depth)
                        released += 1
                        iket.range_end(wait_token)
            # Full completion, including the remote destination writes, precedes
            # global retirement. Read-completion above only permits ring reuse.
            cute.arch.cp_async_bulk_wait_group(0, read=False)
            for index in cutlass.range(released, consumed + 1):
                cute.arch.mbarrier_arrive(empty + ring_base + index % self.depth)
            iket.range_end(scatter_token)

        elif warp < self.send_warp:
            pack_token = iket.range_start('phase.pack')
            local_channel = warp - self.pack_warp
            channel = bidx * self.WARPS + local_channel
            if channel < self.C:
                counts = cute.make_rmem_tensor(self.D - 1, Int32)
                counts.fill(0)
                for token in cutlass.range(channel, self.S, self.C):
                    if cutlass.const_expr(self.is_mxfp8):
                        # Reuse the gathered scale words for all peer domains.
                        scale_words = mxfp8.load_scale_words(scales, token, self.H)
                    value = Int32(0)
                    weight = Int32(0)
                    target_domain = Int32(-1)
                    if lane < self.K:
                        value = dst[token * self.K + lane]
                        if cutlass.const_expr(self.with_weights and self.K > 16):
                            weight = weights[token * self.K + lane]
                        raw = value if value >= 0 else -value - 1
                        target_domain = raw // self.NvS // self.L
                    elif cutlass.const_expr(self.with_weights and self.K <= 16):
                        if lane < 2 * self.K:
                            value = weights[token * self.K + lane - self.K]
                    if cutlass.const_expr(self.build_plan):
                        active = lane < self.K and value >= 0 and target_domain == domain
                        local_count = cute.arch.popc(cute.arch.vote_ballot_sync(active))
                        if lane == 0:
                            combine_counts[((self.D - 1) * self.C + channel) * self.T + token // self.C] = Uint8(local_count)
                    for part in cutlass.range(self.D - 1):
                        peer_domain = part + Int32(part >= domain)
                        hit = cute.arch.vote_ballot_sync(target_domain == peer_domain) != 0
                        if cutlass.const_expr(self.build_plan):
                            if lane == 0:
                                index = Int32(-1)
                                if hit:
                                    index = counts[part]
                                send_index[part * self.S + token] = send_index.element_type(index)
                        if hit:
                            slot = (part * self.C + channel) * self.T + counts[part]
                            target = send_window.tensor(Int32, cute.make_layout(self.record_bytes // 4),
                                                        offset=send_offset + Int64(slot) * self.record_bytes)
                            copy_token = iket.range_start('pack.copy')
                            if cutlass.const_expr(self.bulk_load):
                                if cutlass.const_expr(self.pack_vectors > 0):
                                    for chunk in cutlass.range(self.pack_chunks):
                                        word = chunk * (128 * self.pack_vectors) + lane * 4
                                        _copy_global_vectors((target.iterator + word).toint().ir_value(),
                                            (hidden.iterator + Int64(token) * self.data_words + word).toint().ir_value(),
                                            self.pack_vectors)
                                tail_word = cutlass.const_expr(self.pack_chunks * 128 * self.pack_vectors)
                                for word in cutlass.range(tail_word + lane * 4, self.data_words, 128):
                                    _copy_global_16((target.iterator + word).toint().ir_value(),
                                        (hidden.iterator + Int64(token) * self.data_words + word).toint().ir_value())
                            else:
                                mxfp8.load_data_words(hidden, token, target, self.H)
                            if cutlass.const_expr(self.is_mxfp8):
                                mxfp8.store_scale_words(scale_words, target, self.H)
                            # Clear only the padding after the route and weight fields.
                            for word in cutlass.range(lane + self.payload_words + 2 * self.K, self.record_bytes // 4, 32):
                                target[word] = Int32(0)
                            if cutlass.const_expr(not self.with_weights):
                                cute.arch.sync_warp()
                            if cutlass.const_expr(self.with_weights and self.K <= 16):
                                # Lower K lanes carry routes, the next K carry
                                # weights. The GIN header is one contiguous store.
                                if lane < 2 * self.K:
                                    target[self.payload_words + lane] = value
                            else:
                                if lane < self.K:
                                    target[self.payload_words + lane] = value
                                    if cutlass.const_expr(self.with_weights):
                                        target[self.payload_words + self.K + lane] = weight
                            counts[part] += 1
                            iket.range_end(copy_token)
                            if cutlass.const_expr(self.T >= self.send_batch):
                                if counts[part] % self.send_batch == 0:
                                    batch = counts[part] // self.send_batch - 1
                                    event = (part * self.WARPS + local_channel) * self.batch_slots + batch
                                    if lane == 0:
                                        batch_info[event] = self.send_batch
                                    # All 32 generic writers publish to the sender.
                                    cute.arch.mbarrier_arrive(ready + event)
                for part in cutlass.range(self.D - 1):
                    event = (part * self.WARPS + local_channel) * self.batch_slots
                    tail = counts[part]
                    if cutlass.const_expr(self.T >= self.send_batch):
                        event += counts[part] // self.send_batch
                        tail = counts[part] % self.send_batch
                    if lane == 0:
                        # Negative encodes final batch, including an empty tail.
                        batch_info[event] = -1 - tail
                    cute.arch.mbarrier_arrive(ready + event)
            iket.range_end(pack_token)
            if cutlass.const_expr(self.build_plan and not self.with_weights):
                self._prefetch_plan(comm.rank, prefetch_args)

        elif warp < self.meta_warp_base:
            send_token = iket.range_start('phase.send')
            local_channel = warp - self.send_warp
            channel = bidx * self.WARPS + local_channel
            if channel < self.C:
                gin = self._gin(comm, channel)
                completion = gin.read_counter(counter=channel, ord=nccl_cute.MemoryOrder.ACQUIRE)
                has_uncounted = cutlass.Boolean(False)
                # Poll across remote domains so ready batches issue to GIN as
                # soon as any destination fills, rather than blocking behind an
                # empty or slow peer domain in fixed order.
                if cutlass.const_expr(self.D > 2 and self.D <= 32):
                    peer_domain = remote_peer_domain(domain, channel, lane, self.D)
                    part = peer_domain - Int32(peer_domain > domain)
                    active = lane < self.D - 1
                    next_batch = Int32(0)
                    remaining = Int32(self.D - 1)
                    while remaining > 0:
                        is_ready = cutlass.Boolean(False)
                        if active:
                            ev = (part * self.WARPS + local_channel) * self.batch_slots + next_batch
                            is_ready = cute.arch.mbarrier_try_wait(ready + ev, 0)
                        pending = Uint32(cute.arch.vote_ballot_sync(is_ready))
                        while pending != Uint32(0):
                            selected = ctz_b32(pending)
                            dst_part = cute.arch.shuffle_sync(part, selected)
                            batch = cute.arch.shuffle_sync(next_batch, selected)
                            event = (dst_part * self.WARPS + local_channel) * self.batch_slots + batch
                            cute.arch.mbarrier_wait(ready + event, 0)
                            gin, count, terminal = self._submit_event(
                                gin, rail_team, coop, send_window, recv_window, send_offset, recv_offset,
                                domain, dst_part, channel, batch, batch_info[event],
                            )
                            if count > 0:
                                completion += Int64(1)
                            else:
                                has_uncounted = cutlass.Boolean(True)
                            if terminal:
                                remaining -= 1
                            if lane == selected:
                                next_batch += 1
                                active = not terminal
                            pending = pending & (pending - Uint32(1))
                else:
                    # Rotate destinations by source domain so concurrent senders
                    # do not all congest the lowest-numbered remote domain first.
                    for peer_step in cutlass.range(self.D - 1):
                        peer_domain = remote_peer_domain(domain, channel, peer_step, self.D)
                        part = peer_domain - Int32(peer_domain > domain)
                        batch = Int32(0)
                        finished = cutlass.Boolean(False)
                        while not finished:
                            event = (part * self.WARPS + local_channel) * self.batch_slots + batch
                            wait_token = iket.range_start('send.wait_pack')
                            cute.arch.mbarrier_wait(ready + event, 0)
                            iket.range_end(wait_token)
                            gin, count, finished = self._submit_event(
                                gin, rail_team, coop, send_window, recv_window, send_offset, recv_offset,
                                domain, part, channel, batch, batch_info[event],
                            )
                            if count > 0:
                                completion += Int64(1)
                            else:
                                has_uncounted = cutlass.Boolean(True)
                            batch += 1
                wait_token = iket.range_start('put.wait_counter')
                gin.wait_counter(coop, counter=channel, least=completion, ord=nccl_cute.MemoryOrder.ACQUIRE)
                if has_uncounted:
                    # Empty channels emit uncounted gin.signal WQEs not tracked by wait_counter.
                    gin.flush(coop, nccl_cute.MemoryOrder.ACQUIRE)
                iket.range_end(wait_token)
            iket.range_end(send_token)

        else:
            if cutlass.const_expr(self.with_weights):
                weight_token = iket.range_start('phase.weights')
                meta_warp = warp - self.meta_warp_base
                if cutlass.const_expr(self.build_plan):
                    # Fresh packers carry weights with the payload. These
                    # warps can prepare prefetch while the GIN ring fills.
                    self._prefetch_plan(comm.rank, prefetch_args)
                # Local peer stores and incoming weights run independently
                # of the payload packers and GIN senders.
                for local_channel in cutlass.range(meta_warp, self.WARPS, self.meta_warps):
                    channel = bidx * self.WARPS + local_channel
                    if channel < self.C:
                        for item in cutlass.range(lane, self.T * self.K, 32):
                            token = channel + (item // self.K) * self.C
                            choice = item % self.K
                            if token < self.S:
                                value = dst[token * self.K + choice]
                                raw = Uint32(value if value >= 0 else -value - 1)
                                peer = raw // self.NvS
                                if peer // self.L == domain:
                                    pointer = cute.make_ptr(Int32,
                                        meta_bases[peer - domain * self.L] + Int64(raw % self.NvS) * 4,
                                        cute.AddressSpace.gmem, assumed_align=4)
                                    cute.arch.store(pointer, weights[token * self.K + choice])
                # Independent signal acquires protect generic receive reads.
                # No ring credit or payload scatter progress is needed here.
                consumed_channels = cute.make_rmem_tensor((self.D - 1) * self.WARPS, Int32)
                finished_channels = cute.make_rmem_tensor((self.D - 1) * self.WARPS, Int32)
                consumed_channels.fill(0)
                finished_channels.fill(0)
                remaining = Int32(0)
                for local_channel in cutlass.range(meta_warp, self.WARPS, self.meta_warps):
                    if bidx * self.WARPS + local_channel < self.C:
                        remaining += self.D - 1
                while remaining > 0:
                    for part in cutlass.range(self.D - 1):
                        for local_channel in cutlass.range(meta_warp, self.WARPS, self.meta_warps):
                            channel = bidx * self.WARPS + local_channel
                            state = part * self.WARPS + local_channel
                            if channel < self.C and finished_channels[state] == 0:
                                consumed = consumed_channels[state]
                                tail, finished = self._poll_signal(comm, channel, part, consumed)
                                # Transfer lane 0's acquire to all generic readers.
                                cute.arch.sync_warp()
                                end = min(tail, consumed + self.BATCH)
                                begin = consumed
                                for item in cutlass.range(lane, (end - begin) * self.K, 32):
                                    index = begin + item // self.K
                                    choice = item % self.K
                                    slot = (part * self.C + channel) * self.T + index
                                    source = recv_window.tensor(Int32, cute.make_layout(2 * self.K),
                                        offset=recv_offset + Int64(slot) * self.record_bytes + self.payload_words * 4)
                                    value = source[choice]
                                    raw = Uint32(value if value >= 0 else -value - 1)
                                    peer = raw // self.NvS
                                    if peer // self.L == domain:
                                        pointer = cute.make_ptr(Int32,
                                            meta_bases[peer - domain * self.L] + Int64(raw % self.NvS) * 4,
                                            cute.AddressSpace.gmem, assumed_align=4)
                                        cute.arch.store(pointer, source[self.K + choice])
                                consumed_channels[state] = end
                                if finished and end == tail:
                                    finished_channels[state] = 1
                                    remaining -= 1
                iket.range_end(weight_token)

        retire_token = iket.range_start('sync.retire')
        cute.arch.fence_proxy('alias')
        # Every channel's readers observed its terminal signal and consumed all
        # records; senders waited for source-read completion, and scatterers
        # drained their S2G destination writes.
        if cutlass.const_expr(self.pairs == 1):
            cute.arch.sync_threads()
            if warp == 0 and lane == 0:
                for channel in cutlass.range(bidx * self.WARPS, min((bidx + 1) * self.WARPS, self.C)):
                    gin = self._gin(comm, channel)
                    for part in cutlass.range(self.D - 1):
                        gin.reset_signal(signal=part * self.C + channel)
        grid_sync(sync_bar, Int32(self.sms), tid)
        if bidx == 0:
            if cutlass.const_expr(self.pairs > 1):
                # Loaders steal remote streams across CTAs, so reset GIN signals
                # and dynamic work_state only after all CTAs join above.
                n_streams = cutlass.const_expr((self.D - 1) * self.C)
                for s in cutlass.range(tid, n_streams, self.num_warps * 32):
                    self._gin(comm, s % self.C).reset_signal(signal=s)
                for i in cutlass.range(tid, 2 + n_streams, self.num_warps * 32):
                    work_state[i] = Int32(0)
                cute.arch.sync_threads()
            if cutlass.const_expr(self.build_plan):
                if tid == 0:
                    single_cursor[0] = Int32(0)
            cta = nccl_cute.cta()
            local = nccl_cute.lsa_default(cta, comm, index=0)
            if cutlass.const_expr(self.build_plan):
                # Only LSA peers write the scattered rows and links consumed here.
                # The next API entry retires this inbox before any new rail PUT.
                local.sync(cta, nccl_cute.MemoryOrder.ACQ_REL)
                local.destroy()
            else:
                # Standalone cached kernels also retire the rail before returning.
                control = comm.gin(nccl_cute.GinBackendMask.ALL, 0)
                rail = nccl_cute.rail_gin(cta, control, comm, index=0)
                local.sync(cta, nccl_cute.MemoryOrder.ACQ_REL)
                rail.sync(cta, nccl_cute.MemoryOrder.ACQ_REL, nccl_cute.GinFenceLevel.NONE)
                local.destroy()
                rail.destroy()
        grid_sync(sync_bar, Int32(self.sms), tid)
        if cutlass.const_expr(self.build_plan):
            links = meta_window.tensor(Int32, cute.make_layout(self.NvS), offset=Int64(links_off) * 4)
            warps = self.sms * self.num_warps
            for base in cutlass.range((bidx * self.num_warps + warp) * 32, self.NvS, warps * 32):
                i = base + lane
                header = Int32(0)
                if i < self.NvS:
                    header = links[i]
                    # A negative link belongs to a duplicate. Only its group
                    # leader writes that slot, avoiding a race with this scan.
                    if header >= 0:
                        primary_loffs[i] = i
                is_single = (i < self.NvS) & (header == Int32(0))
                singles = cute.arch.vote_ballot_sync(is_single)
                if singles != 0:
                    single_base = Int32(0)
                    if lane == 0:
                        single_base = cute.arch.atomic_add(single_cursor.iterator, Int32(cute.arch.popc(singles)))
                    single_base = cute.arch.shuffle_sync(single_base, 0)
                    if is_single:
                        s_pos = single_base + Int32(cute.arch.popc(singles & ((Uint32(1) << lane) - Uint32(1))))
                        singleton_loffs[s_pos] = i
                n = (header & ((1 << KIDX_BITS) - 1)) if header > 0 else Int32(0)
                members = cute.arch.vote_ballot_sync(n > 0)
                if members != 0:
                    end = warp_prefix(n)
                    total = cute.arch.shuffle_sync(end, 31)
                    group_base, loff_base = Int32(0), Int32(0)
                    if lane == 0:
                        group_base = cute.arch.atomic_add(dup_counts.iterator, Int32(cute.arch.popc(members)))
                        loff_base = cute.arch.atomic_add(dup_counts.iterator + 1, total)
                    group_base = cute.arch.shuffle_sync(group_base, 0)
                    loff_base = cute.arch.shuffle_sync(loff_base, 0)
                    if n > 0:
                        g = group_base + Int32(cute.arch.popc(members & ((Uint32(1) << lane) - Uint32(1))))
                        start = loff_base + end - n
                        groups[3 * g], groups[3 * g + 1], groups[3 * g + 2] = i, start, n
                        nxt = header >> KIDX_BITS
                        for j in cutlass.range(n):
                            loffs[start + j] = nxt
                            primary_loffs[nxt] = i
                            if j + 1 < n:
                                nxt = -links[nxt] - 1
        # Do not emit griddepcontrol.launch_dependents here: all CTAs hold
        # nearly full per-SM SMEM and have no trailing work after retire/links.
        # Triggering early packs 2 CTAs/SM of the full-SM DispatchEpilogueKernel
        # onto free SMs while leaving these SMs idle.
        iket.range_end(retire_token)
        iket.range_end(dispatch_token)


@functools.lru_cache(None)
def _dispatch_geometry(H, S, K, R, L, channels, capacity):
    """Keep the tuned batch size whenever a two-stage ring fits."""
    if H % 8:
        raise ValueError("RDMA dispatch requires H aligned to 8 elements")
    # Cap pipeline depth for this row geometry to leave room for the L1 cache.
    max_stages = 12 if (H == 7168 and K == 8) else RdmaDispatchKernel.MAX_STAGES
    smem_budget = capacity - 1024
    sms = (channels + RdmaDispatchKernel.WARPS - 1) // RdmaDispatchKernel.WARPS
    tokens_per_channel = (S + channels - 1) // channels
    # Size the pipeline with the minimum send batch. Larger MXFP8 PUTs can
    # shrink the actual event table without changing the selected depth.
    record_bytes = _record_bytes(H * 2, K)
    event_batch = RdmaDispatchKernel.BATCH
    while True:
        for stages in range(max_stages, RdmaDispatchKernel.MIN_STAGES - 1, -1):
            _, _, required = RdmaDispatchKernel._smem_layout(
                record_bytes, tokens_per_channel, R // L, L, stages, event_batch,
            )
            if required <= smem_budget:
                return RdmaDispatchKernel._pairs_and_stages(stages, sms, K, R, L)[1], event_batch
        # At one terminal event per channel/domain the table cannot shrink.
        if event_batch > tokens_per_channel:
            raise ValueError("RDMA dispatch requires at least two NVLink pipeline stages")
        event_batch *= 2


def _dispatch_stages(H, S, K, R, L, channels, capacity):
    return _dispatch_geometry(H, S, K, R, L, channels, capacity)[0]


def _compiled_dispatch(H, S, K, NvS, R, L, channels, contexts, with_weights, build_plan,
                       padding_groups=0, prefetch=(), mx_alignment=None, device=None):
    device = torch.cuda.current_device() if device is None else torch.device(device).index
    capacity = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    width = mxfp8.payload_bytes(H) // 2 if mx_alignment else H
    stages, event_batch = _dispatch_geometry(width, S, K, R, L, channels, capacity)
    return _compiled_dispatch_impl(H, S, K, NvS, R, L, channels, contexts, with_weights, build_plan,
                                   stages, padding_groups, prefetch, mx_alignment, device, event_batch)


@functools.lru_cache(maxsize=None)
def _compiled_dispatch_impl(H, S, K, NvS, R, L, channels, contexts, with_weights, build_plan, stages,
                            padding_groups=0, prefetch=(), mx_alignment=None, device=None, event_batch=None):
    with torch.cuda.device(device):
        kernel = RdmaDispatchKernel(H, S, K, NvS, R, L, channels, contexts, with_weights, build_plan,
                                    stages, padding_groups, prefetch, mx_alignment, event_batch=event_batch,
                                    use_pdl=is_pdl_supported(device))

        def i32(*shape):
            return fake_tensor(Int32, shape, assumed_align=4)

        bar = i32(1)
        outputs = (bar, i32(NvS, 3), i32(NvS), i32(2), i32(NvS), i32(NvS), i32(1), Int32(0)) if build_plan else bar
        if padding_groups:
            outputs = (outputs, i32(padding_groups, 2))
        if build_plan:
            frame = kernel.frame_plans[0]
            tables = (i32(frame.topology_words), *(i32(f.words) for f in kernel.frame_plans))
            outputs = (outputs, (i32(R, frame.slots), i32(frame.E), i32(frame.prefetch_scratch_words),
                                 i32(2), tables))
        hidden = mxfp8.signature(S, H, mx_alignment) if mx_alignment else fake_tensor(BFloat16, (S, H))
        compiled = compile_kernel(
            kernel, fake_comm(), *(Int64(0),) * 6,
            hidden,
            fake_tensor(Float32, (S, K), assumed_align=4) if with_weights else i32(S * K),
            i32(S * K), *channel_table_signature(kernel.D, channels, S, K),
            i32(2 + (kernel.D - 1) * channels),
            outputs,
        )
        check_dynamic_smem(compiled, kernel.smem_bytes, "RDMA dispatch")
        return compiled


class RdmaDispatch:
    @staticmethod
    def _plan_ring(ctx):
        t = ctx['rdma']
        if not t.enabled:
            raise ValueError("RdmaDispatch requires more than one domain")
        channels = t.num_channels
        tokens_per_channel = (ctx['S'] + channels - 1) // channels
        record_bytes = _record_bytes(ctx['H'] * 2, ctx['K'])
        records = (t.num_domains - 1) * channels * tokens_per_channel
        if records * ctx['K'] > 2**31 - 1:
            raise ValueError("RDMA route table exceeds int32 indexing capacity")
        return channels, tokens_per_channel, record_bytes, records * record_bytes

    @classmethod
    def workspace_sizes(cls, ctx) -> tuple[int, int]:
        _, _, _, ring_bytes = cls._plan_ring(ctx)
        return ring_bytes, ring_bytes

    def __init__(self, ctx, frame_layouts, *,
                 send: WindowTensor | None = None, recv: WindowTensor | None = None):
        self.ctx = ctx
        self.transport = ctx['rdma']
        self.channels, self.tokens_per_channel, self.record_bytes, ring_bytes = self._plan_ring(ctx)
        limit = torch.cuda.get_device_properties(ctx['device']).shared_memory_per_block_optin
        _dispatch_stages(ctx['H'], ctx['S'], ctx['K'], ctx['R'],
                         self.transport.lsa_size, self.channels, limit)
        owns_send = send is None
        if owns_send:
            self.send = self.transport.allocate((ring_bytes,), torch.uint8)
        else:
            if (not isinstance(send, WindowTensor) or send.window._owner is not self.transport
                    or not send.window.is_valid or send.offset % 128 or send.nbytes < ring_bytes):
                raise ValueError("dispatch send must be a live 128-byte aligned window binding")
            self.send = send
        try:
            if recv is None:
                self.recv = self.transport.allocate((ring_bytes,), torch.uint8)
            else:
                if (not isinstance(recv, WindowTensor) or recv.window._owner is not self.transport
                        or not recv.window.is_valid or recv.offset % 128 or recv.nbytes < ring_bytes):
                    raise ValueError("dispatch recv must be a live 128-byte aligned window binding")
                self.recv = recv
        except BaseException:
            if owns_send:
                self.transport.unregister([self.send.window])
            raise
        ctx['comm_windows']['dispatch_send'] = self.send
        ctx['comm_windows']['dispatch_recv'] = self.recv

        self.frame_layouts = {layout.T: layout for layout in frame_layouts}
        scratch_words = max((layout.prefetch_scratch_words for layout in self.frame_layouts.values()), default=0)
        self.prefetch_scratch = torch.empty(scratch_words, dtype=torch.int32, device=ctx['device'])
        self.work_state = torch.zeros(
            2 + (self.transport.num_domains - 1) * self.channels,
            dtype=torch.int32, device=ctx['device'],
        )

    def compiled_kernel(self, *, with_weights, build_plan, mx_alignment=None):
        ctx = self.ctx
        padding_groups = 2 * ctx['E'] // ctx['R'] if ctx['token_padding'] > 1 else 0
        config = (ctx['E'], tuple(self.frame_layouts)) if build_plan else ()
        # BF16-sized rings also fit the smaller MXFP8 records.
        return _compiled_dispatch(
            ctx['H'], ctx['S'], ctx['K'], ctx['NvS'], ctx['R'], self.transport.lsa_size,
            self.channels, self.transport.num_contexts, with_weights, build_plan, padding_groups, config,
            mx_alignment, device=ctx['device'])

    def make_plan(self, plan):
        D = self.transport.num_domains
        C, T, K, S = self.channels, self.tokens_per_channel, self.ctx['K'], self.ctx['S']
        device = self.ctx['hidden_buf_local'].device
        frames = {layout.T: torch.empty(layout.words, device=device, dtype=torch.int32)
                  for layout in self.frame_layouts.values()}
        rdma = RdmaPlan(
            ranks_per_domain=self.transport.lsa_size,
            channels=C,
            frames=frames,
            frame_targets=plan.rail.topology,
            send_index=torch.empty((D - 1, S), dtype=channel_index_types(T)[0], device=device),
            recv_routes=torch.empty((D - 1, C, T, K), dtype=torch.int32, device=device),
            recv_counts=torch.empty((D - 1, C), dtype=torch.int32, device=device),
            combine_counts=torch.empty((D, C, T), dtype=torch.uint8, device=device),
        )
        return replace(plan, frames=frames, frame_targets=plan.rail.topology, rdma=rdma)

    def launch(self, hidden, weights, plan, *, build_plan):
        ctx = self.ctx
        rdma = plan.rdma
        assert rdma is not None and rdma.channels == self.channels
        assert rdma.ranks_per_domain == self.transport.lsa_size
        assert plan.R == ctx['R'] and plan.NvS == ctx['NvS'] and plan.K == ctx['K'] and plan.N == ctx['N']
        mx_alignment = mxfp8.data_alignment(hidden)
        if mx_alignment:
            hidden = mxfp8.byte_views(hidden)
        else:
            assert hidden.dtype == torch.bfloat16 and hidden.is_contiguous() and hidden.is_cuda
            assert tuple(hidden.shape) == (ctx['S'], ctx['H']) and hidden.data_ptr() % 16 == 0
        if weights is not None:
            assert weights.dtype == torch.float32 and weights.is_contiguous() and weights.is_cuda
            assert tuple(weights.shape) == (ctx['S'], ctx['K'])
        padding_groups = 2 * ctx['E'] // ctx['R'] if ctx['token_padding'] > 1 else 0
        kernel = self.compiled_kernel(with_weights=weights is not None, build_plan=build_plan, mx_alignment=mx_alignment)
        outputs = ctx['grid_sync_bar']
        if build_plan:
            outputs = (outputs, plan.dup_groups, plan.dup_loffs,
                       plan.dup_counts, plan.primary_loffs, plan.singleton_loffs,
                       ctx['singleton_cursor'], ctx['LINKS_OFF'])
        if padding_groups:
            outputs = (outputs, plan.zero_fill_ranges)
        if build_plan:
            tensors = (plan.experts_to_copy, plan.rail.two_stage, self.prefetch_scratch, ctx['builder_bar'])
            frame_tensors = (rdma.frame_targets, *(layout.table(plan.rail, rdma, self.transport)
                                                  for layout in self.frame_layouts.values()))
            outputs = (outputs, (*tensors, frame_tensors))
        dst = plan.dst.flatten()
        kernel(
            ctx['comm_arg'], self.send.window_handle, self.recv.window_handle,
            int(self.send.offset), int(self.recv.offset),
            ctx['comm_windows']['hidden'].window_handle, ctx['comm_windows']['meta'].window_handle,
            hidden, weights if weights is not None else dst, dst,
            *rdma.tensors(), self.work_state, outputs,
        )
