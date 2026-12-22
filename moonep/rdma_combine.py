"""RDMA combine with all remote channels before all local channels.

A cooperative communication grid follows the requested SM budget. Its warps
load peer rows, reduce domain partials, pipeline output stores, and issue GIN
PUTs; dedicated weight warps gather route weights. Payload roles alternate
all remote channels before local channels; metadata and sender retain remote channel order. After source counters, remote terminal signals, and
local and incoming partials become ready per channel, dedicated merge warps
read global partials and accumulate in registers. Their shared state contains
only readiness events; they never consume ACC shared output records.
"""

import functools
from cutlass.cute.experimental import iket

import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint8
import nccl.core.device.cute as nccl_cute

from ._common import (
    cp_async_bulk_g2s,
    device_trap,
    grid_sync,
    griddepcontrol_wait,
    atom_add_release_gpu,
    ld_acquire_gpu_s32,
    named_barrier_sync,
    GRID_SYNC_TAG,
)
from .rdma_common import channel_table_signature, remote_peer_domain
from .combine_prologue import launch_combine_prologue
from .rdma_dispatch import _store_record
from ._launch import compile_kernel, fake_tensor, is_pdl_supported
from .nccl_ffi import as_comm, as_window, check_dynamic_smem, fake_comm


@cute.jit
def _join_local_readers(scratch, blocks: cutlass.Constexpr, threads: cutlass.Constexpr):
    # Same release/acquire generation barrier as grid_sync, with exactly the
    # input producer/consumer warps. CTA leader tid0 belongs to the loader warp.
    # The sender warp is absent, so named_barrier_sync uses aligned=False.
    named_barrier_sync(1, threads)
    if cute.arch.thread_idx()[0] == 0:
        inc = Int32(1)
        if cute.arch.block_idx()[0] == 0:
            inc = Int32(GRID_SYNC_TAG) - (Int32(blocks) - 1)
        old = atom_add_release_gpu(scratch.toint().ir_value(), inc)
        done = cutlass.Boolean(False)
        while not done:
            current = ld_acquire_gpu_s32(scratch.toint().ir_value())
            done = ((current ^ old) & GRID_SYNC_TAG) != 0
    named_barrier_sync(1, threads)


@cute.jit
def _retire_local_readers(comm, scratch, blocks: cutlass.Constexpr,
                          reader_threads: cutlass.Constexpr, sender_warp: cutlass.Constexpr,
                          merge_warp: cutlass.Constexpr,
                          lsa_multimem: cutlass.Constexpr):
    tid = cute.arch.thread_idx()[0]
    warp = cute.arch.warp_idx()
    if warp != sender_warp and warp < merge_warp:
        # All hidden/meta readers, ACC completion and full S2G drains join
        # here. Sender and merge use separate GIN/source/output/control storage.
        sync_retire_readers_iket_token = iket.range_start('sync.retire.readers')
        _join_local_readers(scratch, blocks, reader_threads)
        iket.range_end(sync_retire_readers_iket_token)
        if cute.arch.block_idx()[0] == 0 and warp == 0:
            coop = nccl_cute.warp()
            local = nccl_cute.lsa_default(coop, comm, index=0,
                multimem=lsa_multimem, mm_handle=comm.lsa_multimem)
            sync_retire_lsa_iket_token = iket.range_start('sync.retire.lsa')
            local.sync(coop, nccl_cute.MemoryOrder.ACQ_REL)
            iket.range_end(sync_retire_lsa_iket_token)
            local.destroy()
    # Sender's counters, incoming signals/reset and every final shared access
    # still complete before this all-role CTA/grid join permits any CTA exit.
    # It also distributes CTA0's LSA acquire to every participant.
    sync_retire_final_iket_token = iket.range_start('sync.retire.final')
    grid_sync(scratch, Int32(blocks), tid)
    iket.range_end(sync_retire_final_iket_token)


# Explicit START_END tokens pair each region without a warp-level push/pop stack.
# All lanes on the surrounding code path issue markers; no profiling-only lane guard.
# Region markers cover every CTA and warp. CuTe removes them in normal builds;
# `python -m iket.cli.main ... profile` retains and instruments them. Keep the
# regions beside their operations so traces can be read against this source.
FUSED_MERGE_WARPS = 16


class RdmaCombineKernel:
    # Bound in-flight notifications independently of the number of chunks.
    # Records are unique persistent slots; source counters retire their GIN
    # readers before next-invocation reuse.
    READY_STAGES = 16
    MERGE_BATCH = 16
    MIN_STAGES = 1
    MAX_STAGES = 32

    @classmethod
    def _layout_params(cls, H, S, R, L, channels, sms, with_weights, merge_batch, stages):
        D = R // L
        T = (S + channels - 1) // channels
        # Metadata warps write weights directly to the wire. Only hidden
        # rows pass through the two shared output slots.
        record_bytes = (H * 2 + 127) // 128 * 128
        # Keep wide single-stage rows within the shared memory budget.
        ready_stages = 8 if stages == 1 else cls.READY_STAGES
        channels_per_cta = (channels + sms - 1) // sms
        # With at least two channels per CTA and four stages, compact rows
        # fit two independent (Load, 2-warp ACC, S2G) pipelines per CTA.
        lanes = 2 if (512 <= H <= 1024 and channels_per_cta >= 2 and H % 64 == 0) else 1
        # One-shot CTA-local events: full local stores, incoming GIN completion,
        # and (when enabled) all metadata writers. No phase reuse this launch.
        merge_batches = (T + merge_batch - 1) // merge_batch
        merge_events = merge_batches + 1 + int(with_weights)
        count_slots = channels_per_cta * T * D
        # Planning allows at most 32 choices per row, so each count fits in one byte.
        cache_limit = 32768 if H <= 2048 else 8192
        cache_counts = count_slots <= cache_limit
        return (D, T, record_bytes, channels_per_cta, merge_batches,
                merge_events, count_slots, cache_counts, lanes, ready_stages)

    def __init__(self, H, S, K, NvS, R, L, channels, contexts, signal_base, sms, with_weights, stages,
                 lsa_multimem=False, smem_budget=None, *, use_pdl=False):
        self.use_pdl = use_pdl
        assert K <= 32, "RDMA combine requires one lane per choice"
        if stages < self.MIN_STAGES:
            raise ValueError('merge warp leaves no input pipeline stage')
        self.lsa_multimem = lsa_multimem
        shape = (H, S, K, R, L, channels, sms, with_weights)
        if smem_budget is not None:
            _, self.MERGE_BATCH = _combine_geometry(*shape, smem_budget)
        (self.D, self.T, self.record_bytes, self.CHANNELS_PER_CTA,
         self.MERGE_BATCHES, self.MERGE_EVENTS, self.COUNT_SLOTS,
         self.CACHE_COUNTS, raw_lanes, self.READY_STAGES) = self._layout_params(
            H, S, R, L, channels, sms, with_weights, self.MERGE_BATCH, stages)
        self.LANES = raw_lanes if stages >= 2 * raw_lanes else 1
        # Transport allocates four channels per CTA. Dual-lane senders
        # and metadata warps process these channels in complete pairs.
        if self.LANES == 2:
            assert channels % (2 * sms) == 0
        # Dual-lane uses 2 ACC warps per lane (4 warps/lane: Load + 2 ACC + S2G);
        # single-lane keeps 4 ACC warps (6 warps/lane) when H % 128 == 0.
        self.ACC_THREADS = 64 if (self.LANES > 1 or H % 128 != 0) else 128
        self.ACC_WARPS = self.ACC_THREADS // 32
        self.LANE_WARPS = self.ACC_WARPS + 2
        self.SENDER_WARP = self.LANES * self.LANE_WARPS
        # Give random peer weight loads more warps at large S*K. Compact
        # rows can use six metadata warps and still fit in a dual-lane CTA
        # (8 + 1 + 6 + 16 = 31 warps).
        self.META_WARPS = (
            (6 if (sms <= 16 and H <= 1024 and S * K >= 262144) else 4)
            if S * K >= 131072 else 2
        ) if with_weights else 0
        self.META_WARP = self.SENDER_WARP + 1
        self.MERGE_WARP = self.META_WARP + self.META_WARPS
        self.MERGE_WARPS = FUSED_MERGE_WARPS
        self.THREADS = (self.MERGE_WARP + self.MERGE_WARPS) * 32
        self.WARPS = self.THREADS // 32
        self.H, self.S, self.K, self.NvS = H, S, K, NvS
        self.L = L
        self.C, self.contexts, self.sms = channels, contexts, sms
        self.BATCH = 32
        # Batch more small rows per GIN PUT to reduce NIC work requests
        # and S2G drain overhead.
        if H <= 1024:
            self.BATCH = 64
        self.with_weights = with_weights
        self.weight_offset = H * 2
        # All ranks use the same weight mode for a given collective.
        self.wire_bytes = (H * 2 + (K * 4 if with_weights else 0) + 15) // 16 * 16
        self.signal_base = signal_base
        self.reduce_vector = 8 if H % 256 == 0 else 4
        self.acc_vector = 8 if H % (self.ACC_THREADS * 8) == 0 else 4 if H % (self.ACC_THREADS * 4) == 0 else 1
        self.acc_tail_cols = H % self.ACC_THREADS
        self.acc_elems_per_thread = (H + self.ACC_THREADS - 1) // self.ACC_THREADS
        # Split stages evenly across payload lanes when dual-lane is active.
        self.stages_per_lane = stages // self.LANES
        self.total_load_stages = self.stages_per_lane * self.LANES
        self.smem_bytes = self.smem_bytes_for_stages(*shape, stages, merge_batch=self.MERGE_BATCH)
        if self.CACHE_COUNTS and smem_budget is not None and self.smem_bytes > smem_budget:
            # A stage selected without the optional cache reads counts directly
            # from the plan. The launch size and kernel specialization must agree.
            self.CACHE_COUNTS = False
            self.smem_bytes = self.smem_bytes_for_stages(
                *shape, stages, allow_count_cache=False, merge_batch=self.MERGE_BATCH,
            )
        self.MERGE_VECTOR = self.reduce_vector * 4

    @classmethod
    def smem_bytes_for_stages(cls, H, S, K, R, L, channels, sms, with_weights, stages,
                              *, allow_count_cache=True, merge_batch=None):
        # Mirror SmemAllocator order and alignments in kernel().
        (_, _, record_bytes, channels_per_cta, _,
         merge_events, count_slots, cache_counts, raw_lanes, ready_stages) = cls._layout_params(
            H, S, R, L, channels, sms, with_weights, cls.MERGE_BATCH if merge_batch is None else merge_batch, stages)
        lanes = raw_lanes if stages >= 2 * raw_lanes else 1
        stages_per_lane = stages // lanes
        total_stages = stages_per_lane * lanes
        merge_bytes = channels_per_cta * merge_events * 8
        count_bytes = count_slots if cache_counts and allow_count_cache else 0
        offset = total_stages * 16 + lanes * 32                         # load_barriers, out_barriers
        offset = (offset + 127) // 128 * 128 + total_stages * H * 2     # tiles (align 128)
        offset = (offset + 127) // 128 * 128 + lanes * 2 * record_bytes # records (align 128)
        offset += (lanes + int(with_weights)) * ready_stages * 16       # ready and metadata barriers
        offset += count_bytes                                           # input_counts
        offset = (offset + 7) // 8 * 8                                  # merge_events (align 8)
        return offset + merge_bytes

    @cute.jit
    def _issue_load_tile(self, key, lsa_base, hidden_window, tiles, load_barriers, stage):
        full = load_barriers + stage
        cute.arch.mbarrier_arrive_and_expect_tx(full, self.H * 2)
        peer = cutlass.Uint32(key) // self.NvS
        offset = cutlass.Uint32(key) % self.NvS
        source = cute.make_ptr(BFloat16, hidden_window.lsa_pointer(
            Int64(offset) * (self.H * 2), Int32(peer) - lsa_base))
        cp_async_bulk_g2s((tiles.iterator + stage * self.H).toint().ir_value(),
                         source.toint().ir_value(), Int32(self.H * 2).ir_value(),
                         full.toint().ir_value())

    @cute.jit
    def _load_token_prepared(self, routes, domain, lsa_base, hidden_window,
                             tiles, load_barriers, load_state):
        lane = cute.arch.lane_idx()
        key = Int32(0x7fffffff)
        active = Int32(0)
        if lane < self.K:
            value = routes[lane]
            if value >= 0 and cutlass.Uint32(value) // (self.NvS * self.L) == cutlass.Uint32(domain):
                key = value
                active = Int32(1)
        count = cute.arch.warp_redux_sync(active, "add")
        # Preserve the original sorted reduction order, while issuing in the
        # route lanes' original order when batching. Canonical nonnegative rows
        # are unique and strictly less than 0x7fffffff, so inactive lanes get
        # position == count and never match position == begin.
        # Keep the shuffle sort unconditional after warp_redux_sync so PTXAS
        # overlaps REDUX.SUM latency with the independent SHFL.IDX chain.
        position = Int32(0)
        for other in cutlass.range_constexpr(self.K):
            neighbor = cute.arch.shuffle_sync(key, Int32(other))
            if neighbor < key:
                position += 1
        # Consumers release slots in order. Batch four rows on deep rings,
        # two when a full token fits in a shorter ring, and one otherwise
        # so waiting for multiple free slots does not stall a shallow ring.
        # Zero-count records reserve no slots.
        nstages = cutlass.const_expr(self.stages_per_lane)
        group_size = cutlass.const_expr(
            4 if nstages >= 16
            else (min(2, nstages) if nstages >= self.K else 1)
        )
        single_wrap = cutlass.const_expr(group_size > 1 and nstages >= self.K)
        if cutlass.const_expr(single_wrap):
            # Hoist stage/phase calculation out of the issue loop so LLVM also
            # hoists barrier and tile address arithmetic ahead of mbarrier_wait.
            hoisted_stage = load_state.index + position
            hoisted_phase = load_state.phase
            if hoisted_stage >= nstages:
                hoisted_stage -= nstages
                hoisted_phase ^= 1
        else:
            next_index = Int32(load_state.index)
            next_phase = Int32(load_state.phase)
        any_unready = cutlass.Boolean(False)
        for begin in cutlass.range(0, count, group_size, unroll=1):
            load_wait_empty_iket_token = iket.range_start('load.wait_empty')
            if cutlass.const_expr(group_size == 1):
                wait_index = next_index
                wait_phase = next_phase
            else:
                end = min(begin + group_size, count)
                if cutlass.const_expr(single_wrap):
                    wait_index = load_state.index + end - 1
                    wait_phase = load_state.phase
                else:
                    wait_index = next_index + (end - begin) - 1
                    wait_phase = next_phase
                if wait_index >= nstages:
                    wait_index -= nstages
                    wait_phase ^= 1
            cute.arch.mbarrier_wait(load_barriers + nstages + wait_index, wait_phase)
            cute.arch.sync_warp()
            iket.range_end(load_wait_empty_iket_token)
            load_work_iket_token = iket.range_start('load.work')
            if cutlass.const_expr(group_size == 1):
                if position == begin:
                    self._issue_load_tile(key, lsa_base, hidden_window, tiles, load_barriers, next_index)
            else:
                in_batch = (active != 0) and (position >= begin) and (position < end)
                stage = hoisted_stage if cutlass.const_expr(single_wrap) else Int32(0)
                stage_phase = hoisted_phase if cutlass.const_expr(single_wrap) else Int32(0)
                if cutlass.const_expr(not single_wrap):
                    if in_batch:
                        stage = next_index + (position - begin)
                        stage_phase = next_phase
                        if stage >= nstages:
                            stage -= nstages
                            stage_phase ^= 1
                # ACC releases empty slots in FIFO order, so the tail wait
                # implies all earlier slots are ready. Observe each earlier
                # phase before reuse and consume the predicates once per token
                # so ptxas keeps the checks live without a per-slot spin loop.
                if in_batch and position + Int32(1) < end:
                    if not cute.arch.mbarrier_test_wait(
                        load_barriers + nstages + stage, stage_phase
                    ):
                        any_unready = cutlass.Boolean(True)
                if in_batch:
                    self._issue_load_tile(key, lsa_base, hidden_window, tiles, load_barriers, stage)
            cute.arch.sync_warp()
            iket.range_end(load_work_iket_token)
            if cutlass.const_expr(not single_wrap):
                next_index = wait_index + 1
                next_phase = wait_phase
                if next_index == nstages:
                    next_index = Int32(0)
                    next_phase ^= 1
        if cutlass.const_expr(group_size > 1):
            if cute.arch.vote_ballot_sync(any_unready) != cutlass.Uint32(0):
                device_trap()
        if cutlass.const_expr(single_wrap):
            next_index = load_state.index + count
            next_phase = load_state.phase
            if next_index >= nstages:
                next_index -= nstages
                next_phase ^= 1
        return pipeline.PipelineState(nstages, load_state.count + count,
                                      next_index, next_phase)

    @cute.jit
    def _accumulate_token(self, input_count, acc_tid, lane, tiles, records, load_barriers,
                          load_pipe, out_pipe, load_state, out_state):
        accum = cute.make_rmem_tensor(self.acc_elems_per_thread, Float32)
        accum.fill(0)
        # Planning keeps one nonnegative row per destination rank.
        # The loader still sorts these rows; consumers only need
        # their count to follow that same ordered tile stream.
        for _ in cutlass.range(input_count):
            acc_wait_input_iket_token = iket.range_start('acc.wait_input')
            load_pipe.consumer_wait(load_state)
            iket.range_end(acc_wait_input_iket_token)
            acc_work_iket_token = iket.range_start('acc.work')
            for j in cutlass.range_constexpr(self.H // self.ACC_THREADS // self.acc_vector):
                start = load_state.index * self.H + (j * self.ACC_THREADS + acc_tid) * self.acc_vector
                vec = cute.make_tensor(cute.make_ptr(BFloat16, (tiles.iterator + start).toint(),
                    cute.AddressSpace.smem, assumed_align=self.acc_vector * 2),
                    cute.make_layout(self.acc_vector)).load().to(Float32)
                for v in cutlass.range_constexpr(self.acc_vector):
                    accum[j * self.acc_vector + v] += vec[v]
            if cutlass.const_expr(self.acc_tail_cols):
                if acc_tid < self.acc_tail_cols:
                    col = self.H - self.acc_tail_cols + acc_tid
                    value = tiles[load_state.index * self.H + col]
                    accum[self.acc_elems_per_thread - 1] += Float32(value)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(load_barriers + self.stages_per_lane + load_state.index)
            load_state.advance()
            iket.range_end(acc_work_iket_token)
        acc_wait_output_iket_token = iket.range_start('acc.wait_output')
        out_pipe.producer_acquire(out_state)
        iket.range_end(acc_wait_output_iket_token)
        record = cute.make_tensor(records.iterator + out_state.index * (self.record_bytes // 4),
                                  cute.make_layout(self.record_bytes // 4))
        acc_work_2_iket_token = iket.range_start('acc.work')
        output_record = cute.make_ptr(BFloat16, record.iterator.toint(), cute.AddressSpace.smem, assumed_align=16)
        for j in cutlass.range_constexpr(self.H // self.ACC_THREADS // self.acc_vector):
            vec = cute.make_rmem_tensor(self.acc_vector, BFloat16)
            for v in cutlass.range_constexpr(self.acc_vector):
                vec[v] = BFloat16(accum[j * self.acc_vector + v])
            start = (j * self.ACC_THREADS + acc_tid) * self.acc_vector
            if cutlass.const_expr(self.acc_vector == 1):
                output_record[start] = vec[0]
            else:
                cute.make_tensor(cute.make_ptr(BFloat16, (output_record + start).toint(),
                    cute.AddressSpace.smem, assumed_align=self.acc_vector * 2),
                    cute.make_layout(self.acc_vector)).store(vec.load())
        if cutlass.const_expr(self.acc_tail_cols):
            if acc_tid < self.acc_tail_cols:
                col = self.H - self.acc_tail_cols + acc_tid
                output_record[col] = BFloat16(accum[self.acc_elems_per_thread - 1])
        cute.arch.fence_view_async_shared()
        out_pipe.producer_commit(out_state)
        out_state.advance()
        iket.range_end(acc_work_2_iket_token)
        return load_state, out_state

    @cute.jit
    def _channel_gin(self, comm, channel):
        # RdmaCombine never shares GIN contexts with inter_rank_sync (which
        # flushes in a separate launch), so all contexts 0..contexts-1 are usable.
        context = (channel % self.sms) % self.contexts
        return comm.gin(nccl_cute.GinBackendMask.ALL, context)

    @cute.jit
    def _remote_batches(self, domain, channel, peer_step, recv_counts):
        # Sender and metadata producers consume credits in the same order.
        # Empty channels still need a credit for their standalone terminal.
        peer = remote_peer_domain(domain, channel, peer_step, self.D)
        part = peer - Int32(peer > domain)
        count = recv_counts[part * self.C + channel]
        batches = max(Int32(1), (count + self.BATCH - 1) // self.BATCH)
        return part, count, batches

    @cute.jit
    def _put_batch(self, gin, rail_team, coop, send_window, recv_window, send_offset, recv_offset,
                   domain, part, channel, begin, count, finished):
        peer_domain = part + Int32(part >= domain)
        remote_part = domain - Int32(domain > peer_domain)
        source_index = (part * self.C + channel) * self.T + begin
        target_index = (remote_part * self.C + channel) * self.T + begin
        signal = self.signal_base + remote_part * self.C + channel
        # The final nonempty PUT can carry the terminal bit itself. Empty
        # channels still issue a standalone terminal signal.
        increment = Int64(count) + (Int64(finished) << 32)
        if count > 0:
            layout = cute.make_layout(Int64(count) * (self.wire_bytes // 4))
            source = send_window.tensor(Int32, layout, offset=send_offset + Int64(source_index) * self.wire_bytes)
            target = recv_window.tensor(Int32, layout, offset=recv_offset + Int64(target_index) * self.wire_bytes)
            gin.put(rail_team, peer_domain, recv_window, target, send_window, source, coop,
                    is_signal=True, signal_id=signal, signal_op=1, signal_op_arg=increment,
                    is_counter=True, counter_id=channel)
        else:
            gin.signal(rail_team, peer_domain, True, signal, 1, increment, coop)
        return gin

    @cute.jit
    def _send_ready_batch(self, gin, rail_team, coop, send_window, recv_window,
                          send_offset, recv_offset, domain, part, channel, begin, end, count,
                          ready_pipe, ready_state, meta_pipe, meta_state, comp, has_uncounted):
        size = end - begin
        put_wait_payload_iket_token = iket.range_start('put.wait_payload')
        ready_pipe.consumer_wait(ready_state)
        iket.range_end(put_wait_payload_iket_token)
        if cutlass.const_expr(self.with_weights):
            put_wait_meta_iket_token = iket.range_start('put.wait_meta')
            meta_pipe.consumer_wait(meta_state)
            iket.range_end(put_wait_meta_iket_token)
        put_work_iket_token = iket.range_start('put.work')
        gin = self._put_batch(gin, rail_team, coop, send_window, recv_window,
                              send_offset, recv_offset,
                              domain, part, channel, begin, size, end == count)
        if size > 0:
            comp += 1
        else:
            has_uncounted = cutlass.Boolean(True)
        ready_pipe.consumer_release(ready_state)
        if cutlass.const_expr(self.with_weights):
            meta_pipe.consumer_release(meta_state)
        iket.range_end(put_work_iket_token)
        return gin, comp, has_uncounted

    @cute.jit
    def _local_weight(self, meta_window, value, lsa_base):
        """Read this call's weight from the slot holder, including duplicate choices."""
        raw = value if value >= 0 else -value - 1
        rail = raw // self.NvS - lsa_base
        weight = Int32(0)
        if cutlass.Uint32(rail) < self.L:
            source = cute.make_ptr(Int32, meta_window.lsa_pointer(Int64(raw % self.NvS) * 4, rail))
            weight = source[0]
        return weight

    @cute.jit
    def _gather_meta_batch(self, meta_warp, lane, lsa_base, part, channel, begin, size,
                           recv_routes, meta_window, send_window, send_offset, meta_pipe, meta_state):
        meta_wait_empty_iket_token = iket.range_start('meta.wait_empty')
        meta_pipe.producer_acquire(meta_state)
        iket.range_end(meta_wait_empty_iket_token)
        meta_work_iket_token = iket.range_start('meta.work')
        for chunk in cutlass.range(meta_warp, (size * self.K + 31) // 32, self.META_WARPS):
            item = chunk * 32 + lane
            if item < size * self.K:
                slot = (part * self.C + channel) * self.T + begin + item // self.K
                choice = item % self.K
                value = recv_routes[slot * self.K + choice]
                weight = self._local_weight(meta_window, value, lsa_base)
                target = send_window.tensor(Int32, cute.make_layout(self.K),
                    offset=send_offset + Int64(slot) * self.wire_bytes + self.weight_offset)
                target[choice] = weight
        # Every writer publishes its preceding generic store.
        meta_pipe.producer_commit(meta_state)
        iket.range_end(meta_work_iket_token)

    @cute.jit
    def reduce(self, comm, hidden_window, meta_window, send_window, recv_window,
               send_offset: Int64, recv_offset: Int64, dst,
               send_index, recv_routes, recv_counts, combine_counts, sync_bar, output,
               output_weights, counter_targets, stream: cuda.CUstream):
        self.kernel(
            as_comm(comm), as_window(hidden_window), as_window(meta_window),
            as_window(send_window), as_window(recv_window), send_offset, recv_offset, dst,
            cute.make_tensor(recv_routes.iterator, cute.make_layout((self.D - 1) * self.C * self.T * self.K)),
            cute.make_tensor(recv_counts.iterator, cute.make_layout((self.D - 1) * self.C)),
            cute.make_tensor(combine_counts.iterator, cute.make_layout(self.D * self.C * self.T)),
            sync_bar.iterator,
            cute.make_tensor(send_index.iterator, cute.make_layout((self.D - 1) * self.S)),
            cute.make_tensor(output.iterator, cute.make_layout(self.S * self.H)),
            cute.make_tensor(cute.recast_ptr(output_weights.iterator, dtype=Int32), cute.make_layout(self.S * self.K)),
            counter_targets,
        ).launch(grid=(self.sms, 1, 1), block=(self.THREADS, 1, 1),
                 smem=self.smem_bytes, stream=stream, cooperative=True, use_pdl=self.use_pdl)

    @cute.kernel
    def kernel(self, comm, hidden_window, meta_window, send_window, recv_window,
                      send_offset, recv_offset, dst, recv_routes, recv_counts, combine_counts, sync_bar,
                      send_index, output, output_weights, counter_targets):
        combine_iket_token = iket.range_start('combine')
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx = cute.arch.block_idx()[0]
        rank = comm.rank
        domain = rank // self.L
        lsa_base = domain * self.L
        rail_team = comm.team_rail
        coop = nccl_cute.warp()
        allocator = utils.SmemAllocator()
        load_barriers = allocator.allocate_array(Int64, num_elems=2 * self.total_load_stages)
        out_barriers = allocator.allocate_array(Int64, num_elems=4 * self.LANES)
        tiles = allocator.allocate_tensor(BFloat16, cute.make_layout(self.total_load_stages * self.H), byte_alignment=128)
        records = allocator.allocate_tensor(Int32, cute.make_layout(self.LANES * 2 * (self.record_bytes // 4)), byte_alignment=128)
        load_pipes = [
            pipeline.PipelineTmaAsync.create(
                barrier_storage=load_barriers + ln * 2 * self.stages_per_lane,
                num_stages=self.stages_per_lane,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.ACC_WARPS),
                tx_count=self.H * 2, defer_sync=True,
            )
            for ln in range(self.LANES)
        ]
        out_pipes = [
            pipeline.PipelineAsync.create(
                barrier_storage=out_barriers + ln * 4, num_stages=2,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.ACC_THREADS),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32), defer_sync=True,
            )
            for ln in range(self.LANES)
        ]
        meta_pipe = None
        if cutlass.const_expr(self.with_weights):
            meta_barriers = allocator.allocate_array(Int64, num_elems=2 * self.READY_STAGES)
            meta_pipe = pipeline.PipelineAsync.create(
                barrier_storage=meta_barriers, num_stages=self.READY_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.META_WARPS * 32),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32), defer_sync=True)
        ready_barriers = allocator.allocate_array(Int64, num_elems=self.LANES * 2 * self.READY_STAGES)
        ready_pipes = [
            pipeline.PipelineAsync.create(
                barrier_storage=ready_barriers + ln * 2 * self.READY_STAGES,
                num_stages=self.READY_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32), defer_sync=True,
            )
            for ln in range(self.LANES)
        ]
        if cutlass.const_expr(self.CACHE_COUNTS):
            input_counts = allocator.allocate_tensor(Uint8, cute.make_layout(self.COUNT_SLOTS))
        merge_events = allocator.allocate_array(Int64,
            num_elems=self.CHANNELS_PER_CTA * self.MERGE_EVENTS)
        if warp == 0 and lane == 0:
            for channel_group in cutlass.range_constexpr(self.CHANNELS_PER_CTA):
                event = merge_events + channel_group * self.MERGE_EVENTS
                for batch in cutlass.range_constexpr(self.MERGE_BATCHES):
                    cute.arch.mbarrier_init(event + batch, 32)
                cute.arch.mbarrier_init(event + self.MERGE_BATCHES, 32)
                if cutlass.const_expr(self.with_weights):
                    cute.arch.mbarrier_init(event + self.MERGE_BATCHES + 1, self.META_WARPS * 32)
        # All four pipeline initializers use warp0. Publish their mbarrier
        # initialization once; the full CTA/grid join below precedes every
        # first pipeline use and also publishes the immutable count cache.
        cute.arch.mbarrier_init_fence()
        # Wait for CombinePrologueKernel to complete and flush local writes
        # before bridging to the peer alias and entering the LSA rendezvous.
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        cute.arch.fence_proxy("alias")
        sync_entry_iket_token = iket.range_start('sync.entry')
        if bidx == 0 and warp == 0:
            entry_coop = nccl_cute.warp()
            entry_session = nccl_cute.lsa_default(entry_coop, comm, index=0,
                multimem=self.lsa_multimem, mm_handle=comm.lsa_multimem)
            sync_entry_lsa_arrive_iket_token = iket.range_start('sync.entry.lsa_arrive')
            entry_session.arrive(entry_coop, nccl_cute.MemoryOrder.RELEASE)
            iket.range_end(sync_entry_lsa_arrive_iket_token)
            sync_entry_lsa_iket_token = iket.range_start('sync.entry.lsa')
            entry_session.wait(entry_coop, nccl_cute.MemoryOrder.ACQUIRE)
            iket.range_end(sync_entry_lsa_iket_token)
            entry_session.destroy()
        else:
            if cutlass.const_expr(self.CACHE_COUNTS):
                if warp != 0:
                    init_input_counts_iket_token = iket.range_start('init.input_counts')
                    # The plan owns counts computed while dispatch builds its
                    # routes. Copy only this CTA's channel rows into its cache.
                    count_worker = (warp - 1) * 32 + lane
                    count_workers = (self.WARPS - 1) * 32
                    for cache_slot in cutlass.range(count_worker, self.COUNT_SLOTS, count_workers):
                        remote_slots = self.CHANNELS_PER_CTA * self.T * (self.D - 1)
                        channel_group = Int32(0)
                        part = Int32(0)
                        index = Int32(0)
                        if cache_slot < remote_slots:
                            channel_group = cache_slot // ((self.D - 1) * self.T)
                            part = (cache_slot // self.T) % (self.D - 1)
                            index = cache_slot % self.T
                        else:
                            local_slot = cache_slot - remote_slots
                            channel_group = local_slot // self.T
                            part = Int32(self.D - 1)
                            index = local_slot % self.T
                        channel = bidx + channel_group * self.sms
                        count = Int32(0)
                        if channel < self.C:
                            count = Int32(combine_counts[(part * self.C + channel) * self.T + index])
                        input_counts[cache_slot] = Uint8(count)
                    iket.range_end(init_input_counts_iket_token)
        # Join all initialization/count writers and readiness snapshots;
        # distribute the LSA acquire to every payload issuer before first use.
        grid_sync(sync_bar, Int32(self.sms), cute.arch.thread_idx()[0])
        iket.range_end(sync_entry_iket_token)
        if (warp < self.SENDER_WARP and warp % self.LANE_WARPS == 0) or lane == 0:
            cute.arch.fence_proxy("async.global")
        if warp < self.SENDER_WARP:
            for ln in cutlass.range_constexpr(self.LANES):
                w_base = cutlass.const_expr(ln * self.LANE_WARPS)
                ln_load_bar = load_barriers + ln * 2 * self.stages_per_lane
                ln_tiles = cute.make_tensor(
                    tiles.iterator + ln * self.stages_per_lane * self.H,
                    cute.make_layout(self.stages_per_lane * self.H),
                )
                ln_records = cute.make_tensor(
                    records.iterator + ln * 2 * (self.record_bytes // 4),
                    cute.make_layout(2 * (self.record_bytes // 4)),
                )
                ch_start = bidx + Int32(ln * self.sms)
                ch_stride = cutlass.const_expr(self.LANES * self.sms)
                if warp == w_base:
                    load_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.stages_per_lane)
                    # Submit every remote channel before local work, leaving the
                    # complete local phase available to overlap asynchronous GIN sends.
                    for phase_index in cutlass.range(2, unroll=1):
                        for channel in cutlass.range(ch_start, self.C, ch_stride):
                            if phase_index == 0:
                                phase_remote_iket_token = iket.range_start('phase.remote')
                                # All payload and metadata pipeline roles use this
                                # same source-relative order, avoiding destination incast.
                                for peer_step in cutlass.range(self.D - 1):
                                    peer_domain = remote_peer_domain(domain, channel, peer_step, self.D)
                                    part = peer_domain - Int32(peer_domain > domain)
                                    count = recv_counts[part * self.C + channel]
                                    for index in cutlass.range(count):
                                        slot = (part * self.C + channel) * self.T + index
                                        routes = cute.make_tensor(recv_routes.iterator + slot * self.K, cute.make_layout(self.K))
                                        load_state = self._load_token_prepared(
                                            routes, domain, lsa_base, hidden_window,
                                            ln_tiles, ln_load_bar, load_state)
                                iket.range_end(phase_remote_iket_token)
                            else:
                                phase_local_iket_token = iket.range_start('phase.local')
                                local_channel = channel
                                for local_index in cutlass.range(self.T, unroll=1):
                                    token = local_channel + local_index * self.C
                                    if token < self.S:
                                        routes = cute.make_tensor(dst.iterator + token * self.K, cute.make_layout(self.K))
                                        load_state = self._load_token_prepared(
                                            routes, domain, lsa_base, hidden_window,
                                            ln_tiles, ln_load_bar, load_state)
                                iket.range_end(phase_local_iket_token)
                elif warp > w_base and warp <= w_base + self.ACC_WARPS:
                    acc_tid = (warp - Int32(w_base + 1)) * Int32(32) + lane
                    # A partial round uses scalar accesses. Only lanes that own a tail
                    # column load and store it. All ACC lanes still advance the pipelines.
                    load_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.stages_per_lane)
                    out_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
                    # Submit every remote channel before local work, leaving the
                    # complete local phase available to overlap asynchronous GIN sends.
                    for phase_index in cutlass.range(2, unroll=1):
                        for channel in cutlass.range(ch_start, self.C, ch_stride):
                            if phase_index == 0:
                                phase_remote_2_iket_token = iket.range_start('phase.remote')
                                for peer_step in cutlass.range(self.D - 1):
                                    peer_domain = remote_peer_domain(domain, channel, peer_step, self.D)
                                    part = peer_domain - Int32(peer_domain > domain)
                                    count = recv_counts[part * self.C + channel]
                                    for index in cutlass.range(count):
                                        if cutlass.const_expr(self.CACHE_COUNTS):
                                            input_count = Int32(input_counts[((channel // self.sms) * (self.D - 1) + part) * self.T + index])
                                        else:
                                            input_count = Int32(combine_counts[(part * self.C + channel) * self.T + index])
                                        load_state, out_state = self._accumulate_token(
                                            input_count, acc_tid, lane, ln_tiles, ln_records, ln_load_bar,
                                            load_pipes[ln], out_pipes[ln], load_state, out_state)
                                iket.range_end(phase_remote_2_iket_token)
                            else:
                                phase_local_2_iket_token = iket.range_start('phase.local')
                                local_channel = channel
                                for local_index in cutlass.range(self.T, unroll=1):
                                    token = local_channel + local_index * self.C
                                    if token < self.S:
                                        if cutlass.const_expr(self.CACHE_COUNTS):
                                            input_count = Int32(input_counts[(self.D - 1) * self.CHANNELS_PER_CTA * self.T + (local_channel // self.sms) * self.T + local_index])
                                        else:
                                            input_count = Int32(combine_counts[((self.D - 1) * self.C + local_channel) * self.T + local_index])
                                        load_state, out_state = self._accumulate_token(
                                            input_count, acc_tid, lane, ln_tiles, ln_records, ln_load_bar,
                                            load_pipes[ln], out_pipes[ln], load_state, out_state)
                                iket.range_end(phase_local_2_iket_token)
                elif warp == w_base + self.ACC_WARPS + 1:
                    out_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    release_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                    pending = Int32(0)
                    ready_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.READY_STAGES)
                    # Submit every remote channel before local work, leaving the
                    # complete local phase available to overlap asynchronous GIN sends.
                    for phase_index in cutlass.range(2, unroll=1):
                        for channel in cutlass.range(ch_start, self.C, ch_stride):
                            if phase_index == 0:
                                phase_remote_3_iket_token = iket.range_start('phase.remote')
                                for peer_step in cutlass.range(self.D - 1):
                                    peer_domain = remote_peer_domain(domain, channel, peer_step, self.D)
                                    part = peer_domain - Int32(peer_domain > domain)
                                    count = recv_counts[part * self.C + channel]
                                    for index in cutlass.range(count):
                                        slot = (part * self.C + channel) * self.T + index
                                        store_wait_input_iket_token = iket.range_start('store.wait_input')
                                        out_pipes[ln].consumer_wait(out_state)
                                        iket.range_end(store_wait_input_iket_token)
                                        record = cute.make_tensor(ln_records.iterator + out_state.index * (self.record_bytes // 4),
                                                                  cute.make_layout(self.record_bytes // 4))
                                        target = send_window.tensor(Int32, cute.make_layout(self.wire_bytes // 4),
                                                                    offset=send_offset + Int64(slot) * self.wire_bytes)
                                        store_work_iket_token = iket.range_start('store.work')
                                        if lane == 0:
                                            _store_record(record.iterator, target.iterator, self.H * 2)
                                            cute.arch.cp_async_bulk_commit_group()
                                        if cutlass.const_expr(self.with_weights and self.K % 4 != 0):
                                            if lane < 4 - self.K % 4:
                                                target[self.H // 2 + self.K + lane] = Int32(0)
                                        out_state.advance()
                                        pending += 1
                                        iket.range_end(store_work_iket_token)
                                        batch_end = ((index + 1) % self.BATCH == 0) or (index + 1 == count)
                                        if batch_end:
                                            # Release out_pipe as soon as SMEM source reads complete,
                                            # then drain destination writes before publishing to GIN.
                                            store_work_2_iket_token = iket.range_start('store.work')
                                            if lane == 0:
                                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                            cute.arch.sync_warp()
                                            while pending > 0:
                                                out_pipes[ln].consumer_release(release_state)
                                                release_state.advance()
                                                pending -= 1
                                            if lane == 0:
                                                cute.arch.cp_async_bulk_wait_group(0, read=False)
                                            cute.arch.sync_warp()
                                            iket.range_end(store_work_2_iket_token)
                                            store_wait_ready_iket_token = iket.range_start('store.wait_ready')
                                            ready_pipes[ln].producer_acquire(ready_state)
                                            iket.range_end(store_wait_ready_iket_token)
                                            ready_pipes[ln].producer_commit(ready_state)
                                            ready_state.advance()
                                        elif pending == 2:
                                            # Within a batch, recycle the older shared record once its
                                            # TMA source read finishes; batch_end drains destinations.
                                            store_work_2_iket_token = iket.range_start('store.work')
                                            if lane == 0:
                                                cute.arch.cp_async_bulk_wait_group(1, read=True)
                                            cute.arch.sync_warp()
                                            out_pipes[ln].consumer_release(release_state)
                                            release_state.advance()
                                            pending -= 1
                                            iket.range_end(store_work_2_iket_token)
                                    if count == 0:
                                        store_wait_ready_3_iket_token = iket.range_start('store.wait_ready')
                                        ready_pipes[ln].producer_acquire(ready_state)
                                        iket.range_end(store_wait_ready_3_iket_token)
                                        ready_pipes[ln].producer_commit(ready_state)
                                        ready_state.advance()
                                iket.range_end(phase_remote_3_iket_token)
                            else:
                                phase_local_3_iket_token = iket.range_start('phase.local')
                                local_channel = channel
                                for local_index in cutlass.range(self.T, unroll=1):
                                    token = local_channel + local_index * self.C
                                    if token < self.S:
                                        store_wait_input_2_iket_token = iket.range_start('store.wait_input')
                                        out_pipes[ln].consumer_wait(out_state)
                                        iket.range_end(store_wait_input_2_iket_token)
                                        record = cute.make_tensor(ln_records.iterator + out_state.index * (self.record_bytes // 4),
                                                                  cute.make_layout(self.record_bytes // 4))
                                        store_work_5_iket_token = iket.range_start('store.work')
                                        if lane == 0:
                                            _store_record(record.iterator, output.iterator + Int64(token) * self.H, self.H * 2)
                                            cute.arch.cp_async_bulk_commit_group()
                                        out_state.advance()
                                        pending += 1
                                        iket.range_end(store_work_5_iket_token)
                                    batch_end = ((local_index + 1) % self.MERGE_BATCH == 0) or (local_index + 1 == self.T)
                                    if batch_end:
                                        # Release out_pipe as soon as SMEM source reads complete,
                                        # then drain destination writes for this MERGE_BATCH before
                                        # releasing the merge warps to read output[].
                                        if pending > 0:
                                            store_work_6_iket_token = iket.range_start('store.work')
                                            if lane == 0:
                                                cute.arch.cp_async_bulk_wait_group(0, read=True)
                                            cute.arch.sync_warp()
                                            while pending > 0:
                                                out_pipes[ln].consumer_release(release_state)
                                                release_state.advance()
                                                pending -= 1
                                            if lane == 0:
                                                cute.arch.cp_async_bulk_wait_group(0, read=False)
                                            cute.arch.sync_warp()
                                            iket.range_end(store_work_6_iket_token)
                                        cute.arch.mbarrier_arrive(merge_events +
                                            (channel // self.sms) * self.MERGE_EVENTS + local_index // self.MERGE_BATCH)
                                    elif pending == 2:
                                        store_work_6_iket_token = iket.range_start('store.work')
                                        if lane == 0:
                                            cute.arch.cp_async_bulk_wait_group(1, read=True)
                                        cute.arch.sync_warp()
                                        out_pipes[ln].consumer_release(release_state)
                                        release_state.advance()
                                        pending -= 1
                                        iket.range_end(store_work_6_iket_token)
                                iket.range_end(phase_local_3_iket_token)
                    store_work_7_iket_token = iket.range_start('store.work')
                    if lane == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=False)
                    cute.arch.sync_warp()
                    while pending > 0:
                        out_pipes[ln].consumer_release(release_state)
                        release_state.advance()
                        pending -= 1
                    iket.range_end(store_work_7_iket_token)
        elif warp == self.SENDER_WARP:
            # Keep per-lane PipelineState in scalar locals (not a Python list)
            # so CuTe DSL's AST region analyzer tracks .advance() as loop-carried.
            ready_state_0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.READY_STAGES)
            if cutlass.const_expr(self.LANES == 2):
                ready_state_1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.READY_STAGES)
            meta_state = None
            if cutlass.const_expr(self.with_weights):
                meta_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.READY_STAGES)
            # Every channel owned by CTA bidx maps to the same GIN context (bidx % contexts).
            gin = self._channel_gin(comm, bidx)
            completion = Int64(0)
            has_uncounted = cutlass.Boolean(False)
            phase_remote_4_iket_token = iket.range_start('phase.remote')
            if cutlass.const_expr(self.LANES == 1):
                for channel in cutlass.range(bidx, self.C, self.sms):
                    completion = gin.read_counter(counter=channel, ord=nccl_cute.MemoryOrder.ACQUIRE)
                    for peer_step in cutlass.range(self.D - 1):
                        part, count, batches = self._remote_batches(domain, channel, peer_step, recv_counts)
                        for batch in cutlass.range(batches):
                            begin = batch * self.BATCH
                            end = min(count, (batch + 1) * self.BATCH)
                            gin, completion, has_uncounted = self._send_ready_batch(
                                gin, rail_team, coop, send_window, recv_window,
                                send_offset, recv_offset, domain, part, channel, begin, end, count,
                                ready_pipes[0], ready_state_0, meta_pipe, meta_state, completion, has_uncounted)
                            ready_state_0.advance()
                            if cutlass.const_expr(self.with_weights):
                                meta_state.advance()
                    if lane == 0:
                        counter_targets[channel] = completion
            else:
                # Interleave ch0 (lane 0) and ch1 (lane 1) batch-by-batch per
                # peer_step so neither lane ever stalls behind READY_STAGES.
                for g in cutlass.range(0, self.CHANNELS_PER_CTA, 2):
                    ch0 = bidx + g * self.sms
                    ch1 = bidx + (g + 1) * self.sms
                    comp0 = gin.read_counter(counter=ch0, ord=nccl_cute.MemoryOrder.ACQUIRE)
                    comp1 = gin.read_counter(counter=ch1, ord=nccl_cute.MemoryOrder.ACQUIRE)
                    for peer_step in cutlass.range(self.D - 1):
                        part0, count0, batches0 = self._remote_batches(domain, ch0, peer_step, recv_counts)
                        part1, count1, batches1 = self._remote_batches(domain, ch1, peer_step, recv_counts)
                        max_batches = max(batches0, batches1)
                        for batch in cutlass.range(max_batches):
                            if batch < batches0:
                                begin0 = batch * self.BATCH
                                end0 = min(count0, (batch + 1) * self.BATCH)
                                gin, comp0, has_uncounted = self._send_ready_batch(
                                    gin, rail_team, coop, send_window, recv_window,
                                    send_offset, recv_offset, domain, part0, ch0, begin0, end0, count0,
                                    ready_pipes[0], ready_state_0, meta_pipe, meta_state, comp0, has_uncounted)
                                ready_state_0.advance()
                                if cutlass.const_expr(self.with_weights):
                                    meta_state.advance()
                            if batch < batches1:
                                begin1 = batch * self.BATCH
                                end1 = min(count1, (batch + 1) * self.BATCH)
                                gin, comp1, has_uncounted = self._send_ready_batch(
                                    gin, rail_team, coop, send_window, recv_window,
                                    send_offset, recv_offset, domain, part1, ch1, begin1, end1, count1,
                                    ready_pipes[1], ready_state_1, meta_pipe, meta_state, comp1, has_uncounted)
                                ready_state_1.advance()
                                if cutlass.const_expr(self.with_weights):
                                    meta_state.advance()
                    if lane == 0:
                        counter_targets[ch0] = comp0
                        counter_targets[ch1] = comp1
            iket.range_end(phase_remote_4_iket_token)
            # The same sender warp consumes its target stores. This join
            # publishes lane 0's global stores before all lanes load the target.
            cute.arch.sync_warp()
            # Explicit tokens keep GIN wait regions paired on the sender path.
            for channel in cutlass.range(bidx, self.C, self.sms):
                for part in cutlass.range(self.D - 1):
                    put_wait_signal_iket_token = iket.range_start('put.wait_signal')
                    gin.wait_signal(coop, signal=self.signal_base + part * self.C + channel,
                                    least=Int64(1) << 32, ord=nccl_cute.MemoryOrder.ACQUIRE)
                    iket.range_end(put_wait_signal_iket_token)
                if lane == 0:
                    for part in cutlass.range(self.D - 1):
                        gin.reset_signal(signal=self.signal_base + part * self.C + channel)
                # Publish receive completion to the merge warp independently
                # of this GPU's outbound source-counter drain.
                cute.arch.sync_warp()
                cute.arch.mbarrier_arrive(merge_events +
                    (channel // self.sms) * self.MERGE_EVENTS + self.MERGE_BATCHES)
            for channel in cutlass.range(bidx, self.C, self.sms):
                put_wait_counter_iket_token = iket.range_start('put.wait_counter')
                gin.wait_counter(coop, counter=channel, least=counter_targets[channel],
                                 ord=nccl_cute.MemoryOrder.ACQUIRE)
                iket.range_end(put_wait_counter_iket_token)
            if has_uncounted:
                # Empty channels emit uncounted gin.signal WQEs not tracked by wait_counter.
                gin.flush(coop, nccl_cute.MemoryOrder.ACQUIRE)
        elif warp >= self.META_WARP and warp < self.MERGE_WARP:
            if cutlass.const_expr(self.with_weights):
                meta_warp = warp - self.META_WARP
                meta_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.READY_STAGES)
                phase_remote_5_iket_token = iket.range_start('phase.remote')
                if cutlass.const_expr(self.LANES == 1):
                    for channel in cutlass.range(bidx, self.C, self.sms):
                        for peer_step in cutlass.range(self.D - 1):
                            part, count, batches = self._remote_batches(domain, channel, peer_step, recv_counts)
                            for batch in cutlass.range(batches):
                                begin = batch * self.BATCH
                                size = min(count, (batch + 1) * self.BATCH) - begin
                                self._gather_meta_batch(
                                    meta_warp, lane, lsa_base, part, channel, begin, size,
                                    recv_routes, meta_window, send_window, send_offset, meta_pipe, meta_state)
                                meta_state.advance()
                else:
                    # Match SENDER_WARP's lockstep (ch0, ch1) batch order.
                    for g in cutlass.range(0, self.CHANNELS_PER_CTA, 2):
                        ch0 = bidx + g * self.sms
                        ch1 = bidx + (g + 1) * self.sms
                        for peer_step in cutlass.range(self.D - 1):
                            part0, count0, batches0 = self._remote_batches(domain, ch0, peer_step, recv_counts)
                            part1, count1, batches1 = self._remote_batches(domain, ch1, peer_step, recv_counts)
                            max_batches = max(batches0, batches1)
                            for batch in cutlass.range(max_batches):
                                if batch < batches0:
                                    begin0 = batch * self.BATCH
                                    size0 = min(count0, (batch + 1) * self.BATCH) - begin0
                                    self._gather_meta_batch(
                                        meta_warp, lane, lsa_base, part0, ch0, begin0, size0,
                                        recv_routes, meta_window, send_window, send_offset, meta_pipe, meta_state)
                                    meta_state.advance()
                                if batch < batches1:
                                    begin1 = batch * self.BATCH
                                    size1 = min(count1, (batch + 1) * self.BATCH) - begin1
                                    self._gather_meta_batch(
                                        meta_warp, lane, lsa_base, part1, ch1, begin1, size1,
                                        recv_routes, meta_window, send_window, send_offset, meta_pipe, meta_state)
                                    meta_state.advance()
                iket.range_end(phase_remote_5_iket_token)
                # Match local payload channel ownership. All metadata warps
                # publish their disjoint writes before this channel is merged.
                phase_local_4_iket_token = iket.range_start('phase.local')
                for channel in cutlass.range(bidx, self.C, self.sms):
                    for chunk in cutlass.range(meta_warp, (self.T * self.K + 31) // 32, self.META_WARPS):
                        item = chunk * 32 + lane
                        token = channel + (item // self.K) * self.C
                        if item < self.T * self.K and token < self.S:
                            choice = item % self.K
                            value = dst[token * self.K + choice]
                            output_weights[token * self.K + choice] = self._local_weight(meta_window, value, lsa_base)
                    cute.arch.mbarrier_arrive(merge_events +
                        (channel // self.sms) * self.MERGE_EVENTS + self.MERGE_BATCHES + 1)
                iket.range_end(phase_local_4_iket_token)
        elif warp >= self.MERGE_WARP:
            merge_warp = warp - self.MERGE_WARP
            merge_channels_iket_token = iket.range_start('merge.channels')
            remote_base = recv_window.tensor(BFloat16, cute.make_layout(1), offset=recv_offset).iterator
            for channel in cutlass.range(bidx, self.C, self.sms):
                event = merge_events + (channel // self.sms) * self.MERGE_EVENTS
                merge_wait_remote_iket_token = iket.range_start('merge.wait_remote')
                cute.arch.mbarrier_wait(event + self.MERGE_BATCHES, 0)
                iket.range_end(merge_wait_remote_iket_token)
                if cutlass.const_expr(self.with_weights):
                    merge_wait_weights_iket_token = iket.range_start('merge.wait_weights')
                    cute.arch.mbarrier_wait(event + self.MERGE_BATCHES + 1, 0)
                    iket.range_end(merge_wait_weights_iket_token)
                merge_work_iket_token = iket.range_start('merge.work')
                for batch in cutlass.range(self.MERGE_BATCHES):
                    merge_wait_local_iket_token = iket.range_start('merge.wait_local')
                    cute.arch.mbarrier_wait(event + batch, 0)
                    iket.range_end(merge_wait_local_iket_token)
                    for position in cutlass.range(batch * self.MERGE_BATCH + merge_warp,
                                                  min((batch + 1) * self.MERGE_BATCH, self.T), self.MERGE_WARPS):
                        token = channel + position * self.C
                        if token < self.S:
                            indices = cute.make_rmem_tensor(self.D - 1, Int32)
                            for part in cutlass.range_constexpr(self.D - 1):
                                indices[part] = Int32(send_index[part * self.S + token])
                            # Four vectors per lane expose independent loads while
                            # bounding the FP32 accumulator to 32 scalars (32 for H%256==0, 16 otherwise).
                            for tile in cutlass.range((self.H + 32 * self.MERGE_VECTOR - 1) // (32 * self.MERGE_VECTOR), unroll=1):
                                accum = cute.make_rmem_tensor(self.MERGE_VECTOR, Float32)
                                accum.fill(0)
                                for part_domain in cutlass.range(self.D):
                                    if part_domain == domain:
                                        row = output.iterator + Int64(token) * self.H
                                        for chunk in cutlass.range_constexpr(4):
                                            start = (tile * 4 * 32 + chunk * 32 + lane) * self.reduce_vector
                                            if start < self.H:
                                                source = row + start
                                                vec = cute.make_tensor(cute.make_ptr(BFloat16, source.toint(),
                                                    cute.AddressSpace.gmem, assumed_align=self.reduce_vector * 2),
                                                    cute.make_layout(self.reduce_vector)).load().to(Float32)
                                                for v in cutlass.range_constexpr(self.reduce_vector):
                                                    accum[chunk * self.reduce_vector + v] += vec[v]
                                    else:
                                        part = part_domain - Int32(part_domain > domain)
                                        index = indices[part]
                                        if index >= 0:
                                            row = remote_base + Int64((part * self.C + channel) * self.T + index) * (self.wire_bytes // 2)
                                            for chunk in cutlass.range_constexpr(4):
                                                start = (tile * 4 * 32 + chunk * 32 + lane) * self.reduce_vector
                                                if start < self.H:
                                                    source = row + start
                                                    vec = cute.make_tensor(cute.make_ptr(BFloat16, source.toint(),
                                                        cute.AddressSpace.gmem, assumed_align=self.reduce_vector * 2),
                                                        cute.make_layout(self.reduce_vector)).load().to(Float32)
                                                    for v in cutlass.range_constexpr(self.reduce_vector):
                                                        accum[chunk * self.reduce_vector + v] += vec[v]
                                for chunk in cutlass.range_constexpr(4):
                                    start = (tile * 4 * 32 + chunk * 32 + lane) * self.reduce_vector
                                    if start < self.H:
                                        result = cute.make_rmem_tensor(self.reduce_vector, BFloat16)
                                        for v in cutlass.range_constexpr(self.reduce_vector):
                                            result[v] = BFloat16(accum[chunk * self.reduce_vector + v])
                                        target = output.iterator + Int64(token) * self.H + start
                                        cute.make_tensor(cute.make_ptr(BFloat16, target.toint(),
                                            cute.AddressSpace.gmem, assumed_align=self.reduce_vector * 2),
                                            cute.make_layout(self.reduce_vector)).store(result.load())
                            if cutlass.const_expr(self.with_weights):
                                if lane < self.K:
                                    value = dst[token * self.K + lane]
                                    raw = value if value >= 0 else -value - 1
                                    destination = raw // self.NvS // self.L
                                    if destination != domain:
                                        part = destination - Int32(destination > domain)
                                        index = indices[part]
                                        remote_weight = recv_window.tensor(Int32, cute.make_layout(self.K),
                                            offset=recv_offset + Int64((part * self.C + channel) * self.T + index) * self.wire_bytes + self.weight_offset)
                                        output_weights[token * self.K + lane] = remote_weight[lane]
                            cute.arch.sync_warp()
                iket.range_end(merge_work_iket_token)
            iket.range_end(merge_channels_iket_token)
        # Retire LSA readers while GIN drains; all roles still join before
        # any CTA exits and retires its shared payload/control arena.
        # START_END keeps the outer lifetime paired across nested GIN/LSA calls.
        sync_retire_iket_token = iket.range_start('sync.retire')
        _retire_local_readers(comm, sync_bar, self.sms, (self.MERGE_WARP - 1) * 32, self.SENDER_WARP, self.MERGE_WARP,
                             self.lsa_multimem)
        iket.range_end(sync_retire_iket_token)
        iket.range_end(combine_iket_token)


@functools.lru_cache(maxsize=None)
def _compiled_combine(H, S, K, NvS, R, L, channels, contexts, signal_base, sms, with_weights, local_stages,
                      lsa_multimem=False, smem_budget=None):
    producer = RdmaCombineKernel(H, S, K, NvS, R, L, channels, contexts, signal_base, sms,
                                 with_weights, local_stages, lsa_multimem, smem_budget,
                                 use_pdl=is_pdl_supported())
    dst = fake_tensor(Int32, (S * K,), assumed_align=4)
    communication = compile_kernel(
        producer.reduce, fake_comm(), *(Int64(0),) * 6, dst,
        *channel_table_signature(producer.D, channels, S, K), fake_tensor(Int32, (1,), assumed_align=4),
        fake_tensor(BFloat16, (S, H)),
        fake_tensor(Float32, (S, K), assumed_align=4) if with_weights else dst,
        fake_tensor(Int64, (channels,), assumed_align=8),
    )
    check_dynamic_smem(communication, producer.smem_bytes, "RDMA combine")
    return communication


@functools.lru_cache(maxsize=None)
def _combine_geometry(H, S, K, R, L, channels, sms, with_weights, smem_budget):
    """Keep the tuned merge cadence whenever one uncached stage fits."""
    kernel = RdmaCombineKernel
    merge_batch = kernel.MERGE_BATCH
    rows = (S + channels - 1) // channels
    while True:
        for allow_count_cache in (True, False):
            for stages in range(kernel.MAX_STAGES, kernel.MIN_STAGES - 1, -1):
                if kernel.smem_bytes_for_stages(
                    H, S, K, R, L, channels, sms, with_weights, stages,
                    allow_count_cache=allow_count_cache, merge_batch=merge_batch,
                ) <= smem_budget:
                    return stages, merge_batch
        # Only coarsen the local completion events. The GIN packet size and
        # the separate incoming/metadata barriers are independent of this batch.
        if merge_batch >= rows:
            break
        merge_batch *= 2
    raise ValueError('RDMA combine local pipeline exceeds shared memory budget')


def _combine_stages(H, S, K, R, L, channels, sms, with_weights, capacity):
    return _combine_geometry(H, S, K, R, L, channels, sms, with_weights, capacity - 1024)[0]


class RdmaCombine:
    def __init__(self, ctx, dispatcher):
        assert ctx['H'] % 8 == 0, "RDMA combine requires H to be a multiple of 8 for 16-byte bulk copies"
        self.ctx = ctx
        self.transport = ctx['rdma']
        self.lsa_multimem = self.transport.lsa_multimem_enabled
        self.channels = dispatcher.channels
        self.tokens_per_channel = dispatcher.tokens_per_channel
        self.sms = ctx['num_sms']
        # One GIN issuer per CTA uses the same per-CTA budget as prefetch.
        self.num_contexts = self.transport._prefetch_contexts
        self._capacity = torch.cuda.get_device_properties(ctx['device']).shared_memory_per_block_optin
        # Dispatch-only buffers need not fit a combine kernel. Select the
        # tuned layout for the requested mode when first compiling it.
        self.local_stages = None
        # Dispatch also carries K route indices, so its window pair fits both
        # record layouts. The API rendezvous retires the preceding use.
        self.send = dispatcher.send
        self.recv = dispatcher.recv
        # Per-Buffer GIN source completion target for each sending channel.
        self.counter_targets = torch.zeros(self.channels, dtype=torch.int64,
                                           device=ctx['hidden_buf_local'].device)

    def _stages_for(self, with_weights):
        if self.local_stages is not None:
            return self.local_stages
        ctx = self.ctx
        return _combine_stages(
            ctx['H'], ctx['S'], ctx['K'], ctx['R'], self.transport.lsa_size,
            self.channels, self.sms, with_weights, self._capacity,
        )

    def launch(self, plan, output, output_weights, *, hidden_in=None, weights_in=None):
        ctx = self.ctx
        assert plan.rdma is not None and plan.rdma.channels == self.channels
        assert plan.rdma.ranks_per_domain == self.transport.lsa_size
        assert plan.R == ctx['R'] and plan.N == ctx['N'] and plan.K == ctx['K'] and plan.NvS == ctx['NvS']
        assert output.dtype == torch.bfloat16 and output.is_contiguous()
        assert tuple(output.shape) == (ctx['S'], ctx['H']) and output.device == ctx['hidden_buf_local'].device
        if output_weights is not None:
            assert output_weights.dtype == torch.float32 and output_weights.is_contiguous()
            assert tuple(output_weights.shape) == (ctx['S'], ctx['K']) and output_weights.device == output.device
        # Validate and compile for the requested weight mode before the
        # prologue can mutate the local NVL shard.
        communication = self.compiled_kernels(output_weights is not None)
        if hidden_in is None and weights_in is None:
            launch_combine_prologue(ctx, plan)
        else:
            launch_combine_prologue(ctx, plan, hidden_in=hidden_in, weights_in=weights_in)
        self._launch_compiled(communication, plan, output, output_weights)

    def compiled_kernels(self, with_weights):
        ctx = self.ctx
        return _compiled_combine(
            ctx['H'], ctx['S'], ctx['K'], ctx['NvS'], ctx['R'], self.transport.lsa_size,
            self.channels, self.num_contexts, self.transport._combine_signal_base, self.sms,
            with_weights, self._stages_for(with_weights), self.lsa_multimem, self._capacity - 1024,
        )

    def _launch_compiled(self, communication, plan, output, output_weights):
        ctx = self.ctx
        dst = plan.dst.flatten()
        communication(
            ctx['comm_arg'], ctx['comm_windows']['hidden'].window_handle,
            ctx['comm_windows']['meta'].window_handle, self.send.window_handle, self.recv.window_handle,
            int(self.send.offset), int(self.recv.offset),
            dst, *plan.rdma.tensors(), ctx['grid_sync_bar'], output,
            output_weights if output_weights is not None else dst, self.counter_targets,
        )

    def launch_core(self, plan, output, output_weights=None):
        """Launch after inter-rank synchronization and local input staging."""
        self._launch_compiled(self.compiled_kernels(output_weights is not None), plan, output, output_weights)
