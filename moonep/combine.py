"""
MoonEP Combine — CuTe DSL implementation.

3-stage warp-specialized G2S / fp32 ACC / S2G with cp.async.bulk per-row TMA,
expressed entirely in the CUTLASS Python DSL. Hidden size H is a JIT constexpr;
the load-pipeline depth (kStagesL) is computed automatically inside the
host-side jit function from H plus the device's per-block opt-in dynamic smem
cap, so callers do not need to dispatch on stage count manually.
``launch_combine`` pulls back only the deduped payload rows (``dst >= 0``);
duplicate entries are pre-reduced into their primary slot by the combine
prologue on the destination rank (``moonep/combine_prologue.py``).
The dedup path runs a cross-rank publish barrier at combine entry before
reading peer ranks' staged NVL rows.
"""

import functools

import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
import nccl.core.device.cute as nccl_cute

from ._launch import compile_kernel, fake_tensor, is_pdl_supported
from .nccl_ffi import as_comm, as_window, check_dynamic_smem, fake_comm
from moonep._common import (
    atom_add_relaxed_gpu_s32,
    cp_async_bulk_g2s as _cp_async_bulk_g2s,
    cp_async_bulk_s2g as _cp_async_bulk_s2g,
    grid_sync,
    griddepcontrol_wait,
    named_barrier_sync,
)


# ============================================================================
# Combine kernel
# ============================================================================

class CombineKernel:
    """3-stage warp-specialized combine.

    Layout:
      - 1, 2, or 4 independent lanes per CTA, each with 1 G2S producer, 2 or 4
        fp32 ACC consumers (4 warps for 1-2 lanes; 2 warps for 4 lanes on
        small H), and 1 S2G consumer, plus optional shared weight gather warps.
      - Each lane's G2S warp dynamically steals token chunks from a persistent
        work counter and forwards chunk base offsets to its ACC warps and
        S2G warp through a per-lane SMEM chunk ring (CHUNK_STAGES entries).
      - Load pipeline (PipelineTmaAsync, stages_l stages per lane) hands one bf16
        row at a time to the lane's ACC warps. stages_l is auto-picked at JIT time.
      - Output pipeline (PipelineAsync, 1 or 2 stages per lane) hands the bf16
        output row to the lane's S2G warp, which TMA-stores it back to gmem.
      - Each lane's ACC warps synchronize on named barrier ``8 + lane``.

    Dedup contract: non-negative ``dst`` entries pull one NVL row and
    accumulate it. Negative entries encode the same raw destination as
    ``-raw_dst - 1`` for duplicate top-k entries: their contribution was
    pre-reduced into the primary slot by the combine prologue on the
    destination rank, so the hidden path skips them entirely; the weight
    gather decodes the raw slot and reads it as usual (route weights are
    per-topk values, never deduplicated). The cross-rank publish barrier runs
    at combine entry before remote rows are consumed.
    """

    STAGES_O = 2
    CHUNK_STAGES = 4
    MIN_STAGES = 2
    MAX_STAGES = 16

    def __init__(
        self,
        H: int,
        R: int,
        S: int,
        K: int,
        NvS: int,
        num_sms: int,
        with_weights: bool,
        smem_budget: int,
        multicast: bool = False,
        use_pdl: bool = False,
        valid_prefix: bool = False,
    ):
        self.use_pdl = use_pdl
        self.valid_prefix = valid_prefix
        self.H = H
        self.R = R
        self.S = S
        self.K = K
        self.NvS = NvS
        self.num_sms = num_sms
        self.with_weights = with_weights
        self.multicast = multicast
        # Pack up to 4 independent G2S/ACC/S2G lanes per CTA on compact hidden
        # sizes (512 <= H <= 2048) whenever 4 lanes keep >= 8 load
        # stages each (trading 4 -> 2 ACC warps per lane to stay within 20 warps).
        # Otherwise pack 2 lanes whenever each keeps >= 4 load stages; when
        # dual-lane SMEM is tight (< 8 load stages/lane), trade one
        # output stage (2 -> 1) for an extra remote G2S stage per lane.
        self.lanes = 1
        self.acc_warps = 4
        self.stages_o = self.STAGES_O
        s_l4 = (
            self._pick_stages_l(H, smem_budget, lanes=4, stages_o=self.STAGES_O)
            if 512 <= H <= 2048
            else 0
        )
        if s_l4 >= 8:
            self.lanes = 4
            self.acc_warps = 2
            self.stages_l = s_l4
        else:
            s_o2 = self._pick_stages_l(H, smem_budget, lanes=2, stages_o=self.STAGES_O)
            if s_o2 >= 4:
                self.lanes = 2
                s_o1 = self._pick_stages_l(H, smem_budget, lanes=2, stages_o=1)
                if s_o2 < 8 and s_o1 > s_o2:
                    self.stages_o, self.stages_l = 1, s_o1
                else:
                    self.stages_l = s_o2
            else:
                self.stages_l = self._pick_stages_l(H, smem_budget, lanes=1, stages_o=self.stages_o)
                if not self.stages_l:
                    # The chunk queue can push a wide row just over the limit.
                    # Keep two input stages and recycle each output after its S2G read.
                    self.stages_o = 1
                    self.stages_l = self._pick_stages_l(H, smem_budget, lanes=1, stages_o=1)
        self.acc_threads = 32 * self.acc_warps
        self.lane_warps = self.acc_warps + 2  # 1 G2S + acc_warps ACC + 1 S2G
        self.weight_warp = self.lanes * self.lane_warps
        # Use extra warps for random 4-byte peer weight gathers when the SM
        # budget is small and each CTA has more work.
        self.weight_warps = (4 if num_sms <= 16 else 2) if with_weights else 0
        self.num_warps = self.weight_warp + self.weight_warps
        self.num_threads = 32 * self.num_warps
        vgrid = self.num_sms * self.lanes
        self.chunk = min(4, max(1, S // max(1, vgrid * 8)))
        if self.stages_l == 0:
            raise RuntimeError(
                f"combine: H={H} too large for per-block smem budget "
                f"{smem_budget} B (need at least "
                f"{self._smem_bytes(H, self.MIN_STAGES, lanes=1, stages_o=self.stages_o)} B)"
            )

    def _smem_bytes(
        self, H: int, stages_l: int, lanes: int | None = None, stages_o: int | None = None,
    ) -> int:
        # Mirror SmemAllocator order and alignments in kernel().
        # The fp32 accumulator lives entirely in registers — no smem cost.
        if lanes is None:
            lanes = self.lanes
        if stages_o is None:
            stages_o = self.stages_o
        def _align(n: int, a: int) -> int:
            return (n + a - 1) // a * a
        offset = lanes * stages_l * 2 * 8                          # load_mbar
        offset += lanes * stages_o * 2 * 8                         # out_mbar
        offset += lanes * self.CHUNK_STAGES * 2 * 8                # chunk_mbar
        offset = _align(offset, 16) + lanes * self.CHUNK_STAGES * 4  # chunk_base
        offset = _align(offset, 16) + self.R * 8                   # hidden_peer_bases
        if self.with_weights:
            offset = _align(offset, 16) + self.R * 8               # meta_peer_bases
        offset = _align(offset, 128) + lanes * stages_l * H * 2    # stage_smem
        offset = _align(offset, 128) + lanes * stages_o * H * 2    # out_smem
        return offset

    def _pick_stages_l(
        self, H: int, smem_budget: int, lanes: int = 1, stages_o: int | None = None,
    ) -> int:
        if stages_o is None:
            stages_o = self.STAGES_O
        for s in range(self.MAX_STAGES, self.MIN_STAGES - 1, -1):
            if self._smem_bytes(H, s, lanes=lanes, stages_o=stages_o) <= smem_budget:
                return s
        return 0

    # ------------------------------------------------------------------ host

    @cute.jit
    def __call__(
        self,
        comm,
        # Tensors
        output: cute.Tensor,        # bf16 [S, H]
        output_sk: cute.Tensor,     # fp32 [S, K] (or placeholder)
        hidden_window: Int64,       # NCCL window handle for bf16 [NvS, H]
        meta_window: Int64,         # NCCL window handle for int32 meta
        dst: cute.Tensor,           # int32 [N=S*K]
        bar: cute.Tensor,           # int32 [1] grid barrier counter
        work_counter: cute.Tensor,  # int32 [1] dynamic chunk work counter
        # Scalars
        weights_off: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        H = cutlass.const_expr(self.H)
        stages_l = cutlass.const_expr(self.stages_l)
        S = cutlass.const_expr(self.S)
        K = cutlass.const_expr(self.K)

        H64 = cutlass.Int64(H)
        gmem_out = cute.make_tensor(
            output.iterator,
            cute.make_layout((S, H), stride=(H64, cutlass.Int64(1))),
        )

        # Reinterpret FP32 weights as 32-bit payloads without arithmetic.
        # With weights disabled, the caller supplies an unused Int32 tensor.
        if cutlass.const_expr(self.with_weights):
            sk_tensor = cute.make_tensor(
                cute.recast_ptr(output_sk.iterator, dtype=Int32), cute.make_layout((S * K,))
            )
        else:
            sk_tensor = cute.make_tensor(
                cute.recast_ptr(output_sk.iterator, dtype=Int32), cute.make_layout((1,))
            )

        smem_bytes = self._smem_bytes(H, stages_l)

        self.kernel(
            as_comm(comm),
            as_window(hidden_window),
            gmem_out,
            dst,
            as_window(meta_window),
            sk_tensor,
            bar,
            work_counter,
            weights_off,
            num_tokens,
        ).launch(
            grid=(self.num_sms, 1, 1),
            block=(self.num_threads, 1, 1),
            smem=smem_bytes,
            stream=stream,
            cooperative=True,
            use_pdl=self.use_pdl,
        )

    # ----------------------------------------------------------------- kernel

    @cute.jit
    def _recv_chunk(
        self, chunk_full, chunk_empty, chunk_base, chunk_off: cutlass.Constexpr, c_step, lane_tid,
    ):
        slot = chunk_off + c_step % self.CHUNK_STAGES
        c_phase = (c_step // self.CHUNK_STAGES) & Int32(1)
        base = Int32(0)
        if lane_tid == Int32(0):
            cute.arch.mbarrier_wait(chunk_full + slot, c_phase)
            base = chunk_base[slot]
            cute.arch.mbarrier_arrive(chunk_empty + slot)
        return cute.arch.shuffle_sync(base, 0)

    @cute.kernel
    def kernel(
        self,
        comm,
        hidden_window,
        gmem_out: cute.Tensor,
        dst_tensor: cute.Tensor,
        meta_window,
        sk_tensor: cute.Tensor,
        bar_tensor: cute.Tensor,
        work_counter: cute.Tensor,
        weights_off: Int32,
        num_tokens: Int32,
    ):
        H = cutlass.const_expr(self.H)
        S = cutlass.const_expr(self.S)
        limit = num_tokens if cutlass.const_expr(self.valid_prefix) else S
        K = cutlass.const_expr(self.K)
        NvS = cutlass.const_expr(self.NvS)
        stages_l = cutlass.const_expr(self.stages_l)
        STAGES_O = cutlass.const_expr(self.stages_o)
        CHUNK_STAGES = cutlass.const_expr(self.CHUNK_STAGES)
        chunk = cutlass.const_expr(self.chunk)
        lanes = cutlass.const_expr(self.lanes)
        ACC_WARPS = cutlass.const_expr(self.acc_warps)
        ACC_THREADS = cutlass.const_expr(self.acc_threads)
        LANE_WARPS = cutlass.const_expr(self.lane_warps)
        num_ranks = cutlass.const_expr(self.R)
        num_threads = cutlass.const_expr(self.num_threads)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_tid = cute.arch.lane_idx()

        # ----- shared memory layout (overlaps with combine_prologue under PDL)
        smem = utils.SmemAllocator()

        # Mbarrier blocks and peer window base tables first (before 128 B tensors).
        load_mbar = smem.allocate_array(Int64, num_elems=lanes * 2 * stages_l)
        out_mbar = smem.allocate_array(Int64, num_elems=lanes * 2 * STAGES_O)
        chunk_mbar = smem.allocate_array(Int64, num_elems=lanes * 2 * CHUNK_STAGES)
        chunk_base = smem.allocate_tensor(
            Int32, cute.make_layout((lanes * CHUNK_STAGES,)), byte_alignment=16,
        )
        hidden_peer_bases = smem.allocate_tensor(
            Int64, cute.make_layout((num_ranks,)), byte_alignment=16,
        )
        if cutlass.const_expr(self.with_weights):
            meta_peer_bases = smem.allocate_tensor(
                Int64, cute.make_layout((num_ranks,)), byte_alignment=16,
            )

        stage_smem = smem.allocate_tensor(
            BFloat16,
            cute.make_ordered_layout((H, stages_l, lanes), order=(0, 1, 2)),
            byte_alignment=128,
        )
        out_smem = smem.allocate_tensor(
            BFloat16,
            cute.make_ordered_layout((H, STAGES_O, lanes), order=(0, 1, 2)),
            byte_alignment=128,
        )

        # ----- per-lane pipelines
        load_pipes = [
            pipeline.PipelineTmaAsync.create(
                barrier_storage=load_mbar + ln * 2 * stages_l,
                num_stages=stages_l,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.acc_warps),
                tx_count=H * 2,  # bf16 row in bytes
                defer_sync=True,
            )
            for ln in range(self.lanes)
        ]
        out_pipes = [
            pipeline.PipelineAsync.create(
                barrier_storage=out_mbar + ln * 2 * STAGES_O,
                num_stages=STAGES_O,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, self.acc_threads
                ),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
                defer_sync=True,
            )
            for ln in range(self.lanes)
        ]

        # Per-lane chunk ring mbarriers: 1 producer arrival (G2S lane 0),
        # acc_warps + 1 consumer arrivals (ACC warps + S2G warp, lane 0 each).
        chunk_full = chunk_mbar
        chunk_empty = chunk_mbar + lanes * CHUNK_STAGES
        if tidx < Int32(lanes * CHUNK_STAGES):
            cute.arch.mbarrier_init(chunk_full + tidx, 1)
            cute.arch.mbarrier_init(chunk_empty + tidx, self.acc_warps + 1)
        cute.arch.mbarrier_init_fence()

        # Cache per-rank LSA window base addresses once per CTA so G2S and weight
        # warps avoid repeated global loads of the window descriptors.
        for r in cutlass.range(tidx, num_ranks, num_threads, unroll=1):
            hidden_peer_bases[r] = cute.make_ptr(
                BFloat16,
                hidden_window.lsa_pointer(Int64(0), r),
                cute.AddressSpace.gmem,
            ).toint()
            if cutlass.const_expr(self.with_weights):
                meta_peer_bases[r] = cute.make_ptr(
                    Int32,
                    meta_window.lsa_pointer(Int64(weights_off) * Int64(4), r),
                    cute.AddressSpace.gmem,
                ).toint()

        # Wait for CombinePrologueKernel to complete and flush local writes
        # before bridging to the peer alias and synchronizing the NVLink domain.
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        # ----- entry barrier: publish combine_prologue generic writes to peers
        # before any rank's TMA G2S reads peer NVL rows. Warp 0 of CTA 0
        # bridges those writes to the peer alias before lsa_default(warp)
        # synchronizes the domain; grid_sync below also publishes the CTA's
        # mbarrier_init_fence and peer base tables before any pipeline use.
        if bidx == 0 and warp_idx == 0:
            cute.arch.fence_proxy("alias")
            join = nccl_cute.lsa_default(
                nccl_cute.warp(), comm, index=0,
                multimem=self.multicast, mm_handle=comm.lsa_multimem,
            )
            join.sync(nccl_cute.warp(), nccl_cute.MemoryOrder.ACQ_REL)
            join.destroy()
        if bidx == 0 and tidx == 0:
            work_counter[0] = Int32(0)
        grid_sync(bar_tensor.iterator, Int32(self.num_sms), tidx)
        # Bridge every TMA G2S producer warp (warp 0, LANE_WARPS, ...) before
        # it reads peer NVL rows published by the entry rendezvous.
        if warp_idx < lanes * LANE_WARPS and warp_idx % LANE_WARPS == 0 and lane_tid == 0:
            cute.arch.fence_proxy("async.global")

        # ----- dynamic token-chunk stealing across all virtual lanes
        work_ptr = work_counter.iterator.toint().ir_value()
        H_BYTES = cutlass.const_expr(H * 2)  # bf16 row size

        for ln in cutlass.range_constexpr(lanes):
            w_base = cutlass.const_expr(ln * LANE_WARPS)
            smem_l_off = cutlass.const_expr(ln * stages_l * H)
            smem_o_off = cutlass.const_expr(ln * STAGES_O * H)
            chunk_off = cutlass.const_expr(ln * CHUNK_STAGES)

            # ============================================
            # Lane G2S producer (warp w_base)
            # ============================================
            if warp_idx == Int32(w_base):
                load_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, stages_l
                )
                c_step = Int32(0)
                claiming = cutlass.Boolean(True)
                while claiming:
                    c_idx = c_step % CHUNK_STAGES
                    c_phase = (c_step // CHUNK_STAGES) & Int32(1)
                    slot = chunk_off + c_idx
                    base = Int32(0)
                    if lane_tid == Int32(0):
                        cute.arch.mbarrier_wait(chunk_empty + slot, c_phase ^ Int32(1))
                        base = atom_add_relaxed_gpu_s32(work_ptr, Int32(chunk))
                        chunk_base[slot] = base
                        cute.arch.mbarrier_arrive(chunk_full + slot)
                    base = cute.arch.shuffle_sync(base, 0)
                    c_step += Int32(1)
                    if base >= limit:
                        claiming = cutlass.Boolean(False)
                    else:
                        end = cutlass.min(base + Int32(chunk), limit)
                        for s in cutlass.range(base, end, unroll=1):
                            sK = s * K
                            for k in cutlass.range(K, unroll=1):
                                dst_val = dst_tensor[sK + k]
                                if dst_val >= Int32(0):
                                    raw_u = Uint32(dst_val)
                                    drank = Int32(raw_u // Uint32(NvS))
                                    loff = Int32(raw_u - Uint32(drank) * Uint32(NvS))

                                    load_pipes[ln].producer_acquire(load_state)

                                    if lane_tid == Int32(0):
                                        g_row_int = hidden_peer_bases[drank] + Int64(loff) * Int64(H_BYTES)
                                        s_row_int = (
                                            stage_smem.iterator + (smem_l_off + load_state.index * H)
                                        ).toint()
                                        mbar_int = load_pipes[ln].producer_get_barrier(load_state).toint()
                                        _cp_async_bulk_g2s(
                                            s_row_int.ir_value(),
                                            g_row_int.ir_value(),
                                            Int32(H_BYTES).ir_value(),
                                            mbar_int.ir_value(),
                                        )

                                    load_state.advance()

            # ============================================
            # Lane fp32 ACC consumers (warps w_base+1..w_base+ACC_WARPS, 8x/4x bf16 vectorized)
            # ============================================
            elif warp_idx > Int32(w_base) and warp_idx <= Int32(w_base + ACC_WARPS):
                acc_tid = (warp_idx - Int32(w_base + 1)) * Int32(32) + lane_tid
                VEC = cutlass.const_expr(8 if H % (8 * self.acc_threads) == 0 else 4)
                round_elems = cutlass.const_expr(VEC * self.acc_threads)
                full_rounds = cutlass.const_expr(H // round_elems)
                rounds = cutlass.const_expr(cute.ceil_div(H, round_elems))
                thread_offset = acc_tid * VEC
                owns_tail = thread_offset < H % round_elems
                acc_reg = cute.make_rmem_tensor(
                    cute.make_layout((VEC, rounds)), Float32
                )
                tmp_bf16 = cute.make_rmem_tensor(
                    cute.make_layout((VEC,)), BFloat16
                )

                load_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, stages_l
                )
                out_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, STAGES_O
                )

                c_step = Int32(0)
                running = cutlass.Boolean(True)
                while running:
                    base = self._recv_chunk(chunk_full, chunk_empty, chunk_base, chunk_off, c_step, lane_tid)
                    c_step += Int32(1)
                    if base >= limit:
                        running = cutlass.Boolean(False)
                    else:
                        end = cutlass.min(base + Int32(chunk), limit)
                        for s in cutlass.range(base, end, unroll=1):
                            sK = s * K

                            acc_reg.fill(Float32(0.0))

                            for k in cutlass.range(K, unroll=1):
                                dst_val = dst_tensor[sK + k]
                                if dst_val >= Int32(0):
                                    load_pipes[ln].consumer_wait(load_state)
                                    s_base = stage_smem.iterator + cute.assume(
                                        smem_l_off + load_state.index * H + thread_offset,
                                        divby=VEC,
                                    )
                                    s_vecs = cute.make_tensor(
                                        s_base, cute.make_layout((VEC, rounds), stride=(1, round_elems))
                                    )
                                    for r in cutlass.range_constexpr(rounds):
                                        if cutlass.const_expr(r < full_rounds) or owns_tail:
                                            cute.autovec_copy(s_vecs[None, r], tmp_bf16)
                                            for i in cutlass.range_constexpr(VEC):
                                                acc_reg[i, r] = acc_reg[i, r] + Float32(tmp_bf16[i])

                                    cute.arch.fence_view_async_shared()
                                    cute.arch.sync_warp()
                                    load_pipes[ln].consumer_release(load_state)
                                    load_state.advance()

                            out_pipes[ln].producer_acquire(out_state)
                            o_base = out_smem.iterator + cute.assume(
                                smem_o_off + out_state.index * H + thread_offset,
                                divby=VEC,
                            )
                            o_vecs = cute.make_tensor(
                                o_base, cute.make_layout((VEC, rounds), stride=(1, round_elems))
                            )
                            for r in cutlass.range_constexpr(rounds):
                                if cutlass.const_expr(r < full_rounds) or owns_tail:
                                    for i in cutlass.range_constexpr(VEC):
                                        tmp_bf16[i] = BFloat16(acc_reg[i, r])
                                    cute.autovec_copy(tmp_bf16, o_vecs[None, r])
                            # All ACC threads must finish writing out_smem before
                            # S2G's TMA store proxy can read it. Non-aligned barrier
                            # since other warps in the CTA do not participate.
                            named_barrier_sync(8 + ln, ACC_THREADS)
                            cute.arch.fence_view_async_shared()
                            out_pipes[ln].producer_commit(out_state)
                            out_state.advance()

            # ============================================
            # Lane S2G consumer (warp w_base + ACC_WARPS + 1)
            # ============================================
            elif warp_idx == Int32(w_base + ACC_WARPS + 1):
                use_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, STAGES_O
                )
                rel_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, STAGES_O
                )
                c_step = Int32(0)
                s_local = Int32(0)
                running = cutlass.Boolean(True)
                while running:
                    base = self._recv_chunk(chunk_full, chunk_empty, chunk_base, chunk_off, c_step, lane_tid)
                    c_step += Int32(1)
                    if base >= limit:
                        running = cutlass.Boolean(False)
                    else:
                        end = cutlass.min(base + Int32(chunk), limit)
                        for s in cutlass.range(base, end, unroll=1):
                            out_pipes[ln].consumer_wait(use_state)

                            if lane_tid == Int32(0):
                                g_row_int = (
                                    gmem_out.iterator + cutlass.Int64(s) * cutlass.Int64(H)
                                ).toint()
                                s_row_int = (
                                    out_smem.iterator + (smem_o_off + use_state.index * H)
                                ).toint()
                                _cp_async_bulk_s2g(
                                    s_row_int.ir_value(),
                                    g_row_int.ir_value(),
                                    Int32(H_BYTES).ir_value(),
                                )
                                cute.arch.cp_async_bulk_commit_group()

                            use_state.advance()

                            if s_local >= Int32(STAGES_O - 1):
                                cute.arch.cp_async_bulk_wait_group(STAGES_O - 1, read=True)
                                out_pipes[ln].consumer_release(rel_state)
                                rel_state.advance()

                            s_local += Int32(1)

                cute.arch.cp_async_bulk_wait_group(0)
                if cutlass.const_expr(STAGES_O > 1):
                    for _ in cutlass.range(STAGES_O - 1, unroll=1):
                        if rel_state.count < use_state.count:
                            out_pipes[ln].consumer_release(rel_state)
                            rel_state.advance()

        # ============================================
        # Weight-gather epilogue warps
        # ============================================
        if warp_idx >= Int32(self.weight_warp):
            if cutlass.const_expr(self.with_weights):
                w_warp = warp_idx - Int32(self.weight_warp)
                cta_tpb = cutlass.const_expr((S + self.num_sms - 1) // self.num_sms)
                cta_s_beg = bidx * cta_tpb
                cta_s_end = cutlass.min(cta_s_beg + cta_tpb, limit)
                cta_n_tok = cutlass.max(cta_s_end - cta_s_beg, Int32(0))
                sk_base = cta_s_beg * K
                sk_total = cta_n_tok * K
                n_chunks = (sk_total + 31) // 32
                for sk_chunk in cutlass.range(w_warp, n_chunks, self.weight_warps, unroll=1):
                    sk_local = sk_chunk * 32 + lane_tid
                    if sk_local < sk_total:
                        sk_global = sk_base + sk_local
                        dst_val = dst_tensor[sk_global]
                        raw_dst = dst_val
                        if raw_dst < 0:
                            raw_dst = -raw_dst - Int32(1)
                        raw_u = Uint32(raw_dst)
                        drank = Int32(raw_u // Uint32(NvS))
                        loff = Int32(raw_u - Uint32(drank) * Uint32(NvS))
                        w_ptr = cute.make_ptr(
                            Int32,
                            meta_peer_bases[drank] + Int64(loff) * Int64(4),
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        )
                        sk_tensor[sk_global] = cute.make_tensor(
                            w_ptr, cute.make_layout((1,)),
                        )[0]

# ============================================================================
# Host launcher and compile cache
# ============================================================================

@functools.lru_cache(maxsize=None)
def _max_smem_per_block_optin(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin


@functools.lru_cache(maxsize=None)
def _get_compiled(
    H: int,
    R: int,
    S: int,
    K: int,
    NvS: int,
    num_sms: int,
    with_weights: bool,
    multicast: bool,
    device_index: int,
    valid_prefix: bool,
):
    smem_budget = _max_smem_per_block_optin(device_index) - 1024
    kernel = CombineKernel(
        H=H, R=R, S=S, K=K, NvS=NvS,
        num_sms=num_sms,
        with_weights=with_weights, smem_budget=smem_budget,
        multicast=multicast, use_pdl=is_pdl_supported(device_index), valid_prefix=valid_prefix,
    )

    compiled = compile_kernel(
        kernel,
        fake_comm(),
        fake_tensor(BFloat16, (S, H)),
        (fake_tensor(Float32, (S, K)) if with_weights
         else fake_tensor(Int32, (S * K,))),
        Int64(0),
        Int64(0),
        fake_tensor(Int32, (S * K,)),
        fake_tensor(Int32, (1,)),
        fake_tensor(Int32, (1,)),
        Int32(0),
        Int32(0),
    )
    check_dynamic_smem(compiled, kernel._smem_bytes(H, kernel.stages_l), "NVLink combine")
    return compiled


def prepare_combine(
    ctx: dict,
    output_sh,
    dst,
    output_sk=None,
    *,
    num_valid_tokens: int | None = None,
):
    """Validate the configuration and bind the kernel before any in-place prologue.

    Args:
        output_sh: [S, H] bf16 output buffer to receive the per-token
            accumulated result.
        dst: [N=S*K] int32 routing offsets (must match the dispatch that
            populated hidden_buf / weights_buf). Non-negative entries encode
            ``dest_rank * NvS + local_offset`` and are pulled and accumulated.
            Negative entries encode the same raw destination as
            ``-raw_dst - 1`` (duplicate top-k entries, pre-reduced into the
            primary slot by the combine prologue): the hidden path skips
            them, the weights gather decodes and reads them as usual.
        output_sk: [S, K] fp32 buffer to receive gathered route weights, or
            None to skip the weights gather (the kernel ignores the
            placeholder Tensor argument when with_weights=False).
        num_valid_tokens: only gather the first T tokens for this source.
    """
    transport = ctx['transport']
    transport._check_live()
    with_weights = output_sk is not None
    if not with_weights:
        # Placeholder; kernel will not dereference.
        output_sk = dst

    assert dst.dtype == torch.int32, "dst must be int32"
    assert ctx['meta_buf'].dtype == torch.int32
    assert ctx['H'] % 8 == 0, "H must be multiple of 8 for 16-B bulk-copy alignment"

    H = int(ctx['H'])
    R = int(ctx['R'])
    S = int(ctx['S'])
    K = int(ctx['K'])
    NvS = int(ctx['NvS'])
    num_sms = int(ctx['num_sms'])
    device_index = output_sh.device.index
    assert device_index is not None, "combine requires a CUDA device"
    assert output_sh.device == dst.device == ctx['hidden_buf_local'].device
    assert dst.shape == (S * K,) and dst.is_contiguous(), "dst must be contiguous with shape [S*K]"

    compiled = _get_compiled(
        H, R, S, K, NvS,
        num_sms, with_weights, transport.lsa_multimem_enabled, device_index, num_valid_tokens is not None,
    )

    return compiled, (
        ctx['comm_arg'],
        output_sh, output_sk,
        ctx['comm_windows']['hidden'].window_handle,
        ctx['comm_windows']['meta'].window_handle,
        dst, ctx['grid_sync_bar'], ctx['combine_counter'],
        int(ctx['WEIGHTS_OFF']),
        S if num_valid_tokens is None else num_valid_tokens,
    )


def launch_combine(ctx: dict, output_sh, dst, output_sk=None):
    """Gather a full S*K destination table on already staged inputs.

    Use Buffer.combine for prefix plans so their source length is preserved.
    """
    compiled, args = prepare_combine(ctx, output_sh, dst, output_sk)
    compiled(*args)
