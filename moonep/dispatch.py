"""
MoonEP NVLink Dispatch — CuTe DSL implementation.

``NvlinkDispatch`` / ``launch_dispatch`` sends representative payload rows
(``dst >= 0``) with per-row TMA, scatters all route weights and clears segment
padding. Fresh dispatches also write same-rank duplicate links into ``meta_buf``
(``LINKS_OFF``), run ``local_two_stage`` + ``FrameSchedule.lower`` in dedicated
builder warps overlapped with payload scatter, and scan ``links[0:NvS]`` after
the NVLS/LSA exit barrier to materialize the dedup tables.
"""

from dataclasses import replace
import functools

import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
import nccl.core.device.cute as nccl_cute

from . import mxfp8
from ._launch import compile_kernel, fake_tensor, is_pdl_supported
from .nccl_ffi import as_comm, as_window, fake_comm
from moonep._common import (
    atom_add_relaxed_gpu_s32,
    cp_async_bulk_g2s,
    cp_async_bulk_s2g,
    cross_warp_sync,
    ctz_b32,
    grid_sync,
    griddepcontrol_wait,
    match_any_b32,
)
from moonep.constants import KIDX_BITS
from moonep.planning import MoonEPCommPlan
from moonep.planning.dsl_common import warp_prefix
from moonep.planning.dsl_rails import local_two_stage
from moonep.planning.frame_schedule import FrameSchedule


def _output_pointers(arg):
    if isinstance(arg, tuple):
        return tuple(_output_pointers(child) for child in arg)
    return arg.iterator if isinstance(arg, cute.Tensor) else arg


class DispatchKernel:
    """Warp-specialized NVLink dispatch with overlapped rail/frame schedule lowering."""

    MIN_STAGES = 2
    MAX_STAGES = 16
    MAX_STAGES_PER_PAIR = 8
    BUILDERS = 2

    def __init__(
        self,
        H: int,
        R: int,
        S: int,
        K: int,
        zero_groups: int,
        NvS: int,
        num_sms: int,
        with_weights: bool,
        build_plan: bool,
        multicast: bool,
        smem_budget: int,
        prefetch: tuple[int, tuple[int, ...]] = (),
        mx_alignment: int | None = None,
        use_pdl: bool = False,
        valid_prefix: bool = False,
    ):
        self.use_pdl = use_pdl
        self.valid_prefix = valid_prefix
        self.is_mxfp8 = mx_alignment is not None
        self.bulk_load = mx_alignment != 4
        self.full_arrivals = int(self.bulk_load) + (32 if self.is_mxfp8 else 0)
        self.input_h = H
        self.data_bytes = H if self.is_mxfp8 else H * 2
        self.H = mxfp8.payload_bytes(H) // 2 if self.is_mxfp8 else H
        self.R = R
        self.S = S
        self.K = K
        self.zero_groups = zero_groups
        self.NvS = NvS
        self.num_sms = num_sms
        self.with_weights = with_weights
        self.build_plan = build_plan
        self.multicast = multicast
        self.zero_elems = self.H
        raw_stages = self._pick_stages(self.H, smem_budget)
        if not raw_stages:
            # Keep both payload slots when the token queue pushes a full zero
            # row over budget. The same 16-byte aligned tile serves both halves.
            self.zero_elems = (self.H + 15) // 16 * 8
            if self._smem_bytes(self.H, self.MIN_STAGES) <= smem_budget:
                raw_stages = self.MIN_STAGES
        # Compact rows (MXFP8 at K<=8 or H_payload<=1600, and BF16 512<=H<=1024)
        # under-fill SMEM at 2 pairs; 4 pairs doubles NVLink TMA writers at <=16 SM.
        if (
            ((self.is_mxfp8 and (self.K <= 8 or self.H <= 1600)) or (512 <= self.H <= 1024))
            and self.H <= 2048
            and raw_stages >= 8
        ):
            self.pairs = 4
            raw_stages = self._pick_stages(
                self.H, smem_budget, max_stages=self.MAX_STAGES_PER_PAIR * self.pairs
            )
        else:
            self.pairs = 2 if raw_stages >= 4 else 1
        self.stages = (raw_stages // self.pairs) * self.pairs
        self.chunk = min(8, max(1, S // max(1, num_sms * self.pairs * 8)))
        self.zero_warp = 2 * self.pairs
        self.first_builder = self.zero_warp + 1
        self.builders = self.BUILDERS if build_plan else 0
        self.num_warps = self.first_builder + self.builders
        self.num_threads = 32 * self.num_warps
        if build_plan:
            if not prefetch or not prefetch[1]:
                raise ValueError("fresh NVLink dispatch needs the configured expert frame queues")
            self.experts, frame_counts = prefetch
            self.frame_plans = tuple(
                FrameSchedule(R, R, self.experts, t, num_sms, self.builders * 32,
                              first_warp=self.first_builder)
                for t in frame_counts
            )
        if self.stages == 0:
            raise RuntimeError(
                f"dispatch: H={H} too large for per-block smem budget "
                f"{smem_budget} B (need at least "
                f"{self._smem_bytes(self.H, self.MIN_STAGES)} B)"
            )

    def _smem_bytes(self, H: int, stages: int) -> int:
        def _align(n: int, a: int) -> int:
            return (n + a - 1) // a * a
        offset = stages * 2 * 8                              # load_mbar: Int64[2 * stages]
        offset = _align(offset, 16) + stages * 4             # stage_token: Int32[stages]
        offset = _align(offset, 16) + self.R * 8             # hidden_peer_bases: Int64[R]
        if self.with_weights or self.build_plan:
            offset = _align(offset, 16) + self.R * 8         # meta_peer_bases: Int64[R]
        offset = _align(offset, 128) + stages * H * 2        # stage_smem: BFloat16[H, stages]
        offset = _align(offset, 128) + self.zero_elems * 2   # zero_smem: BFloat16[zero_elems]
        return offset

    def _pick_stages(self, H: int, smem_budget: int, max_stages: int | None = None) -> int:
        if max_stages is None:
            max_stages = self.MAX_STAGES
        for s in range(max_stages, self.MIN_STAGES - 1, -1):
            if self._smem_bytes(H, s) <= smem_budget:
                return s
        return 0

    @cute.jit
    def _prefetch_plan(self, rank, args):
        copies_p, two_stage_p, tmp, bar, frames = args
        slots = cutlass.const_expr(self.experts // self.R)
        team = cute.arch.block_idx()[0] * self.builders + cute.arch.warp_idx() - self.first_builder
        teams = cutlass.const_expr(self.num_sms * self.builders)
        copies = cute.make_tensor(copies_p, cute.make_layout((self.R, slots), stride=(slots, 1)))
        two_stage = cute.make_tensor(two_stage_p, cute.make_layout(self.experts))
        if team == 0:
            local_two_stage(tmp, copies, two_stage, Int32(0), cute.arch.lane_idx(),
                            teams, 32, 1, self.R, slots)
        cross_warp_sync(bar, teams, Int32(team == 0))
        for j in cutlass.range_constexpr(len(self.frame_plans)):
            self.frame_plans[j].lower(rank, copies_p, two_stage_p, frames[j + 1], frames[0], tmp, bar,
                                      j == 0, j + 1 == len(self.frame_plans))

    @cute.jit
    def __call__(
        self,
        comm,
        hidden_sh,
        hidden_window: Int64,
        weights: cute.Tensor,
        dst: cute.Tensor,
        meta_window: Int64,
        zero_fill_ranges: cute.Tensor,
        bar: cute.Tensor,
        work_counter: cute.Tensor,
        weights_off: Int32,
        num_tokens: Int32,
        outputs,
        stream: cuda.CUstream,
    ):
        H = cutlass.const_expr(self.H)
        S = cutlass.const_expr(self.S)
        K = cutlass.const_expr(self.K)
        stages = cutlass.const_expr(self.stages)

        if cutlass.const_expr(self.is_mxfp8):
            gmem_src, scales = hidden_sh
        else:
            gmem_src, scales = hidden_sh, None

        if cutlass.const_expr(self.with_weights):
            w_tensor = cute.make_tensor(
                cute.recast_ptr(weights.iterator, dtype=Int32), cute.make_layout((S * K,))
            )
        else:
            w_tensor = cute.make_tensor(
                cute.recast_ptr(weights.iterator, dtype=Int32), cute.make_layout((1,))
            )
        zero_fill_ranges_tensor = cute.make_tensor(
            zero_fill_ranges.iterator,
            cute.make_layout((2 * cutlass.const_expr(self.zero_groups),)),
        )
        smem_bytes = self._smem_bytes(H, stages)

        self.kernel(
            as_comm(comm),
            gmem_src,
            scales,
            as_window(hidden_window),
            dst,
            as_window(meta_window),
            w_tensor,
            zero_fill_ranges_tensor,
            bar,
            work_counter,
            weights_off,
            num_tokens,
            _output_pointers(outputs),
        ).launch(
            grid=(self.num_sms, 1, 1),
            block=(self.num_threads, 1, 1),
            smem=smem_bytes,
            stream=stream,
            cooperative=True,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        comm,
        gmem_src: cute.Tensor,
        scales,
        hidden_window,
        dst_tensor: cute.Tensor,
        meta_window,
        w_tensor: cute.Tensor,
        zero_fill_ranges_tensor: cute.Tensor,
        bar_tensor: cute.Tensor,
        work_counter: cute.Tensor,
        weights_off: Int32,
        num_tokens: Int32,
        outputs,
    ):
        R = cutlass.const_expr(self.R)
        H = cutlass.const_expr(self.H)
        limit = num_tokens if cutlass.const_expr(self.valid_prefix) else self.S
        K = cutlass.const_expr(self.K)
        zero_groups = cutlass.const_expr(self.zero_groups)
        NvS = cutlass.const_expr(self.NvS)
        stages = cutlass.const_expr(self.stages)
        num_threads = cutlass.const_expr(self.num_threads)
        H_BYTES = cutlass.const_expr(H * 2)
        zero_elems = cutlass.const_expr(self.zero_elems)

        if cutlass.const_expr(self.build_plan):
            groups_p, loffs_p, counts_p, primary_p, singles_p, single_cursor_p, links_off, prefetch_args = outputs
            groups = cute.make_tensor(groups_p, cute.make_layout(NvS * 3))
            loffs = cute.make_tensor(loffs_p, cute.make_layout(NvS))
            dup_counts = cute.make_tensor(counts_p, cute.make_layout(2))
            primary_loffs = cute.make_tensor(primary_p, cute.make_layout(NvS))
            singleton_loffs = cute.make_tensor(singles_p, cute.make_layout(NvS))
            single_cursor = cute.make_tensor(single_cursor_p, cute.make_layout(1))

        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()

        smem = utils.SmemAllocator()
        load_mbar = smem.allocate_array(Int64, num_elems=2 * stages)
        stage_token = smem.allocate_tensor(
            Int32, cute.make_layout((stages,)), byte_alignment=16,
        )
        hidden_peer_bases = smem.allocate_tensor(
            Int64, cute.make_layout((R,)), byte_alignment=16,
        )
        if cutlass.const_expr(self.with_weights or self.build_plan):
            meta_peer_bases = smem.allocate_tensor(
                Int64, cute.make_layout((R,)), byte_alignment=16,
            )
        stage_smem = smem.allocate_tensor(
            BFloat16,
            cute.make_ordered_layout((H, stages), order=(0, 1)),
            byte_alignment=128,
        )
        zero_smem = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((zero_elems,)),
            byte_alignment=128,
        )

        full, empty = load_mbar, load_mbar + stages
        if tidx < stages:
            cute.arch.mbarrier_init(full + tidx, self.full_arrivals)
            cute.arch.mbarrier_init(empty + tidx, 32)
        cute.arch.mbarrier_init_fence()

        for r in cutlass.range(tidx, R, num_threads, unroll=1):
            hidden_peer_bases[r] = cute.make_ptr(
                BFloat16,
                hidden_window.lsa_pointer(Int64(0), r),
                cute.AddressSpace.gmem,
            ).toint()
            if cutlass.const_expr(self.with_weights or self.build_plan):
                meta_peer_bases[r] = cute.make_ptr(
                    Int32,
                    meta_window.lsa_pointer(Int64(0), r),
                    cute.AddressSpace.gmem,
                ).toint()

        H_PER_THR_ZERO = cutlass.const_expr((zero_elems + num_threads - 1) // num_threads)
        for j in cutlass.range_constexpr(H_PER_THR_ZERO):
            idx = j * num_threads + tidx
            if idx < Int32(zero_elems):
                zero_smem[idx] = BFloat16(0)
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
            # Bridge generic->async.global once per G2S producer before TMA loads
            # from hidden_sh when this kernel is launched directly via PDL.
            if cutlass.const_expr(self.bulk_load):
                if (warp_idx < self.zero_warp) & (warp_idx % 2 == 0) & (lane == 0):
                    cute.arch.fence_proxy("async.global")

        # Dynamic token-chunk stealing balances SM-to-SM NVLink TMA write throughput.
        work_ptr = work_counter.iterator.toint().ir_value()
        depth = cutlass.const_expr(stages // self.pairs)
        pair = warp_idx // 2
        if (warp_idx < self.zero_warp) & (warp_idx % 2 == 0):
            step = Int32(0)
            claiming = cutlass.Boolean(True)
            while claiming:
                base = Int32(0)
                if lane == 0:
                    base = atom_add_relaxed_gpu_s32(work_ptr, Int32(self.chunk))
                base = cute.arch.shuffle_sync(base, 0)
                if base >= limit:
                    claiming = cutlass.Boolean(False)
                else:
                    end = cutlass.min(base + Int32(self.chunk), limit)
                    for s in cutlass.range(base, end, unroll=1):
                        li = step * self.pairs + pair
                        idx = li % stages
                        phase = (li // stages) & 1
                        if cutlass.const_expr(self.is_mxfp8):
                            words = mxfp8.load_scale_words(scales, s, self.input_h)
                            cute.arch.mbarrier_wait(empty + idx, phase ^ 1)
                        mbar = full + idx
                        stage = stage_smem.iterator + idx * H
                        if lane == 0:
                            if cutlass.const_expr(not self.is_mxfp8):
                                cute.arch.mbarrier_wait(empty + idx, phase ^ 1)
                            stage_token[idx] = s
                            if cutlass.const_expr(self.bulk_load):
                                cute.arch.mbarrier_arrive_and_expect_tx(mbar, self.data_bytes)
                                src = gmem_src.iterator + Int64(s) * self.input_h
                                cp_async_bulk_g2s(
                                    stage.toint().ir_value(), src.toint().ir_value(),
                                    Int32(self.data_bytes).ir_value(), mbar.toint().ir_value(),
                                )
                        if cutlass.const_expr(self.is_mxfp8):
                            record = cute.make_tensor(cute.recast_ptr(stage, dtype=Int32), cute.make_layout(H // 2))
                            if cutlass.const_expr(not self.bulk_load):
                                mxfp8.load_data_words(gmem_src, s, record, self.input_h)
                            mxfp8.store_scale_words(words, record, self.input_h)
                            cute.arch.fence_view_async_shared()
                            if cutlass.const_expr(not self.bulk_load):
                                cute.arch.sync_warp()
                            cute.arch.mbarrier_arrive(mbar)
                        step += 1
            li = step * self.pairs + pair
            idx = li % stages
            phase = (li // stages) & 1
            if lane == 0:
                cute.arch.mbarrier_wait(empty + idx, phase ^ 1)
                stage_token[idx] = Int32(-1)
                if cutlass.const_expr(self.bulk_load):
                    cute.arch.mbarrier_arrive(full + idx)
            if cutlass.const_expr(self.is_mxfp8):
                cute.arch.sync_warp()
                cute.arch.mbarrier_arrive(full + idx)

        elif warp_idx < self.zero_warp:
            step = Int32(0)
            running = cutlass.Boolean(True)
            while running:
                li = step * self.pairs + pair
                idx = li % stages
                phase = (li // stages) & 1
                cute.arch.mbarrier_wait(full + idx, phase)
                s = stage_token[idx]
                if s < Int32(0):
                    running = cutlass.Boolean(False)
                else:
                    sK = s * K
                    dst_val, wb = Int32(0), Int32(0)
                    target, loff = Int32(-1), Int32(0)
                    if lane < K:
                        dst_val = dst_tensor[sK + lane]
                        raw = Uint32(dst_val if dst_val >= 0 else -dst_val - 1)
                        target = Int32(raw // Uint32(NvS))
                        loff = Int32(raw % Uint32(NvS))
                        if cutlass.const_expr(self.with_weights):
                            wb = w_tensor[sK + lane]

                    if cutlass.const_expr(self.build_plan):
                        peers = match_any_b32(target)
                        higher = peers & (Uint32(0xfffffffe) << lane)
                        following = cute.arch.shuffle_sync(loff, min(ctz_b32(higher), 31))
                        if lane < K:
                            value = -following - 1
                            if dst_val >= 0:
                                n = Int32(cute.arch.popc(peers)) - 1
                                value = ((following << KIDX_BITS) | n) if n > 0 else Int32(0)
                            lptr = cute.make_ptr(
                                Int32, meta_peer_bases[target] + Int64(links_off + loff) * 4,
                                cute.AddressSpace.gmem, assumed_align=4,
                            )
                            cute.arch.store(lptr, value)

                    if lane < K:
                        if dst_val >= 0:
                            src = stage_smem.iterator + idx * H
                            dst_ptr = hidden_peer_bases[target] + Int64(loff) * H_BYTES
                            cp_async_bulk_s2g(src.toint().ir_value(), dst_ptr.ir_value(), Int32(H_BYTES).ir_value())
                        if cutlass.const_expr(self.with_weights):
                            ptr = cute.make_ptr(
                                Int32, meta_peer_bases[target] + Int64(weights_off + loff) * 4,
                                cute.AddressSpace.gmem, assumed_align=4,
                            )
                            cute.arch.store(ptr, wb)
                    cute.arch.cp_async_bulk_commit_group()
                    if li >= stages - self.pairs:
                        cute.arch.cp_async_bulk_wait_group(depth - 1, read=True)
                        cute.arch.mbarrier_arrive(empty + (li + self.pairs) % stages)
                    step += 1

            cute.arch.cp_async_bulk_wait_group(0, read=False)

        elif warp_idx == self.zero_warp:
            local_hidden_base = cute.make_ptr(
                BFloat16,
                hidden_window.local_pointer(Int64(0)),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            if cutlass.const_expr(self.with_weights):
                local_weights = meta_window.tensor(
                    Int32, cute.make_layout((NvS,)), offset=Int64(weights_off) * Int64(4),
                )
            zero_pending = cutlass.const_expr(min(stages - 1, 15))
            issued = Int32(0)
            e = Int32(bidx)
            while e < Int32(zero_groups):
                pad_start = zero_fill_ranges_tensor[e * Int32(2) + Int32(0)]
                n_pad = zero_fill_ranges_tensor[e * Int32(2) + Int32(1)]
                if n_pad > Int32(0):
                    for j in cutlass.range(n_pad, unroll=1):
                        loff = pad_start + Int32(j)
                        if lane == 0:
                            g_row_int = (local_hidden_base + Int64(loff) * Int64(H)).toint()
                            z_smem_int = zero_smem.iterator.toint()
                            # One commit group per padded row, even for split zeros.
                            for part in cutlass.range_constexpr((H + zero_elems - 1) // zero_elems):
                                start = cutlass.const_expr(part * zero_elems)
                                size = cutlass.const_expr(min(zero_elems, H - start))
                                cp_async_bulk_s2g(
                                    z_smem_int.ir_value(),
                                    (g_row_int + Int64(start * 2)).ir_value(),
                                    Int32(size * 2).ir_value(),
                                )
                            cute.arch.cp_async_bulk_commit_group()
                            if cutlass.const_expr(self.with_weights):
                                local_weights[loff] = Int32(0)
                        if issued >= Int32(zero_pending):
                            cute.arch.cp_async_bulk_wait_group(zero_pending)
                        issued += Int32(1)
                e += Int32(self.num_sms)
            cute.arch.cp_async_bulk_wait_group(0)

        else:
            if cutlass.const_expr(self.build_plan):
                self._prefetch_plan(comm.rank, prefetch_args)

        # Exit barrier: bridge LSA alias writes and synchronize the NVLink domain.
        if cutlass.const_expr(self.build_plan):
            if (bidx == 0) & (tidx < 2):
                dup_counts[tidx] = Int32(0)
            if (bidx == 0) & (tidx == 0):
                single_cursor[0] = Int32(0)
        cute.arch.fence_proxy("alias")
        grid_sync(bar_tensor.iterator, Int32(self.num_sms), tidx)
        if bidx == 0:
            if tidx == 0:
                work_counter[0] = Int32(0)
            cta = nccl_cute.cta()
            local = nccl_cute.lsa_default(
                cta, comm, index=0, multimem=self.multicast, mm_handle=comm.lsa_multimem,
            )
            local.sync(cta, nccl_cute.MemoryOrder.ACQ_REL)
            local.destroy()
        if cutlass.const_expr(self.build_plan):
            grid_sync(bar_tensor.iterator, Int32(self.num_sms), tidx)
            links = meta_window.tensor(Int32, cute.make_layout(NvS), offset=Int64(links_off) * 4)
            warps = cutlass.const_expr(self.num_sms * self.num_warps)
            for base in cutlass.range((bidx * self.num_warps + warp_idx) * 32, NvS, warps * 32):
                i = base + lane
                header = Int32(0)
                if i < NvS:
                    header = links[i]
                    if header >= 0:
                        primary_loffs[i] = i
                is_single = (i < NvS) & (header == Int32(0))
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
        # nearly full per-SM SMEM and have no trailing work after local.sync
        # and the links scan. Triggering early packs 2 CTAs/SM of the full-SM
        # DispatchEpilogueKernel onto free SMs while leaving these SMs idle.


@functools.lru_cache(maxsize=None)
def _max_smem_per_block_optin(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin


@functools.lru_cache(maxsize=None)
def _get_compiled(
    H: int,
    R: int,
    S: int,
    K: int,
    zero_groups: int,
    NvS: int,
    num_sms: int,
    with_weights: bool,
    build_plan: bool,
    multicast: bool,
    prefetch: tuple[int, tuple[int, ...]],
    device_index: int,
    mx_alignment: int | None,
    valid_prefix: bool,
):
    smem_budget = _max_smem_per_block_optin(device_index) - 1024
    kernel = DispatchKernel(
        H=H, R=R, S=S, K=K, zero_groups=zero_groups,
        NvS=NvS, num_sms=num_sms,
        with_weights=with_weights, build_plan=build_plan,
        multicast=multicast, smem_budget=smem_budget,
        prefetch=prefetch, mx_alignment=mx_alignment, valid_prefix=valid_prefix,
        use_pdl=is_pdl_supported(device_index),
    )

    def i32(*shape):
        return fake_tensor(Int32, shape, assumed_align=4)

    if build_plan:
        frame = kernel.frame_plans[0]
        tables = (i32(frame.topology_words), *(i32(f.words) for f in kernel.frame_plans))
        prefetch_sig = (
            i32(R, frame.slots), i32(frame.E), i32(frame.prefetch_scratch_words),
            i32(2), tables,
        )
        outputs = (i32(NvS, 3), i32(NvS), i32(2), i32(NvS), i32(NvS), i32(1), Int32(0), prefetch_sig)
    else:
        outputs = Int32(0)

    return compile_kernel(
        kernel,
        fake_comm(),
        mxfp8.signature(S, H, mx_alignment) if mx_alignment else fake_tensor(BFloat16, (S, H)),
        Int64(0),
        (fake_tensor(Float32, (S, K)) if with_weights else i32(S * K)),
        i32(S * K),
        Int64(0),
        i32(zero_groups, 2),
        i32(1),
        i32(1),
        Int32(0),
        Int32(0),
        outputs,
    )


class NvlinkDispatch:
    """Manages NVLink fresh/reuse dispatch and its unified prefetch/reduce frame tables."""

    def __init__(self, ctx: dict, frame_layouts):
        self.ctx = ctx
        self.frame_layouts = {layout.T: layout for layout in frame_layouts}
        scratch_words = max((layout.prefetch_scratch_words for layout in self.frame_layouts.values()), default=0)
        self.prefetch_scratch = torch.empty(max(1, scratch_words), dtype=torch.int32, device=ctx['device'])

    def make_plan(self, plan: MoonEPCommPlan) -> MoonEPCommPlan:
        device = self.ctx['hidden_buf_local'].device
        frames = {
            layout.T: torch.empty(layout.words, device=device, dtype=torch.int32)
            for layout in self.frame_layouts.values()
        }
        return replace(plan, frames=frames, frame_targets=plan.rail.topology)

    def launch(self, hidden_sh, route_weights_sk, plan: MoonEPCommPlan, *, build_plan: bool = True):
        launch_dispatch(
            self.ctx, hidden_sh, route_weights_sk, plan,
            build_plan=build_plan,
            frame_layouts=self.frame_layouts,
            prefetch_scratch=self.prefetch_scratch,
        )


def _check_dispatch_plan(ctx: dict, plan: MoonEPCommPlan) -> None:
    S = int(ctx['S'])
    K = int(ctx['K'])
    N = S * K
    R = int(ctx['R'])
    NvS = int(ctx['NvS'])
    assert K <= 32, f"one dispatch lane per route requires K <= 32, got {K}"
    assert plan.N == N, f"plan.N must be S*K={N}, got {plan.N}"
    assert plan.R == R, f"plan.R must match ctx R={R}, got {plan.R}"
    assert plan.K == K, f"plan.K must match ctx K={K}, got {plan.K}"
    assert plan.NvS == NvS, f"plan.NvS must match ctx NvS={NvS}, got {plan.NvS}"
    for name in ('dst', 'zero_fill_ranges', 'dup_groups', 'dup_loffs', 'dup_counts', 'primary_loffs', 'singleton_loffs'):
        assert getattr(plan, name).dtype == torch.int32, f"{name} must be int32"


def launch_dispatch(
    ctx: dict,
    hidden_sh,
    route_weights_sk,
    plan: MoonEPCommPlan,
    *,
    build_plan: bool = True,
    frame_layouts=None,
    prefetch_scratch=None,
):
    """Launch the NVLink dispatch kernel."""
    assert isinstance(plan, MoonEPCommPlan)
    with_weights = route_weights_sk is not None
    if not with_weights:
        route_weights_sk = plan.dst

    mx_alignment = mxfp8.data_alignment(hidden_sh)
    data = hidden_sh[0] if mx_alignment else hidden_sh
    H = int(ctx['H'])
    R = int(ctx['R'])
    S = int(ctx['S'])
    K = int(ctx['K'])
    epn = int(ctx['E']) // R
    transport = ctx['transport']
    transport._check_live()
    assert data.is_cuda, "hidden_sh must be a CUDA tensor"
    _check_dispatch_plan(ctx, plan)
    assert ctx['meta_buf'].dtype == torch.int32
    assert ctx['grid_sync_bar'].dtype == torch.int32
    assert ctx['dispatch_counter'].dtype == torch.int32
    assert H % 8 == 0, "H must be multiple of 8 for 16-B bulk-copy alignment"

    if frame_layouts is None and 'nvlink_dispatch' in ctx:
        nv = ctx['nvlink_dispatch']
        frame_layouts = nv.frame_layouts
        prefetch_scratch = nv.prefetch_scratch

    NvS = int(ctx['NvS'])
    num_sms = int(ctx['num_sms'])
    device_index = data.device.index

    if build_plan:
        assert frame_layouts, "fresh NVLink dispatch requires frame_layouts"
        prefetch_cfg = (int(ctx['E']), tuple(frame_layouts))
        frame_tensors = (
            plan.frame_targets,
            *(layout.table(plan.rail, plan, transport) for layout in frame_layouts.values()),
        )
        outputs = (
            plan.dup_groups,
            plan.dup_loffs,
            plan.dup_counts,
            plan.primary_loffs,
            plan.singleton_loffs,
            ctx['singleton_cursor'],
            int(ctx['LINKS_OFF']),
            (plan.experts_to_copy, plan.rail.two_stage, prefetch_scratch, ctx['builder_bar'], frame_tensors),
        )
    else:
        prefetch_cfg = ()
        outputs = Int32(0)

    dispatch_compiled = _get_compiled(
        H, R, S, K, 2 * epn, NvS,
        num_sms, with_weights, build_plan, transport.lsa_multimem_enabled,
        prefetch_cfg, device_index, mx_alignment, plan.num_valid_tokens is not None,
    )

    dispatch_compiled(
        ctx['comm_arg'],
        mxfp8.byte_views(hidden_sh) if mx_alignment else hidden_sh,
        ctx['comm_windows']['hidden'].window_handle,
        route_weights_sk,
        plan.dst,
        ctx['comm_windows']['meta'].window_handle,
        plan.zero_fill_ranges,
        ctx['grid_sync_bar'],
        ctx['dispatch_counter'],
        int(ctx['WEIGHTS_OFF']),
        S if plan.num_valid_tokens is None else plan.num_valid_tokens,
        outputs,
    )
