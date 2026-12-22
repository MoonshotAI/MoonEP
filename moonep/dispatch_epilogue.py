"""
MoonEP Dispatch Epilogue — CuTe DSL implementation.

BF16 uses a full-SM (``grid == num_sms_dedup == max_sms``, ``block == 1024``)
register-tiled kernel that handles both:
  - ``zero_copy=False`` (``hidden_out`` provided): fuses singleton/padding/tail
    copy-out and duplicate-group fanout into one pass over HBM without using
    Copy Engine (CE). Each unique row is read once and each output row is
    written once.
  - ``zero_copy=True`` (``hidden_out=None``): expands duplicate rows in place
    on the local NVL shard.

MXFP8 gathers each output row from its primary record directly into the two
user tensors, restoring the tiled scale layout in the same pass.

Both BF16 and MXFP8 optionally fuse the non-zero-copy routing-weights copy
(``weights_buf_local -> weights_out``), eliminating all post-epilogue CE D2D
copies.

Runs entirely on local memory. Launch after dispatch on the same stream,
after its NVLink or RDMA/LSA completion protocol publishes the final slots.
Its outputs are consumed locally (GEMM) or published later by combine's
entry barrier, so it needs no cross-rank barrier of its own.
"""

import functools

import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Int32, Int64

from . import mxfp8
from ._dedup_copy import (
    copy_flat_1to1,
    copy_flat_vec_singletons,
    copy_striped,
    copy_weights,
    load_vec,
    prepare_weights_copy,
    store_vec,
    use_256b_access,
)
from ._common import griddepcontrol_wait
from ._launch import compile_kernel, fake_tensor, is_pdl_supported
from moonep.planning import MoonEPCommPlan


# ============================================================================
# Dispatch epilogue kernels (BF16 full-SM & MXFP8 per-row)
# ============================================================================

class Mxfp8DispatchEpilogueKernel:
    """MXFP8 per-row gather, tiled scale swizzle, and optional routing-weights copy."""

    num_threads = 128

    def __init__(self, H: int, NvS: int, *, copy_weights: bool = False, use_pdl: bool = False):
        self.H = H
        self.NvS = NvS
        self.copy_weights = copy_weights
        self.use_pdl = use_pdl
        self.blocks, scale_cols = mxfp8.scale_shape(NvS, H)
        self.scale_groups = scale_cols // 4
        self.record_words = mxfp8.payload_bytes(H) // 4

    @cute.jit
    def __call__(
        self,
        hidden_buf_local: cute.Tensor,
        primary_loffs: cute.Tensor,
        data: cute.Tensor,
        scales: cute.Tensor,
        weights_dst: cute.Tensor,
        weights_src: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(hidden_buf_local, primary_loffs, data, scales, weights_dst, weights_src).launch(
            grid=(self.blocks, 1, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Tensor,
        primary_loffs: cute.Tensor,
        data: cute.Tensor,
        scales: cute.Tensor,
        w_dst: cute.Tensor,
        w_src: cute.Tensor,
    ):
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        records = cute.recast_ptr(hidden.iterator, dtype=Int32)
        output = cute.recast_ptr(data.iterator, dtype=Int32)
        sf = cute.make_tensor(
            cute.recast_ptr(scales.iterator, dtype=Int32),
            cute.make_layout(cute.size(scales) // 4),
        )
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        # Each CTA owns one output row. Duplicates only read their primary
        # record, so no CTA depends on another CTA's output or its timing.
        src = Int64(0)
        if row < self.NvS:
            if cutlass.const_expr(self.copy_weights):
                if tid == 0:
                    w_dst[row] = w_src[row]
            src = Int64(primary_loffs[row]) * self.record_words
            dst = Int64(row) * (self.H // 4)
            vectors = cutlass.const_expr(self.H // 16)
            for i in cutlass.range_constexpr((vectors + self.num_threads - 1) // self.num_threads):
                v = i * self.num_threads + tid
                if v < vectors:
                    p = records + cute.assume(src + 4 * v, divby=4)
                    q = output + cute.assume(dst + 4 * v, divby=4)
                    regs = cute.make_rmem_tensor(4, Int32)
                    cute.autovec_copy(cute.make_tensor(p, cute.make_layout(4)), regs)
                    cute.autovec_copy(regs, cute.make_tensor(q, cute.make_layout(4)))

        # The final 128-row tile can extend past the allocated token rows.
        # Those CTAs only clear scale words, without reading a source record.
        for g in cutlass.range(tid, self.scale_groups, self.num_threads):
            word = Int32(0)
            if row < self.NvS:
                word = cute.arch.load(records + src + self.H // 4 + g, Int32)
            sf[mxfp8.scale_word_offset(row, g, self.scale_groups)] = word


class DispatchEpilogueKernel:
    """BF16 duplicate expansion and optional non-zero-copy output copy on the local NVL shard.

    Launches at ``grid == num_sms`` (``max_sms``) and ``block == 1024``
    (32 warps * 1024 B/warp = 32 KiB/SM in-flight):
      - ``n_groups == 0`` (``copy_out=True``): flat contiguous 1:1 copy.
      - ``H % 512 == 0`` (exact 1024 B multiples): 1024 B/warp register tiles
        with lane-owned ``dup_loffs`` shuffle and a 4-byte SMEM CTA-local warp
        queue. Round-robin assignment spreads fanout writes across SMs.
      - Other ``H % 8 == 0`` widths: 100%-active 1D-vector-flattened copy/fanout.
    """

    num_threads = 1024

    def __init__(
        self,
        H: int,
        NvS: int,
        num_sms: int,
        *,
        copy_out: bool = False,
        copy_weights: bool = False,
        use_256b: bool = True,
        use_pdl: bool = False,
    ):
        self.H = H
        self.NvS = NvS
        self.num_sms = num_sms
        self.copy_out = copy_out
        self.copy_weights = copy_weights
        self.use_256b = use_256b and (H % 16 == 0)
        self.use_pdl = use_pdl
        self.vec_elems = 16 if self.use_256b else 8
        self.is_flat_vec = (H % 512 != 0)
        self.vecs_per_row = H // self.vec_elems
        self.total_tiles = 1 if self.is_flat_vec else (H // 512)
        self.smem_bytes = 0 if self.is_flat_vec else 16

    # ------------------------------------------------------------------ host

    @cute.jit
    def __call__(
        self,
        dst: cute.Tensor,
        hidden_buf_local: cute.Tensor,
        dup_groups: cute.Tensor,
        dup_loffs: cute.Tensor,
        dup_counts: cute.Tensor,
        singleton_loffs: cute.Tensor,
        weights_dst: cute.Tensor,
        weights_src: cute.Tensor,
        stream: cuda.CUstream,
    ):
        flat_groups = cute.make_tensor(dup_groups.iterator, cute.make_layout(self.NvS * 3))
        self.kernel(
            dst, hidden_buf_local, flat_groups, dup_loffs,
            dup_counts, singleton_loffs, weights_dst, weights_src,
        ).launch(
            grid=(self.num_sms, 1, 1),
            block=(self.num_threads, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    # ----------------------------------------------------------------- kernel

    @cute.jit
    def _fanout_thread_vec(
        self,
        dst_ptr: cute.Pointer,
        col: Int64,
        primary: Int32,
        dup_start: Int32,
        dup_n: Int32,
        dup_loffs: cute.Tensor,
        val,
    ):
        H = cutlass.const_expr(self.H)
        if cutlass.const_expr(self.copy_out):
            store_vec(dst_ptr + Int64(primary) * Int64(H) + col, val)
        k = Int32(0)
        while k < dup_n:
            s0 = dup_loffs[dup_start + k]
            store_vec(dst_ptr + Int64(s0) * Int64(H) + col, val)
            k += Int32(1)

    @cute.jit
    def _run_flat_vec(
        self,
        dst_ptr: cute.Pointer,
        src_ptr: cute.Pointer,
        dup_groups: cute.Tensor,
        dup_loffs: cute.Tensor,
        singleton_loffs: cute.Tensor,
        n_singles: Int32,
        n_groups: Int32,
        tid: Int32,
    ):
        total_thr = cutlass.const_expr(self.num_sms * self.num_threads)
        V = cutlass.const_expr(self.vecs_per_row)
        H = cutlass.const_expr(self.H)

        if cutlass.const_expr(self.copy_out):
            copy_flat_vec_singletons(
                dst_ptr, src_ptr, singleton_loffs, n_singles,
                V, H, self.use_256b, total_thr, tid,
            )

        total_d_vecs = Int64(n_groups) * Int64(V)
        if cutlass.const_expr(self.use_256b):
            vi = Int64(tid)
            while vi < total_d_vecs:
                g = Int32(vi // Int64(V))
                col = Int64(vi % Int64(V)) * Int64(16)
                primary, dup_start, dup_n = dup_groups[g * 3], dup_groups[g * 3 + 1], dup_groups[g * 3 + 2]
                x = load_vec(src_ptr + Int64(primary) * Int64(H) + col, True)
                self._fanout_thread_vec(dst_ptr, col, primary, dup_start, dup_n, dup_loffs, x)
                vi += Int64(total_thr)
        else:
            # Pair two 16-byte loads per thread to keep 32 KiB/SM in flight.
            stride2 = Int64(total_thr * 2)
            vi = Int64(tid)
            while vi + Int64(total_thr) < total_d_vecs:
                v0, v1 = vi, vi + Int64(total_thr)
                g0, c0 = Int32(v0 // Int64(V)), Int64(v0 % Int64(V)) * Int64(8)
                p0, ds0, dn0 = dup_groups[g0 * 3], dup_groups[g0 * 3 + 1], dup_groups[g0 * 3 + 2]
                g1, c1 = Int32(v1 // Int64(V)), Int64(v1 % Int64(V)) * Int64(8)
                p1, ds1, dn1 = dup_groups[g1 * 3], dup_groups[g1 * 3 + 1], dup_groups[g1 * 3 + 2]
                x0 = load_vec(src_ptr + Int64(p0) * Int64(H) + c0, False)
                x1 = load_vec(src_ptr + Int64(p1) * Int64(H) + c1, False)
                self._fanout_thread_vec(dst_ptr, c0, p0, ds0, dn0, dup_loffs, x0)
                self._fanout_thread_vec(dst_ptr, c1, p1, ds1, dn1, dup_loffs, x1)
                vi += stride2
            if vi < total_d_vecs:
                g = Int32(vi // Int64(V))
                col = Int64(vi % Int64(V)) * Int64(8)
                primary, dup_start, dup_n = dup_groups[g * 3], dup_groups[g * 3 + 1], dup_groups[g * 3 + 2]
                x = load_vec(src_ptr + Int64(primary) * Int64(H) + col, False)
                self._fanout_thread_vec(dst_ptr, col, primary, dup_start, dup_n, dup_loffs, x)

    @cute.kernel
    def kernel(
        self,
        dst: cute.Tensor,
        src: cute.Tensor,
        dup_groups: cute.Tensor,
        dup_loffs: cute.Tensor,
        dup_counts: cute.Tensor,
        singleton_loffs: cute.Tensor,
        weights_dst: cute.Tensor,
        weights_src: cute.Tensor,
    ):
        bidx = cute.arch.block_idx()[0]
        tidx = cute.arch.thread_idx()[0]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        tid = bidx * self.num_threads + tidx
        total_thr = cutlass.const_expr(self.num_sms * self.num_threads)
        H = cutlass.const_expr(self.H)

        if cutlass.const_expr(not self.is_flat_vec):
            smem = utils.SmemAllocator()
            s_ctr = smem.allocate_array(Int32, num_elems=1)
            if tidx == 0:
                s_ctr[0] = Int32(0)
            cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        if cutlass.const_expr(self.copy_weights):
            copy_weights(weights_dst, weights_src, self.NvS, total_thr, tid)

        dst_ptr = dst.iterator
        src_ptr = src.iterator
        n_groups = dup_counts[0]
        n_dups = dup_counts[1]

        if cutlass.const_expr(self.copy_out) and n_groups == Int32(0):
            copy_flat_1to1(
                dst_ptr, src_ptr, self.NvS * H,
                self.num_sms, self.use_256b, warp_idx, lane,
            )
        elif cutlass.const_expr(self.is_flat_vec):
            n_singles = Int32(self.NvS) - n_groups - n_dups
            self._run_flat_vec(dst_ptr, src_ptr, dup_groups, dup_loffs, singleton_loffs, n_singles, n_groups, tid)
        elif n_groups > Int32(0):
            warps_per_cta = cutlass.const_expr(self.num_threads // 32)
            warp_id = bidx * warps_per_cta + warp_idx
            total_warps = cutlass.const_expr(self.num_sms * warps_per_cta)
            n_tiles = cutlass.const_expr(self.total_tiles)
            vec_e = cutlass.const_expr(self.vec_elems)
            tile_u = cutlass.const_expr(1 if self.use_256b else 2)

            if cutlass.const_expr(self.copy_out):
                n_singles = Int32(self.NvS) - n_groups - n_dups
                total_s = n_singles * Int32(n_tiles)
                for task in cutlass.range(warp_id, total_s, total_warps, unroll=1):
                    s_idx = task // Int32(n_tiles)
                    t = task % Int32(n_tiles)
                    r = singleton_loffs[s_idx]
                    off = Int64(r) * Int64(H) + Int64(t) * Int64(512) + Int64(lane * vec_e)
                    copy_striped(dst_ptr + off, src_ptr + off, tile_u, self.use_256b)

            # Round-robin SM assignment with a 4-byte SMEM CTA-local warp queue
            # spreads scattered fanout writes across SMs and balances skewed
            # dup_n across warps with zero global atomics.
            total_d = n_groups * Int32(n_tiles)
            cta_tasks = (
                (total_d - bidx + Int32(self.num_sms - 1)) // Int32(self.num_sms)
                if bidx < total_d else Int32(0)
            )
            done = cutlass.Boolean(False)
            while not done:
                loc = Int32(0)
                if lane == 0:
                    loc = cute.arch.atomic_add(s_ctr, Int32(1), scope="cta")
                loc = cute.arch.shuffle_sync(loc, Int32(0))
                if loc >= cta_tasks:
                    done = cutlass.Boolean(True)
                else:
                    task = loc * Int32(self.num_sms) + bidx
                    g = task // Int32(n_tiles)
                    t = task % Int32(n_tiles)
                    primary, dup_start, dup_n = dup_groups[g * 3], dup_groups[g * 3 + 1], dup_groups[g * 3 + 2]
                    my_slot = Int32(0)
                    if lane < dup_n:
                        my_slot = dup_loffs[dup_start + lane]
                    col_off = Int64(t) * Int64(512) + Int64(lane * vec_e)
                    src_p = src_ptr + Int64(primary) * Int64(H) + col_off
                    if cutlass.const_expr(self.use_256b):
                        x0 = load_vec(src_p, True)
                        if cutlass.const_expr(self.copy_out):
                            store_vec(dst_ptr + Int64(primary) * Int64(H) + col_off, x0)
                        k = Int32(0)
                        while k < dup_n:
                            s0 = cute.arch.shuffle_sync(my_slot, k)
                            store_vec(dst_ptr + Int64(s0) * Int64(H) + col_off, x0)
                            k += Int32(1)
                    else:
                        x0 = load_vec(src_p, False)
                        x1 = load_vec(src_p + 256, False)
                        if cutlass.const_expr(self.copy_out):
                            primary_ptr = dst_ptr + Int64(primary) * Int64(H) + col_off
                            store_vec(primary_ptr, x0)
                            store_vec(primary_ptr + 256, x1)
                        k = Int32(0)
                        while k < dup_n:
                            s0 = cute.arch.shuffle_sync(my_slot, k)
                            dup_ptr = dst_ptr + Int64(s0) * Int64(H) + col_off
                            store_vec(dup_ptr, x0)
                            store_vec(dup_ptr + 256, x1)
                            k += Int32(1)


# ============================================================================
# Host launcher with per-shape compile cache
# ============================================================================

def _check_epilogue_plan(
    ctx: dict,
    plan: MoonEPCommPlan,
    *,
    is_mxfp8: bool,
) -> None:
    NvS = int(ctx['NvS'])
    assert isinstance(plan, MoonEPCommPlan)
    assert plan.NvS == NvS, f"plan.NvS must match ctx NvS={NvS}, got {plan.NvS}"

    fields = ('primary_loffs',) if is_mxfp8 else ('dup_groups', 'dup_loffs', 'dup_counts', 'singleton_loffs')
    for name in fields:
        assert getattr(plan, name).dtype == torch.int32, f"{name} must be int32"


@functools.lru_cache(maxsize=None)
def _get_compiled(
    H: int,
    NvS: int,
    num_sms: int,
    is_mxfp8: bool,
    copy_out: bool,
    copy_weights_flag: bool,
    use_256b: bool,
    use_pdl: bool,
):
    w_sig = fake_tensor(Int32, (NvS,) if copy_weights_flag else (2,), assumed_align=4)
    if is_mxfp8:
        kernel = Mxfp8DispatchEpilogueKernel(
            H=H, NvS=NvS, copy_weights=copy_weights_flag, use_pdl=use_pdl,
        )
        return compile_kernel(
            kernel,
            fake_tensor(BFloat16, (NvS, H), assumed_align=16),
            fake_tensor(Int32, (NvS,)),
            *mxfp8.signature(NvS, H),
            w_sig,
            w_sig,
        )
    kernel = DispatchEpilogueKernel(
        H=H,
        NvS=NvS,
        num_sms=num_sms,
        copy_out=copy_out,
        copy_weights=copy_weights_flag,
        use_256b=use_256b,
        use_pdl=use_pdl,
    )
    hidden_sig = fake_tensor(BFloat16, (NvS, H), assumed_align=32 if use_256b else 16)
    return compile_kernel(
        kernel,
        hidden_sig,
        hidden_sig,
        fake_tensor(Int32, (NvS, 3)),
        fake_tensor(Int32, (NvS,)),
        fake_tensor(Int32, (2,)),
        fake_tensor(Int32, (NvS,)),
        w_sig,
        w_sig,
    )


def launch_dispatch_epilogue(
    ctx: dict,
    plan: MoonEPCommPlan,
    *,
    hidden_out: torch.Tensor | None = None,
    mxfp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    weights_out: torch.Tensor | None = None,
):
    """Expand duplicate rows in place, into ``hidden_out``, or into ``mxfp8_out``.

    Optionally copies ``ctx['weights_buf_local']`` into ``weights_out`` in the
    same kernel launch (eliminating any post-epilogue CE D2D copy).

    Must run after dispatch on the same stream, after its transport-specific
    completion protocol publishes the representative rows.
    """
    assert not (hidden_out is not None and mxfp8_out is not None), \
        "dispatch epilogue accepts at most one of hidden_out or mxfp8_out"

    H = int(ctx['H'])
    NvS = int(ctx['NvS'])
    num_sms = int(ctx['num_sms_dedup'])
    src = ctx['hidden_buf_local']
    device_index = src.device.index

    assert H % 8 == 0, "H must be multiple of 8 for 16-B vector alignment"
    assert device_index is not None, "dispatch epilogue requires a CUDA device"

    is_mxfp8 = mxfp8_out is not None
    _check_epilogue_plan(ctx, plan, is_mxfp8=is_mxfp8)
    if not is_mxfp8:
        assert plan.K <= 32, (
            "dispatch epilogue's lane-owned dup_loffs shuffle covers dup_count <= 31; "
            f"got K={plan.K}"
        )

    if hidden_out is not None:
        assert hidden_out.is_cuda and hidden_out.device == src.device
        assert hidden_out.dtype == torch.bfloat16 and hidden_out.is_contiguous()
        assert tuple(hidden_out.shape) == (NvS, H)
        assert hidden_out.data_ptr() % 16 == 0, "hidden_out must be 16-byte aligned"
        dst = hidden_out
        copy_out = hidden_out.data_ptr() != src.data_ptr()
    else:
        dst = src
        copy_out = False

    copy_weights_flag, w_dst, w_src = prepare_weights_copy(
        ctx, plan, weights_out, NvS=NvS, device=src.device, is_input=False,
    )
    use_256b = False if is_mxfp8 else use_256b_access(H, device_index, src, dst)
    use_pdl = is_pdl_supported(device_index)

    epilogue_compiled = _get_compiled(
        H, NvS, num_sms, is_mxfp8, copy_out, copy_weights_flag, use_256b, use_pdl,
    )
    if is_mxfp8:
        epilogue_compiled(src, plan.primary_loffs, *mxfp8.byte_views(mxfp8_out), w_dst, w_src)
    else:
        epilogue_compiled(
            dst, src, plan.dup_groups, plan.dup_loffs, plan.dup_counts, plan.singleton_loffs,
            w_dst, w_src,
        )
