"""
MoonEP Combine Prologue — CuTe DSL implementation.

Full-SM (``grid == num_sms_dedup == max_sms``, ``block == 1024``) register-tiled
duplicate accumulation and optional non-zero-copy input staging on the local
NVL shard before combine:
  - ``zero_copy=False`` (``hidden_in`` provided): reads all ``NvS`` rows from
    ``hidden_in``, copies singleton/padding/tail rows directly as raw bits,
    reduces duplicate groups in exact sequential FP32 top-k order, and writes
    only the ``NvS - n_dups`` non-duplicate rows into ``hidden_buf_local``
    (duplicate slots are never read by ``combine`` / ``rdma_combine``).
    Eliminates Copy Engine (CE) D2D staging copies completely.
  - ``zero_copy=True`` (``hidden_in=None``): reduces duplicate groups in place
    on ``hidden_buf_local``.
  - Optional ``weights_in``: fuses ``weights_in -> weights_buf_local`` in the
    same kernel launch, eliminating CE weight copies as well.

This kernel only stages the local rank's combine inputs. Launch it
immediately before ``launch_combine`` / ``RdmaCombine._launch_compiled`` on
the same stream; the combine kernel performs the cross-rank publish barrier
at entry before consuming peer ranks' staged rows.
"""

import functools

import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, llvm
from cutlass.cutlass_dsl import dsl_user_op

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
from ._common import griddepcontrol_launch_dependents, griddepcontrol_wait
from ._launch import compile_kernel, fake_tensor, is_pdl_supported
from moonep.planning import MoonEPCommPlan


# ============================================================================
# Vector BF16 <-> FP32 conversion & software-pipelined reduction (no inline PTX)
# ============================================================================

@dsl_user_op
def _bf16_raw_to_f32(raw_i32_vec, n_words: int, *, loc=None, ip=None):
    """Unpack ``vector<n_words x i32>`` of packed BF16 values to ``vector<2*n_words x f32>``."""
    n_bf16 = n_words * 2
    bf16v = llvm.bitcast(ir.VectorType.get([n_bf16], BFloat16.mlir_type, loc=loc), raw_i32_vec, loc=loc, ip=ip)
    return arith.extf(ir.VectorType.get([n_bf16], Float32.mlir_type, loc=loc), bf16v, loc=loc, ip=ip)


@dsl_user_op
def _f32_vec_add(a, b, *, loc=None, ip=None):
    return arith.addf(a, b, loc=loc, ip=ip)


@dsl_user_op
def _f32_to_bf16_raw(f32_vec, n_words: int, *, loc=None, ip=None):
    """Round ``vector<2*n_words x f32>`` back to packed BF16 ``vector<n_words x i32>``."""
    n_bf16 = n_words * 2
    bf16v = arith.truncf(ir.VectorType.get([n_bf16], BFloat16.mlir_type, loc=loc), f32_vec, loc=loc, ip=ip)
    return llvm.bitcast(ir.VectorType.get([n_words], Int32.mlir_type, loc=loc), bf16v, loc=loc, ip=ip)


@cute.jit
def _reduce_swp_single(
    dst_ptr: cute.Pointer,
    src_ptr: cute.Pointer,
    col_off: Int64,
    H: cutlass.Constexpr,
    primary: Int32,
    dup_n: Int32,
    my_slot: Int32,
    dup_loffs: cute.Tensor,
    dup_start: Int32,
    per_thread: cutlass.Constexpr,
    use_256b: cutlass.Constexpr,
):
    """Double-buffered FP32 reduction in exact sequential k = 0..dup_n-1 order.

    Overlap each global vector load (``r`` or ``q``) with the FP32 unpack
    and addition of the previous row.
    """
    n_words = cutlass.const_expr(8 if use_256b else 4)
    r = load_vec(src_ptr + Int64(primary) * Int64(H) + col_off, use_256b, as_i32=True)
    s0 = dup_loffs[dup_start] if cutlass.const_expr(per_thread) else cute.arch.shuffle_sync(my_slot, Int32(0))
    q = load_vec(src_ptr + Int64(s0) * Int64(H) + col_off, use_256b, as_i32=True)
    acc = _bf16_raw_to_f32(r, n_words)
    k = Int32(1)
    while k < dup_n:
        sk = dup_loffs[dup_start + k] if cutlass.const_expr(per_thread) else cute.arch.shuffle_sync(my_slot, k)
        r = load_vec(src_ptr + Int64(sk) * Int64(H) + col_off, use_256b, as_i32=True)
        acc = _f32_vec_add(acc, _bf16_raw_to_f32(q, n_words))
        k += Int32(1)
        if k < dup_n:
            sk2 = dup_loffs[dup_start + k] if cutlass.const_expr(per_thread) else cute.arch.shuffle_sync(my_slot, k)
            q = load_vec(src_ptr + Int64(sk2) * Int64(H) + col_off, use_256b, as_i32=True)
            acc = _f32_vec_add(acc, _bf16_raw_to_f32(r, n_words))
            k += Int32(1)
        else:
            q = r
    acc = _f32_vec_add(acc, _bf16_raw_to_f32(q, n_words))
    store_vec(dst_ptr + Int64(primary) * Int64(H) + col_off, _f32_to_bf16_raw(acc, n_words))


@cute.jit
def _reduce_swp_warp_128b(
    dst_ptr: cute.Pointer,
    src_ptr: cute.Pointer,
    col_off: Int64,
    H: cutlass.Constexpr,
    primary: Int32,
    dup_n: Int32,
    my_slot: Int32,
):
    """Double-buffered 1024 B/warp FP32 reduction using 2x 16 B striped vectors per thread."""
    sp = src_ptr + Int64(primary) * Int64(H) + col_off
    r0 = load_vec(sp, False, as_i32=True)
    r1 = load_vec(sp + 256, False, as_i32=True)
    s0 = cute.arch.shuffle_sync(my_slot, Int32(0))
    sq = src_ptr + Int64(s0) * Int64(H) + col_off
    q0 = load_vec(sq, False, as_i32=True)
    q1 = load_vec(sq + 256, False, as_i32=True)
    acc0 = _bf16_raw_to_f32(r0, 4)
    acc1 = _bf16_raw_to_f32(r1, 4)
    k = Int32(1)
    while k < dup_n:
        sk = cute.arch.shuffle_sync(my_slot, k)
        sr = src_ptr + Int64(sk) * Int64(H) + col_off
        r0 = load_vec(sr, False, as_i32=True)
        r1 = load_vec(sr + 256, False, as_i32=True)
        acc0 = _f32_vec_add(acc0, _bf16_raw_to_f32(q0, 4))
        acc1 = _f32_vec_add(acc1, _bf16_raw_to_f32(q1, 4))
        k += Int32(1)
        if k < dup_n:
            sk2 = cute.arch.shuffle_sync(my_slot, k)
            sq2 = src_ptr + Int64(sk2) * Int64(H) + col_off
            q0 = load_vec(sq2, False, as_i32=True)
            q1 = load_vec(sq2 + 256, False, as_i32=True)
            acc0 = _f32_vec_add(acc0, _bf16_raw_to_f32(r0, 4))
            acc1 = _f32_vec_add(acc1, _bf16_raw_to_f32(r1, 4))
            k += Int32(1)
        else:
            q0, q1 = r0, r1
    acc0 = _f32_vec_add(acc0, _bf16_raw_to_f32(q0, 4))
    acc1 = _f32_vec_add(acc1, _bf16_raw_to_f32(q1, 4))
    dp = dst_ptr + Int64(primary) * Int64(H) + col_off
    store_vec(dp, _f32_to_bf16_raw(acc0, 4))
    store_vec(dp + 256, _f32_to_bf16_raw(acc1, 4))


# ============================================================================
# Combine prologue kernel
# ============================================================================

class CombinePrologueKernel:
    """Full-SM fp32 duplicate accumulation and optional input copy into the NVL shard.

    Launches at ``grid == num_sms`` (``max_sms``) and ``block == 1024``
    (32 warps * 1024 B/warp = 32 KiB/SM in-flight):
      - ``n_groups == 0`` (``copy_in=True``): flat contiguous 1:1 copy.
      - ``H % 512 == 0`` (exact 1024 B multiples): 1024 B/warp tiles with
        software-pipelined FP32 reduction and a 4-byte SMEM CTA-local warp queue
        over contiguous per-SM task slices. This keeps sibling tiles of
        multi-row reads on the same SM for L2 and DRAM locality.
      - Other ``H % 8 == 0`` widths: 100%-active 1D-vector-flattened copy and
        reduction.

    In-place safety (``copy_in=False``): duplicate groups are pairwise disjoint;
    each tile/vector reads its primary element into registers before reading
    duplicates and only writes back to its own disjoint primary position.
    """

    num_threads = 1024

    def __init__(
        self,
        H: int,
        NvS: int,
        num_sms: int,
        *,
        copy_in: bool = False,
        copy_weights: bool = False,
        use_256b: bool = True,
        use_pdl: bool = False,
    ):
        self.H = H
        self.NvS = NvS
        self.num_sms = num_sms
        self.copy_in = copy_in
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
        hidden_buf_local: cute.Tensor,  # bf16 [NvS, H] destination (local NVL shard)
        hidden_in: cute.Tensor,         # bf16 [NvS, H] source (user tensor or shard)
        dup_groups: cute.Tensor,        # int32 [NvS, 3]
        dup_loffs: cute.Tensor,         # int32 [NvS,]
        dup_counts: cute.Tensor,        # int32 [2,]
        singleton_loffs: cute.Tensor,   # int32 [NvS,]
        weights_dst: cute.Tensor,       # int32 [NvS,] or dummy [2,]
        weights_src: cute.Tensor,       # int32 [NvS,] or dummy [2,]
        stream: cuda.CUstream,
    ):
        flat_groups = cute.make_tensor(dup_groups.iterator, cute.make_layout(self.NvS * 3))
        self.kernel(
            hidden_buf_local, hidden_in, flat_groups, dup_loffs,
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
        vec_e = cutlass.const_expr(self.vec_elems)
        H = cutlass.const_expr(self.H)

        if cutlass.const_expr(self.copy_in):
            copy_flat_vec_singletons(
                dst_ptr, src_ptr, singleton_loffs, n_singles,
                V, H, self.use_256b, total_thr, tid,
            )

        total_d_vecs = Int64(n_groups) * Int64(V)
        vi = Int64(tid)
        while vi < total_d_vecs:
            g = Int32(vi // Int64(V))
            col_off = Int64(vi % Int64(V)) * Int64(vec_e)
            primary, dup_start, dup_n = dup_groups[g * 3], dup_groups[g * 3 + 1], dup_groups[g * 3 + 2]
            _reduce_swp_single(
                dst_ptr, src_ptr, col_off, H, primary, dup_n,
                Int32(0), dup_loffs, dup_start, True, self.use_256b,
            )
            vi += Int64(total_thr)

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
            # Local-only kernel with no cross-rank/grid waits: let the
            # downstream combine overlap launch and SMEM setup as SMs free.
            griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.copy_weights):
            copy_weights(weights_dst, weights_src, self.NvS, total_thr, tid)

        dst_ptr = dst.iterator
        src_ptr = src.iterator
        n_groups = dup_counts[0]
        n_dups = dup_counts[1]

        if cutlass.const_expr(self.copy_in) and n_groups == Int32(0):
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

            if cutlass.const_expr(self.copy_in):
                n_singles = Int32(self.NvS) - n_groups - n_dups
                total_s = n_singles * Int32(n_tiles)
                for task in cutlass.range(warp_id, total_s, total_warps, unroll=1):
                    s_idx = task // Int32(n_tiles)
                    t = task % Int32(n_tiles)
                    r = singleton_loffs[s_idx]
                    off = Int64(r) * Int64(H) + Int64(t) * Int64(512) + Int64(lane * vec_e)
                    copy_striped(dst_ptr + off, src_ptr + off, tile_u, self.use_256b)

            # Contiguous per-SM task slices with a 4-byte SMEM CTA-local warp queue
            # keep sibling tiles of a group on the same SM for L2/DRAM row locality
            # while eliminating intra-CTA warp stragglers with zero global atomics.
            total_d = n_groups * Int32(n_tiles)
            base_len = total_d // Int32(self.num_sms)
            rem = total_d % Int32(self.num_sms)
            cta_tasks = base_len + Int32(bidx < rem)
            cta_beg = bidx * base_len + min(bidx, rem)
            done = cutlass.Boolean(False)
            while not done:
                loc = Int32(0)
                if lane == 0:
                    loc = cute.arch.atomic_add(s_ctr, Int32(1), scope="cta")
                loc = cute.arch.shuffle_sync(loc, Int32(0))
                if loc >= cta_tasks:
                    done = cutlass.Boolean(True)
                else:
                    task = cta_beg + loc
                    g = task // Int32(n_tiles)
                    t = task % Int32(n_tiles)
                    primary, dup_start, dup_n = dup_groups[g * 3], dup_groups[g * 3 + 1], dup_groups[g * 3 + 2]
                    my_slot = Int32(0)
                    if lane < dup_n:
                        my_slot = dup_loffs[dup_start + lane]
                    col_off = Int64(t) * Int64(512) + Int64(lane * vec_e)
                    if cutlass.const_expr(self.use_256b):
                        _reduce_swp_single(
                            dst_ptr, src_ptr, col_off, H, primary, dup_n,
                            my_slot, dup_loffs, dup_start, False, True,
                        )
                    else:
                        _reduce_swp_warp_128b(dst_ptr, src_ptr, col_off, H, primary, dup_n, my_slot)


# ============================================================================
# Host launcher with per-shape compile cache
# ============================================================================

def _check_prologue_plan(ctx: dict, plan: MoonEPCommPlan) -> None:
    assert isinstance(plan, MoonEPCommPlan), "plan must be a MoonEPCommPlan"
    NvS = int(ctx['NvS'])
    assert plan.NvS == NvS, f"plan.NvS must match ctx NvS={NvS}, got {plan.NvS}"

    for name in ('dup_groups', 'dup_loffs', 'dup_counts', 'singleton_loffs'):
        assert getattr(plan, name).dtype == torch.int32, f"{name} must be int32"


@functools.lru_cache(maxsize=None)
def _get_compiled(
    H: int,
    NvS: int,
    num_sms: int,
    copy_in: bool,
    copy_weights_flag: bool,
    use_256b: bool,
    use_pdl: bool,
):
    kernel = CombinePrologueKernel(
        H=H,
        NvS=NvS,
        num_sms=num_sms,
        copy_in=copy_in,
        copy_weights=copy_weights_flag,
        use_256b=use_256b,
        use_pdl=use_pdl,
    )
    hidden_align = 32 if use_256b else 16
    hidden_sig = fake_tensor(BFloat16, (NvS, H), assumed_align=hidden_align)
    w_sig = fake_tensor(Int32, (NvS,) if copy_weights_flag else (2,), assumed_align=4)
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


def launch_combine_prologue(
    ctx: dict,
    plan: MoonEPCommPlan,
    *,
    hidden_in: torch.Tensor | None = None,
    weights_in: torch.Tensor | None = None,
):
    """Accumulate duplicate rows into their primary row on the NVL shard.

    When ``hidden_in`` is provided (``zero_copy=False``), reads from
    ``hidden_in`` and writes singleton copies + reduced primary rows directly
    into ``ctx['hidden_buf_local']`` in one full-SM kernel pass (no CE copy).
    When ``weights_in`` is provided (``router_weights_zero_copy=False``),
    copies ``weights_in`` into ``ctx['weights_buf_local']`` in the same launch.

    Must run immediately before ``launch_combine`` / ``RdmaCombine._launch_compiled``
    on the same stream.
    """
    H = int(ctx['H'])
    NvS = int(ctx['NvS'])
    num_sms = int(ctx['num_sms_dedup'])
    dst = ctx['hidden_buf_local']
    device_index = dst.device.index

    assert H % 8 == 0, "H must be multiple of 8 for 16-B vector alignment"
    assert device_index is not None, "combine prologue requires a CUDA device"
    assert plan.K <= 32, (
        "combine prologue's lane-owned dup_loffs shuffle covers dup_count <= 31; "
        f"got K={plan.K}"
    )
    _check_prologue_plan(ctx, plan)

    if hidden_in is not None:
        assert hidden_in.is_cuda and hidden_in.device == dst.device
        assert hidden_in.dtype == torch.bfloat16 and hidden_in.is_contiguous()
        assert tuple(hidden_in.shape) == (NvS, H)
        assert hidden_in.data_ptr() % 16 == 0, "hidden_in must be 16-byte aligned"
        src = hidden_in
        copy_in = hidden_in.data_ptr() != dst.data_ptr()
    else:
        src = dst
        copy_in = False

    copy_weights_flag, w_dst, w_src = prepare_weights_copy(
        ctx, plan, weights_in, NvS=NvS, device=dst.device, is_input=True,
    )
    use_256b = use_256b_access(H, device_index, dst, src)
    use_pdl = is_pdl_supported(device_index)

    prologue_compiled = _get_compiled(
        H, NvS, num_sms, copy_in, copy_weights_flag, use_256b, use_pdl,
    )
    prologue_compiled(
        dst, src, plan.dup_groups, plan.dup_loffs, plan.dup_counts, plan.singleton_loffs,
        w_dst, w_src,
    )
