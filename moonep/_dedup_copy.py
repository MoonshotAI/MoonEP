"""Shared full-SM vectorized copy primitives for epilogue/prologue kernels.

Both ``DispatchEpilogueKernel`` and ``CombinePrologueKernel`` launch at
``grid == num_sms_dedup == max_sms`` and ``block == 1024`` (32 warps * 1024 B/warp
= 32 KiB/SM in flight) to copy data without occupying a copy engine.

Vector loads/stores use ``cute.arch.load`` / ``cute.arch.store`` (lowered via
``nvvm.load_ext`` / ``nvvm.store_ext``) with no inline PTX:
  - On devices with 256-bit access support, use 256-bit vectors
    (``vector<4xi64>`` / ``vector<8xi32>``) for 32-byte-aligned tensors
    with ``H % 16 == 0``.
  - Otherwise issue two 128-bit vectors (``vector<4xi32>``) per thread
    to keep 32 KiB/SM in flight.
"""

import functools

import torch
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir import ir
from cutlass.cutlass_dsl import dsl_user_op


@functools.lru_cache(maxsize=None)
def _device_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


def use_256b_access(H: int, device_index: int, *tensors: torch.Tensor) -> bool:
    """Return True when 256-bit global loads/stores are architecturally valid and aligned."""
    return (
        _device_major(device_index) >= 10
        and (H % 16 == 0)
        and all(t.data_ptr() % 32 == 0 for t in tensors)
    )


def prepare_weights_copy(
    ctx: dict,
    plan,
    weights: torch.Tensor | None,
    *,
    NvS: int,
    device: torch.device,
    is_input: bool,
) -> tuple[bool, torch.Tensor, torch.Tensor]:
    """Validate optional weights tensor and return ``(enabled, dst, src)``."""
    if weights is None:
        return False, plan.dup_counts, plan.dup_counts
    assert weights.is_cuda and weights.device == device
    assert weights.dtype in (torch.float32, torch.int32) and weights.is_contiguous()
    assert tuple(weights.shape) == (NvS,)
    assert weights.data_ptr() % 4 == 0, "weights tensor must be 4-byte aligned"
    w_user = weights.view(torch.int32)
    w_buf = ctx['weights_buf_local'].view(torch.int32)
    w_dst, w_src = (w_buf, w_user) if is_input else (w_user, w_buf)
    if w_dst.data_ptr() == w_src.data_ptr():
        return False, plan.dup_counts, plan.dup_counts
    return True, w_dst, w_src


@dsl_user_op
def load_vec(ptr: cute.Pointer, use_256b: bool, as_i32: bool = False, *, loc=None, ip=None):
    """Load one 32 B (``v4.b64`` / ``v8.b32``) or 16 B (``v4.b32``) vector via ``nvvm.load_ext``."""
    if use_256b:
        vty = (
            ir.VectorType.get([8], Int32.mlir_type, loc=loc)
            if as_i32 else
            ir.VectorType.get([4], Int64.mlir_type, loc=loc)
        )
    else:
        vty = ir.VectorType.get([4], Int32.mlir_type, loc=loc)
    return cute.arch.load(ptr, vty, loc=loc, ip=ip)


@dsl_user_op
def store_vec(ptr: cute.Pointer, val, *, loc=None, ip=None):
    """Store one 32 B or 16 B vector via ``nvvm.store_ext``."""
    cute.arch.store(ptr, val, loc=loc, ip=ip)


@cute.jit
def copy_striped(
    dst_ptr: cute.Pointer,
    src_ptr: cute.Pointer,
    unroll: cutlass.Constexpr,
    use_256b: cutlass.Constexpr,
):
    """Copy ``unroll`` warp-striped 32 B (stride 512 bf16) or 16 B (stride 256 bf16) vectors.

    Issues all ``unroll`` loads before any store to hold full in-flight volume.
    """
    stride = cutlass.const_expr(512 if use_256b else 256)
    if cutlass.const_expr(unroll == 1):
        store_vec(dst_ptr, load_vec(src_ptr, use_256b))
    elif cutlass.const_expr(unroll == 2):
        v0 = load_vec(src_ptr, use_256b)
        v1 = load_vec(src_ptr + stride, use_256b)
        store_vec(dst_ptr, v0)
        store_vec(dst_ptr + stride, v1)
    elif cutlass.const_expr(unroll == 4):
        v0 = load_vec(src_ptr, use_256b)
        v1 = load_vec(src_ptr + stride, use_256b)
        v2 = load_vec(src_ptr + 2 * stride, use_256b)
        v3 = load_vec(src_ptr + 3 * stride, use_256b)
        store_vec(dst_ptr, v0)
        store_vec(dst_ptr + stride, v1)
        store_vec(dst_ptr + 2 * stride, v2)
        store_vec(dst_ptr + 3 * stride, v3)


@cute.jit
def copy_weights(
    w_dst: cute.Tensor,
    w_src: cute.Tensor,
    NvS: cutlass.Constexpr,
    total_thr: cutlass.Constexpr,
    tid: Int32,
):
    """Copy ``NvS`` 4-byte routing weight words across the full-SM grid.

    Coalesced 4-byte accesses fill a 128-byte cache line per warp without
    requiring a separate kernel specialization for aligned inputs.
    """
    for i in cutlass.range(tid, NvS, total_thr, unroll=1):
        w_dst[i] = w_src[i]


@cute.jit
def copy_flat_1to1(
    dst_ptr: cute.Pointer,
    src_ptr: cute.Pointer,
    total_elems: cutlass.Constexpr,
    grid: cutlass.Constexpr,
    use_256b: cutlass.Constexpr,
    warp_idx: Int32,
    lane: Int32,
):
    """Flat contiguous 1:1 copy for the ``n_groups == 0`` path (no ``singleton_loffs`` read).

    Uses 16 active warps/CTA at 2048 B/warp (``u=2`` 256-bit or ``u=4`` 128-bit,
    32 KiB/SM in flight). This path remains valid when callers zero
    ``dup_counts`` without rebuilding ``singleton_loffs``.
    """
    active_warps = cutlass.const_expr(16)
    if warp_idx < active_warps:
        w_id = cute.arch.block_idx()[0] * active_warps + warp_idx
        tot_w = cutlass.const_expr(grid * active_warps)
        flat_256 = cutlass.const_expr(use_256b and total_elems >= 1024)
        flat_vec = cutlass.const_expr(16 if flat_256 else 8)
        flat_u = cutlass.const_expr(2 if flat_256 else 4)
        flat_chunk = cutlass.const_expr(32 * flat_vec * flat_u)  # 1024 bf16 = 2048 B
        total_chunks = cutlass.const_expr(total_elems // flat_chunk)
        for c in cutlass.range(w_id, total_chunks, tot_w, unroll=1):
            off = Int64(c) * Int64(flat_chunk) + Int64(lane * flat_vec)
            copy_striped(dst_ptr + off, src_ptr + off, flat_u, flat_256)
        rem_start = cutlass.const_expr(total_chunks * flat_chunk)
        rem_v16 = cutlass.const_expr((total_elems - rem_start) // 8)
        if cutlass.const_expr(rem_v16 > 0):
            t_id = w_id * 32 + lane
            tot_t = cutlass.const_expr(tot_w * 32)
            for vi in cutlass.range(t_id, rem_v16, tot_t, unroll=1):
                off = Int64(rem_start) + Int64(vi) * Int64(8)
                copy_striped(dst_ptr + off, src_ptr + off, 1, False)


@cute.jit
def copy_flat_vec_singletons(
    dst_ptr: cute.Pointer,
    src_ptr: cute.Pointer,
    singleton_loffs: cute.Tensor,
    n_singles: Int32,
    V: cutlass.Constexpr,
    H: cutlass.Constexpr,
    use_256b: cutlass.Constexpr,
    total_thr: cutlass.Constexpr,
    tid: Int32,
):
    """Copy singleton rows via 1D-flattened vectors (100% active lanes for any H % 8 == 0).

    The 128-bit path pairs two vectors per thread to keep 32 KiB/SM in flight.
    """
    total_s_vecs = Int64(n_singles) * Int64(V)
    if cutlass.const_expr(use_256b):
        vi = Int64(tid)
        while vi < total_s_vecs:
            r0 = singleton_loffs[Int32(vi // Int64(V))]
            off0 = Int64(r0) * Int64(H) + Int64(vi % Int64(V)) * Int64(16)
            store_vec(dst_ptr + off0, load_vec(src_ptr + off0, True))
            vi += Int64(total_thr)
    else:
        stride2 = Int64(total_thr * 2)
        vi = Int64(tid)
        while vi + Int64(total_thr) < total_s_vecs:
            v0, v1 = vi, vi + Int64(total_thr)
            off0 = Int64(singleton_loffs[Int32(v0 // Int64(V))]) * Int64(H) + Int64(v0 % Int64(V)) * Int64(8)
            off1 = Int64(singleton_loffs[Int32(v1 // Int64(V))]) * Int64(H) + Int64(v1 % Int64(V)) * Int64(8)
            x0 = load_vec(src_ptr + off0, False)
            x1 = load_vec(src_ptr + off1, False)
            store_vec(dst_ptr + off0, x0)
            store_vec(dst_ptr + off1, x1)
            vi += stride2
        if vi < total_s_vecs:
            off0 = Int64(singleton_loffs[Int32(vi // Int64(V))]) * Int64(H) + Int64(vi % Int64(V)) * Int64(8)
            store_vec(dst_ptr + off0, load_vec(src_ptr + off0, False))
