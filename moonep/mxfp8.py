"""Rowwise MXFP8 views and inline CuTe helpers for dispatch.

The public tensors use GEMM's 128x4 UE8M0 scale tiles. A transport record
contains H E4M3 bytes followed by this token's scale words and sector padding.
No record tensor is materialized on the input side.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8
import torch

from ._launch import fake_tensor


def payload_bytes(h):
    """Align each record to a 32-byte sector, including partial scale tiles."""
    if h <= 0 or h % 32:
        raise ValueError("MXFP8 requires a positive H divisible by 32")
    return h + (h // 32 + 31) // 32 * 32


def scale_shape(rows, h):
    return (rows + 127) // 128 * 128, (h + 127) // 128 * 4


def validate(pair, rows, h, device):
    if h % 32 or len(pair) != 2:
        raise ValueError("MXFP8 requires (data, scales) and H divisible by 32")
    data, scales = pair
    for tensor, dtype, shape in (
        (data, torch.float8_e4m3fn, (rows, h)),
        (scales, torch.uint8, scale_shape(rows, h)),
    ):
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or tensor.shape != shape
                or not tensor.is_contiguous() or tensor.device != device or tensor.data_ptr() % 4):
            raise ValueError(f"expected contiguous, 4-byte aligned MXFP8 {dtype} {shape} on {device}")


def data_alignment(hidden):
    """Select the input specialization. BF16 uses its original tensor signature."""
    if not isinstance(hidden, tuple):
        return None
    return 16 if hidden[0].data_ptr() % 16 == 0 else 4


def byte_views(pair):
    # Recast pointers inside CuTe. A byte-aligned storage base can have an
    # odd storage_offset even when the tensor's actual address is aligned.
    data, scales = pair
    return data.view(torch.uint8).view(-1).view(data.shape), scales.view(-1)


def signature(rows, h, alignment=16):
    padded, cols = scale_shape(rows, h)
    return (fake_tensor(Uint8, (rows, h), assumed_align=alignment),
            fake_tensor(Uint8, (padded * cols,), assumed_align=4))


def allocate_output(rows, h, device):
    data = torch.empty((rows, h), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty(scale_shape(rows, h), dtype=torch.uint8, device=device)
    return data, scales


@cute.jit
def scale_word_offset(row, group, num_groups: cutlass.Constexpr):
    # [row_tile, group, row % 32, row_in_tile // 32, 4 bytes]
    tile = Int64(row >> 7) * num_groups + group
    return tile * 128 + (row & 31) * 4 + ((row >> 5) & 3)


@cute.jit
def load_data_words(data, row, record, hidden_size: cutlass.Constexpr):
    """Read a 4B-aligned slice directly when the input cannot use 16B TMA/vector loads."""
    src = cute.recast_ptr(data.iterator, dtype=Int32) + Int64(row) * (hidden_size // 4)
    for word in cutlass.range(cute.arch.lane_idx(), hidden_size // 4, 32):
        record[word] = cute.arch.load(src + word, Int32)


@cute.jit
def load_scale_words(scales, row, hidden_size: cutlass.Constexpr):
    """One warp gathers the source token's UE8M0 words into registers."""
    groups = cutlass.const_expr((hidden_size + 127) // 128)
    count = cutlass.const_expr((groups + 31) // 32)
    src = cute.make_tensor(cute.recast_ptr(scales.iterator, dtype=Int32), cute.make_layout(cute.size(scales) // 4))
    words = cute.make_rmem_tensor(count, Int32)
    for i in cutlass.range_constexpr(count):
        group = i * 32 + cute.arch.lane_idx()
        words[i] = Int32(0)
        if group < groups:
            words[i] = src[scale_word_offset(row, group, groups)]
    return words


@cute.jit
def store_scale_words(words, record, hidden_size: cutlass.Constexpr):
    """Append the gathered words to this stage or GIN slot, including zero alignment words."""
    padded_groups = cutlass.const_expr((payload_bytes(hidden_size) - hidden_size) // 4)
    for i in cutlass.range_constexpr((padded_groups + 31) // 32):
        group = i * 32 + cute.arch.lane_idx()
        if group < padded_groups:
            record[hidden_size // 4 + group] = words[i]
