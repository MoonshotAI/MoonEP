"""Integer tables and stable warp selection used by the fused CuTe planner."""

from .exchange import ExchangeLayout

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
import torch

INF = 2147483647
PLAN_SMEM_WORDS = 49152
# Rank, expert, domain and quota columns. Each column is contiguous.
CAP, DELTA, PEAK, LARGEST, LENGTH, INVALID = range(6)
COUNT, SORTED, KEPT, CROSS, FAN = range(5)
NET, ROOM, IN, OUT = range(4)
SRC, DST, LABEL, AMOUNT = range(4)
NQ, OVERFLOW, POST_NEEDED = range(3)


@cute.jit
def matrix(ptr, offset: cutlass.Constexpr, n: cutlass.Constexpr, m: cutlass.Constexpr):
    return cute.make_tensor(ptr + offset, cute.make_layout((n, m), stride=(m, 1)))


@cute.jit
def key_min(a, b):
    same = cutlass.Boolean(True)
    choose = cutlass.Boolean(False)
    for j in cutlass.range_constexpr(len(a)):
        choose = choose | (same & (a[j] < b[j]))
        same = same & (a[j] == b[j])
    result = ()
    for j in cutlass.range_constexpr(len(a)):
        result = result + (Int32(a[j]) if choose else Int32(b[j]),)
    return result


@cute.jit
def warp_key(key):
    """Lexicographic min on signed columns. The last column resolves stable ties."""
    eligible = cutlass.Boolean(True)
    result = ()
    for j in cutlass.range_constexpr(len(key)):
        x = Int32(key[j])
        v = cute.arch.warp_redux_sync(x if eligible else Int32(INF), "min")
        eligible = eligible & (x == v)
        result = result + (v,)
    return result


@cute.jit
def pop_count(x):
    return Int32(cute.arch.popc(Uint32(x)))


@cute.jit
def warp_sum(x):
    return cute.arch.warp_redux_sync(Int32(x), "add")


@cute.jit
def warp_max(x):
    return cute.arch.warp_redux_sync(Int32(x), "max")


@cute.jit
def warp_min(x):
    return cute.arch.warp_redux_sync(Int32(x), "min")


@cute.jit
def warp_prefix(x):
    lane = cute.arch.lane_idx()
    for j in cutlass.range_constexpr(5):
        prev = cute.arch.shuffle_sync_up(x, 1 << j, mask_and_clamp=0)
        x = x + (prev if lane >= (1 << j) else Int32(0))
    return x


@cute.jit
def index_of(ids, rank, size, expert):
    i = Int32(0)
    while i < size:
        if ids[rank, i] == expert:
            i = size + i + 1
        else:
            i += 1
    return i - size - 1


@cute.jit
def append_receipt(rd, ids, amounts, rank, expert, n):
    length = rd[LENGTH, rank]
    j = index_of(ids, rank, length, expert)
    if j < 0:
        ids[rank, length] = expert
        amounts[rank, length] = n
        rd[LENGTH, rank] = length + 1
    else:
        amounts[rank, j] = amounts[rank, j] + n


@cute.jit
def remove_receipt(rd, ids, amounts, r, idx):
    size = rd[LENGTH, r] - 1
    for j in cutlass.range(idx, size, 1, unroll=1):
        ids[r, j] = ids[r, j + 1]
        amounts[r, j] = amounts[r, j + 1]
    rd[LENGTH, r] = size


@cute.jit
def has_recipient(mask, e, r):
    return ((Uint32(mask[e, r // 32]) >> Uint32(r % 32)) & Uint32(1)) != 0


@cute.jit
def write_rank_slots(rd, ed, ids, amounts, slots, copies, r, lane, width: cutlass.Constexpr):
    for tile in cutlass.range_constexpr((width + 31) // 32):
        slot = tile * 32 + lane
        if slot < width:
            e = r * width + slot
            slots[slot] = ed[KEPT, e]
            size = rd[LENGTH, r]
            if slot < size:
                e = ids[r, slot]
                pos = Int32(0)
                for j in cutlass.range(size, unroll=1):
                    pos += Int32(ids[r, j] < e)
                copies[pos] = e
                slots[width + pos] = amounts[r, slot]
            else:
                copies[slot] = -1
                slots[width + slot] = 0


def rail_scratch_words(width, slots):
    # Recipient bitmap and two per-expert arrays, per-rail loads, two counters.
    return width * slots * (2 + (width + 31) // 32) + width + 2


class PlanShape:
    """Workspace is private to a planner, and has no values to reset on the host."""

    def __init__(self, ranks, width, experts, capacity, multicast, *, blocks=None, threads=256):
        self.exchange = ExchangeLayout(ranks, width, experts)
        self.R, self.L, self.E, self.capacity = ranks, width, experts, capacity
        self.S, self.D = experts // ranks, ranks // width
        self.slot_unroll = min(self.S, 16)
        self.slot_mask = (1 << (self.S - 1).bit_length()) - 1
        self.Q = experts + 2 * ranks
        self.T = threads
        self.W = self.T // 32
        if blocks is None:
            blocks = max(4, ranks)
            if torch.cuda.is_available():
                blocks = min(
                    blocks,
                    torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count,
                )
        self.ctas = blocks
        self.multicast = multicast
        self.fields_r = 0
        self.fields_e = self.fields_r + 6 * ranks
        self.fields_b = self.fields_e + 5 * experts
        self.fields_q = self.fields_b + 4 * self.D
        self.ids = self.fields_q + 4 * self.Q
        self.amounts = self.ids + ranks * experts
        self.ctrl = self.amounts + ranks * experts
        rank_warps = (ranks + 31) // 32
        prepare_words = 4 * ranks + max(6 * max(self.W, rank_warps) + 8, 2 * self.D)
        self.domain_words = 5 * experts + 12 * ranks
        self.smem_words = max(
            self.domain_words,  # domain placement
            self.E + 2 * self.R + 5 * self.D,  # inter-domain quotas
            prepare_words,  # input validation and quota trim
        )
        self.words = self.ctrl + 3

    @cute.jit
    def placement_state(self, ptr):
        return (matrix(ptr, self.fields_r, 6, self.R), matrix(ptr, self.fields_e, 5, self.E),
                matrix(ptr, self.fields_b, 4, self.D), matrix(ptr, self.fields_q, 4, self.Q),
                matrix(ptr, self.ids, self.R, self.E), matrix(ptr, self.amounts, self.R, self.E),
                cute.make_tensor(ptr + self.ctrl, cute.make_layout(3)))
