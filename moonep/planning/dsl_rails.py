"""Choose the 0/1 local two-stage forwarding flag for each expert from the final copy table."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32

from .._common import ctz_b32
from .dsl_common import (INF, has_recipient, matrix, pop_count, rail_scratch_words, warp_max, warp_min, warp_sum)
from .dsl_receipts import ReceiptStages


@cute.jit
def rail_join(threads: cutlass.Constexpr):
    if cutlass.const_expr(threads == 32):
        cute.arch.sync_warp()
    else:
        cute.arch.sync_threads()


@cute.jit
def local_two_stage(sp, copies, two_stage, bid, tid, blocks: cutlass.Constexpr, threads: cutlass.Constexpr,
                    domains: cutlass.Constexpr, width: cutlass.Constexpr, slots: cutlass.Constexpr):
    lane = cute.arch.lane_idx()
    warp = tid // 32
    experts_total = cutlass.const_expr(domains * width * slots)
    experts = cutlass.const_expr(width * slots)
    words = cutlass.const_expr((width + 31) // 32)
    local = matrix(sp, 0, experts, words)
    flags = cute.make_tensor(sp + experts * words, cute.make_layout(experts))
    candidates = cute.make_tensor(sp + experts * (words + 1), cute.make_layout(experts))
    writes = cute.make_tensor(sp + experts * (words + 2), cute.make_layout(width))
    control = cute.make_tensor(writes.iterator + width, cute.make_layout(2))

    # A local fanout can change only the write loads in its owner's domain.
    # Give each domain to one CTA, including every expert with zero replicas.
    for domain in cutlass.range(bid, domains, blocks):
        start = domain * experts
        for i in cutlass.range(tid, experts, threads):
            flags[i] = 0
            for w in cutlass.range_constexpr(words):
                local[i, w] = 0
        for r in cutlass.range(tid, width, threads):
            writes[r] = 0
        if tid < 2:
            control[tid] = 0
        rail_join(threads)

        for j in cutlass.range(tid, experts_total, threads):
            target = j // slots
            i = copies[target, j % slots] - start
            if (i >= 0) & (i < experts):
                if target // width == domain:
                    rail = target % width
                    cute.arch.atomic_or(
                        local.iterator + i * words + rail // 32,
                        Uint32(1) << Uint32(rail % 32),
                        scope="cta",
                    )
                else:
                    cute.arch.atomic_or(flags.iterator + i, Uint32(1), scope="cta")
        rail_join(threads)

        for i in cutlass.range(tid, experts, threads):
            crossing = flags[i] != 0
            fan = Int32(0)
            for w in cutlass.range_constexpr(words):
                fan += pop_count(Uint32(local[i, w]))
            flag = Int32(0)
            if not crossing and fan > 1:
                flag = Int32(1)
                slot = cute.arch.atomic_add(control.iterator, Int32(1), scope="cta")
                candidates[slot] = fan * experts + i
                for w in cutlass.range_constexpr(words):
                    bits = Uint32(local[i, w])
                    while bits != 0:
                        r = w * 32 + ctz_b32(bits)
                        cute.arch.atomic_add(writes.iterator + r, Int32(1), scope="cta")
                        bits &= bits - Uint32(1)
            if crossing | (fan > 0):
                cute.arch.atomic_add(writes.iterator + i // slots, Int32(1), scope="cta")
            flags[i] = flag
        rail_join(threads)

        # Most inputs keep all multicast weights on their recipients. If none
        # would move at the initial loads, the ordered scan also makes no moves.
        n = control[0]
        for j in cutlass.range(tid, n, threads):
            key = candidates[j]
            i = key % experts
            peak = Int32(-1)
            ties = Int32(0)
            for w in cutlass.range_constexpr(words):
                bits = Uint32(local[i, w])
                while bits != 0:
                    load = writes[w * 32 + ctz_b32(bits)]
                    if load > peak:
                        peak = load
                        ties = Int32(1)
                    elif load == peak:
                        ties += 1
                    bits &= bits - Uint32(1)
            cost = writes[i // slots] + key // experts
            if (cost < peak) | ((cost == peak) & (ties > 1)):
                cute.arch.atomic_or(control.iterator + 1, Uint32(1), scope="cta")
        rail_join(threads)

        if (warp == 0) & (control[1] != 0):
            last = Int32(-1)
            for _ in cutlass.range(n, unroll=1):
                best = Int32(INF)
                for j in cutlass.range(lane, n, 32):
                    key = candidates[j]
                    if key > last:
                        best = min(best, key)
                last = warp_min(best)
                i = last % experts
                owner = i // slots
                peak = Int32(-1)
                for r in cutlass.range(lane, width, 32):
                    if has_recipient(local, i, r):
                        peak = max(peak, writes[r])
                peak = warp_max(peak)
                ties = Int32(0)
                for r in cutlass.range(lane, width, 32):
                    ties += Int32(has_recipient(local, i, r) & (writes[r] == peak))
                ties = warp_sum(ties)
                cost = writes[owner] + last // experts
                if (cost < peak) | ((cost == peak) & (ties > 1)):
                    cute.arch.sync_warp()
                    if lane == 0:
                        flags[i] = Int32(0)
                        writes[owner] = cost
                    for r in cutlass.range(lane, width, 32):
                        if has_recipient(local, i, r):
                            writes[r] = writes[r] - 1
                    cute.arch.sync_warp()
        rail_join(threads)
        for i in cutlass.range(tid, experts, threads):
            two_stage[start + i] = flags[i]
        rail_join(threads)


class RailStages(ReceiptStages):
    def __init__(self, *shape, **kwargs):
        super().__init__(*shape, **kwargs)
        # The dense rail bitmap for a very wide domain can exceed a CTA's
        # shared memory. Give each active CTA a private workspace arena when needed.
        rail_words = rail_scratch_words(self.L, self.S)
        self.rail_stride = rail_words if rail_words > self.smem_words else 0
        self.words = self.ctrl + 3 + min(self.ctas, self.D) * self.rail_stride

    @cute.jit
    def rails(self, sp, copies, two_stage, workspace):
        if cutlass.const_expr(self.rail_stride != 0):
            sp = workspace + self.ctrl + 3 + cute.arch.block_idx()[0] * self.rail_stride
        local_two_stage(sp, copies, two_stage, cute.arch.block_idx()[0], cute.arch.thread_idx()[0],
                        self.ctas, self.T, self.D, self.L, self.S)
