"""NVLink reduction and same-rail GIN exchange for the fused planner."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cute.experimental import iket
import nccl.core.device.cute as device

from .._common import device_trap


@dsl_user_op
def _multimem_sum4(addr, *, loc=None, ip=None):
    values = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [addr],
        "multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0,$1,$2,$3},[$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), values, [j], loc=loc, ip=ip)) for j in range(4))


@cute.jit
def flush_rail_contexts(comm, teams: cutlass.Constexpr):
    warp = cute.arch.warp_idx()
    if warp < teams:
        gin = comm.gin(device.GinBackendMask.ALL, warp, resource_sharing_mode=device.GinResourceSharingMode.CTA)
        gin.flush(device.warp(), device.MemoryOrder.ACQUIRE)


class ExchangeLayout:
    def __init__(self, ranks, width, experts):
        self.domains = ranks // width
        self.stride = (experts + 3) // 4 * 4
        # Two send banks, two sets of incoming rows, two integer/FP32 LSA banks.
        # Routed messages carry adjacent raw and domain-total rows.
        self.packet = 2 * self.stride
        self.scratch = (2 + 2 * self.domains) * self.packet
        self.results = self.scratch + 4 * self.stride
        self.words = self.results + 6 * self.stride


class HistogramExchange:
    shards = None  # Standalone histogram exchange accepts a rectangular source row.

    @staticmethod
    def _window_offset(network):
        return network[3] if len(network) > 3 else Int64(0)

    @cute.jit
    def lsa_ready(self, comm):
        cute.arch.fence_proxy("alias")
        join = device.lsa_default(
            device.cta(), comm, index=0, multimem=self.multicast, mm_handle=comm.lsa_multimem
        )
        join.sync(device.cta(), device.MemoryOrder.ACQ_REL)
        join.destroy()

    @cute.jit
    def lsa_integer_count(self, window, scratch_off, e):
        # Keep peer lookups in constant-size tiles so a whole large domain
        # does not have to be inlined for every expert load.
        tile_size = cutlass.const_expr(min(self.L, 64))
        total = Uint64(0)
        for tile in cutlass.range((self.L + tile_size - 1) // tile_size, unroll=1):
            for i in cutlass.range_constexpr(tile_size):
                peer = tile * tile_size + i
                if peer < self.L:
                    addr = window.lsa_pointer(scratch_off, peer)
                    row = cute.make_tensor(cute.make_ptr(Uint32, addr, cute.AddressSpace.gmem, assumed_align=16),
                                           cute.make_layout(self.exchange.stride))
                    total += Uint64(row[e])
        return Int32(Uint32(total)) if total <= Uint64(2147483647) else Int32(-1)

    @cute.jit
    def lsa_sum(self, comm, window, scratch_off, source):
        stride = cutlass.const_expr(self.exchange.stride)
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.multicast):
            mm = cute.make_ptr(
                Float32,
                window.lsa_multimem_pointer(scratch_off + stride * 4, comm),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            for j in cutlass.range_constexpr((self.E + 4 * self.T - 1) // (4 * self.T)):
                begin = 4 * (j * self.T + tid)
                if begin < self.E:
                    sums = _multimem_sum4((mm + begin).toint().ir_value())
                    for k in cutlass.range_constexpr(4):
                        # Below 2**24 every partial sum of nonnegative integers is
                        # exactly representable in FP32. At the boundary reread the
                        # original unsigned integers, including malformed negative inputs.
                        f = sums[k]
                        if cutlass.const_expr(self.R * self.capacity <= 1 << 24):
                            source[begin + k] = Int32(f)
                        elif f < Float32(16777216):
                            source[begin + k] = Int32(f)
                        else:
                            source[begin + k] = self.lsa_integer_count(window, scratch_off, begin + k)
        else:
            for j in cutlass.range_constexpr((self.E + self.T - 1) // self.T):
                e = j * self.T + tid
                if e < self.E:
                    source[e] = self.lsa_integer_count(window, scratch_off, e)

    @cute.jit
    def exchange_rail(self, comm, window, epoch, base_off=Int64(0)):
        stride = cutlass.const_expr(self.exchange.packet)
        bank = Int32(epoch & Int64(1))
        domain = comm.rank // self.L
        warp = cute.arch.warp_idx()
        cute.arch.fence_proxy("alias")
        cute.arch.sync_threads()
        stage = iket.range_start("plan.reduce.rdma")
        if cutlass.const_expr(self.D > 1):
            teams = cutlass.const_expr(self.gin_teams)
            rail_team = comm.team_rail
            if warp < teams:
                gin = comm.gin(
                    device.GinBackendMask.ALL, warp, resource_sharing_mode=device.GinResourceSharingMode.CTA
                )
                w = device.warp()
                dst = window.tensor(
                    Int32,
                    cute.make_layout(self.exchange.packet),
                    offset=base_off + (Int64(2) + Int64(bank) * self.D + domain) * stride * 4,
                )
                send = window.tensor(
                    Int32,
                    cute.make_layout(self.exchange.packet),
                    offset=base_off + Int64(bank) * stride * 4,
                )
                for j in cutlass.range(warp, self.D - 1, teams):
                    gin.put(
                        rail_team,
                        (domain + 1 + j) % self.D,
                        window,
                        dst,
                        window,
                        send,
                        w,
                        is_signal=True,
                        signal_id=domain,
                    )
                for j in cutlass.range(warp, self.D - 1, teams):
                    gin.wait_signal(
                        w,
                        signal=(domain + self.D - 1 - j) % self.D,
                        least=epoch,
                        ord=device.MemoryOrder.ACQUIRE,
                    )
        # The following release/barrier transfers these acquires to
        # the threads that read the received rows.
        cute.arch.sync_threads()
        cute.arch.fence_proxy("alias")
        iket.range_end(stage)

    @cute.jit
    def flush_rail(self, comm):
        if cutlass.const_expr(self.D > 1):
            flush_rail_contexts(comm, self.gin_teams)

    @cute.jit
    def publish_counts(self, network, src, epoch):
        comm, window = network[0], network[1]
        base_off = self._window_offset(network)
        tid = cute.arch.thread_idx()[0]
        bank = Int32(epoch & Int64(1))
        stride = cutlass.const_expr(self.exchange.stride)
        scratch_off = base_off + Int64(self.exchange.scratch + 2 * bank * stride) * 4
        local = window.tensor(Uint32, cute.make_layout(stride), offset=scratch_off)
        floats = window.tensor(Float32, cute.make_layout(stride), offset=scratch_off + stride * 4)
        source = window.tensor(Int32, cute.make_layout(stride),
                               offset=base_off + Int64(bank) * self.exchange.packet * 4)
        for e in cutlass.range(tid, stride, self.T):
            value = Int32(0)
            if e < self.E:
                if cutlass.const_expr(self.shards is None):
                    value = src[e]
                else:
                    value = self.shards.count(src, 0, e)
                if Uint32(value) > Uint32(self.capacity):
                    device_trap()
            source[e] = value
            local[e] = Uint32(value)
            if cutlass.const_expr(self.multicast):
                floats[e] = Float32(Uint32(value))
        self.lsa_ready(comm)
        return source, scratch_off

    @cute.jit
    def sum_peer_tile(self, sp, window, epoch, blocks: cutlass.Constexpr, base_off=Int64(0)):
        # A CTA owns 128 adjacent expert counts. Its warps read disjoint peers
        # and reduce their partial rows in CTA-local shared memory.
        lane, warp = cute.arch.lane_idx(), cute.arch.warp_idx()
        tid, bid = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        bank = Int32(epoch & Int64(1))
        stride = cutlass.const_expr(self.exchange.stride)
        offset = base_off + Int64(self.exchange.scratch + 2 * bank * stride) * 4
        totals = window.tensor(Int32, cute.make_layout(stride),
                               offset=base_off + Int64(bank * self.exchange.packet + stride) * 4)
        partial = cute.make_tensor(sp, cute.make_layout((self.W, 128), stride=(128, 1)))
        for tile in cutlass.range(bid, (self.E + 127) // 128, blocks):
            first = tile * 128 + lane * 4
            # Source rows are padded to four words. Each count is validated
            # against capacity, and R * capacity fits in a signed int32.
            accum = cute.make_rmem_tensor(4, Uint32)
            accum.fill(0)
            if first < self.E:
                groups = cutlass.const_expr((self.L + self.W - 1) // self.W)
                for group in cutlass.range(groups, unroll=min(16, groups)):
                    peer = group * self.W + warp
                    if peer < self.L:
                        ptr = cute.make_ptr(Uint32, window.lsa_pointer(offset, peer),
                                            cute.AddressSpace.gmem, assumed_align=16)
                        values = cute.make_rmem_tensor(4, Uint32)
                        cute.autovec_copy(cute.make_tensor(ptr + first, cute.make_layout(4)), values)
                        for i in cutlass.range_constexpr(4):
                            accum[i] += values[i]
            for i in cutlass.range_constexpr(4):
                partial[warp, lane * 4 + i] = Int32(accum[i])
            cute.arch.sync_threads()
            e = tile * 128 + tid
            if (tid < 128) & (e < self.E):
                total = Int32(0)
                for w in cutlass.range_constexpr(self.W):
                    total += partial[w, tid]
                totals[e] = total
            cute.arch.sync_threads()

    @cute.jit
    def exchange_counts(self, network, src, epoch, domain_ready: cutlass.Constexpr = False):
        comm, window = network[0], network[1]
        base_off = self._window_offset(network)
        tid = cute.arch.thread_idx()[0]
        bank = Int32(epoch & Int64(1))
        stride = cutlass.const_expr(self.exchange.stride)
        stage = iket.range_start("plan.reduce.publish")
        if cutlass.const_expr(domain_ready):
            source = window.tensor(Int32, cute.make_layout(stride),
                                   offset=base_off + Int64(bank) * self.exchange.packet * 4)
        else:
            source, scratch_off = self.publish_counts(network, src, epoch)
        domain_counts = window.tensor(Int32, cute.make_layout(stride),
                                      offset=base_off + Int64(bank * self.exchange.packet + stride) * 4)
        if cutlass.const_expr(not domain_ready):
            self.lsa_sum(comm, window, scratch_off, domain_counts)
        self.exchange_rail(comm, window, epoch, base_off)
        # Solver CTAs consume the all-domain sum immediately. The token
        # subgroup publishes same-rail totals across LSA while placement runs.
        domain = comm.rank // self.L
        rows = cute.make_tensor(self.result_base(window, base_off), cute.make_layout(self.exchange.words))
        base = self.exchange.results + 3 * bank * stride
        for e in cutlass.range(tid, self.E, self.T):
            total = Int32(Uint32(domain_counts[e]))
            rail = Int32(Uint32(source[e]))
            earlier = Int32(0)
            for d in cutlass.range_constexpr(self.D):
                if d != domain:
                    off = (2 + bank * self.D + d) * self.exchange.packet
                    raw = Int32(Uint32(rows[off + e]))
                    total += Int32(Uint32(rows[off + stride + e]))
                    rail += raw
                    if d < domain:
                        earlier += raw
            rows[base + e] = total
            rows[base + stride + e] = earlier
            rows[base + 2 * stride + e] = rail
        # Remote LSA readers use different virtual mappings. Bridge on
        # every writer before the local release signals the token subgroup.
        cute.arch.fence_proxy("alias")
        iket.range_end(stage)

    @cute.jit
    def result_base(self, window, base_off=Int64(0)):
        return cute.make_ptr(Int32, window.local_pointer(base_off), cute.AddressSpace.gmem, assumed_align=16)

    @cute.jit
    def read_count(self, base, network, epoch, e):
        bank = Int32(epoch & Int64(1))
        stride = cutlass.const_expr(self.exchange.stride)
        rows = cute.make_tensor(base, cute.make_layout(self.exchange.words))
        return rows[self.exchange.results + 3 * bank * stride + e]
