"""A single cooperative CuTe launch from rank-local counts to placement and token routes."""

import functools

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Int32, Int64
from cutlass.cute.experimental import iket
import torch

from .._launch import compile_kernel, fake_tensor, is_pdl_supported
from ..nccl_ffi import as_comm, as_window, fake_comm
from .._common import (
    atom_add_release_gpu,
    grid_sync,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    ld_acquire_gpu_s32,
)
from .dsl_common import (
    CROSS,
    FAN,
    NQ,
    PLAN_SMEM_WORDS,
    matrix,
)
from .dsl_quotas import QuotaStages
from .dsl_receipts import ReceiptStages
from .exchange import HistogramExchange
from .routes import TokenRoutes


def _fake_topk(n, layout):
    if layout:
        shape, stride = zip(*layout)
        return fake_tensor(Int32, shape, stride=stride, assumed_align=4)
    return fake_tensor(Int32, (n,), assumed_align=4)


@cute.jit
def _token_order(topk):
    # CuTe scalar indices traverse the first mode fastest. PyTorch top-k traverses the last.
    if cutlass.const_expr(cute.rank(topk.layout) == 1 and topk.stride[0] == 1):
        return topk
    layout = cute.make_layout(tuple(reversed(topk.shape)), stride=tuple(Int64(s) for s in reversed(topk.stride)))
    return cute.make_tensor(topk.iterator, layout)


class _ExpertShards:
    def __init__(self, experts, ranks):
        self.experts, self.ranks = experts, ranks
        self.width = (experts + ranks - 1) // ranks
        self.uneven = experts % ranks != 0

    @cute.jit
    def local_count(self, rank):
        if cutlass.const_expr(self.uneven):
            return (rank + 1) * self.experts // self.ranks - rank * self.experts // self.ranks
        return self.width

    @cute.jit
    def slot(self, expert):
        if cutlass.const_expr(self.uneven):
            # Invert the shard boundaries floor(owner * experts / ranks).
            owner = ((expert + 1) * self.ranks - 1) // self.experts
            return owner * self.width + expert - owner * self.experts // self.ranks
        return expert

    @cute.jit
    def expert(self, slot):
        owner, local = slot // self.width, slot % self.width
        valid = (slot >= 0) & (local < self.local_count(owner))
        return owner * self.experts // self.ranks + local if valid else Int32(-1)

    @cute.jit
    def count(self, src, base, slot):
        if cutlass.const_expr(self.uneven):
            expert = self.expert(slot)
            value = Int32(0)
            if expert >= 0:
                value = src[base + expert]
            return value
        return src[base + slot]

    @cute.jit
    def write_seqlen(self, cu, rank, slot, end):
        if cutlass.const_expr(self.uneven):
            local = self.local_count(rank)
            if slot < local or slot >= self.width:
                row = slot if slot < self.width else local + slot - self.width
                cu[row] = end
        else:
            cu[slot] = end


@cute.jit
def wait_for_counts(ready, tid):
    if tid == 0:
        value = ld_acquire_gpu_s32(ready.toint().ir_value())
        while value == 0:
            value = ld_acquire_gpu_s32(ready.toint().ir_value())
    cute.arch.sync_threads()


class RdmaPlanningKernel(QuotaStages, HistogramExchange):
    def __init__(self, *shape, routing, gin_teams=None, real_experts=None, num_sms=None, device_index=None,
                 use_pdl=False, valid_prefix=False):
        self.use_pdl = use_pdl
        experts = shape[2]
        # The histogram and the concurrent domain solvers reuse the same SMEM.
        # Thread count also determines the route workspace allocated before JIT.
        budget = PLAN_SMEM_WORDS
        if device_index is not None or torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device_index)
            budget = min(budget, (props.shared_memory_per_block_optin - 1024) // 4)
            if num_sms is None:
                num_sms = min(max(4, shape[0]), props.multi_processor_count)
        plan_threads = 512 if (16 * (experts + 1) <= budget and routing[0] >= 16384) else 256
        super().__init__(*shape, blocks=num_sms, threads=plan_threads)
        self.shards = _ExpertShards(self.E if real_experts is None else real_experts, self.R)
        self.tokens = TokenRoutes(self.R, self.L, self.E, self.ctas, self.T, routing, self.shards, valid_prefix)
        # Only the solver CTAs place domains and overlap the GIN flush.
        self.solve_stage = ReceiptStages(
            *shape, blocks=self.tokens.solver_blocks, threads=self.T, gin_teams=gin_teams,
            smem_budget_words=budget,
        )
        self.gin_teams = self.solve_stage.gin_teams
        self.smem_words = max(
            self.solve_stage.smem_words,
            self.W * (self.E + 1),
            self.W * 128,
            6 * self.E,
            2 * self.T,
        )
        if self.smem_words > budget:
            raise ValueError(f"RDMA planning needs {4 * self.smem_words} bytes of shared memory, "
                             f"exceeding the {4 * budget}-byte budget")

    @cute.jit
    def __call__(self, src, quotas, global_counts, scratch, bar, alloc, copies, comm, window, window_offset: Int64,
                 epoch, route, num_routes: Int32, stream):
        network = (as_comm(comm), as_window(window), epoch.iterator, window_offset)
        self.kernel(src.iterator, quotas.iterator, global_counts.iterator, scratch.iterator, bar.iterator, alloc.iterator,
                    copies.iterator, network, (_token_order(route[0]), *(t.iterator for t in route[1:])),
                    num_routes).launch(
            grid=(self.ctas, 1, 1),
            block=(self.T, 1, 1),
            smem=4 * self.smem_words,
            cooperative=True,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, src_p, qp, gp, p, bar, ap, cp, network, route, num_routes: Int32):
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        src = cute.make_tensor(src_p, cute.make_layout(self.shards.experts))
        quotas = cute.make_tensor(qp, cute.make_layout(self.R))
        counts = cute.make_tensor(gp, cute.make_layout(self.E))
        state = self.placement_state(p)
        slots = matrix(ap, 0, self.R, 2 * self.S)
        copies = matrix(cp, 0, self.R, self.S)
        sp = utils.SmemAllocator().allocate_array(Int32, self.smem_words)
        blocks = cutlass.const_expr(self.tokens.solver_blocks)
        topk = route[0]
        dst = cute.make_tensor(route[1], cute.make_layout(self.tokens.N))
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        if bid < blocks:
            self.solve_blocks(sp, bar, state, slots, copies, counts, src, quotas, network, route, blocks)
        else:
            self.token_blocks(sp, bar, route, topk, dst, network, blocks, num_routes)
        grid_sync(bar, Int32(self.ctas), tid)
        # All cross-rank exchanges and grid barriers are complete; destinations
        # is purely local, so dispatch can overlap its launch and SMEM setup.
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()
        if (bid == 0) & (tid == 0):
            ready = cute.make_tensor(bar + 3, cute.make_layout(1))
            ready[0] = 0
        phase = iket.range_start("plan.destinations")
        self.tokens.destinations(sp, route[2], topk, dst, num_routes)
        iket.range_end(phase)

    @cute.jit
    def solve_blocks(self, sp, bar, state, slots, copies, counts, src, quotas, network,
                     route, blocks: cutlass.Constexpr):
        tid, bid = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        rd, ed, bd, q, ids, amounts, ctrl = state
        epoch = cute.make_tensor(network[2], cute.make_layout(1))[0] + Int64(1)
        recv = self.result_base(network[1], network[3])
        if cutlass.const_expr(not self.multicast):
            lsa_phase = iket.range_start("plan.reduce.lsa")
            if bid == 0:
                self.publish_counts(network, src, epoch)
            # The exchange CTA has observed every peer's published histogram.
            # Transfer the acquire to each reading CTA before using its LSA alias.
            grid_sync(bar + 1, Int32(blocks), tid)
            cute.arch.fence_proxy("alias")
            self.sum_peer_tile(sp, network[1], epoch, blocks, network[3])
            # Each writer bridges its output before the exchange CTA sends it.
            cute.arch.fence_proxy("alias")
            grid_sync(bar + 1, Int32(blocks), tid)
            iket.range_end(lsa_phase)
        if bid == 0:
            phase = iket.range_start("plan.reduce")
            self.exchange_counts(network, src, epoch, not self.multicast)
            # Publish the completed domain totals and rail rows locally.
            # The token subgroup performs the LSA handoff while placement runs.
            cute.arch.sync_threads()
            if tid == 0:
                atom_add_release_gpu((bar + 3).toint().ir_value(), Int32(epoch & Int64(1)) + 1)
            iket.range_end(phase)
        else:
            for e in cutlass.range((bid - 1) * self.T + tid, self.E, (blocks - 1) * self.T):
                ed[FAN, e] = 0
                ed[CROSS, e] = 0
            raw = route[2] + self.tokens.tiles * self.E
            masks = cute.make_tensor(raw + 4 * self.E, cute.make_layout(self.E * self.tokens.mask_words))
            for j in cutlass.range((bid - 1) * self.T + tid, self.E * self.tokens.mask_words, (blocks - 1) * self.T):
                masks[j] = 0
            if (bid == 1) & (tid == 0):
                cursor = cute.make_tensor(route[2] + self.tokens.cursor, cute.make_layout(1))
                cursor[0] = 0
        solver_bar = bar + 1
        # The exchange CTA publishes all counts. Other solver CTAs can
        # start on that release independently of each other's initialization.
        if bid != 0:
            wait_for_counts(bar + 3, tid)
        for r in cutlass.range(bid * self.W + cute.arch.warp_idx(), self.R, blocks * self.W):
            self.owner_stats(rd, ed, counts, r, network, epoch, recv, quotas)
        grid_sync(solver_bar, Int32(blocks), tid)
        if bid == 0:
            if tid == 0:
                sequence = cute.make_tensor(network[2], cute.make_layout(1))
                sequence[0] = epoch
            phase = iket.range_start("plan.quotas")
            self.prepare(sp, rd, ed, bd, q, ctrl, self.tokens.valid_prefix)
            if cutlass.const_expr(self.D > 1):
                if ctrl[NQ] < 0:
                    self.domain_quotas(sp, rd, ed, bd, q, ctrl)
            iket.range_end(phase)
        grid_sync(solver_bar, Int32(blocks), tid)
        rail_comm = network[0] if cutlass.const_expr(self.D > 1) else None
        self.solve_stage.finish_placement(sp, solver_bar, state, rail_comm)
        self.tokens.layout(sp, solver_bar, state, slots, copies, network[0].rank, route, blocks)

    @cute.jit
    def token_blocks(self, sp, bar, route, topk, dst, network, blocks: cutlass.Constexpr, num_routes):
        tid = cute.arch.thread_idx()[0]
        phase = iket.range_start("plan.ordinals")
        self.tokens.local_ordinals(sp, route, topk, dst, self.ctas, blocks, num_routes)
        if cute.arch.block_idx()[0] == blocks:
            wait_for_counts(bar + 3, tid)
            if cutlass.const_expr(self.D > 1):
                self.lsa_ready(network[0])
        # Publish every ordinal tile and the leader CTA's handoff. At D == 1,
        # publish_counts already fenced & synced LSA scratch across the domain,
        # so source_prefix reads peer counts directly with a single alias bridge.
        grid_sync(bar + 2, Int32(self.ctas - blocks), tid, blocks)
        if cutlass.const_expr(self.D == 1):
            cute.arch.fence_proxy("alias")
        bank = cute.make_tensor(bar + 3, cute.make_layout(1))[0] - 1
        self.tokens.source_prefix(sp, route, network[0], network[1], Int64(bank), self.ctas, self.T, blocks,
                                  network[3])
        # Stripe tiles while the solver is still constructing replica intervals.
        grid_sync(bar + 2, Int32(self.ctas - blocks), tid, blocks)
        base = self.result_base(network[1], network[3])
        totals = cute.make_tensor(base + self.exchange.results + 3 * bank * self.exchange.stride,
                                  cute.make_layout(self.E))
        self.tokens.stripe(sp, totals, route[2], dst, self.ctas, blocks, num_routes)
        iket.range_end(phase)


@functools.lru_cache(None)
def compile_plan(ranks, width, experts, capacity, gin_teams, multicast, device_index, routing, real_experts=None,
                 num_sms=None, valid_prefix=False):
    k = RdmaPlanningKernel(ranks, width, experts, capacity, multicast, routing=routing, gin_teams=gin_teams,
                           real_experts=real_experts, num_sms=num_sms, device_index=device_index,
                           use_pdl=is_pdl_supported(device_index), valid_prefix=valid_prefix)

    def i32(*shape):
        return fake_tensor(Int32, shape, assumed_align=4)

    n, _, nvs = routing[:3]
    topk = _fake_topk(n, routing[4] if len(routing) > 4 else ())
    cu = i32(cute.sym_int()) if k.shards.uneven else i32(2 * k.S)
    route = (topk, i32(n), i32(k.tokens.words), cu, i32(2 * k.S, 2), i32(nvs), i32(2))
    return compile_kernel(k, i32(k.shards.experts), i32(ranks), i32(experts), i32(k.words), i32(4), i32(ranks, 2 * k.S),
                          i32(ranks, k.S), fake_comm(), Int64(0), Int64(0),
                          fake_tensor(Int64, (1,), assumed_align=8), route, Int32(0))


def launch(planner, counts, histogram, *, output, routing, route_tensors, quotas=None, num_valid_tokens=None):
    with torch.cuda.device(counts.device):
        return _launch_on_device(planner, counts, histogram, output, routing, route_tensors,
                                 quotas=quotas, num_valid_tokens=num_valid_tokens)


def _launch_on_device(planner, counts, histogram, output, routing, route_tensors, quotas=None, num_valid_tokens=None):
    r, e = output.experts_to_copy.shape[0], histogram.experts
    if histogram.comm_arg is None:
        raise RuntimeError("RDMA histogram has been closed")
    if quotas is None:
        quotas = planner.default_quotas
    # Specialize on the mode, not on each batch length. Keep the capacity-sized workspace.
    valid_prefix = num_valid_tokens is not None
    num_routes = num_valid_tokens * routing[1] if valid_prefix else routing[0]
    native = compile_plan(r, output.domain_size, e, planner.capacity, histogram.gin_teams,
                          histogram.transport.lsa_multimem_enabled, counts.device.index, routing,
                          counts.numel(), planner.num_sms, valid_prefix)

    tensors = (counts, quotas, planner.global_counts, planner.workspace, planner.barrier,
               output.slot_counts, output.experts_to_copy)
    native(*tensors, histogram.comm_arg, histogram.buffer.window_handle,
           int(histogram.buffer.offset), histogram.epoch, route_tensors, num_routes)
    return output
