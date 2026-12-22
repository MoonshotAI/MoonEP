"""RDMA combine ordering, drain and CUDA Graph replay across NCCL LSA teams.

Run with:
    NCCL_LSA_TEAM_SIZE=2 torchrun --standalone --nproc_per_node=4 -m pytest -s tests/test_rdma_combine.py
"""

import time
from contextlib import ExitStack

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertPool, ExpertSpec
from moonep.transport import CommTransport
from tests.kernel_test_utils import assert_all_ranks, assert_kernel_graph_all_ranks, assert_tensor_equal_all_ranks


@pytest.fixture(scope="module")
def rdma_num_contexts(rdma_comm):
    if rdma_comm.n_lsa_teams == 1:
        pytest.skip("requires multiple NCCL LSA teams")
    return 1 if rdma_comm.team_lsa.n_ranks == 1 else 5


def _rdma_routes(tokens, choices, experts, rank, world, iteration):
    generator = torch.Generator(device="cuda").manual_seed(3100 + iteration * world + rank)
    per_rank = experts // world
    upper = experts if iteration % 3 == 0 else per_rank
    routes = torch.randint(upper, (tokens, choices), dtype=torch.int32,
                           device="cuda", generator=generator)
    if iteration % 3 == 2:
        routes += rank * per_rank
    counts = torch.bincount(routes.flatten(), minlength=experts).to(torch.int32)
    return routes, counts


def _rdma_reference(ctx, plan, expert_output, weights, local):
    """Independent rank-then-domain BF16 rounding, including duplicate choices."""
    world, tokens, hidden, choices, capacity = (ctx[k] for k in ("R", "S", "H", "K", "NvS"))
    gathered = torch.empty((world * capacity, hidden), dtype=torch.bfloat16, device="cuda")
    dist.all_gather_into_tensor(gathered, expert_output)
    dst = plan.dst.reshape(tokens, choices)
    raw = torch.where(dst < 0, -dst - 1, dst).long()
    values = [gathered[raw[:, choice]].float() for choice in range(choices)]
    total = torch.zeros((tokens, hidden), dtype=torch.float32, device="cuda")
    for domain in range(world // local):
        domain_sum = torch.zeros_like(total)
        for rank in range(domain * local, (domain + 1) * local):
            rank_sum = torch.zeros_like(total)
            for choice in range(choices):
                rank_sum.add_(torch.where((raw[:, choice] // capacity == rank)[:, None],
                                          values[choice], 0.0))
            domain_sum.add_(rank_sum.to(torch.bfloat16).float())
        total.add_(domain_sum.to(torch.bfloat16).float())
    expected_weights = None
    if weights is not None:
        all_weights = torch.empty(world * capacity, dtype=torch.float32, device="cuda")
        dist.all_gather_into_tensor(all_weights, weights)
        expected_weights = all_weights[raw]
    return total.to(torch.bfloat16), expected_weights


def _check_rdma_result(output, weights, expected):
    correct = torch.equal(output, expected[0])
    correct = correct and (weights is None) == (expected[1] is None)
    if weights is not None and expected[1] is not None:
        correct = correct and torch.equal(weights, expected[1])
    verdict = torch.tensor(int(correct), dtype=torch.int32, device="cuda")
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
    assert verdict.item(), "RDMA combine differs from the hierarchical reference"


@pytest.mark.rdma_smoke
@pytest.mark.parametrize("tokens,hidden,choices,last_tokens", [
    (48, 128, 1, 0),
    (48, 128, 1, 24),
    (1026, 512, 4, 0),  # Two lanes, duplicate choices, a full batch and a partial tail.
])
def test_rdma_combine_switches_weight_mode(rdma_comm, rdma_num_contexts, tokens, hidden, choices, last_tokens):
    """All ranks switch together, including a rank with zero local quota."""
    rank, world = rdma_comm.rank, rdma_comm.nranks
    if world not in (2, 4):
        pytest.skip("requires two or four ranks")
    experts = 2 * world
    last = world - 1
    # Keep the same capacity (and compiled kernels) for both quota cases.
    quotas = [world * tokens * choices // last] * last + [last_tokens * choices]
    buffer = Buffer(tokens, hidden, choices, experts, world, num_sms=4, token_padding=1,
                    token_quotas=quotas, num_contexts=rdma_num_contexts,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)),
                    grad=None, explicitly_destroy=True)
    try:
        # At LSA width 2, rank 1 routes to rank 2 via rank 3 even when
        # rank 3 has no expert rows of its own.
        rows = torch.arange(tokens, dtype=torch.int32, device="cuda")
        if rank == last:
            owners = rows % last
            owners[:last_tokens] = last
        else:
            owners = torch.full_like(rows, (rank + 1) % last)
        routes = (2 * owners[:, None]).expand(-1, choices).contiguous()
        counts = torch.bincount(routes.flatten(), minlength=experts).int()
        ids = (rows + rank * tokens + 1).view(tokens, 1)
        columns = torch.arange(hidden, dtype=torch.int32, device="cuda")
        x = ((ids + columns) % 251 + 1).bfloat16()
        weights = ids.float() * choices + torch.arange(choices, device="cuda")
        data, local_weights, ends, plan = buffer.dispatch(x, weights, routes, counts)
        raw = torch.where(plan.dst >= 0, plan.dst, -plan.dst - 1)
        assert_tensor_equal_all_ranks("destination ranks", raw.view_as(routes) // plan.NvS,
                                      owners[:, None].expand_as(routes), rank, world)

        # Reuse the same plan and packet windows. The final gather must
        # return current weights after two hidden-only calls.
        received = int(ends[-1])
        for step, weighted in enumerate((True, False, False, True), 1):
            data[:received].neg_()
            local_weights[:received].add_(300)
            supplied = local_weights if weighted else None
            output, gathered, handle = buffer.combine(plan, data, supplied, async_finish=step % 2 == 0)
            if handle is not None:
                handle.wait()
            expected = weights + step * 300 if weighted else None
            _check_rdma_result(output, gathered, (x * (-choices if step % 2 else choices), expected))
    finally:
        buffer.destroy()


def test_rdma_combine_wide_rows(rdma_comm):
    """Exercise both collective weight modes near the shared memory limit."""
    rank, world = rdma_comm.rank, rdma_comm.nranks
    if world not in (2, 4) or rdma_comm.n_lsa_teams == 1:
        pytest.skip("requires two or four ranks across multiple LSA teams")
    capacity = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    minimum = torch.tensor(capacity, device="cuda")
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    if minimum.item() < 232_448:
        pytest.skip("wide rows require 227 KiB of opt-in shared memory per block")
    if rdma_comm.team_lsa.n_ranks == 1:
        tokens, hidden, choices, sms = 32, 38464, 1, None
    else:
        tokens, hidden, choices, sms = 1024, 38416, 2, 4
    experts = 2 * world
    buffer = Buffer(tokens, hidden, choices, experts, world, num_sms=sms, token_padding=8,
                    num_contexts=1, weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)),
                    grad=None, explicitly_destroy=True)
    try:
        # Fail together before a peer can enter LSA/GIN and wait for a rank
        # whose weighted kernel exceeds its shared memory budget.
        combine = buffer._require_ctx()["rdma_combine"]
        error = None
        try:
            for weighted in (False, True):
                combine.compiled_kernels(weighted)
        except (ValueError, RuntimeError) as exc:
            error = str(exc)
        assert_all_ranks(error is None, rank, world, "wide combine compilation", error)

        peer = (rank + world // 2) % world
        routes = torch.full((tokens, choices), 2 * peer, dtype=torch.int32, device="cuda")
        counts = torch.bincount(routes.flatten(), minlength=experts).int()
        generator = torch.Generator(device="cuda").manual_seed(6200 + rank)
        x = torch.empty((tokens, hidden), dtype=torch.bfloat16, device="cuda").random_(-3, 4, generator=generator)
        weights = torch.arange(tokens * choices, dtype=torch.float32, device="cuda").view_as(routes)
        weights.add_(rank * tokens * choices + 1)
        data, local_weights, _, plan = buffer.dispatch(x, weights, routes, counts)
        for supplied in (local_weights, None):
            output, gathered, _ = buffer.combine(plan, data, supplied)
            expected = weights if supplied is not None else None
            _check_rdma_result(output, gathered, (x * choices, expected))
    finally:
        buffer.destroy()


@pytest.mark.rdma_smoke
def test_shared_transport_interleaved_combine(dist_env):
    """Opposite ranks reach different Buffers first, despite identical submission order."""
    rank, world = dist_env
    if world < 2:
        pytest.skip("requires a peer")
    peer = (rank + 1) % world
    hidden = torch.zeros((8, 128), dtype=torch.bfloat16, device="cuda")
    topk = torch.full((8, 1), 2 * peer, dtype=torch.int32, device="cuda")
    counts = torch.bincount(topk.flatten(), minlength=2 * world).int()
    with ExitStack() as stack:
        transport = CommTransport(None, num_sms=8)
        stack.callback(transport.destroy)
        buffers = []
        for i in range(2):
            buf = Buffer(8, 128, 1, 2 * world, world, num_sms=8, token_padding=1,
                         weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)),
                         grad=None, explicitly_destroy=True, _shared_transport=transport)
            stack.callback(buf.destroy)
            data, _, _, plan = buf.dispatch(hidden, topk_experts_sk=topk, tokens_per_expert=counts)
            buf.combine(plan, data.fill_(-1 - i * world - rank))
            buffers.append((buf, plan, data, torch.cuda.Stream()))
        torch.cuda.synchronize()

        for epoch in range(3):
            dist.barrier()
            results = []
            for i, (buf, plan, data, stream) in enumerate(buffers):
                base = 1 + (epoch * 2 + i) * world
                with torch.cuda.stream(stream):
                    if rank % 2 != i:
                        torch.cuda._sleep(20_000_000)
                    data.fill_(base + rank)
                    out, _, handle = buf.combine(plan, data, async_finish=True)
                results.append((out, handle, base + peer))
            for i, (out, handle, value) in enumerate(results):
                handle.wait()
                assert_tensor_equal_all_ranks(
                    f"combine[{i}] epoch {epoch}", out, torch.full_like(out, value), rank, world,
                )


@pytest.mark.parametrize(("context_options", "cx8", "prefetch"), [
    pytest.param({}, False, 32, id="default", marks=pytest.mark.rdma_smoke),
    pytest.param({"num_contexts": 0}, False, 32, id="zero"),
    pytest.param({"num_contexts": 65}, False, 32, id="65"),
    pytest.param({"num_contexts": 17}, False, 17, id="17"),
    pytest.param({}, True, 32, id="auto-cx8", marks=pytest.mark.rdma_smoke),
])
def test_rounded_contexts_dispatch_and_teardown(two_rank_domains, monkeypatch, context_options, cx8, prefetch):
    """Only the requested contexts are usable after NCCL rounds the allocation."""
    from nccl.bindings import nccl as nccl_bindings
    from moonep import api, transport as transport_mod

    rank, world = two_rank_domains
    if world != 4:
        pytest.skip("requires four ranks")
    monkeypatch.setenv("NCCL_GIN_NCONNECTIONS", "4")
    if cx8:
        monkeypatch.setattr(transport_mod, "_default_gin_contexts", lambda: 17)
    requirement_counts = []
    create_dev_comm = transport_mod.nccl.Communicator.create_dev_comm

    def record(comm, requirements):
        requirement_counts.append((requirements.gin_context_count, requirements.gin_signal_count,
                                   requirements.gin_counter_count))
        return create_dev_comm(comm, requirements)

    monkeypatch.setattr(transport_mod.nccl.Communicator, "create_dev_comm", record)
    # Each rail has enough weight frames to exercise the full context budget.
    options = dict(num_sms=32, token_padding=1,
                   weight=ExpertSpec.from_gate_shape(torch.bfloat16, (65536, 128)), grad=None,
                   explicitly_destroy=True, **context_options)
    buffer = Buffer(129, 128, 1, world * 2, world, **options)
    try:
        t = buffer._transport
        dev = nccl_bindings.DevComm.from_ptr(t.device_resource.ptr, readonly=True, owner=t.device_resource)
        requested = context_options.get("num_contexts") or transport_mod._default_gin_contexts()
        reserved = max(requested, prefetch)
        assert buffer.rdma_enabled and buffer.num_sms == 32
        assert dev.gin_connection_count == 4
        assert buffer.allocated_gin_contexts == dev.gin_context_count == (reserved + 3) // 4 * 4
        assert buffer.num_contexts == requested
        assert buffer.combine_num_contexts == min(buffer.num_sms, reserved)
        assert buffer._ctx["rdma_prefetch"].groups == prefetch
        assert requirement_counts[0] == (reserved, 2 * 128 + t.num_domains + transport_mod.REDUCE_SIGNALS + 2, 128)
        hidden = torch.full((129, 128), rank + 1, dtype=torch.bfloat16, device="cuda")
        routes, counts = _rdma_routes(129, 1, world * 2, rank, world, 0)
        received, _, _, plan = buffer.dispatch(hidden, topk_experts_sk=routes, tokens_per_expert=counts)
        for _ in range(2):
            out, _, _ = buffer.combine(plan, received)
            assert torch.equal(out, hidden)
            received, _, _, _ = buffer.dispatch(hidden, plan=plan)
        assert plan.rdma.channels == 128
    finally:
        buffer.destroy()

    # Force a failure after registering a window but before publishing Buffer._ctx.
    partial = []

    def fail(*args, **kwargs):
        transport = kwargs["transport"]
        partial.append((transport, transport.allocate((32,), torch.int32)))
        raise RuntimeError("injected partial construction failure")

    monkeypatch.setattr(api, "_create_context", fail)
    with pytest.raises(RuntimeError, match="partial construction"):
        Buffer(129, 128, 1, world * 2, world, **options)
    transport, binding = partial.pop()
    assert transport.closed and not transport.device_resource.is_valid and not binding.window.is_valid


def test_independent_buffers_combine_then_cached_dispatch(rdma_num_contexts):
    """A wider cached dispatch can start while peers retire the narrow combine."""
    from nccl.bindings import nccl as nccl_bindings

    rank, world = dist.get_rank(), dist.get_world_size()
    tokens, hidden, choices = 65, 128, 4
    x = torch.ones((tokens, hidden), dtype=torch.bfloat16, device="cuda")
    routes, counts = _rdma_routes(tokens, choices, world * 2, rank, world, 0)
    with ExitStack() as stack:
        pairs = []
        for sms in (4, 6):
            buffer = Buffer(tokens, hidden, choices, world * 2, world, num_sms=sms,
                            weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
                            explicitly_destroy=True, num_contexts=rdma_num_contexts)
            stack.callback(buffer.destroy)
            _, _, _, plan = buffer.dispatch(x, topk_experts_sk=routes, tokens_per_expert=counts)
            pairs.append((buffer, plan))
        (narrow, narrow_plan), (wide, wide_plan) = pairs
        assert narrow._transport.comm is not wide._transport.comm
        for buf in (narrow, wide):
            t = buf._transport
            dev = nccl_bindings.DevComm.from_ptr(t.device_resource.ptr, readonly=True, owner=t.device_resource)
            channels = 4 * buf._require_ctx()['num_sms']
            assert t.num_channels == dev.gin_counter_count == channels
            assert t._combine_signal_base == channels * (t.num_domains - 1)
        pool = ExpertPool((tokens,), torch.int32)
        narrow.prepare_expert_pools([pool])
        window = narrow._expert_pool_view(pool).window
        with pytest.raises(ValueError, match="belong"):
            wide._transport.unregister([window])
        narrow.release_expert_pools([pool])
        assert not window.is_valid
        ones = torch.ones_like(narrow.hidden_nvsh_buffer_view)
        for epoch in range(4):
            x.fill_(epoch * world + rank + 1)
            if rank == epoch % world:
                torch.cuda._sleep(100000)
            first, _, _ = narrow.combine(narrow_plan, ones)
            received, _, _, _ = wide.dispatch(x, plan=wide_plan, zero_copy=True)
            second, _, _ = wide.combine(wide_plan, received, zero_copy=True)
            _check_rdma_result(first, None, (torch.full_like(x, choices), None))
            _check_rdma_result(second, None, (x * choices, None))

        narrow_pool = narrow._expert_pool_view(pool)
        wide_pool = wide._expert_pool_view(pool)
        narrow.destroy()
        narrow.destroy()
        assert not narrow_pool.window.is_valid and wide_pool.window.is_valid
        with pytest.raises(RuntimeError, match="unregistered"):
            narrow_pool.window.bind(narrow_pool.tensor)
        wide.dispatch(x, plan=wide_plan)
        wide.destroy()
        assert not wide_pool.window.is_valid


@pytest.mark.parametrize("tokens,hidden,choices,stages,num_sms", [
    (65, 128, 8, 1, 5),     # Odd SM budget with uneven channel lengths.
    (3, 128, 32, 1, 4),     # Empty channels.
    (3, 8, 8, 1, 4),        # A full BF16 bulk copy but only a partial ACC round.
    (65, 1088, 8, 2, 4),    # Whole 64-thread rounds at a non-128-multiple width.
    pytest.param(65, 128, 8, 1, 4, marks=pytest.mark.rdma_smoke),  # One-slot wraparound across channels.
    pytest.param(65, 128, 8, None, 4, id="uncached-counts", marks=pytest.mark.rdma_smoke),
    pytest.param(1025, 128, 8, None, 4, id="coalesced-merge-events", marks=pytest.mark.rdma_smoke),
    (129, 256, 8, 2, None), # Default communication grid.
    (65, 128, 8, 29, 4),    # Batched loaders and uneven channel lengths.
    pytest.param(65, 128, 8, 13, 4, marks=pytest.mark.rdma_smoke),  # Shallow-ring 2-wide batched loader (K <= stages < 16).
    pytest.param(2053, 1024, 16, 16, 4, marks=pytest.mark.rdma_smoke),  # Dual-lane lockstep (ch0, ch1) with BATCH=64 and compact unweighted records.
    (512, 128, 3, 2, 4),    # Exact chunk boundary and padded weight records.
    (513, 128, 8, 2, 4),    # Partial tail after full 32-record chunks.
    (515, 128, 32, 2, 4),   # Uneven channel lengths with 32 choices.
    (8194, 128, 8, 2, 4),   # K8 ready/meta ring wrap and source-counter reuse.
    (8193, 128, 16, 2, 4),  # Wrap the ready/metadata queues with reused plans.
    (4096, 128, 16, 2, 4),  # K16 full batches and ready/meta queue reuse.
    (65, 128, 16, 2, 33),   # Cross the former 128-channel limit on a larger communication grid.
])
def test_rdma_combine_reuses_plan_and_storage(
    rdma_num_contexts, rdma_comm, tokens, hidden, choices, stages, num_sms,
):
    rank, world = dist.get_rank(), dist.get_world_size()
    experts = world * 2
    buffer = Buffer(tokens, hidden, choices, experts, world, num_sms=num_sms,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
                    explicitly_destroy=True, num_contexts=rdma_num_contexts)
    try:
        ctx = buffer._require_ctx()
        assert ctx["rdma_combine"].sms == ctx["num_sms"]
        assert ctx["rdma_dispatch"].channels == ctx["rdma_combine"].channels == 4 * ctx["num_sms"]
        combine = ctx["rdma_combine"]
        if stages is None:
            # Fit one uncached weighted stage. At T=65 only the first channel
            # has a row in the final 32-row batch; every channel must publish it.
            from moonep.rdma_combine import RdmaCombineKernel

            combine._capacity = 1024 + RdmaCombineKernel.smem_bytes_for_stages(
                hidden, tokens, choices, world, rdma_comm.team_lsa.n_ranks,
                combine.channels, combine.sms, True, 1, allow_count_cache=False, merge_batch=32,
            )
            assert combine._stages_for(True) == 1
        else:
            combine.local_stages = stages
        saved_plan = None
        for iteration in range(4):
            routes, counts = _rdma_routes(tokens, choices, experts, rank, world, iteration)
            _, _, _, plan = buffer.dispatch(torch.zeros((tokens, hidden), dtype=torch.bfloat16, device="cuda"),
                                             topk_experts_sk=routes, tokens_per_expert=counts)
            if saved_plan is None:
                saved_plan = plan.clone()
            selected = plan if iteration % 2 == 0 else saved_plan
            generator = torch.Generator(device="cuda").manual_seed(4100 + iteration * world + rank)
            expert_output = torch.randn(ctx["hidden_buf_local"].shape, dtype=torch.bfloat16,
                                         device="cuda", generator=generator)
            weights = (torch.randn((ctx["NvS"],), device="cuda", generator=generator)
                       if iteration % 2 == 0 else None)
            expected = _rdma_reference(ctx, selected, expert_output, weights, rdma_comm.team_lsa.n_ranks)
            if iteration == 1 and rank == world - 1:
                time.sleep(0.01)
            output, output_weights, done = buffer.combine(
                selected, expert_output, weights, async_finish=bool(iteration % 2))
            if done is not None:
                done.wait()
            _check_rdma_result(output, output_weights, expected)
    finally:
        buffer.destroy()


@pytest.mark.parametrize("hidden,choices,stages", [
    (256, 4, 2),
    (3584, 16, 16),
    (3584, 16, 29),
])
def test_rdma_combine_graph_changes_inputs(rdma_num_contexts, rdma_comm, hidden, choices, stages):
    rank, world = dist.get_rank(), dist.get_world_size()
    buffer = Buffer(65, hidden, choices, world * 2, world, num_sms=4, token_padding=16,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
                    explicitly_destroy=True, num_contexts=rdma_num_contexts)
    try:
        ctx = buffer._require_ctx()
        ctx["rdma_combine"].local_stages = stages
        routes, counts = _rdma_routes(65, choices, world * 2, rank, world, 0)
        _, _, _, plan = buffer.dispatch(torch.zeros((65, hidden), dtype=torch.bfloat16, device="cuda"),
                                         topk_experts_sk=routes, tokens_per_expert=counts)
        expert_output = torch.randn_like(ctx["hidden_buf_local"])
        weights = torch.randn((ctx["NvS"],), device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            buffer.combine(plan, expert_output, weights)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output, output_weights, _ = buffer.combine(plan, expert_output, weights)
        for iteration in range(8):
            generator = torch.Generator(device="cuda").manual_seed(5100 + iteration * world + rank)
            expert_output.normal_(generator=generator)
            weights.normal_(generator=generator)
            expected = _rdma_reference(ctx, plan, expert_output, weights, rdma_comm.team_lsa.n_ranks)
            if iteration == 2 and rank == world - 1:
                time.sleep(0.01)
            graph.replay()
            _check_rdma_result(output, output_weights, expected)
        torch.cuda.synchronize()
        del graph
    finally:
        buffer.destroy()


def test_rdma_combine_graph_pipeline(rdma_num_contexts, rdma_comm):
    """Replay consecutive combines with changing inputs and skewed ranks."""
    rank, world = dist.get_rank(), dist.get_world_size()
    buffer = Buffer(65, 256, 8, world * 2, world, num_sms=4, token_padding=16,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, 256)), grad=None,
                    explicitly_destroy=True, num_contexts=rdma_num_contexts)
    try:
        ctx = buffer._require_ctx()
        routes, counts = _rdma_routes(65, 8, world * 2, rank, world, 0)
        _, _, _, plan = buffer.dispatch(
            torch.zeros((65, 256), dtype=torch.bfloat16, device="cuda"),
            topk_experts_sk=routes, tokens_per_expert=counts)
        inputs = [torch.randn_like(ctx["hidden_buf_local"]) for _ in range(4)]
        weights = [torch.randn((ctx["NvS"],), device="cuda") if i % 2 else None
                   for i in range(4)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for value, weight in zip(inputs, weights):
                buffer.combine(plan, value, weight)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        outputs = []
        with torch.cuda.graph(graph, stream=stream):
            for i, (value, weight) in enumerate(zip(inputs, weights)):
                if rank == (0, world - 1, world // 2, 1)[i]:
                    torch.cuda._sleep(2_000_000)
                outputs.append(buffer.combine(plan, value, weight)[:2])
        for iteration in range(4):
            generator = torch.Generator(device="cuda").manual_seed(6100 + iteration * world + rank)
            for value, weight in zip(inputs, weights):
                value.normal_(generator=generator)
                if weight is not None:
                    weight.normal_(generator=generator)
            expected = [_rdma_reference(ctx, plan, value, weight,
                                        rdma_comm.team_lsa.n_ranks)
                        for value, weight in zip(inputs, weights)]
            graph.replay()
            # No host collective occurs between the four captured combines.
            for (output, output_weights), reference in zip(outputs, expected):
                _check_rdma_result(output, output_weights, reference)
        torch.cuda.synchronize()
        del graph
    finally:
        buffer.destroy()


@pytest.mark.parametrize("choices,hidden", [
    (8, 128),
    pytest.param(32, 128, marks=pytest.mark.rdma_smoke),
    pytest.param(8, 136, marks=pytest.mark.rdma_smoke),  # Eight tail columns immediately before the weights.
])
def test_dispatch_combine_share_packet_windows(rdma_num_contexts, choices, hidden):
    rank, world = dist.get_rank(), dist.get_world_size()
    # Short rows use 64-record combine PUTs across 16 channels at four SMs.
    batch = 64
    tokens, experts = 16 * batch + 1, world * 2
    buffer = Buffer(tokens, hidden, choices, experts, world, num_sms=4, token_padding=1,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
                    explicitly_destroy=True, num_contexts=rdma_num_contexts)
    try:
        ctx = buffer._require_ctx()
        dispatch, combine = ctx["rdma_dispatch"], ctx["rdma_combine"]
        assert combine.send is dispatch.send
        assert combine.recv is dispatch.recv
        assert dispatch.send.window is dispatch.recv.window is ctx["comm_windows"]["meta"].window
        assert dispatch.send.offset + dispatch.send.nbytes <= dispatch.recv.offset

        inputs = [torch.zeros((tokens, hidden), dtype=torch.bfloat16, device="cuda") for _ in range(2)]
        weights = torch.zeros((tokens, choices), device="cuda")
        plans = []
        for i, value in enumerate(inputs):
            if i == 0:
                routes, counts = _rdma_routes(tokens, choices, experts, rank, world, i)
            else:
                # Every token crosses to the next domain on this rail. Each
                # rank receives an equal load, so the planner keeps its experts.
                peer = (rank + dispatch.transport.lsa_size) % world
                per_rank = experts // world
                choices_on_peer = torch.arange(choices, device="cuda", dtype=torch.int32) % per_rank
                routes = (peer * per_rank + choices_on_peer).repeat(tokens, 1)
                counts = torch.bincount(routes.flatten(), minlength=experts).int()
            plans.append(buffer.dispatch(value, topk_experts_sk=routes, tokens_per_expert=counts)[3])
        # With 16 channels, one peer sends a full batch on every channel
        # and one additional record on channel zero.
        received = plans[1].rdma.recv_counts
        actual_counts = received[received.any(dim=1)].tolist()
        expected_counts = [[batch + 1] + [batch] * (dispatch.channels - 1)]
        assert_all_ranks(
            actual_counts == expected_counts,
            rank,
            world,
            "recv_counts",
            f"actual={actual_counts}, expected={expected_counts}",
        )

        def round_trip(i):
            value, score, _, _ = buffer.dispatch(
                inputs[i], weights if i else None, plan=plans[i], zero_copy=True,
                router_weights_zero_copy=bool(i))
            return buffer.combine(plans[i], value, score, zero_copy=True,
                                  router_weights_zero_copy=bool(i))[:2]

        for i in range(2):
            round_trip(i)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        outputs = []
        with torch.cuda.graph(graph):
            for i in range(2):
                if rank == i:
                    torch.cuda._sleep(2_000_000)
                outputs.append(round_trip(i))
        generator = torch.Generator(device="cuda").manual_seed(1729 + rank)
        for _ in range(4):
            for value in inputs:
                value.random_(-3, 4, generator=generator)
            weights.uniform_(generator=generator)
            graph.replay()
            for i, (value, score) in enumerate(outputs):
                _check_rdma_result(value, score, (inputs[i] * choices, weights if i else None))
        del graph
    finally:
        buffer.destroy()


@pytest.mark.rdma_smoke
def test_rdma_full_sm_dedup_graph(rdma_num_contexts, rdma_comm):
    rank, world = dist.get_rank(), dist.get_world_size()
    tokens, hidden, choices, experts = 65, 128, 8, world * 2
    buffer = Buffer(
        tokens, hidden, choices, experts, world, num_sms=4, token_padding=16,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
        explicitly_destroy=True, num_contexts=rdma_num_contexts,
    )
    graph = None
    try:
        ctx = buffer._require_ctx()
        max_sms = torch.cuda.get_device_properties(ctx["device"]).multi_processor_count
        assert_all_ranks(ctx["num_sms_dedup"] == max_sms, rank, world, "RDMA dedup SM count")
        routes, counts = _rdma_routes(tokens, choices, experts, rank, world, 0)
        x = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        w = torch.zeros((tokens, choices), dtype=torch.float32, device="cuda")
        _, _, _, plan = buffer.dispatch(x, w, topk_experts_sk=routes, tokens_per_expert=counts)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            h, rw, _, _ = buffer.dispatch(x, w, plan=plan, zero_copy=True, router_weights_zero_copy=True)
            buffer.combine(plan, h, rw, zero_copy=True, router_weights_zero_copy=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            h, rw, _, _ = buffer.dispatch(x, w, plan=plan, zero_copy=True, router_weights_zero_copy=True)
            y, yw, _ = buffer.combine(plan, h, rw, zero_copy=True, router_weights_zero_copy=True)
        assert_kernel_graph_all_ranks(graph, rank, world, "RDMA zero-copy graph", dedup_sms=max_sms)
        for iteration in range(4):
            generator = torch.Generator(device="cuda").manual_seed(8300 + iteration * world + rank)
            x.random_(-3, 4, generator=generator)
            w.uniform_(generator=generator)
            if rank == iteration % world:
                torch.cuda._sleep(500_000)
            graph.replay()
            _check_rdma_result(y, yw, (x * choices, w))
        torch.cuda.synchronize()
    finally:
        if graph is not None:
            graph.reset()
        buffer.destroy()


@pytest.mark.rdma_smoke
def test_rdma_combine_batched_loader_wraps_ring_when_count_exceeds_stages(rdma_num_contexts, rdma_comm):
    """Verify _load_token_prepared works bit-identically across all stage regimes."""
    rank, world = dist.get_rank(), dist.get_world_size()
    local = rdma_comm.team_lsa.n_ranks
    domain = rank // local
    domains = world // local
    tokens, hidden, choices, experts = 65, 128, 20, world * 2
    buffer = Buffer(
        tokens, hidden, choices, experts, world, num_sms=4, token_padding=16,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
        explicitly_destroy=True, num_contexts=rdma_num_contexts,
    )
    try:
        ctx = buffer._require_ctx()
        NvS = ctx["NvS"]
        channels = ctx["rdma_combine"].channels
        T = ctx["rdma_combine"].tokens_per_channel
        routes, counts = _rdma_routes(tokens, choices, experts, rank, world, 0)
        _, _, _, plan = buffer.dispatch(
            torch.zeros((tokens, hidden), dtype=torch.bfloat16, device="cuda"),
            topk_experts_sk=routes, tokens_per_expert=counts,
        )
        # Synthesize unsorted unique nonnegative local-domain routes with up to K=20
        # active rows per token on both local and remote phases so count > load_stages
        # forces mid-token ring wraps across both deep-ring batched (stages >= 16) and
        # shallow-ring single-slot (stages < 16) paths even on a small LSA team.
        plan.dup_counts.zero_()
        count_pattern = (0, 1, 3, 5, 7, 13, 17, 20)
        dst_cpu = torch.full((tokens, choices), -1, dtype=torch.int32)
        combine_counts_cpu = torch.zeros((domains, channels, T), dtype=torch.uint8)
        for t in range(tokens):
            c = count_pattern[t % len(count_pattern)]
            if c > 0:
                for j in range(c):
                    peer = domain * local + ((t + j) % local)
                    slot = (t * choices + (c - 1 - j)) % NvS
                    dst_cpu[t, j] = peer * NvS + slot
            ch, idx = t % channels, t // channels
            combine_counts_cpu[domains - 1, ch, idx] = c
        plan.dst.copy_(dst_cpu.reshape(-1).cuda())

        recv_counts_cpu = plan.rdma.recv_counts.cpu()
        recv_routes_cpu = torch.full((domains - 1, channels, T, choices), -1, dtype=torch.int32)
        for part in range(domains - 1):
            for ch in range(channels):
                n_rec = int(recv_counts_cpu[part, ch].item())
                for idx in range(n_rec):
                    c = count_pattern[(part + ch + idx) % len(count_pattern)]
                    for j in range(c):
                        peer = domain * local + ((ch + idx + j) % local)
                        slot = ((part * 31 + ch * 17 + idx) * choices + (c - 1 - j)) % NvS
                        recv_routes_cpu[part, ch, idx, j] = peer * NvS + slot
                    combine_counts_cpu[part, ch, idx] = c
        plan.rdma.recv_routes.copy_(recv_routes_cpu.cuda())
        plan.rdma.combine_counts.copy_(combine_counts_cpu.cuda())

        generator = torch.Generator(device="cuda").manual_seed(9100 + rank)
        expert_output = torch.randn(ctx["hidden_buf_local"].shape, dtype=torch.bfloat16,
                                    device="cuda", generator=generator)

        gathered = torch.empty((world * NvS, hidden), dtype=torch.bfloat16, device="cuda")
        dist.all_gather_into_tensor(gathered, expert_output)
        all_recv_routes = torch.empty((world, domains - 1, channels, T, choices), dtype=torch.int32, device="cuda")
        dist.all_gather_into_tensor(all_recv_routes, plan.rdma.recv_routes)
        send_index_cpu = plan.rdma.send_index.cpu()
        expected = torch.zeros((tokens, hidden), dtype=torch.float32, device="cuda")
        for t in range(tokens):
            ch = t % channels
            for part_domain in range(domains):
                if part_domain == domain:
                    keys = sorted(int(v) for v in dst_cpu[t].tolist() if v >= 0)
                else:
                    part = part_domain - int(part_domain > domain)
                    sidx = int(send_index_cpu[part, t].item())
                    if sidx < 0:
                        continue
                    peer_rank = part_domain * local + (rank % local)
                    remote_part = domain - int(domain > part_domain)
                    keys = sorted(
                        int(v) for v in all_recv_routes[peer_rank, remote_part, ch, sidx].tolist() if v >= 0
                    )
                domain_acc = torch.zeros(hidden, dtype=torch.float32, device="cuda")
                for k in keys:
                    domain_acc += gathered[k].float()
                expected[t] += domain_acc.to(torch.bfloat16).float()
        expected_bf16 = expected.to(torch.bfloat16)

        # Verify bit-identical outputs across all three _load_token_prepared paths:
        # single-wrap batched (29 >= K), rolling batched (17, 16 >= 16 and < K),
        # and shallow-ring per-slot (14, 5, 2, 1 < 16).
        for stages in (29, 17, 16, 14, 5, 2, 1):
            ctx["rdma_combine"].local_stages = stages
            out, _, _ = buffer.combine(plan, expert_output, None)
            torch.cuda.synchronize()
            assert_all_ranks(
                torch.equal(out, expected_bf16),
                rank,
                world,
                f"RDMA combine mid-token wrap stages={stages}",
            )
    finally:
        buffer.destroy()


@pytest.mark.rdma_smoke
def test_rdma_non_zero_copy_cuda_graph_uses_zero_ce_memcpy(rdma_num_contexts):
    """Non-zero-copy RDMA dispatch + combine graph must use full-SM epilogue/prologue with zero CE memcpy."""
    rank, world = dist.get_rank(), dist.get_world_size()
    tokens, hidden, choices, experts = 65, 1024, 8, world * 2
    buffer = Buffer(
        tokens, hidden, choices, experts, world, num_sms=4,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
        explicitly_destroy=True, num_contexts=rdma_num_contexts,
    )
    max_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    graph = None
    try:
        routes, counts = _rdma_routes(tokens, choices, experts, rank, world, 0)
        x = torch.randint(-3, 4, (tokens, hidden), dtype=torch.bfloat16, device="cuda")
        w = torch.rand((tokens, choices), dtype=torch.float32, device="cuda")
        _, _, _, plan = buffer.dispatch(x, w, topk_experts_sk=routes, tokens_per_expert=counts)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            h, rw, _, _ = buffer.dispatch(x, w, plan=plan, zero_copy=False, router_weights_zero_copy=False)
            buffer.combine(plan, h, rw, zero_copy=False, router_weights_zero_copy=False)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            h, rw, _, _ = buffer.dispatch(x, w, plan=plan, zero_copy=False, router_weights_zero_copy=False)
            y, yw, _ = buffer.combine(plan, h, rw, zero_copy=False, router_weights_zero_copy=False)

        assert_kernel_graph_all_ranks(graph, rank, world, "RDMA copy-out graph", dedup_sms=max_sms)
        for iteration in range(4):
            generator = torch.Generator(device="cuda").manual_seed(9300 + iteration * world + rank)
            x.random_(-3, 4, generator=generator)
            w.uniform_(generator=generator)
            if rank == iteration % world:
                torch.cuda._sleep(500_000)
            graph.replay()
            _check_rdma_result(y, yw, (x * choices, w))
        torch.cuda.synchronize()
    finally:
        if graph is not None:
            graph.reset()
        buffer.destroy()
