"""RDMA dispatch payload reuse and receive-slot retirement."""
import time

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertSpec
from moonep.dispatch_epilogue import launch_dispatch_epilogue
from moonep.mxfp8 import payload_bytes
from moonep.rdma_dispatch import RdmaDispatchKernel, _compiled_dispatch, _dispatch_geometry
from tests.kernel_test_utils import assert_all_ranks
from tests.test_rdma_combine import rdma_num_contexts, _rdma_routes


@pytest.mark.rdma_smoke
@pytest.mark.parametrize("tokens,hidden,choices,ranks,width,sms,mx_alignment,batch,send", [
    (24576, 1024, 16, 64, 8, 16, None, 16, 16),
    (65536, 512, 8, 128, 1, 32, None, 16, 16),
    (65536, 512, 8, 128, 1, 16, None, 32, 32),
    (1835008, 128, 1, 4, 1, 16, None, 32, 32),
    # For MXFP8 the tuned 51-row PUT can exceed the event batch or fall short of it.
    (24576, 1024, 16, 64, 8, 16, 4, 16, 51),
    (65536, 1024, 16, 128, 1, 16, 16, 32, 51),
    # Exact multiple of the 2-domain 256 KiB batch still needs an empty terminal.
    (13056, 1024, 16, 128, 64, 16, 16, 16, 204),
    (131072, 1024, 16, 128, 1, 16, 16, 64, 64),
])
def test_dispatch_event_table_fits_smem(tokens, hidden, choices, ranks, width, sms, mx_alignment, batch, send):
    capacity = 232448
    channels = 4 * sms
    row = payload_bytes(hidden) // 2 if mx_alignment else hidden
    stages, event_batch = _dispatch_geometry(row, tokens, choices, ranks, width, channels, capacity)
    assert event_batch == batch
    kernel = RdmaDispatchKernel(hidden, tokens, choices, tokens * choices, ranks, width,
                                channels, 17, True, False, stages, mx_alignment=mx_alignment, event_batch=event_batch)
    assert kernel.smem_bytes <= capacity - 1024
    assert kernel.send_batch == send
    rows = (tokens + channels - 1) // channels
    assert kernel.batch_slots == rows // send + 1
    assert kernel.ready_slots == (ranks // width - 1) * 4 * (rows // send + 1)


@pytest.mark.rdma_smoke
def test_long_dispatch_channels_include_terminal_event(rdma_comm):
    if rdma_comm.nranks != 4 or rdma_comm.team_lsa.n_ranks != 1:
        pytest.skip("requires four single-rank domains")
    # At four SMs, a 16-row event table alone would take 258192 B.
    # Channel 0 has a one-row tail and the rest need an empty terminal event.
    tokens, hidden, ranks = 458753, 16, 4
    rank = rdma_comm.rank
    buf = Buffer(tokens, hidden, 1, 2 * ranks, ranks, num_sms=4, token_padding=1, num_contexts=1,
                 weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden)), grad=None,
                 explicitly_destroy=True)
    try:
        routes = torch.full((tokens, 1), 2 * ((rank + 1) % ranks), device='cuda', dtype=torch.int32)
        counts = torch.bincount(routes.flatten(), minlength=2 * ranks).int()
        tags = torch.arange(tokens, device='cuda', dtype=torch.float32)
        x = (tags % 31 + rank * 32).bfloat16()[:, None].expand(tokens, hidden).contiguous()
        out, weights, _, _ = buf.dispatch(x, tags[:, None], routes, counts)
        expected = (weights % 31 + ((rank - 1) % ranks) * 32).bfloat16()
        ok = torch.equal(weights.sort().values, tags) and torch.equal(out, expected[:, None].expand_as(out))
        assert_all_ranks(ok, rank, ranks, 'long-channel dispatch payload and weight coverage')
    finally:
        buf.destroy()


@pytest.mark.parametrize("tokens,hidden_size,choices", [
    (3, 128, 8),       # Empty channels and zero-byte terminal signals.
    pytest.param(65, 128, 8, marks=pytest.mark.rdma_smoke),  # Uneven channel lengths and short RDMA batches.
    (129, 3584, 16),   # Partial batch with a non-power-of-two hidden size.
    pytest.param(257, 7168, 16, marks=pytest.mark.rdma_smoke),  # Force shared ring wraparound.
    pytest.param(24577, 512, 8, marks=pytest.mark.rdma_smoke),  # High-token meta_warps=4 (RDMA) and pairs=4 (NVLink).
])
def test_rdma_dispatch_reuses_old_plan(rdma_num_contexts, tokens, hidden_size, choices):
    rank, world = dist.get_rank(), dist.get_world_size()
    buffer = Buffer(tokens, hidden_size, choices, world * 2, world, num_sms=4,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden_size)), grad=None,
                    explicitly_destroy=True, num_contexts=rdma_num_contexts)
    try:
        ctx = buffer._require_ctx()
        hidden = torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device='cuda')
        weights = torch.zeros((tokens, choices), dtype=torch.float32, device='cuda')
        routes, counts = _rdma_routes(tokens, choices, world * 2, rank, world, 0)
        _, _, _, plan = buffer.dispatch(hidden, weights, topk_experts_sk=routes,
                                        tokens_per_expert=counts)
        plan = plan.clone()
        routes, counts = _rdma_routes(tokens, choices, world * 2, rank, world, 2)
        # Every route now stays on its source rank: all RDMA channels must
        # publish empty terminal batches while local payload/weights remain valid.
        hidden.copy_((torch.arange(tokens, device='cuda')[:, None] % 31 + 1 + rank % 7)
                     .expand(tokens, hidden_size))
        weights.copy_(((torch.arange(tokens, device='cuda')[:, None]
                        + torch.arange(choices, device='cuda')[None, :]) % 31 + 1).float() / 32)
        local_hidden, local_weights, _, local_plan = buffer.dispatch(
            hidden, weights, topk_experts_sk=routes, tokens_per_expert=counts,
        )
        local_dst = torch.where(local_plan.dst < 0, -local_plan.dst - 1, local_plan.dst).long()
        local_slots = (local_dst % ctx['NvS']).reshape(tokens, choices)
        local_ok = torch.equal(local_hidden[local_slots],
                               hidden[:, None, :].expand(tokens, choices, hidden_size))
        local_ok = local_ok and local_weights is not None and torch.equal(local_weights[local_slots], weights)
        verdict = torch.tensor(int(local_ok), dtype=torch.int32, device='cuda')
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item(), 'All-local dispatch failed with empty RDMA channels'
        raw = torch.where(plan.dst < 0, -plan.dst - 1, plan.dst).long().reshape(tokens, choices)
        payloads = torch.empty((world * ctx['NvS'], hidden_size), dtype=torch.bfloat16, device='cuda')
        gathered_weights = torch.empty(world * ctx['NvS'], dtype=torch.float32, device='cuda')

        def fill(iteration):
            generator = torch.Generator(device='cuda').manual_seed(7100 + iteration * world + rank)
            hidden.copy_(torch.randint(-32, 33, hidden.shape, device='cuda', generator=generator))
            weights.normal_(generator=generator)

        def validate(dispatched_hidden, dispatched_weights, *, weighted):
            # Agree on the return contract before any rank enters the optional gather.
            assert_all_ranks(
                (dispatched_weights is not None) == weighted, rank, world,
                'Reused dispatch plan weight presence', f'expected weighted={weighted}',
            )
            dist.all_gather_into_tensor(payloads, dispatched_hidden)
            correct = torch.equal(payloads[raw], hidden[:, None, :].expand(tokens, choices, hidden_size))
            if weighted:
                dist.all_gather_into_tensor(gathered_weights, dispatched_weights)
                correct = correct and torch.equal(gathered_weights[raw], weights)
            verdict = torch.tensor(int(correct), dtype=torch.int32, device='cuda')
            dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
            assert verdict.item(), 'Reused dispatch plan returned wrong payload or weights'

        for iteration in range(4):
            fill(iteration)
            weighted = iteration % 2 == 0
            if iteration == 1 and rank == world - 1:
                time.sleep(.01)
            out_h, out_w, _, _ = buffer.dispatch(hidden, weights if weighted else None, plan=plan)
            validate(out_h, out_w, weighted=weighted)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            buffer.dispatch(hidden, weights, plan=plan)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_h, g_w, _, _ = buffer.dispatch(hidden, weights, plan=plan)
        for iteration in range(4, 8):
            fill(iteration)
            graph.replay()
            validate(g_h, g_w, weighted=True)
        torch.cuda.synchronize()
        del graph
    finally:
        buffer.destroy()


@pytest.mark.parametrize('tokens,hidden_size,choices', [
    (3, 128, 8),       # Empty channels and zero-byte terminal signals.
    pytest.param(65, 128, 8, marks=pytest.mark.rdma_smoke),  # Partial batches across multiple CTAs.
    (129, 3584, 16),
    (257, 7168, 16),   # Shared ring wraparound.
])
@pytest.mark.parametrize('with_weights', [False, True])
def test_dispatch_exit_retires_receive_slots(rdma_num_contexts, tokens, hidden_size, choices, with_weights):
    rank, world = dist.get_rank(), dist.get_world_size()
    buffer = Buffer(tokens, hidden_size, choices, world * 2, world, num_sms=4,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, hidden_size)), grad=None,
                    explicitly_destroy=True, num_contexts=rdma_num_contexts)
    graph = None
    try:
        ctx = buffer._require_ctx()
        dispatcher = ctx['rdma_dispatch']
        generator = torch.Generator(device='cuda').manual_seed(9200 + rank)
        hidden = [torch.randint(-32, 33, (tokens, hidden_size), device='cuda', generator=generator)
                  .to(torch.bfloat16) for _ in range(8)]
        weights = [torch.randn((tokens, choices), device='cuda', generator=generator)
                   for _ in hidden]
        for route_kind in (0, 2):  # Mixed routes, then all-local/empty RDMA channels.
            routes, counts = _rdma_routes(tokens, choices, world * 2, rank, world, route_kind)
            ctx['hidden_buf_local'].fill_(19)
            ctx['weights_buf_local'].fill_(-1)
            _, _, _, plan = buffer.dispatch(
                hidden[-1], weights[-1] if with_weights else None,
                topk_experts_sk=routes, tokens_per_expert=counts,
                zero_copy=True, router_weights_zero_copy=True,
            )
            expected = ctx['hidden_buf_local'].clone()
            expected_weights = ctx['weights_buf_local'].clone()
            # Retire these output readers before another rank overwrites slots.
            torch.cuda.synchronize()
            dist.barrier()

            rdma = plan.rdma
            compiled = _compiled_dispatch(
                hidden_size, tokens, choices, ctx['NvS'], world,
                dispatcher.transport.lsa_size, dispatcher.channels, dispatcher.transport.num_contexts,
                with_weights, False)
            common = (ctx['comm_arg'], dispatcher.send.window_handle, dispatcher.recv.window_handle,
                      int(dispatcher.send.offset), int(dispatcher.recv.offset),
                      ctx['comm_windows']['hidden'].window_handle, ctx['comm_windows']['meta'].window_handle)
            plan_args = (plan.dst, *rdma.tensors(), dispatcher.work_state, ctx['grid_sync_bar'])

            # Same storage and element count, but the cached FFI entry requires the route table's rank.
            with pytest.raises(ValueError, match="ndim"):
                compiled(*common, hidden[0], weights[0] if with_weights else plan.dst,
                         plan.dst, rdma.send_index.flatten(), *plan_args[2:])

            def sequence():
                for iteration, (value, weight) in enumerate(zip(hidden, weights)):
                    if rank == iteration % world:
                        torch.cuda._sleep(200000)
                    compiled(*common, value, weight if with_weights else plan.dst, *plan_args)
                # The intermediate results have no consumers. Expanding or
                # copying them would need a separate output-lifetime handshake.
                launch_dispatch_epilogue(ctx, plan)

            def validate():
                ok = torch.equal(ctx['hidden_buf_local'], expected)
                if with_weights:
                    ok = ok and torch.equal(ctx['weights_buf_local'], expected_weights)
                verdict = torch.tensor(int(ok), dtype=torch.int32, device='cuda')
                dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
                assert verdict.item(), 'Dispatch exit raced receive-buffer reuse or signal reset'

            # No presync, plan build, collective, or host wait between dispatches.
            sequence()
            validate()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                sequence()
            for _ in range(4):
                # Vary earlier rounds so stale records differ from the final
                # round, whose single-call API reference stays fixed.
                for value, weight in zip(hidden[:-1], weights[:-1]):
                    value.add_(1)
                    weight.add_(0.125)
                graph.replay()
                validate()
            torch.cuda.synchronize()
            del graph
            graph = None
    finally:
        torch.cuda.synchronize()
        if graph is not None:
            del graph
        buffer.destroy()
