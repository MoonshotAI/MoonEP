"""Rail prefetch: byte payloads, offsets, tails, delayed peers and graph reuse."""
import logging
import re
import time
from contextlib import ExitStack

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertPool, ExpertSpec, rdma_prefetch
from moonep.transport import CommTransport
from tests.kernel_test_utils import assert_all_ranks, expert_pool_compute_alias, make_rdma_test_buffer
from tests.planning_test_utils import build_frame_tables
from moonep.rdma_prefetch import RdmaPrefetch
from tests.rdma_planning_reference import plan_prefetch


def byte_payload(sizes):
    return ExpertSpec(torch.uint8, *((n,) for n in sizes))


def bind_plan(op, reference):
    rail, tables = build_frame_tables(reference, op.frame_layout, op.transport)
    return op.bind(rail, tables)


@pytest.fixture(scope='module')
def rdma_buffer(two_rank_domains):
    _, world = two_rank_domains
    result = make_rdma_test_buffer(world)
    yield result
    result.destroy()


@pytest.mark.parametrize('sizes,offset', [((16,32,80),16), ((8208,16400,272),0),
                                        ((131088,262160,524304),16),
                                        pytest.param((131088,262160,524304,32,48,80),16,
                                                     id='fused_projection_tails', marks=pytest.mark.rdma_smoke),
                                        ((1048576,1048576,1048576),16),
                                        # An aligned payload that fills only part of a frame.
                                        pytest.param((32768,65536,131072),16,
                                                     id='aligned_partial_frame', marks=pytest.mark.rdma_smoke)])
def test_prefetch_reuse(rdma_buffer, sizes, offset):
    _check_prefetch_reuse(rdma_buffer, sizes, offset)


@pytest.mark.rdma_smoke
def test_prefetch_reuse_with_reduced_ring(rdma_buffer, monkeypatch):
    compile_kernel = rdma_prefetch.compiled_prefetch

    def compile_with_budget(*args, capacity):
        # Limit shared memory to exercise a shallower ring.
        return compile_kernel(*args, capacity=min(capacity, 200 << 10))

    monkeypatch.setattr(rdma_prefetch, 'compiled_prefetch', compile_with_budget)
    _check_prefetch_reuse(rdma_buffer, (32768, 65536, 131072), 16)


@pytest.mark.rdma_smoke
def test_fused_prefetch_with_odd_frame_and_slot_counts(rdma_buffer):
    # Three slots and a three-frame row exercise general quotient/remainder
    # geometry as the graph alternates a cross-domain plan with an empty one.
    sizes = (524304, 524336, 1048640, 8208, 16400, 32784)
    _check_prefetch_reuse(rdma_buffer, sizes, 16, epn=3)


@pytest.mark.rdma_smoke
def test_fused_prefetch_two_local_fanouts(dist_env, rdma_comm, request):
    from tests.planning_test_utils import rail_plan_from_allocation

    _, world = dist_env
    width = rdma_comm.team_lsa.n_ranks
    if world != 2 * width or width < 4:
        pytest.skip("requires two LSA domains with at least four ranks each")
    blocks, slots = 5, 2
    buffer = make_rdma_test_buffer(world, num_sms=blocks)
    request.addfinalizer(buffer.destroy)
    allocation = torch.eye(world, dtype=torch.int64).repeat_interleave(slots, dim=1)
    for owner in range(0, world, width):
        first = owner * slots
        allocation[owner + 1:owner + 3, first:first + 2] = 1
        allocation[owner + 3, first + 1] = 1
    routed = rail_plan_from_allocation(allocation, width)
    for owner in range(0, world, width):
        # The first expert goes directly to both peers. The second seeds three relays.
        routed.two_stage[owner * slots] = 0
        routed.two_stage[owner * slots + 1] = 1
    idle = plan_prefetch([1] * (world * slots), world, width)
    sizes = (131088, 196624, 262160, 8192, 16384, 32784)
    _check_prefetch_reuse(buffer, sizes, 16, epn=slots, plans=(routed, idle),
                          blocks=blocks, chunk_bytes=64 << 10)


def _check_prefetch_reuse(rdma_buffer, sizes, offset, epn=2, *, plans=None, blocks=32, chunk_bytes=1024*1024):
    transport = rdma_buffer._transport
    rank, world = transport.rank, transport.world_size
    ctx = dict(rdma=transport, R=world, E=world*epn, num_sms=blocks, comm_windows={})
    op = RdmaPrefetch(ctx, byte_payload(sizes[:3]), chunk_bytes=chunk_bytes,
                      scale_payload=byte_payload(sizes[3:]) if len(sizes) == 6 else None)
    _, _, _, _, _, _, _, expected_control_bytes, expected_total_control_bytes = RdmaPrefetch._plan_workspace(
        ctx, byte_payload(sizes[:3]), chunk_bytes=chunk_bytes,
        scale_payload=byte_payload(sizes[3:]) if len(sizes) == 6 else None,
    )
    assert op.control.tensor.shape == (expected_control_bytes,) and op.control.nbytes == expected_control_bytes
    assert ctx['comm_windows']['prefetch_weight_control'].nbytes == expected_total_control_bytes
    if len(sizes) == 6:
        assert expected_control_bytes < expected_total_control_bytes
    if plans is None:
        counts = torch.zeros(world*epn, dtype=torch.int64)
        counts[0] = world*16
        plans = (plan_prefetch(counts, world, transport.lsa_size),
                 plan_prefetch(torch.full_like(counts, 8), world, transport.lsa_size))
    skewed, local = plans
    prepared = [bind_plan(op, p) for p in (skewed, local)]
    offsets = [offset + 16*((rank+p) % 4) if len(sizes) == 6 else offset for p in range(len(sizes))]
    padding = 48 if len(sizes) == 6 else 0
    targets = [transport.allocate((epn*n+offset+padding+33,), torch.uint8) for n in sizes]
    weights = [torch.empty(epn*n+offset+33, dtype=torch.uint8, device='cuda')[offset:offset+epn*n].view(epn,n)
               for n in sizes]
    pools = [b.window.bind(b.tensor[pos:pos+epn*n].view(epn,n))
             for b,n,pos in zip(targets,sizes,offsets,strict=True)]
    indices = [torch.arange(n,device='cuda') for n in sizes]

    def fill(epoch):
        # Active sparse-reset flags must never inherit a stale ready value.
        op.control.tensor.fill_(0x55)
        for p,(weight,target,index) in enumerate(zip(weights,targets,indices)):
            target.tensor.fill_(231)
            for slot in range(epn):
                weight[slot].copy_((index*13+(rank*epn+slot)*17+epoch*7+p*43) % 229)

    def check(plan, epoch):
        ok=True
        for p,(target,index,n) in enumerate(zip(targets,indices,sizes)):
            expected = torch.full_like(target.tensor,231)
            for slot,e in enumerate(plan.experts_to_copy[rank].tolist()):
                if e>=0:
                    expected[offsets[p]+slot*n:offsets[p]+(slot+1)*n]=((index*13+e*17+epoch*7+p*43)%229).to(torch.uint8)
            ok &= torch.equal(target.tensor,expected)
        verdict = torch.tensor(int(ok), device='cuda')
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item(), 'payload, empty slots, prefix/suffix guards'

    try:
        for epoch in range(4):
            which = epoch % 2
            if rank == world-1 and epoch == 2:
                # Delay before filling local control flags so faster peers enter
                # 6-projection prefetch and publish peer offsets before entry sync.
                time.sleep(.03)
            fill(epoch)
            if rank == world-1 and epoch == 3:
                time.sleep(.03)
            op.launch(prepared[which], weights, pools)
            check((skewed, local)[which], epoch)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            op.launch(prepared[0], weights, pools)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            op.launch(prepared[0], weights, pools)
        for epoch in range(4, 12):
            fill(epoch)
            graph.replay()
            check(skewed, epoch)
        torch.cuda.synchronize()
        del graph
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        transport.unregister([x.window for x in targets] + [x.window for x in ctx['comm_windows'].values()])


def test_delayed_physical_rail_and_nonuniform_views(rdma_buffer):
    transport = rdma_buffer._transport
    if transport.world_size != 4:
        pytest.skip("requires two physical NCCL LSA domains of two ranks each")

    rank = transport.rank
    ctx = dict(rdma=transport, R=4, E=8, num_sms=32, comm_windows={})
    counts = torch.zeros(8, dtype=torch.int64)
    counts[0] = 64
    network = plan_prefetch(counts, 4, 2)
    plans = [network, plan_prefetch(torch.full_like(counts, 8), 4, 2)]
    sizes = (1048576, 1572864, 1048592)
    op = RdmaPrefetch(ctx, byte_payload(sizes))
    prepared = [bind_plan(op, plan) for plan in plans]
    assert sum(prepared[1].tensors[-1].tolist()[:2]) == 0
    backing = [transport.allocate((2*n + 96,), torch.uint8) for n in sizes]

    def bind(offset):
        return tuple(b.window.bind(b.tensor[offset:offset + 2*n].view(2, n))
                     for b, n in zip(backing, sizes, strict=True))

    source_offset = 16*(rank + 1)
    weights = [torch.empty(2*n + 96, dtype=torch.uint8, device='cuda')[source_offset:source_offset+2*n].view(2, n)
               for n in sizes]
    pool_offsets = [16*(3 - rank), 16*rank]
    pools = [bind(off) for off in pool_offsets]
    indices = [torch.arange(n, device='cuda', dtype=torch.int32) for n in sizes]
    graphs = {}
    try:
        for i, plan in enumerate(prepared):
            for v, pool in enumerate(pools):
                op.launch(plan, weights, pool)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    op.launch(plan, weights, pool)
                graphs[i, v] = graph
        for epoch in range(12):
            i, v = epoch // 2 % len(plans), epoch % 2
            # Delay actual device work on either a leader or a follower. There
            # is no presync between writing this epoch and launching prefetch.
            dist.barrier()
            if rank == epoch % 4:
                torch.cuda._sleep(2_000_000)
            for p, (weight, x) in enumerate(zip(weights, indices, strict=True)):
                for slot in range(2):
                    weight[slot].copy_((x*13 + (2*rank + slot)*31 + p*53 + epoch*7) % 229)
                backing[p].tensor.fill_(237)
            op.control.tensor.fill_(0x55)
            op.scratch.tensor.fill_(119)
            graphs[i, v].replay()

            valid = True
            for p, (dst, x, n) in enumerate(zip(backing, indices, sizes, strict=True)):
                wanted = torch.full_like(dst.tensor, 237)
                for slot, expert in enumerate(plans[i].experts_to_copy[rank].tolist()):
                    if expert >= 0:
                        begin = pool_offsets[v] + slot*n
                        wanted[begin:begin + n] = ((x*13 + expert*31 + p*53 + epoch*7) % 229).to(torch.uint8)
                valid &= torch.equal(dst.tensor, wanted)
            ok = torch.tensor(int(valid), device='cuda')
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            assert ok.item(), 'stale frame, incorrect pool offset, or overwritten guard'
    finally:
        torch.cuda.synchronize()
        for graph in graphs.values():
            graph.reset()
        dist.barrier()
        transport.unregister([b.window for b in backing] + [b.window for b in ctx['comm_windows'].values()])


def test_async_physical_rail_epoch_reuse(rdma_buffer):
    transport = rdma_buffer._transport
    """Check consecutive epochs without inter-epoch host or rank synchronization."""
    if transport.world_size != 4:
        pytest.skip("requires two physical NCCL LSA domains of two ranks each")

    rank = transport.rank
    ctx = dict(rdma=transport, R=4, E=8, num_sms=32, comm_windows={})
    counts = torch.zeros(8, dtype=torch.int64)
    counts[0] = 64
    network = plan_prefetch(counts, 4, 2)
    plans = [network, plan_prefetch(torch.full_like(counts, 8), 4, 2)]
    sizes = (1048576, 1572864, 1048592)
    op = RdmaPrefetch(ctx, byte_payload(sizes))
    prepared = [bind_plan(op, plan) for plan in plans]
    assert sum(prepared[1].tensors[-1].tolist()[:2]) == 0
    backing = [transport.allocate((2*n + 96,), torch.uint8) for n in sizes]

    def bind(offset):
        return tuple(b.window.bind(b.tensor[offset:offset + 2*n].view(2, n))
                     for b, n in zip(backing, sizes, strict=True))

    source_offset = 16*(rank + 1)
    weights = [torch.empty(2*n + 96, dtype=torch.uint8, device='cuda')[source_offset:source_offset+2*n].view(2, n)
               for n in sizes]
    pool_offsets = [16*(3 - rank), 16*rank]
    pools = [bind(off) for off in pool_offsets]
    indices = [torch.arange(n, device='cuda', dtype=torch.int32) for n in sizes]
    graphs = {}
    try:
        for i, plan in enumerate(prepared):
            for v, pool in enumerate(pools):
                op.launch(plan, weights, pool)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    op.launch(plan, weights, pool)
                graphs[i, v] = graph
        # Keep all epochs on-stream. A host collective between calls would
        # hide a previous peer write racing the next control/scratch reset.
        passed = []
        dist.barrier()
        for epoch in range(12):
            i, v = epoch // 2 % len(plans), epoch % 2
            # Delay actual device work on either a leader or a follower. There
            # is no presync between writing this epoch and launching prefetch.
            if rank == epoch % 4:
                torch.cuda._sleep(2_000_000)
            for p, (weight, x) in enumerate(zip(weights, indices, strict=True)):
                for slot in range(2):
                    weight[slot].copy_((x*13 + (2*rank + slot)*31 + p*53 + epoch*7) % 229)
                backing[p].tensor.fill_(237)
            op.control.tensor.fill_(0x55)
            op.scratch.tensor.fill_(119)
            graphs[i, v].replay()

            valid = torch.ones((), dtype=torch.bool, device="cuda")
            for p, (dst, x, n) in enumerate(zip(backing, indices, sizes, strict=True)):
                wanted = torch.full_like(dst.tensor, 237)
                for slot, expert in enumerate(plans[i].experts_to_copy[rank].tolist()):
                    if expert >= 0:
                        begin = pool_offsets[v] + slot*n
                        wanted[begin:begin + n] = ((x*13 + expert*31 + p*53 + epoch*7) % 229).to(torch.uint8)
                valid &= (dst.tensor == wanted).all()
            passed.append(valid)
        ok = torch.stack(passed).all().int()
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        assert ok.item(), 'stale frame, incorrect pool offset, or overwritten guard'
    finally:
        torch.cuda.synchronize()
        for graph in graphs.values():
            graph.reset()
        dist.barrier()
        transport.unregister([b.window for b in backing] + [b.window for b in ctx['comm_windows'].values()])


@pytest.mark.rdma_smoke
def test_window_cache_uses_byte_ranges(rdma_buffer):
    from moonep.buffer import get_vmm_granularity

    granularity = get_vmm_granularity()
    allocation = ExpertPool((5 * granularity,), torch.uint8)
    first = allocation.local.narrow(0, granularity, granularity)
    second = allocation.local.view(torch.float32).narrow(0, granularity, granularity // 4)
    assert first.storage_offset() == second.storage_offset() and first.nbytes == second.nbytes
    transport = rdma_buffer._transport
    windows = []
    try:
        for view in (first, second):
            windows.append(transport.register(view))
        assert windows[0] is not windows[1]
        assert transport.register(first.view(torch.float32)) is windows[0]
        assert transport.register(second.view(torch.uint8)) is windows[1]
        for window, view in zip(windows, (first, second), strict=True):
            assert window.bind(view).offset == 0
        with pytest.raises(ValueError, match="outside"):
            windows[0].bind(second)
    finally:
        transport.unregister(windows)


@pytest.mark.rdma_smoke
def test_buffer_size_log(dist_env, caplog):
    rank, world = dist_env
    with ExitStack() as cleanup:
        transport = CommTransport(None, num_sms=8, num_contexts=5, timing=lambda *_: None)
        cleanup.callback(transport.destroy)
        transport.allocate((1,), torch.uint8)  # Pre-existing window on the shared transport.
        timings_before = len(transport.resource_timings)
        caplog.set_level(logging.INFO, logger="moonep.api")
        # Initialize the process group's barrier tensor before measuring Buffer scratch.
        dist.barrier(device_ids=[torch.cuda.current_device()])
        torch.cuda.synchronize()
        native_allocator = torch.cuda.get_allocator_backend() == "native"
        before = torch.cuda.memory_stats()["requested_bytes.all.current"] if native_allocator else None
        experts = max(world, 2 * world - 1)
        buffer = Buffer(16, 128, 2, experts, world, token_padding=8, num_sms=8,
                        weight=ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=ExpertSpec("fp32"),
                        scale=ExpertSpec("fp32", (4, 4), (4, 4), (4, 4)),
                        _shared_transport=transport, explicitly_destroy=True)
        cleanup.callback(buffer.destroy)
        torch.cuda.synchronize()
        scratch_bytes = (
            torch.cuda.memory_stats()["requested_bytes.all.current"] - before
            if native_allocator else None
        )

        reports = [message for name, _, message in caplog.record_tuples
                   if name == "moonep.api" and message.startswith("MoonEP comm buffer sizes:")]
        assert len(reports) == int(rank == 0)
        if rank != 0:
            return
        assert f", E={experts}, " in reports[0]
        assert "NvS_padded" not in reports[0]
        sizes = {
            label: int(nbytes)
            for label, nbytes in re.findall(r"^  (\w+)\s*:.*?(\d+) B\)?$", reports[0], re.MULTILINE)
        }
        # Compare with the bytes requested at allocation, before windows are bound or shared.
        allocations = [row['bytes'] for row in transport.resource_timings[timings_before:]
                       if row['operation'] == 'allocate']
        detail = re.findall(r"^    .+?:.*?(\d+) B\)?$", reports[0], re.MULTILINE)
        assert sorted(map(int, detail)) == sorted(allocations)
        comm_bytes = sum(allocations)
        assert sizes['registered_window_size'] == comm_bytes
        if native_allocator:
            assert sizes['local_temp_buffer_size'] == scratch_bytes
        else:
            assert sizes['local_temp_buffer_size'] > 0
        assert sizes['total_size'] == comm_bytes + sizes['local_temp_buffer_size']
        cw = buffer._require_ctx()['comm_windows']
        assert len(allocations) == 2
        assert cw['hidden'].window is not cw['meta'].window
        if buffer.rdma_enabled:
            meta_window = cw['meta'].window
            shared_keys = (
                'meta', 'planner_histogram', 'reduce_control', 'prefetch_weight_control',
                'reduce_scratch', 'prefetch_weight_scratch', 'dispatch_send', 'dispatch_recv',
            )
            for key in shared_keys:
                binding = cw[key]
                assert binding.window is meta_window
                assert binding.offset % 128 == 0
            assert cw['reduce_scratch'].offset == cw['prefetch_weight_scratch'].offset
            disjoint_spans = [
                (cw[k].offset, cw[k].offset + cw[k].nbytes)
                for k in ('meta', 'planner_histogram', 'reduce_control', 'prefetch_weight_control',
                          'dispatch_send', 'dispatch_recv')
            ]
            disjoint_spans.append((
                cw['reduce_scratch'].offset,
                cw['reduce_scratch'].offset + max(cw['reduce_scratch'].nbytes, cw['prefetch_weight_scratch'].nbytes),
            ))
            disjoint_spans.sort()
            for (_, end), (start, _) in zip(disjoint_spans, disjoint_spans[1:]):
                assert end <= start


@pytest.mark.rdma_smoke
def test_shared_transport_expert_pool_lifetime(rdma_buffer):
    transport = rdma_buffer._transport
    before = set(transport._windows.values())
    world = transport.world_size
    shared = ExpertPool((2, 128, 128), torch.bfloat16)
    private = ExpertPool((2, 128, 128), torch.bfloat16)
    borrower = Buffer(1, 128, 1, 2 * world, world, num_sms=rdma_buffer.num_sms,
                      token_padding=1, explicitly_destroy=True, _shared_transport=transport,
                      weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)), grad=None)
    try:
        private_comm = transport._attached_buffers[borrower]
        assert private_comm is not transport.device_resource and private_comm.is_valid
        rdma_buffer.prepare_expert_pools([shared])
        borrower.prepare_expert_pools([shared, private])
        shared_window = borrower._expert_pool_view(shared).window
        private_window = borrower._expert_pool_view(private).window
        rdma_buffer.release_expert_pools([shared])
        assert shared_window.is_valid
        rdma_buffer.prepare_expert_pools([shared])
        assert rdma_buffer._expert_pool_view(shared).window is shared_window
        borrower.destroy()
        assert shared_window.is_valid and not private_window.is_valid
        assert transport.device_resource.is_valid and not private_comm.is_valid
    finally:
        borrower.destroy()
        rdma_buffer.release_expert_pools([shared])
    assert not shared_window.is_valid
    assert set(transport._windows.values()) == before


@pytest.mark.rdma_smoke
def test_expert_pool_oom_raises_python_exception(rdma_buffer):
    oversized = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory + (1 << 30)
    with pytest.raises(torch.OutOfMemoryError, match=r"cuMemCreate failed to allocate \d+ bytes"):
        ExpertPool((oversized,), torch.uint8)
    # Process stays alive and subsequent allocations still succeed.
    pool = ExpertPool((2, 128, 128), torch.bfloat16)
    rdma_buffer.prepare_expert_pools([pool])
    rdma_buffer.release_expert_pools([pool])


@pytest.mark.rdma_smoke
def test_buffer_prefetch_scales_async_and_capture(two_rank_domains):
    rank, world = two_rank_domains
    buffer = Buffer(8, 128, 2, world*2, world, num_sms=7, token_padding=8,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (8192, 128)), grad=None,
                    scale=ExpertSpec(torch.float32, (4,4), (4,4), (4,4)),
                    num_contexts=5, explicitly_destroy=True)
    ctx = buffer._require_ctx()
    assert ctx['rdma_grad_reduce'] is None
    assert not any(key.startswith('reduce_') for key in ctx['comm_windows'])
    try:
        routes = torch.zeros((8,2), dtype=torch.int32, device='cuda')
        counts = torch.bincount(routes.flatten(), minlength=world*2).to(torch.int32)
        _, _, _, plan = buffer.dispatch(torch.zeros((8,128), dtype=torch.bfloat16, device='cuda'),
                                        topk_experts_sk=routes, tokens_per_expert=counts)
        assert set(plan.rdma.frames) == {13}
        plan = plan.clone()
        # A later fresh dispatch owns a new fused frame table.
        local_routes = torch.full_like(routes, rank * 2)
        buffer.dispatch(torch.zeros((8,128), dtype=torch.bfloat16, device='cuda'),
                        topk_experts_sk=local_routes,
                        tokens_per_expert=local_routes.flatten().bincount(minlength=world*2).int())
        arguments = {}
        payloads = []
        for kind, dtype in [('weight',torch.bfloat16), ('scale',torch.float32)]:
            for name in ('gate','up','down'):
                shape = (2,4,4) if kind == 'scale' else ((2,128,8192) if name == 'down' else (2,8192,128))
                local = torch.empty(shape, dtype=dtype, device='cuda')
                pool = ExpertPool(shape, dtype)
                arguments[f'local_{name}_{kind}'] = local
                key = f'{name}_prefetch_buffer' if kind=='weight' else f'{name}_scale_prefetch_buffer'
                arguments[key] = pool
                payloads.append((local,pool))
        compute_views = [expert_pool_compute_alias(pool) for _, pool in payloads]

        def fill(epoch):
            for p,(local,pool) in enumerate(payloads):
                for slot in range(2):
                    local[slot].fill_(rank*2+slot+epoch*7+p*32)
                pool.local.fill_(-9)
        def check(epoch):
            ok=True
            for p, alias in enumerate(compute_views):
                for slot,e in enumerate(plan.rail.experts_to_copy[rank].tolist()):
                    ok &= bool((alias[slot] == (e+epoch*7+p*32 if e>=0 else -9)).all())
            verdict=torch.tensor(int(ok),device='cuda')
            dist.all_reduce(verdict,op=dist.ReduceOp.MIN)
            assert verdict.item()
        buffer.prepare_expert_pools(pool for _, pool in payloads)
        with pytest.raises(TypeError, match='ExpertPool'):
            buffer.prefetch_weight(plan=plan, **{**arguments, 'gate_prefetch_buffer': compute_views[0]})
        scale = arguments['local_up_scale']
        shifted = torch.empty(scale.numel()+1,device=scale.device,dtype=scale.dtype)[1:].view_as(scale)
        prepared = buffer._require_ctx()['rdma_prefetch']._prepared
        reserved = {key: id(value) for key, value in prepared.items()}
        with pytest.raises(ValueError,match='16-byte'):
            buffer.prefetch_weight(plan=plan,async_finish=True,**{**arguments,'local_up_scale':shifted})
        assert {key: id(value) for key, value in prepared.items()} == reserved

        weight_pool = arguments['gate_prefetch_buffer'].local
        aliased_scale = weight_pool.view(torch.float32).flatten()[:scale.numel()].view_as(scale)
        with pytest.raises(ValueError, match='overlap a prefetch destination'):
            buffer.prefetch_weight(plan=plan, **{**arguments, 'local_up_scale': aliased_scale})

        fill(1)
        done=buffer.prefetch_weight(plan=plan,async_finish=True,**arguments)
        done.wait()
        check(1)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            buffer.prefetch_weight(plan=plan,**arguments)
        for epoch in (2,3,4):
            fill(epoch)
            graph.replay()
            check(epoch)
        torch.cuda.synchronize()
        del graph
        buffer.release_expert_pools(pool for _, pool in payloads)
        fill(5)
        buffer.prefetch_weight(plan=plan, **arguments)
        check(5)
        assert len(buffer._require_ctx()['rdma_prefetch']._prepared)==1
        assert buffer._require_ctx()['rdma_prefetch'].groups == 5
        assert buffer._require_ctx()['rdma_grad_reduce'] is None
        reduce_args={f'local_{name}_grad':payloads[i][0] for i,name in enumerate(('gate','up','down'))}
        reduce_args.update({f'{name}_reduce_buffer':payloads[i][1] for i,name in enumerate(('gate','up','down'))})
        with pytest.raises(ValueError, match='inference'):
            buffer.reduce_grad(plan=plan,**reduce_args)
        for i, name in enumerate(('gate','up','down')):
            reduce_args[f'local_{name}_grad'] = payloads[(i+1)%3][1]
        with pytest.raises(ValueError, match='inference'):
            buffer.reduce_grad(plan=plan,**reduce_args)
    finally:
        buffer.destroy()


@pytest.mark.rdma_smoke
def test_reject_invalid_prefetch_bindings(rdma_buffer):
    transport = rdma_buffer._transport
    world = transport.world_size
    ctx = dict(rdma=transport,R=world,E=world*2,comm_windows={})
    plan = plan_prefetch(torch.full((world*2,),8),world,2)
    with pytest.raises(ValueError,match='16-byte'):
        RdmaPrefetch(ctx, byte_payload((16,24,24)))
    assert not ctx['comm_windows']
    op = RdmaPrefetch(ctx, byte_payload((16,16,16)))
    with pytest.raises(ValueError,match='dispatch plan'):
        op.bind(plan, None)
    prepared = bind_plan(op, plan)
    backing = transport.allocate((400,),torch.uint8)
    def bind(offset, size=16):
        return backing.window.bind(backing.tensor[offset:offset+2*size].view(2,size))

    weights = tuple(bind(o).tensor for o in (0,64,128))
    pools = tuple(bind(o) for o in (192,256,320))
    try:
        with pytest.raises(ValueError,match='together'):
            op.launch(prepared,weights[0],pools[0])
        with pytest.raises(ValueError,match='16-byte'):
            op.launch(prepared,(weights[0],bind(65).tensor,weights[2]),pools)
        with pytest.raises(ValueError,match='16-byte'):
            op.launch(prepared,weights,(*pools[:2],bind(321)))
        with pytest.raises(ValueError,match='expects'):
            op.launch(prepared, (bind(0,24).tensor, *weights[1:]), (bind(192,24), *pools[1:]))
        with pytest.raises(ValueError,match='projection bindings must not overlap'):
            op.launch(prepared,weights,(pools[0],bind(0),pools[2]))
    finally:
        transport.unregister([backing.window]+[x.window for x in ctx['comm_windows'].values()])


@pytest.mark.parametrize('domain,mixed,sizes,source_offset,pool_offset,blocks,chunk_bytes', [
    (2,False,(272,528,784),16,32,3,64),
    (2,True,(272,528,784),16,32,3,64),
    (2,True,(32768,65536,98304),16,16,32,1024),
    (2,True,(4096,8192,12288),0,16,3,1024),
    (2,True,(4096,8192,12288),16,0,3,1024),
    (4,True,(272,528,784),16,32,4,64),
    (4,True,(4096,8192,12288),0,0,3,1024),
    (4,False,(1048576,1048576,1048576),16,16,32,1024),
    # Tile tasks cross projection boundaries, include empty final tasks, and
    # cover a frame that is not divisible by the32KiB tile width.
    (2,True,(131088,262160,524304),16,16,32,262144),
    (4,True,(131088,262160,524304),16,16,32,131088),
    # Publisher cohorts cross warp-sized CTA groups and reuse notification slots.
    pytest.param(2,True,(8192,8192,8192),16,32,33,64,
                 id='notification_cohorts_33_ctas'),
    pytest.param(4,True,(8192,8192,8192),16,32,65,64,
                 id='notification_cohorts_65_ctas'),
    # No frame-ring wrap; most producers emit only END. The notification bank
    # must still fit even though E*frames is smaller than 8*blocks.
    pytest.param(2,True,(272,528,784),16,32,33,512<<10,
                 id='notification_empty_producers'),
])
def test_terminal_pool_shards(dist_env,rdma_comm,domain,mixed,sizes,source_offset,pool_offset,blocks,chunk_bytes):
    from tests.prefetch_plan_reference import terminal_plan
    rank,world=dist_env
    if world!=4 or rdma_comm.team_lsa.n_ranks!=domain:
        pytest.skip(f'handcrafted four-rank routes require LSA team size {domain}')
    # Buffer's planner needs at least four SMs. Keep the standalone prefetch
    # grid at the requested size so the three-CTA cases still exercise tails.
    rdma_buffer = make_rdma_test_buffer(world, num_sms=max(4, blocks))
    transport = rdma_buffer._transport
    ctx=dict(rdma=transport,R=world,E=16,num_sms=blocks,comm_windows={})
    op=RdmaPrefetch(ctx,byte_payload(sizes),chunk_bytes=chunk_bytes)
    assert op.blocks == blocks
    plan=terminal_plan(domain,mixed=mixed)
    empty_plan = plan_prefetch([1]*16,4,domain)
    prepared=bind_plan(op,plan)
    empty=bind_plan(op,empty_plan)
    # Per-rank binding offsets also exercise the peer-header address exchange.
    so=source_offset+(rank%2)*16
    po=pool_offset+(rank%2)*16
    targets=[transport.allocate((4*n+po+37,),torch.uint8) for n in sizes]
    weights=[torch.empty(4*n+so+37,dtype=torch.uint8,device='cuda')[so:so+4*n].view(4,n) for n in sizes]
    pools=[b.window.bind(b.tensor[po:po+4*n].view(4,n)) for b,n in zip(targets,sizes)]
    indices=[torch.arange(n,device='cuda') for n in sizes]

    def fill(epoch):
        op.control.tensor.fill_(0x55)
        for p,(owner,target,index) in enumerate(zip(weights,targets,indices)):
            target.tensor.fill_(239)
            for slot in range(4):
                owner[slot].copy_((index*11+(rank*4+slot)*19+epoch*7+p*31)%233)
        op.scratch.tensor.fill_(197)

    def check(selected,epoch):
        ok=True
        for p,(target,index,n) in enumerate(zip(targets,indices,sizes)):
            expected=torch.full_like(target.tensor,239)
            for slot,expert in enumerate((plan if selected is prepared else empty_plan).experts_to_copy[rank].tolist()):
                if expert>=0:
                    expected[po+slot*n:po+(slot+1)*n]=((index*11+expert*19+epoch*7+p*31)%233).to(torch.uint8)
            ok &= torch.equal(target.tensor,expected)
        if selected is prepared and (domain == world or not mixed):
            assert sum(prepared.tensors[-1].tolist()[:2]) == 0
            ok &= bool((op.scratch.tensor==197).all())
        verdict=torch.tensor(int(ok),device='cuda')
        dist.all_reduce(verdict,op=dist.ReduceOp.MIN)
        assert verdict.item(),'terminal payload, untouched scratch, empty slots and byte guards'

    try:
        for epoch in range(4):
            selected=empty if epoch==1 else prepared
            fill(epoch)
            if rank==0 and epoch==2:
                time.sleep(.03)
            op.launch(selected,weights,pools)
            check(selected,epoch)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op.launch(prepared,weights,pools)
        for epoch in range(4,12):
            fill(epoch)
            graph.replay()
            check(prepared,epoch)
        torch.cuda.synchronize()
        del graph
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        transport.unregister([v.window for v in targets]+[v.window for v in ctx['comm_windows'].values()])
        rdma_buffer.destroy()


def test_fused_prefetch_uses_full_offsets_when_the_window_fits(rdma_buffer):
    transport = rdma_buffer._transport
    ctx = dict(rdma=transport, R=transport.world_size, E=2*transport.world_size, comm_windows={})
    payload = byte_payload((16, 32, 16))
    try:
        op = RdmaPrefetch(ctx, payload, scale_payload=payload, chunk_bytes=64)
        layout = op.frame_layout
        assert layout.T == 2 and not op.paged
        assert op.scratch.nbytes == (layout.frame_capacity + layout.foreign_capacity) * op.frame_bytes
        standalone = RdmaPrefetch(ctx, payload, role="scale", chunk_bytes=64)
        assert standalone.scratch.window is op.scratch.window
    finally:
        transport.unregister([b.window for b in ctx["comm_windows"].values()])


@pytest.mark.parametrize(
    "domain,projection_units,frame_units",
    [
        pytest.param(2, (4, 6, 8), 2, marks=pytest.mark.rdma_smoke),
        pytest.param(2, (4, 6, 8, 1, 2, 3), 2, marks=pytest.mark.rdma_smoke),
        (1, (8, 8, 8), 2),
        (2, (3, 4, 3), 8),
    ],
    ids=["projection_tail", "fused_projection_tail", "many_domains_with_tail", "short_rail_contexts"],
)
def test_prefetch_staging_page_reuse(dist_env, rdma_comm, request, domain, projection_units, frame_units):
    from moonep.buffer import get_vmm_granularity
    from tests.planning_test_utils import rail_plan_from_allocation

    rank, world = dist_env
    if world < 4 or world % 2 or rdma_comm.team_lsa.n_ranks != domain:
        pytest.skip(f"requires an even world of at least four ranks with LSA team size {domain}")
    rdma_buffer = make_rdma_test_buffer(world)
    request.addfinalizer(rdma_buffer.destroy)
    transport = rdma_buffer._transport
    slots, width = 4, transport.lsa_size
    ctx = dict(rdma=transport, R=world, E=slots*world, comm_windows={})
    # Force overflow even after NCCL rounds each allocation to its physical granularity.
    unit = max(32 << 10, get_vmm_granularity() // 64)
    tails = (16, 0, 48, 32, 16, 0)[:len(projection_units)]
    sizes = tuple(n * unit + tail for n, tail in zip(projection_units, tails, strict=True))
    op = RdmaPrefetch(ctx, byte_payload(sizes[:3]), chunk_bytes=frame_units * unit,
                      scale_payload=byte_payload(sizes[3:]) if len(sizes) == 6 else None)
    # Alternating send and receive on the same pages, followed by a local
    # transfer assigned to the final page even at an exact capacity boundary.
    alloc = torch.eye(world, dtype=torch.int64).repeat_interleave(slots, dim=1)
    for owner in range(world):
        dest = (owner + width) % world
        alloc[dest, owner*slots:owner*slots+3] = 1
        alloc[owner ^ 1, owner*slots+3] = 1
    dense = rail_plan_from_allocation(alloc, width)
    idle = plan_prefetch([1]*(slots*world), world, width)
    peak = op.frame_layout.staging_slots
    assert op.paged
    assert peak < 3*world
    assert op.scratch.nbytes == peak * ((op.frame_layout.T + width - 1)//width) * op.frame_bytes
    prepared = tuple(bind_plan(op, ref) for ref in (dense, idle))
    local = tuple(torch.empty((slots, n), dtype=torch.uint8, device="cuda") for n in sizes)
    pools = tuple(transport.allocate((slots, n), torch.uint8) for n in sizes)
    graph = torch.cuda.CUDAGraph()
    try:
        op.launch(prepared[0], local, pools)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            for frame in (prepared[0], prepared[1], prepared[0]):
                if rank == world - 1:
                    torch.cuda._sleep(100_000)
                op.launch(frame, local, pools)
        for epoch in range(4):
            for p, (src, dst) in enumerate(zip(local, pools, strict=True)):
                x = torch.arange(src.shape[1], device="cuda")
                for slot in range(slots):
                    src[slot].copy_((x + 13*(rank*slots + slot) + 11*p + epoch) % 241)
                dst.tensor.fill_(255)
            graph.replay()
            ok = torch.ones((), device="cuda", dtype=torch.bool)
            for p, dst in enumerate(pools):
                x = torch.arange(dst.tensor.shape[1], device="cuda")
                for slot, expert in enumerate(dense.experts_to_copy[rank].tolist()):
                    ok &= (dst.tensor[slot] == (x + 13*expert + 11*p + epoch) % 241).all()
            verdict = ok.int()
            dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
            assert verdict.item(), 'stale or overwritten staging page'
    finally:
        torch.cuda.synchronize()
        graph.reset()
        transport.unregister([b.window for b in (*pools, *ctx['comm_windows'].values())])


@pytest.mark.rdma_smoke
def test_buffer_rolls_back_one_rank_bind_failure(two_rank_domains, monkeypatch):
    from moonep.transport import CommWindow

    rank, world = two_rank_domains
    group = torch.distributed.group.WORLD
    weights = (torch.empty((2, 128, 128), dtype=torch.bfloat16, device="cuda"),) * 3
    buffer = Buffer(8, 128, 2, 2 * world, world, group=group, num_sms=8,
                    weight=ExpertSpec.from_tensors(*weights), grad=None)
    try:
        pool = ExpertPool(weights[0].shape, weights[0].dtype, group)
        before = set(buffer._transport._windows.values())
        bind = CommWindow.bind

        def fail_bind(window, tensor):
            if rank == 1 and tensor is pool.local:
                raise ValueError("injected bind failure on EP rank 1")
            return bind(window, tensor)

        with monkeypatch.context() as patch:
            patch.setattr(CommWindow, "bind", fail_bind)
            with pytest.raises((ValueError, RuntimeError), match="EP rank 1"):
                buffer.prepare_expert_pools([pool])
        assert pool not in buffer._expert_pools
        assert set(buffer._transport._windows.values()) == before
        buffer.prepare_expert_pools([pool])
        window = buffer._expert_pool_view(pool).window
        assert window.is_valid
        buffer.release_expert_pools([pool])
        assert not window.is_valid

        # The released pool can be registered again.
        buffer.prepare_expert_pools([pool])
        window = buffer._expert_pool_view(pool).window
        buffer.release_expert_pools([pool])
        assert not window.is_valid
    finally:
        buffer.destroy()


@pytest.mark.rdma_smoke
def test_shared_scratch_when_prefetch_exceeds_reduce_limit(two_rank_domains):
    """Buffer allocates one shared expert scratch window even when prefetch needs more than reduce."""
    rank, world = two_rank_domains
    if world != 4:
        pytest.skip("requires 4 ranks across 2 two-rank domains so reduce hits its 4 MiB limit")
    S, H, Hp, K, epn = 16, 1024, 4096, 2, 2
    E = world * epn
    buf = Buffer(
        S, H, K, E, world, num_sms=8, token_padding=8, num_contexts=5,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (Hp, H)),
        grad=ExpertSpec(torch.float32),
        explicitly_destroy=True,
    )
    try:
        ctx = buf._require_ctx()
        cw = ctx['comm_windows']
        assert len(buf._buffer_windows) == 2
        assert cw['hidden'].window is not cw['meta'].window
        assert cw['prefetch_weight_scratch'].nbytes > cw['reduce_scratch'].nbytes
        assert cw['reduce_scratch'].window is cw['prefetch_weight_scratch'].window is cw['meta'].window
        assert cw['reduce_scratch'].offset == cw['prefetch_weight_scratch'].offset > 0
        assert (cw['meta'].window is cw['planner_histogram'].window
                is cw['reduce_control'].window is cw['prefetch_weight_control'].window
                is cw['dispatch_send'].window is cw['dispatch_recv'].window)
        assert cw['planner_histogram'].offset > 0
        assert cw['reduce_control'].offset > cw['planner_histogram'].offset
        assert cw['prefetch_weight_control'].offset > cw['reduce_control'].offset
        assert cw['reduce_scratch'].offset > cw['prefetch_weight_control'].offset
        assert cw['dispatch_send'].offset > cw['reduce_scratch'].offset
        assert cw['dispatch_recv'].offset > cw['dispatch_send'].offset

        # Route heavily to expert 0 to trigger cross-domain prefetch and gradient reduction.
        routes = torch.zeros((S, K), dtype=torch.int32, device='cuda')
        routes[:, 1] = (rank * epn + 1) % E
        counts = torch.bincount(routes.flatten(), minlength=E).to(torch.int32)
        hidden = torch.full((S, H), float(rank + 1), dtype=torch.bfloat16, device='cuda')
        h_out, _, _, plan = buf.dispatch(hidden, topk_experts_sk=routes, tokens_per_expert=counts)
        comb, _, _ = buf.combine(plan=plan, hidden_nvsh=h_out)
        torch.testing.assert_close(comb, (hidden.float() * K).to(torch.bfloat16), rtol=0, atol=0)

        w_shapes = ((epn, Hp, H), (epn, Hp, H), (epn, H, Hp))
        local_weights = tuple(
            torch.full(shape, float(rank * 10 + i + 1), dtype=torch.bfloat16, device='cuda')
            for i, shape in enumerate(w_shapes)
        )
        w_pools = tuple(ExpertPool(shape, torch.bfloat16) for shape in w_shapes)
        w_aliases = tuple(expert_pool_compute_alias(p) for p in w_pools)
        for alias in w_aliases:
            alias.fill_(-1)
        buf.prefetch_weight(
            plan=plan,
            local_gate_weight=local_weights[0], local_up_weight=local_weights[1], local_down_weight=local_weights[2],
            gate_prefetch_buffer=w_pools[0], up_prefetch_buffer=w_pools[1], down_prefetch_buffer=w_pools[2],
        )
        torch.cuda.synchronize()
        etc = plan.rail.experts_to_copy.cpu()
        for slot in range(epn):
            expert = int(etc[rank, slot].item())
            if expert >= 0:
                owner = expert // epn
                for i, alias in enumerate(w_aliases):
                    torch.testing.assert_close(
                        alias[slot], torch.full_like(alias[slot], float(owner * 10 + i + 1)), rtol=0, atol=0,
                    )

        local_grads = tuple(torch.zeros(shape, dtype=torch.float32, device='cuda') for shape in w_shapes)
        g_pools = tuple(ExpertPool(shape, torch.float32) for shape in w_shapes)
        g_aliases = tuple(expert_pool_compute_alias(p) for p in g_pools)
        for i, alias in enumerate(g_aliases):
            alias.fill_(float(rank + 1 + i))
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        buf.reduce_grad(
            plan=plan,
            local_gate_grad=local_grads[0], local_up_grad=local_grads[1], local_down_grad=local_grads[2],
            gate_reduce_buffer=g_pools[0], up_reduce_buffer=g_pools[1], down_reduce_buffer=g_pools[2],
        )
        torch.cuda.synchronize()
        for i, grad in enumerate(local_grads):
            for le in range(epn):
                expert = rank * epn + le
                expected = sum(
                    float(src + 1 + i)
                    for src in range(world)
                    for slot in range(epn)
                    if int(etc[src, slot].item()) == expert
                )
                torch.testing.assert_close(grad[le], torch.full_like(grad[le], expected), rtol=0, atol=0)
    finally:
        buf.destroy()


@pytest.mark.rdma_smoke
@pytest.mark.parametrize("mode", ["bf16_3proj", "mxfp8_6proj"])
def test_nvlink_prefetch_scatter_bcast_all_regimes(dist_env, rdma_comm, mode):
    """Exercise the D==1 compile-time scatter-broadcast fast path across all copy regimes."""
    from moonep.rdma_prefetch import RdmaPrefetchKernel
    from tests.planning_test_utils import single_domain_regime_plans

    rank, world = dist_env
    if world < 2 or rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires >= 2 ranks in a single NCCL LSA domain (D=1)")
    epn = 3
    if mode == "bf16_3proj":
        w_spec = ExpertSpec.from_gate_shape(torch.bfloat16, (512, 512))
        s_spec = None
        w_shapes = ((epn, 512, 512), (epn, 512, 512), (epn, 512, 512))
        s_shapes = ()
    else:
        w_spec = ExpertSpec.from_gate_shape(torch.float8_e4m3fn, (512, 512))
        s_spec = ExpertSpec(torch.uint8, (512, 16), (512, 16), (512, 16))
        w_shapes = ((epn, 512, 512), (epn, 512, 512), (epn, 512, 512))
        s_shapes = ((epn, 512, 16), (epn, 512, 16), (epn, 512, 16))

    buf = Buffer(
        16, 512, 2, epn * world, world, num_sms=8, token_padding=8,
        weight=w_spec, scale=s_spec, grad=None, explicitly_destroy=True,
    )
    try:
        ctx = buf._require_ctx()
        op = ctx["prefetch"]
        assert op.frame_layout.D == 1
        assert op.frame_bytes == (256 << 10)
        assert op.paged is False
        k_shape = RdmaPrefetchKernel(
            world, world, epn * world, op.frame_layout.T, op._sizes, op.frame_bytes,
            op.blocks, op.transport._prefetch_signal_base, op.groups, op.transport.lsa_multimem_enabled,
        )
        assert k_shape.threads == 96

        w_locals = [torch.empty(sh, dtype=w_spec.dtype, device="cuda") for sh in w_shapes]
        s_locals = [torch.empty(sh, dtype=torch.uint8, device="cuda") for sh in s_shapes]
        sources = (*w_locals, *s_locals)

        def row(p, expert, epoch):
            idx = torch.arange(sources[p][0].nbytes, device="cuda", dtype=torch.int32)
            if expert < 0:
                return torch.full_like(idx, 251, dtype=torch.uint8)
            if p < 3:
                values = expert * 31 + p * 17 + epoch * 7 + (idx >> 8)
            else:
                values = expert * 19 + (p - 3) * 13 + epoch * 5 + idx
            return (values % 239 + 1).to(torch.uint8)

        def payload(experts, epoch):
            return [torch.stack([row(p, e, epoch) for e in experts]) for p in range(len(sources))]

        local = range(rank * epn, (rank + 1) * epn)
        for t, data in zip(sources, payload(local, 0), strict=True):
            t.view(torch.uint8).view(epn, -1).copy_(data)

        w_pools = [ExpertPool(sh, w_spec.dtype) for sh in w_shapes]
        s_pools = [ExpertPool(sh, torch.uint8) for sh in s_shapes]
        all_pools = [*w_pools, *s_pools]
        buf.prepare_expert_pools(all_pools)
        aliases = [expert_pool_compute_alias(p) for p in all_pools]
        pool_views = tuple(buf._expert_pool_view(p) for p in all_pools)

        bound = []
        for name, ref in single_domain_regime_plans(world, epn):
            rail, table = build_frame_tables(ref, op.frame_layout, op.transport)
            bound.append((name, ref, op.bind(rail, table)))

        for name, ref, prepared in bound:
            graph = torch.cuda.CUDAGraph()
            op._launch_validated(prepared, sources, pool_views)
            torch.cuda.synchronize()
            dist.barrier()
            with torch.cuda.graph(graph):
                op._launch_validated(prepared, sources, pool_views)
            for slow_rank in range(world):
                epoch = slow_rank + 1
                data = payload(local, epoch)
                expected = payload(ref.experts_to_copy[rank].tolist(), epoch)
                torch.cuda.synchronize()
                dist.barrier()
                # Delay both publication and replay on the same stream.
                if rank == slow_rank:
                    torch.cuda._sleep(10_000_000)
                for t, values in zip(sources, data, strict=True):
                    t.view(torch.uint8).view(epn, -1).copy_(values)
                for a in aliases:
                    a.view(torch.uint8).fill_(251)
                graph.replay()
                # Observe local outputs before any cross-rank synchronization.
                checks = [(a.view(torch.uint8).view(epn, -1) == values).all(dim=1)
                          for a, values in zip(aliases, expected, strict=True)]
                failed = (~torch.stack(checks)).nonzero().tolist()
                assert_all_ranks(not failed, rank, world, f"{mode}/{name}/e{epoch}", f"projection/slot {failed}")
            graph.reset()
            del graph
    finally:
        buf.destroy()


@pytest.mark.rdma_smoke
@pytest.mark.parametrize("ts_pair", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_single_issuer_two_local_rows_direct_fanout_regression(dist_env, rdma_comm, ts_pair):
    """Exercise the six-projection single issuer on two multicast rows of the same owner."""
    from tests.planning_test_utils import rail_plan_from_allocation

    rank, world = dist_env
    width = rdma_comm.team_lsa.n_ranks
    if rdma_comm.n_lsa_teams not in (1, 2) or width < 3:
        pytest.skip("requires one or two LSA domains with at least two peers per owner")
    epn = 2
    w_spec = ExpertSpec.from_gate_shape(torch.float8_e4m3fn, (512, 512))
    s_spec = ExpertSpec(torch.uint8, (512, 16), (512, 16), (512, 16))
    buf = Buffer(
        16, 512, 2, epn * world, world, num_sms=8, token_padding=8,
        weight=w_spec, scale=s_spec, grad=None, explicitly_destroy=True,
    )
    try:
        ctx = buf._require_ctx()
        op = ctx["prefetch"]
        alloc = torch.eye(world, dtype=torch.int64).repeat_interleave(epn, dim=1)
        for owner in range(0, world, width):
            alloc[owner + 1:owner + width, owner * epn:(owner + 1) * epn] = 1
        ref = rail_plan_from_allocation(alloc, width)
        ref.two_stage.zero_()
        for owner in range(0, world, width):
            ref.two_stage[owner * epn] = ts_pair[0]
            ref.two_stage[owner * epn + 1] = ts_pair[1]
        rail, table = build_frame_tables(ref, op.frame_layout, op.transport)
        prepared = op.bind(rail, table)
        w_shapes = ((epn, 512, 512),) * 3
        s_shapes = ((epn, 512, 16),) * 3
        sources = tuple(
            torch.empty(sh, dtype=w_spec.dtype if idx < 3 else torch.uint8, device="cuda")
            for idx, sh in enumerate([*w_shapes, *s_shapes])
        )
        for p, t in enumerate(sources):
            u = t.view(torch.uint8)
            for le in range(epn):
                e = rank * epn + le
                idx = torch.arange(u[le].numel(), device="cuda", dtype=torch.int32)
                u[le].view(-1).copy_(((e * 29 + p * 11 + (idx >> 7)) % 239 + 1).to(torch.uint8))
        pools = [ExpertPool(sh, w_spec.dtype if idx < 3 else torch.uint8) for idx, sh in enumerate([*w_shapes, *s_shapes])]
        buf.prepare_expert_pools(pools)
        for p in pools:
            p.local.view(torch.uint8).fill_(251)
        torch.cuda.synchronize()
        dist.barrier()
        op._launch_validated(prepared, sources, tuple(buf._expert_pool_view(p) for p in pools))
        torch.cuda.synchronize()
        dist.barrier()
        etc = ref.experts_to_copy.cpu()
        owner = rank // width * width
        assert etc[rank].tolist() == ([-1, -1] if rank == owner else [owner * epn, owner * epn + 1])
        for p_idx, pool in enumerate(pools):
            u = pool.local.view(torch.uint8)
            for slot in range(epn):
                e = int(etc[rank, slot].item())
                if e >= 0:
                    idx = torch.arange(u[slot].numel(), device="cuda", dtype=torch.int32)
                    exp = ((e * 29 + p_idx * 11 + (idx >> 7)) % 239 + 1).to(torch.uint8)
                    assert torch.equal(u[slot].view(-1), exp), f"ts={ts_pair} proj={p_idx} slot={slot} e={e}"
                else:
                    assert bool((u[slot] == 251).all()), f"ts={ts_pair} proj={p_idx} unused slot={slot}"
    finally:
        buf.destroy()
