"""Exercise the public backward weight path with the same plans as prefetch."""
import gc
import time
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertPool, ExpertSpec
from tests.kernel_test_utils import (
    assert_all_ranks, expert_pool_compute_alias, graph_checks_all_ranks, graph_kernel_grids, make_rdma_test_buffer,
)
from moonep.rdma_grad_reduce import RdmaGradReduce, TILE_BYTES
from tests.planning_test_utils import build_frame_tables, rail_plan_from_allocation
from tests.rdma_planning_reference import plan_prefetch


@pytest.fixture(scope='module')
def rdma_buffer(two_rank_domains):
    _, world = two_rank_domains
    t = make_rdma_test_buffer(world)
    yield t
    t.destroy()


def gradient_payload(*words):
    return ExpertSpec(torch.float32, *((n,) for n in words))


def test_buffer_requires_expert_configuration():
    from moonep.expert_layout import ExpertLayout
    with pytest.raises(TypeError, match='weight'):
        Buffer(16, 128, 2, 8, 4)
    weight = ExpertSpec.from_gate_shape(torch.bfloat16, (256,128))
    for kwargs in (dict(weight=weight, grad=ExpertSpec(torch.float16)),
                   dict(weight=ExpertSpec(torch.int32), grad=None),
                   dict(weight=ExpertSpec(torch.bfloat16), grad=ExpertSpec(torch.float32)),
                   dict(weight=ExpertSpec.from_gate_shape("fp8",(256,64)), grad=None)):
        with pytest.raises(ValueError):
            ExpertLayout(128, scale=None, **kwargs)
    with pytest.raises(TypeError, match="ExpertSpec"):
        ExpertLayout(128, torch.bfloat16, None, None)
    with pytest.raises(ValueError, match="even"):
        ExpertSpec.from_gate_shape("mxfp4", (255,64))
    packed = ExpertLayout(128, ExpertSpec("mxfp4"), ExpertSpec.from_gate_shape(torch.float32,(256,128)), None)
    assert packed.weight.shapes == ((256,64),(256,64),(128,128))
    with pytest.raises(ValueError, match="positive"):
        ExpertSpec(torch.uint8, (8,0), (8,4), (4,8))


@pytest.mark.rdma_smoke
def test_reduce_grad_preserves_rank_order(dist_env, rdma_comm):
    """Each relay must use the same FP32 tree, even when its own slot is last."""
    if dist_env[1] < 4:
        pytest.skip("requires an owner and at least three replicas")
    width = rdma_comm.team_lsa.n_ranks
    # Exercise the short, two-wave schedule on wide NVLink teams.
    _check_rank_order(dist_env, width, 1024 if width > 16 else 512)


@pytest.mark.parametrize("num_sms", [24, 32])
def test_rdma_grad_reduce_short_stripes(dist_env, rdma_comm, num_sms):
    if rdma_comm.n_lsa_teams < 2 or rdma_comm.team_lsa.n_ranks != 8:
        pytest.skip("requires multiple eight-rank LSA teams")
    # A 108 MiB payload gives each rail 27 frames, uneven over four waves.
    _check_rank_order(dist_env, 8, 3072, num_sms)


def _check_rank_order(dist_env, width, hidden, num_sms=None):
    rank, world = dist_env
    tokens, epn = 16, 3
    buf = Buffer(
        tokens, hidden, 1, epn * world, world, num_sms=num_sms, token_padding=8,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (hidden, hidden)),
        grad=ExpertSpec(torch.float32), explicitly_destroy=True,
    )
    try:
        # Saturating expert 0 fills one slot on every other rank. At EP4 in
        # one domain its six frames split evenly across three relay ranks.
        x = torch.ones((tokens, hidden), dtype=torch.bfloat16, device="cuda")
        routes = torch.zeros((tokens, 1), dtype=torch.int32, device="cuda")
        hist = torch.zeros(epn * world, dtype=torch.int32, device="cuda")
        hist[0] = tokens
        _, _, _, plan = buf.dispatch(x, topk_experts_sk=routes, tokens_per_expert=hist)
        slots = plan.experts_to_copy[rank].tolist()
        assert_all_ranks((0 in slots) == (rank != 0), rank, world, "replicas of expert 0")
        if width == world:
            assert_all_ranks(plan.rail.two_stage[0].item() == 1, rank, world, "local relay")

        names = ("gate", "up", "down")
        shape = (epn, hidden, hidden)
        pools = [ExpertPool(shape, torch.float32) for _ in names]
        buf.prepare_expert_pools(pools)
        args = {f"{name}_reduce_buffer": pool for name, pool in zip(names, pools, strict=True)}
        # Four FP32 patterns repeat in every tile. Reordering the first
        # three replicas loses a residual or overflows a finite sum.
        large, extreme = 2.0**25, 2.0**127
        values = torch.zeros((world, 4), dtype=torch.float32, device="cuda")
        values[:4] = values.new_tensor([
            [0, large, -large, 1],
            [0, 1, -1, 2.0**-26],
            [0, extreme, -extreme, extreme],
            [large, -large, 1, 0],
        ]).T
        if 3 <= width < world:
            # With three home replicas, keep column 0 for IMPORT. Starting
            # with the third replica loses the 1 in (large - large) + 1.
            # The foreign STAGE still exercises cancellation and overflow.
            stage_cols = slice(1 if width >= 4 else 0, 3)
            values[width:width + 3, stage_cols] = values[1:4, stage_cols].clone()
            values[:width, stage_cols] = 0

        def ordered_sum(rows):
            result = rows[0]
            for row in rows[1:]:
                result = result + row
            return result

        # The owner rail starts with the existing gradient. Other rails
        # first merge local replicas and one partial per foreign domain.
        frames_per_proj = hidden * hidden * 4 // buf._require_ctx()["grad_reduce"].frame_bytes
        frames = len(names) * frames_per_proj
        expected = values.new_zeros((frames, 4))
        if rank == 0:
            packets = [ordered_sum(values[r:r + width]) for r in range(width, world, width)]
            inputs = [*values[1:width], *packets]
            owner_frames = round(frames / width) if width < world else 0
            expected[:owner_frames] = ordered_sum([values[0], *inputs])
            expected[owner_frames:] = values[0] + ordered_sum(inputs)

        # Only RDMA accepts unaligned gradients. Include a mixed launch
        # with scalar owner accumulation and aligned peer transfers.
        modes = ("aligned",) if width == world else ("aligned", "owner_offset", "all_offset")
        for mode in modes:
            offset = int(mode == "all_offset" or (mode == "owner_offset" and rank == 0))
            for name, pool in zip(names, pools, strict=True):
                grad = values.new_zeros((epn * hidden * hidden + offset,))[offset:].view(shape)
                if rank == 0:
                    grad[0].view(-1, 4).copy_(values[0])
                pool.local.fill_(-17.)
                if rank != 0:
                    pool.local[slots.index(0)].view(-1, 4).copy_(values[rank])
                args[f"local_{name}_grad"] = grad
            buf.reduce_grad(plan, **args)

            ok = torch.ones((), dtype=torch.bool, device="cuda")
            for p, (name, pool) in enumerate(zip(names, pools, strict=True)):
                grad = args[f"local_{name}_grad"]
                start = frames_per_proj * p
                ok &= (grad[0].view(frames_per_proj, -1, 4) == expected[start:start + frames_per_proj, None, :]).all()
                ok &= (grad[1:] == 0.).all()
                for slot, expert in enumerate(slots):
                    ok &= (pool.local[slot] == (0. if expert >= 0 else -17.)).all()
            assert_all_ranks(ok.item(), rank, world, f"rank order {width=} {mode=}")
    finally:
        buf.destroy()


@pytest.mark.rdma_smoke
def test_reduce_sm_budget(rdma_buffer):
    transport = rdma_buffer._transport
    available = torch.cuda.get_device_properties(transport.device).multi_processor_count
    ctx = dict(rdma=transport, R=transport.world_size, E=transport.world_size, num_sms=available, comm_windows={})
    try:
        assert RdmaGradReduce(ctx, gradient_payload(64,64,64)).blocks == available
    finally:
        transport.unregister([v.window for v in ctx['comm_windows'].values()])


@pytest.mark.rdma_smoke
def test_full_gpu_sms_rdma_e2e(two_rank_domains):
    """All RDMA operators honor num_sms up to the full device SM count without a 32-SM cap."""
    rank, world = two_rank_domains
    if world != 4:
        pytest.skip("requires four ranks")
    max_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    epn, tokens, k, hidden_dim = 2, 16, 2, 128
    intermediate = 512
    matrices = ((intermediate, hidden_dim), (intermediate, hidden_dim), (hidden_dim, intermediate))
    weights = tuple(torch.empty((epn, m, n // 2), dtype=torch.uint8, device="cuda") for m, n in matrices)
    scales = tuple(torch.empty((epn, m * n // 32), dtype=torch.uint8, device="cuda") for m, n in matrices)
    buf = Buffer(
        tokens, hidden_dim, k, epn * world, world,
        num_sms=max_sms, token_padding=8, num_contexts=5,
        weight=ExpertSpec.from_tensors(*weights),
        grad=ExpertSpec(torch.float32),
        scale=ExpertSpec.from_tensors(*scales),
        explicitly_destroy=True,
    )
    ctx = buf._require_ctx()
    assert ctx["num_sms"] == max_sms
    assert ctx["rdma_planner"].ctas == max_sms
    assert ctx["rdma_dispatch"].channels == 4 * max_sms
    assert ctx["rdma_combine"].sms == max_sms
    assert ctx["rdma_prefetch"].blocks == max_sms
    assert ctx["rdma_grad_reduce"].blocks == max_sms

    hidden = torch.full((tokens, hidden_dim), rank + 1, dtype=torch.bfloat16, device="cuda")
    route_weights = torch.full((tokens, k), 0.5, dtype=torch.float32, device="cuda")
    routes = torch.zeros((tokens, k), dtype=torch.int32, device="cuda")
    hist = torch.zeros(world * epn, dtype=torch.int32, device="cuda")
    hist[0] = tokens * k

    prefetch_args, grad_args = {}, {}
    weight_pools, scale_pools, grad_pools, grads = [], [], [], []
    for i, name in enumerate(("gate", "up", "down")):
        rows, cols = matrices[i]
        for kind, local, bucket in (("weight", weights[i], weight_pools), ("scale", scales[i], scale_pools)):
            pool = ExpertPool(local.shape, local.dtype)
            for slot in range(epn):
                local.view(torch.uint8)[slot].fill_((rank * epn + slot + 17 * i + 3) % 239)
            pool.local.view(torch.uint8).fill_(251)
            prefetch_args[f"local_{name}_{kind}"] = local
            prefix = name if kind == "weight" else f"{name}_scale"
            prefetch_args[f"{prefix}_prefetch_buffer"] = pool
            bucket.append(pool)
        grad = torch.full((epn, rows, cols), 2.0 + i, dtype=torch.float32, device="cuda")
        pool = ExpertPool(grad.shape, torch.float32)
        pool.local.fill_(float(rank + i + 1))
        grads.append(grad)
        grad_pools.append(pool)
        grad_args[f"local_{name}_grad"] = grad
        grad_args[f"{name}_reduce_buffer"] = pool

    buf.prepare_expert_pools([*weight_pools, *scale_pools, *grad_pools])
    graph = None
    def check_outputs(stage, cur_plan, cur_y, cur_yw):
        local_ok = torch.equal(cur_y, hidden * k) and torch.equal(cur_yw, route_weights)
        for i, (wp, sp) in enumerate(zip(weight_pools, scale_pools, strict=True)):
            for slot, e in enumerate(cur_plan.experts_to_copy[rank].tolist()):
                expected = (e + 17 * i + 3) % 239 if e >= 0 else 251
                local_ok = local_ok and bool((wp.local.view(torch.uint8)[slot] == expected).all())
                local_ok = local_ok and bool((sp.local.view(torch.uint8)[slot] == expected).all())
        for i, (grad, gp) in enumerate(zip(grads, grad_pools, strict=True)):
            for slot, e in enumerate(cur_plan.experts_to_copy[rank].tolist()):
                expected_pool = 0.0 if e >= 0 else float(rank + i + 1)
                local_ok = local_ok and bool((gp.local[slot] == expected_pool).all())
            if rank == 0:
                replicas = [r for r in range(world) if 0 in cur_plan.experts_to_copy[r].tolist()]
                expected_owner = (2.0 + i) + sum(float(r + i + 1) for r in replicas)
                local_ok = local_ok and bool((grad[0] == expected_owner).all())
        ok = torch.tensor(int(local_ok), dtype=torch.int32, device="cuda")
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        assert ok.item(), f"full-GPU SM RDMA E2E {stage} numerical check failed on at least one rank"

    try:
        # Warm up outside capture.
        h, w, _, plan = buf.dispatch(hidden, route_weights, routes, hist, zero_copy=True, router_weights_zero_copy=True)
        buf.prefetch_weight(plan=plan, **prefetch_args)
        y, yw, _ = buf.combine(plan, h, w, zero_copy=True, router_weights_zero_copy=True)
        buf.reduce_grad(plan=plan, **grad_args)
        torch.cuda.synchronize()
        check_outputs("warmup", plan, y, yw)

        # Re-initialize weight/scale/grad pools and capture to verify actual kernel grid dims == max_sms.
        for i, (wp, sp, grad, gp) in enumerate(zip(weight_pools, scale_pools, grads, grad_pools, strict=True)):
            wp.local.view(torch.uint8).fill_(251)
            sp.local.view(torch.uint8).fill_(251)
            grad.fill_(2.0 + i)
            gp.local.fill_(float(rank + i + 1))
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            h, w, _, plan = buf.dispatch(hidden, route_weights, routes, hist, zero_copy=True, router_weights_zero_copy=True)
            buf.prefetch_weight(plan=plan, **prefetch_args)
            y, yw, _ = buf.combine(plan, h, w, zero_copy=True, router_weights_zero_copy=True)
            buf.reduce_grad(plan=plan, **grad_args)
        with graph_checks_all_ranks(rank, world, "full-SM RDMA graph"):
            prefetch_symbol, = ctx["rdma_prefetch"].native.kernel_info
            reduce_symbol, = ctx["rdma_grad_reduce"].native.kernel_info
            observed = {}
            for name, grid in graph_kernel_grids(graph):
                for key in (b"RdmaPlanningKernel", b"RdmaDispatchKernel", b"RdmaCombineKernel"):
                    if key in name:
                        observed[key] = grid
                if name == prefetch_symbol.encode():
                    observed[b"RdmaPrefetchKernel"] = grid
                if name == reduce_symbol.encode():
                    observed[b"RdmaGradReduceKernel"] = grid
            expected_grids = {
                b"RdmaPlanningKernel": max_sms,
                b"RdmaDispatchKernel": max_sms,
                b"RdmaCombineKernel": max_sms,
                b"RdmaPrefetchKernel": max_sms,
                b"RdmaGradReduceKernel": max_sms,
            }
            assert observed == expected_grids
        graph.replay()
        torch.cuda.synchronize()
        check_outputs("replay", plan, y, yw)
    finally:
        torch.cuda.synchronize()
        if graph is not None:
            graph.reset()
        buf.destroy()


def test_bare_placement_requires_dispatch_frames(rdma_buffer):
    transport = rdma_buffer._transport
    ranks = transport.world_size
    ctx = dict(rdma=transport, R=ranks, E=ranks, comm_windows={})
    op = RdmaGradReduce(ctx, gradient_payload(64, 64, 64))
    try:
        rail = plan_prefetch(torch.ones(ranks, dtype=torch.int64), ranks, transport.lsa_size, 1)
        with pytest.raises(ValueError, match="dispatch plan"):
            op.bind(rail, None)
    finally:
        transport.unregister([v.window for v in ctx['comm_windows'].values()])


@pytest.mark.parametrize(("words", "groups"), [
    pytest.param(65536, 1, marks=pytest.mark.rdma_smoke),
    pytest.param(4 << 20, 5, id="five-data-contexts", marks=pytest.mark.rdma_smoke),
])
def test_dispatch_and_reduce_replay_with_prebuilt_frames(two_rank_domains, words, groups):

    r, world = two_rank_domains
    tokens, k, epn = 16, 2, 2
    buf = Buffer(tokens, 128, k, world*epn, world, num_contexts=5,
                 weight=ExpertSpec.from_gate_shape(torch.bfloat16, (words//128, 128)), grad=ExpertSpec(torch.float32),
                 num_sms=32, token_padding=8, explicitly_destroy=True)
    transport = buf._transport
    assert buf._ctx['rdma_grad_reduce'].groups == groups
    graph = torch.cuda.CUDAGraph()
    shapes = ((epn, words//128, 128),)*2 + ((epn, 128, words//128),)
    grads = tuple(torch.empty(shape, device='cuda', dtype=torch.float32) for shape in shapes)
    pools = tuple(ExpertPool(shape, torch.float32) for shape in shapes)
    buf.prepare_expert_pools(pools)
    compute_grads = tuple(expert_pool_compute_alias(pool) for pool in pools)
    args = {f'local_{p}_grad': b for p,b in zip(('gate','up','down'), grads)}
    args.update({f'{p}_reduce_buffer': b for p,b in zip(('gate','up','down'), pools)})
    hidden = torch.zeros((tokens,128), device='cuda', dtype=torch.bfloat16)
    routes = torch.zeros((tokens,k), device='cuda', dtype=torch.int32)
    hist = torch.zeros(world*epn, device='cuda', dtype=torch.int32)
    hist[0] = tokens*k

    def fresh():
        _,_,_,plan = buf.dispatch(hidden, topk_experts_sk=routes, tokens_per_expert=hist)
        buf.reduce_grad(plan=plan, **args)
        return plan

    try:
        from unittest.mock import patch
        # Warm up lazy compilation before CUDA Graph capture; neither warmup
        # nor capture may register a late RDMA workspace.
        with patch.object(transport, 'allocate', side_effect=AssertionError('late workspace')):
            fresh()
            torch.cuda.synchronize()
            with patch('cutlass.cute.compile', side_effect=AssertionError('compiled during capture')):
                with torch.cuda.graph(graph):
                    warm = fresh()
        ctx = buf._require_ctx()
        op = ctx['rdma_grad_reduce']
        if words == 65536:
            assert ctx['rdma_prefetch'].scratch.window is op._scratch.window
        prepared = op.bind(warm.rail, warm.rdma)
        weight_frames = (6 * words + op.frame_bytes - 1) // op.frame_bytes
        grad_frames = (12 * words + op.frame_bytes - 1) // op.frame_bytes
        assert set(warm.rdma.frames) == {weight_frames, grad_frames}
        assert warm.rdma.frame_targets is warm.rail.topology and op.frame_bytes == 512 << 10
        assert prepared.tensors[3].data_ptr() == warm.rdma.frames[grad_frames].data_ptr()
        for expert in (0, world*epn-1, None, 0):
            selected = epn*r if expert is None else expert
            counts = torch.zeros(world*epn, dtype=torch.int32)
            if expert is None:
                counts[::epn] = tokens*k
            else:
                counts[expert] = world*tokens*k
            expected = plan_prefetch(counts, world, transport.lsa_size, tokens*k)
            copies = expected.experts_to_copy.tolist()
            routes.fill_(selected)
            hist.zero_()
            hist[selected] = tokens*k
            for i in range(3):
                grads[i].fill_(3)
                compute_grads[i].fill_(r+i+1)
            graph.replay()
            correct = torch.ones((), device='cuda', dtype=torch.bool)
            for i in range(3):
                for slot in range(epn):
                    value = 3 + sum(s+i+1 for s,row in enumerate(copies) if r*epn+slot in row)
                    correct &= (grads[i][slot] == value).all()
                    correct &= (compute_grads[i][slot] == (0 if copies[r][slot]>=0 else r+i+1)).all()
            ok = correct.int()
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            assert ok.item()
    finally:
        torch.cuda.synchronize()
        graph.reset()
        buf.destroy()


@pytest.mark.parametrize('layout', ['aligned', 'unaligned', 'aligned_tail'])
def test_reduce_grad_plan_graph_and_guards(two_rank_domains, layout):
    irregular = layout == 'unaligned'
    rank, world = two_rank_domains
    epn, E = 3, 3*world
    intermediate = 512 if layout == 'aligned' else 513
    buf = Buffer(8, 128, 2, E, world, num_sms=5, token_padding=8,
                 weight=ExpertSpec.from_gate_shape(torch.bfloat16, (intermediate, 128)), grad=ExpertSpec(torch.float32),
                 num_contexts=5, explicitly_destroy=True)
    transport = buf._transport
    graphs = []
    try:
        # Start with dispatch's real plan; also cover isolated local edges,
        # multiple replicas per domain, multiple sending domains and empty ranks.
        routes = torch.zeros((8, 2), dtype=torch.int32, device='cuda')
        counts = torch.bincount(routes.flatten(), minlength=E).int()
        _, _, _, plan = buf.dispatch(torch.zeros((8, 128), dtype=torch.bfloat16, device='cuda'),
                                     topk_experts_sk=routes, tokens_per_expert=counts)
        dispatch_rail = plan.rail
        alloc = torch.zeros((world, E), dtype=torch.int64)
        for r in range(world):
            alloc[r, r*epn] = 1
            alloc[r, 0] = 1
        alloc[0, epn+1] = 1
        alloc[0, 2*epn+1] = 1
        mixed = rail_plan_from_allocation(alloc, 2)
        empty = rail_plan_from_allocation(torch.eye(world, dtype=torch.int64).repeat_interleave(epn, dim=1), 2)
        sizes = (128 * intermediate,) * 3
        op = buf._require_ctx()['rdma_grad_reduce']

        def with_tables(reference):
            rail, tables = build_frame_tables(reference, op.frame_layout, transport)
            rdma = replace(plan.rdma, frames=tables.frames, frame_targets=tables.frame_targets)
            return replace(plan, rail=rail, experts_to_copy=rail.experts_to_copy,
                           frames=tables.frames, frame_targets=tables.frame_targets, rdma=rdma)
        plans = (plan, with_tables(mixed), with_tables(empty))
        local, pools, backing, indices = [], [], [], []
        for p, n in enumerate(sizes):
            shape = (epn, intermediate, 128) if p < 2 else (epn, 128, intermediate)
            offset = 1+(rank+2*p)%5 if irregular else 8
            data = torch.empty(epn*n+16, dtype=torch.float32, device='cuda')
            local.append(data[offset:offset+epn*n].view(shape))
            backing.append((data, offset, epn*n))
            pool = ExpertPool(shape, torch.float32)
            pools.append(pool)
            backing.append((pool._backing.view(torch.float32)[:epn*n+16], 0, epn*n))
            indices.append((torch.arange(n, device='cuda', dtype=torch.int32)%127-63).float())
        kwargs = {f'local_{k}_grad': x for k, x in zip(('gate','up','down'), local, strict=True)}
        kwargs.update({f'{k}_reduce_buffer': x for k, x in zip(('gate','up','down'), pools, strict=True)})

        def fill(epoch):
            for data, _, _ in backing:
                data.fill_(-303)
            for p in range(3):
                for slot in range(epn):
                    local[p][slot].fill_(5+epoch+p+slot)
                    pools[p].local[slot].view(-1).copy_(indices[p]+rank*17+epoch*3+p+slot)
                    local[p][slot,0,0] = (slot+1)*2.**-140
                    pools[p].local[slot,0,0] = (rank+1)*(-1)**p*2.**-140

        def check(reference, epoch):
            ok = torch.ones((), dtype=torch.bool, device='cuda')
            table = reference.experts_to_copy.tolist()
            for p in range(3):
                for slot in range(epn):
                    want = torch.full_like(indices[p], 5+epoch+p+slot)
                    for peer, row in enumerate(table):
                        expert = rank*epn+slot
                        if expert in row:
                            want += indices[p]+peer*17+epoch*3+p+row.index(expert)
                    tiny = sum(r+1 for r, row in enumerate(table) if rank*epn+slot in row)
                    want[0] = (slot+1+(-1)**p*tiny)*2.**-140
                    ok &= (local[p][slot].view(-1) == want).all()
                    expected = 0 if table[rank][slot] >= 0 else indices[p]+rank*17+epoch*3+p+slot
                    if table[rank][slot] < 0:
                        expected[0] = (rank+1)*(-1)**p*2.**-140
                    ok &= (pools[p].local[slot].view(-1) == expected).all()
            for data, offset, length in backing:
                ok &= (data[:offset] == -303).all() & (data[offset+length:] == -303).all()
            result = ok.int()
            dist.all_reduce(result, op=dist.ReduceOp.MIN)
            assert result.item(), 'owner gradient, consumed/unused replica slot or allocation guard'

        for epoch, plan in enumerate(plans):
            reference = plan.rail
            fill(epoch)
            if epoch == 1 and rank == world-1:
                time.sleep(.03)
            done = buf.reduce_grad(plan=plan, async_finish=True, **kwargs)
            done.wait()
            check(reference, epoch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                buf.reduce_grad(plan=plan, **kwargs)
            graphs.append(graph)
        for epoch in range(3, 12):
            i = epoch % 3
            fill(epoch)
            graphs[i].replay()
            check((dispatch_rail, mixed, empty)[i], epoch)
        # A training iteration may drop its Python plan while its graph still
        # owns the captured call. Keep only that metadata and reuse the windows.
        ephemeral_plan = with_tables(mixed)
        n_windows = len(buf._require_ctx()['comm_windows'])
        buf.reduce_grad(plan=ephemeral_plan, **kwargs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            buf.reduce_grad(plan=ephemeral_plan, **kwargs)
        graphs.append(graph)
        del ephemeral_plan
        gc.collect()
        assert len(buf._require_ctx()['comm_windows']) == n_windows
        fill(12)
        graph.replay()
        check(mixed, 12)
    finally:
        torch.cuda.synchronize()
        for graph in graphs:
            graph.reset()
        buf.destroy()


@pytest.mark.rdma_smoke
def test_single_local_replica_crosses_2gib(two_rank_domains):
    rank, world = two_rank_domains
    boundary = (1 << 31) // 4  # FP32 elements
    tile_words = TILE_BYTES // 4
    sizes = (boundary + tile_words, tile_words, tile_words)
    buf = make_rdma_test_buffer(world)
    try:
        transport = buf._transport
        ctx = dict(rdma=transport, R=world, E=world, comm_windows={})
        op = RdmaGradReduce(ctx, gradient_payload(*sizes))
        # One replica per owner, all within two-rank domains, reduces each projection in one wave.
        placement = torch.eye(world, dtype=torch.int64)
        ranks = torch.arange(world)
        placement[ranks, ranks ^ 1] = 1
        plan = rail_plan_from_allocation(placement, transport.lsa_size)
        rail, tables = build_frame_tables(plan, op.frame_layout, transport)

        grads = tuple(torch.ones((1, n), dtype=torch.float32, device='cuda') for n in sizes)
        pools = tuple(transport.allocate((1, n), torch.float32) for n in sizes)
        for pool in pools:
            pool.tensor.fill_(rank + 1)
        grads[0][0, boundary:].fill_(10)
        pools[0].tensor[0, boundary:].fill_(2 * (rank + 1))
        op.reduce(rail, grads, pools, rdma_plan=tables)

        peer_value = (rank ^ 1) + 1
        gate = grads[0][0]
        correct = (gate[boundary - tile_words:boundary] == 1 + peer_value).all()
        correct &= (gate[boundary:] == 10 + 2 * peer_value).all()
        verdict = correct.int()
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item()
    finally:
        buf.destroy()


def test_local_fanin_uses_only_replica_pools(dist_env, rdma_comm):
    """Intermediates of a pure NVLink fan-in must leave RDMA scratch untouched."""
    rank, ranks = dist_env
    if ranks != 4 or rdma_comm.team_lsa.n_ranks != ranks:
        pytest.skip('uses a four-rank physical NVLink domain')
    rdma_buffer = make_rdma_test_buffer(ranks, num_contexts=4)
    assert not rdma_buffer.rdma_enabled and rdma_buffer.num_contexts == 0
    t = rdma_buffer._transport
    sizes = (24576, 32768, 4096)
    op = RdmaGradReduce(dict(rdma=t, R=ranks, E=ranks, num_sms=32, comm_windows={}), gradient_payload(*sizes), chunk_bytes=8192)
    grads = tuple(torch.empty((1, n), device='cuda') for n in sizes)
    pools = tuple(t.allocate((1, n), torch.float32) for n in sizes)
    try:
        a = torch.eye(ranks, dtype=torch.int64)
        a[1:, 0] = 1
        plan = rail_plan_from_allocation(a, ranks)
        plan.two_stage[0] = 1
        op._scratch.tensor.fill_(93)
        for p, (grad, pool) in enumerate(zip(grads, pools)):
            grad.fill_(3+p)
            pool.tensor.fill_(1+rank+p)
        rail, tables = build_frame_tables(plan, op.frame_layout, t)
        op.reduce(rail, grads, pools, rdma_plan=tables)
        ok = (op._scratch.tensor == 93).all()
        for p, (grad, pool) in enumerate(zip(grads, pools)):
            expected = 3+p + (sum(1+s+p for s in range(1,ranks)) if rank == 0 else 0)
            ok &= (grad == expected).all() & (pool.tensor == (0 if rank else 1+p)).all()
        verdict = ok.int()
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item()
    finally:
        rdma_buffer.destroy()


@pytest.mark.parametrize("weight_dtype, packing", [(torch.float8_e4m3fn, 1), (torch.uint8, 2)])
def test_quantized_prefetch_and_fp32_gradient_queues(two_rank_domains, weight_dtype, packing):
    rank, world = two_rank_domains
    epn, tokens, words = 2, 16, 256 << 10
    intermediate = words // 128
    scale_shape = (words//32,)
    matrices = ((intermediate, 128), (intermediate, 128), (128, intermediate))
    weights = tuple(torch.empty((epn, m, n//packing), dtype=weight_dtype, device='cuda') for m,n in matrices)
    scales = tuple(torch.empty((epn, *scale_shape), dtype=torch.uint8, device='cuda') for _ in matrices)
    buffer = Buffer(tokens, 128, 2, epn * world, world, num_contexts=5,
                    weight=ExpertSpec.from_tensors(*weights), grad=ExpertSpec(torch.float32),
                    scale=ExpertSpec.from_tensors(*scales),
                    num_sms=32, token_padding=8, explicitly_destroy=True)
    ctx = buffer._require_ctx()
    sizes = tuple((n,) * 3 for n in (words // packing, words // 32, words * 4))
    weight_sizes, scale_sizes, grad_sizes = sizes
    frame = 512 << 10
    prefetch_frame = 256 << 10
    counts = ((sum(weight_sizes + scale_sizes) + prefetch_frame - 1) // prefetch_frame,
              (sum(grad_sizes) + frame - 1) // frame)
    hidden = torch.ones((tokens, 128), dtype=torch.bfloat16, device='cuda')
    topk = torch.zeros((tokens, 2), dtype=torch.int32, device='cuda')
    hist = torch.zeros(world * epn, dtype=torch.int32, device='cuda')
    hist[0] = 2 * tokens
    bindings, grad_args, prefetch_args = [], {}, {}

    def fresh():
        return buffer.dispatch(hidden, topk_experts_sk=topk, tokens_per_expert=hist)[3]

    try:
        op = ctx['rdma_grad_reduce']
        plan = fresh()
        assert plan.rdma.frame_targets is plan.rail.topology
        assert set(plan.rdma.frames) == set(counts)
        prepared = op.bind(plan.rail, plan.rdma)
        assert op.frame_bytes == frame
        assert prepared.tensors[3].data_ptr() == plan.rdma.frames[counts[-1]].data_ptr()
        missing = replace(plan.rdma, frames={n:t for n,t in plan.rdma.frames.items() if n != counts[-1]})
        with pytest.raises(ValueError, match="frame count"):
            op.bind(plan.rail, missing)
        cloned = plan.clone()
        assert cloned.rdma.frame_targets is cloned.rail.topology
        assert cloned.rdma.frame_targets is not plan.rdma.frame_targets
        for i, name in enumerate(('gate', 'up', 'down')):
            rows, cols = matrices[i]
            for kind, local in (("weight", weights[i]), ("scale", scales[i])):
                pool = ExpertPool(local.shape, local.dtype)
                for slot in range(epn):
                    local.view(torch.uint8)[slot].fill_(rank * epn + slot + 31 * i)
                pool.local.view(torch.uint8).fill_(251)
                prefetch_args[f'local_{name}_{kind}'] = local
                prefix = name if kind == 'weight' else f'{name}_scale'
                prefetch_args[f'{prefix}_prefetch_buffer'] = pool
                bindings.append((pool, i))
            grad = torch.full((epn, rows, cols), 2., device='cuda')
            pool = ExpertPool(grad.shape, torch.float32)
            pool.local.fill_(rank + i + 1)
            grad_args[f'local_{name}_grad'], grad_args[f'{name}_reduce_buffer'] = grad, pool
        # Equal byte counts do not authorize a different physical matrix layout.
        wrong = grad_args['local_gate_grad'].view(epn, 128, intermediate)
        wrong_pool = ExpertPool(wrong.shape, wrong.dtype)
        with pytest.raises(ValueError, match="gate gradient expects"):
            buffer.reduce_grad(plan, **{**grad_args, "local_gate_grad": wrong, "gate_reduce_buffer": wrong_pool})
        other_dtype = torch.float8_e4m3fn if packing == 2 else torch.uint8
        wrong_weight_pool = ExpertPool(weights[0].shape, other_dtype)
        with pytest.raises(ValueError, match="gate weight expects"):
            buffer.prefetch_weight(plan, **{**prefetch_args, "local_gate_weight": weights[0].view(other_dtype),
                "gate_prefetch_buffer": wrong_weight_pool})
        with pytest.raises(ValueError):
            buffer.prefetch_weight(plan, **{**prefetch_args, "local_gate_scale": None})
        buffer.prefetch_weight(plan, **prefetch_args)
        buffer.reduce_grad(cloned, **grad_args)
        copies = plan.rail.experts_to_copy.tolist()
        ok = torch.ones((), dtype=torch.bool, device='cuda')
        for pool, i in bindings:
            for slot, expert in enumerate(copies[rank]):
                want = expert + 31*i if expert >= 0 else 251
                ok &= (pool.local.view(torch.uint8)[slot] == want).all()
        for i, name in enumerate(('gate', 'up', 'down')):
            for slot, expert in enumerate(copies[rank]):
                value = 2 + sum(r+i+1 for r, row in enumerate(copies) if rank*epn+slot in row)
                ok &= (grad_args[f'local_{name}_grad'][slot] == value).all()
                ok &= (grad_args[f'{name}_reduce_buffer'].local[slot] == (0 if expert >= 0 else rank+i+1)).all()
        verdict = ok.int()
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item()
    finally:
        buffer.destroy()


def test_overlapping_window_views_across_unpaced_epochs(rdma_buffer):
    """A rank may write its pool for the next call as soon as its kernel exits."""
    transport = rdma_buffer._transport
    rank, world = transport.rank, transport.world_size
    epn, row = 2, 32768
    ctx = dict(rdma=transport, R=world, E=world*epn, num_sms=8, comm_windows={})
    op = RdmaGradReduce(ctx, gradient_payload(row,row,row), chunk_bytes=8192)
    other_ctx = dict(ctx, num_sms=2, comm_windows={})
    other = RdmaGradReduce(other_ctx, gradient_payload(row,row,row), chunk_bytes=16384)
    data = [transport.allocate((epn*row+32,), torch.float32) for _ in range(6)]
    graph = torch.cuda.CUDAGraph()
    try:
        a = torch.zeros((world, world*epn), dtype=torch.int64)
        for r in range(world):
            a[r, epn*r] = 1
        a[2, 0] = a[0, epn] = a[3, 2*epn] = 1
        mixed = rail_plan_from_allocation(a, 2)
        local = rail_plan_from_allocation(torch.eye(world, dtype=torch.int64).repeat_interleave(epn, dim=1), 2)
        order = (mixed, local, mixed, mixed)
        operators = (op, other, other, op)
        frames = [build_frame_tables(p, operation.frame_layout, transport)
                  for operation, p in zip(operators, order, strict=True)]

        offset_views = []
        for call in range(len(order)):
            offsets = [1+(5*rank+7*call+3*i)%29 for i in range(6)]
            views = [d.window.bind(d.tensor[k:k+epn*row].view(epn,row))
                     for d,k in zip(data,offsets,strict=True)]
            offset_views.append((offsets, views))
        sample = (torch.arange(row, device='cuda', dtype=torch.int32)%97).float()
        saved = torch.empty((len(order),6,epn*row+32), device='cuda')
        for call in (0, 1):
            _, views = offset_views[call]
            operators[call].reduce(frames[call][0], [v.tensor for v in views[:3]], views[3:], rdma_plan=frames[call][1])
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            for call, plan in enumerate(order):
                _, views = offset_views[call]
                if rank == call % world:
                    torch.cuda._sleep(100000)
                for p, d in enumerate(data):
                    d.tensor.fill_(-303)
                    for slot in range(epn):
                        views[p].tensor[slot].copy_(sample+17*rank+5*p+slot+call)
                operators[call].reduce(frames[call][0], [v.tensor for v in views[:3]], views[3:], rdma_plan=frames[call][1])
                for p, d in enumerate(data):
                    saved[call,p].copy_(d.tensor)
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        ok = torch.ones((),device='cuda',dtype=torch.bool)
        for call, plan in enumerate(order):
            table = plan.experts_to_copy.tolist()
            for p, k in enumerate(offset_views[call][0]):
                result = saved[call,p,k:k+epn*row].view(epn,row)
                ok &= (saved[call,p,:k] == -303).all() & (saved[call,p,k+epn*row:] == -303).all()
                for slot in range(epn):
                    want = sample+17*rank+5*p+slot+call
                    if p < 3:
                        for peer, copies in enumerate(table):
                            expert = rank*epn+slot
                            if expert in copies:
                                want = want + (sample+17*peer+5*(p+3)+copies.index(expert)+call)
                    elif table[rank][slot] >= 0:
                        want = 0
                    ok &= (result[slot] == want).all()
        verdict = ok.int()
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item()
    finally:
        torch.cuda.synchronize()
        graph.reset()
        buffers = [v.window for c in (ctx, other_ctx) for v in c['comm_windows'].values()]
        transport.unregister([v.window for v in data] + buffers)


@pytest.mark.parametrize('words', [pytest.param(16387, marks=pytest.mark.rdma_smoke), (1 << 19)+3])
def test_many_domain_inbox_reuse(dist_env, rdma_comm, words):
    rank, world = dist_env
    if world < 4 or rdma_comm.team_lsa.n_ranks != 1:
        pytest.skip('requires at least four singleton NCCL LSA teams')
    # Multiple counterpart domains use the ordinary single-bank handshake.
    rdma_buffer = make_rdma_test_buffer(world, num_sms=4, num_contexts=3)
    t = rdma_buffer._transport
    ctx = dict(rdma=t, R=world, E=2*world, comm_windows={}, num_sms=4)
    op = RdmaGradReduce(ctx, gradient_payload(words,words,words), chunk_bytes=8192)
    graph = None
    try:
        alloc = torch.eye(world, dtype=torch.int64).repeat_interleave(2, dim=1)
        alloc[:,0] = 1
        plan = rail_plan_from_allocation(alloc, 1)
        data = [t.allocate((2, words), torch.float32) for _ in range(6)]
        rail, tables = build_frame_tables(plan, op.frame_layout, t)
        prepared = op.bind(rail, tables)
        if words > 1 << 19 and world == 4:
            assert int(prepared.tensors[2][-2]) * op.frame_bytes * op.frame_layout.T > op._page_bytes
        # Alternate a fan-in with a different peer graph. A grant belongs
        # only to the ordered pair that actually exchanges payload this call.
        ring = torch.eye(world, dtype=torch.int64).repeat_interleave(2, dim=1)
        for r in range(world):
            ring[(r+1)%world, 2*r+1] = 1
        ring_plan = rail_plan_from_allocation(ring,1)
        empty = rail_plan_from_allocation(torch.eye(world, dtype=torch.int64).repeat_interleave(2, dim=1),1)
        order = (plan,ring_plan,empty,ring_plan,plan)
        frames = [build_frame_tables(ref, op.frame_layout, t) for ref in order]
        snapshots = torch.empty((len(order),6,2,words),device='cuda')
        op.reduce(frames[0][0], [b.tensor for b in data[:3]], data[3:], rdma_plan=frames[0][1])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for epoch,reference in enumerate(order):
                if rank == epoch%world:
                    torch.cuda._sleep(120000)
                for i,b in enumerate(data):
                    b.tensor.fill_(rank+3*i+epoch+1)
                op.reduce(frames[epoch][0], [b.tensor for b in data[:3]], data[3:], rdma_plan=frames[epoch][1])
                for i,b in enumerate(data):
                    snapshots[epoch,i].copy_(b.tensor)
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        ok = torch.ones((),device='cuda',dtype=torch.bool)
        for epoch,reference in enumerate(order):
            table = reference.experts_to_copy.tolist()
            for i in range(3):
                start = rank+3*i+epoch+1
                source = rank+3*(i+3)+epoch+1
                for slot in range(2):
                    extra = sum(r+3*(i+3)+epoch+1 for r,row in enumerate(table) if 2*rank+slot in row)
                    ok &= (snapshots[epoch,i,slot] == start+extra).all()
                    ok &= (snapshots[epoch,3+i,slot] == (0 if table[rank][slot] >= 0 else source)).all()
        verdict = ok.int()
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item()
    finally:
        torch.cuda.synchronize()
        if graph is not None:
            graph.reset()
        rdma_buffer.destroy()


@pytest.mark.parametrize(('use_multimem', 'cache_spans'), [(True, True), (False, True), (True, False)])
def test_return_preserves_fp32_and_unregistered_owner(rdma_buffer, monkeypatch, use_multimem, cache_spans):
    """Owners accumulate locally into unregistered views, including subnormals."""
    transport = rdma_buffer._transport

    rank, world = transport.rank, transport.world_size
    if not cache_spans:
        # Exercise queue consumption on a CTA without space for the span cache.
        from moonep import rdma_grad_reduce
        init = rdma_grad_reduce.RdmaGradReduceKernel.__init__

        def without_span_cache(kernel, *args):
            init(kernel, *args)
            kernel.buffered = False
            assert not kernel.bulk_add and kernel.private_bars == 0
            assert kernel.storage_bytes == kernel.stages * TILE_BYTES

        monkeypatch.setattr(rdma_grad_reduce.RdmaGradReduceKernel, '__init__', without_span_cache)
        monkeypatch.setattr(rdma_grad_reduce, '_compile', rdma_grad_reduce._compile.__wrapped__)
    if not use_multimem:
        monkeypatch.setattr(transport, 'lsa_multimem_enabled', False)
    ctx = dict(rdma=transport, R=world, E=2*world, num_sms=8, comm_windows={})
    placement = torch.eye(world, dtype=torch.int64).repeat_interleave(2, dim=1)
    placement[2, 0] = placement[3, 0] = 1
    plan = rail_plan_from_allocation(placement, 2)
    sizes = (24580, 16384, 12292)
    op = RdmaGradReduce(ctx, gradient_payload(*sizes), chunk_bytes=8192)
    windows, graph = [], None
    try:
        # Replica pools are registered; owner storage is a private CUDA allocation.
        def allocate(n):
            view = transport.allocate((2*n+64,), torch.float32)
            windows.append(view.window)
            return view

        destinations = [[torch.empty(2*n+64,device='cuda') for _ in range(2)] for n in sizes]
        sources = [allocate(n) for n in sizes]
        for p, n in enumerate(sizes):
            for dst in destinations[p]:
                dst.fill_(-77)
            sources[p].tensor.fill_(-77)
        rail, tables = build_frame_tables(plan, op.frame_layout, transport)
        old, vals = [], []
        specials = torch.tensor([0., -0., 2.**-149, -2.**-149, 2.**-126, -2.**-126,
                                 2.**-100, -2.**-100, 1., -1.], device='cuda')
        for p, n in enumerate(sizes):
            j = torch.arange(n, device='cuda')
            old.append(torch.where(j%2==0, -specials[(j+p+3)%len(specials)], (1+j%13).float()))
            vals.append([torch.where((j//1024)%2==0, (1+(j+sender+p)%19).float(),
                                     specials[(j+sender+p)%len(specials)]) for sender in (2,3)])
        # Alternate aligned and unaligned destinations in the same graph.
        snapshots = [[torch.empty((2,n), device='cuda') for n in sizes] for _ in range(2)]
        pool_snapshots = [[torch.empty((2,n), device='cuda') for n in sizes] for _ in range(2)]

        def run_calls():
            for call in range(2):
                grads, pools = [], []
                for p, n in enumerate(sizes):
                    win = destinations[p][(rank+p+call)%2]
                    off = 4*(rank%2)+call
                    grad = win[off:off+2*n].view(2,n)
                    src = sources[p]
                    pool = src.window.bind(src.tensor[4:4+2*n].view(2,n))
                    grad[0].copy_(old[p])
                    grad[1].fill_(-13)
                    pool.tensor.fill_(-11)
                    if rank in (2,3):
                        pool.tensor[0].copy_(vals[p][rank-2])
                    grads.append(grad)
                    pools.append(pool)
                if rank==call:
                    torch.cuda._sleep(50000)
                op.reduce(rail, grads, pools, rdma_plan=tables)
                for p in range(3):
                    snapshots[call][p].copy_(grads[p])
                    pool_snapshots[call][p].copy_(pools[p].tensor)

        run_calls()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_calls()
        ok = torch.ones((), dtype=torch.bool, device='cuda')
        for _ in range(3):
            graph.replay()
            for call in range(2):
                for p in range(3):
                    expected = old[p] + (vals[p][0]+vals[p][1]) if rank==0 else old[p]
                    ok &= (snapshots[call][p][0].view(torch.int32)==expected.view(torch.int32)).all()
                    ok &= (snapshots[call][p][1]==-13).all()
                    ok &= (pool_snapshots[call][p][0] == (0 if rank in (2,3) else -11)).all()
                    ok &= (pool_snapshots[call][p][1] == -11).all()
        verdict = ok.int()
        dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
        assert verdict.item()
    finally:
        torch.cuda.synchronize()
        if graph is not None:
            graph.reset()
        transport.unregister(windows + [v.window for v in ctx['comm_windows'].values()])


@pytest.mark.rdma_smoke
def test_nvlink_grad_reduce_interleaved_48mb_all_regimes(dist_env, rdma_comm):
    """Test large >= 32 MiB D=1 grad_reduce with waves=4, interleave=True, stages=5."""
    _, world = dist_env
    if world < 2 or rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires >= 2 ranks in a single NCCL LSA domain (D=1)")
    # Use four waves even on wide NVLink teams so the test always covers
    # interleaved pool clearing. Up to 32 SMs use two waves there.
    _check_nvlink_grad_48mb(dist_env, 40 if world > 16 else 16, 4)


@pytest.mark.parametrize("num_sms", [24, 32])
def test_nvlink_grad_reduce_short_stripes(dist_env, rdma_comm, num_sms):
    """Two-wave relays must finish every read before clearing the replica pools."""
    if dist_env[1] <= 16 or rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires a wide NVLink team")
    _check_nvlink_grad_48mb(dist_env, num_sms, 2)


def _check_nvlink_grad_48mb(dist_env, num_sms, rounds):
    from moonep.rdma_grad_reduce import RdmaGradReduceKernel
    from tests.planning_test_utils import single_domain_regime_plans

    rank, world = dist_env
    epn = 3
    H, Hp = 2048, 2048
    buf = Buffer(
        16, H, 2, epn * world, world, num_sms=num_sms, token_padding=8,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (Hp, H)),
        grad=ExpertSpec(torch.float32),
        explicitly_destroy=True,
    )
    try:
        ctx = buf._require_ctx()
        op = ctx["grad_reduce"]
        assert op.frame_layout.D == 1
        k_shape = RdmaGradReduceKernel(
            world, world, epn * world, op._sizes, op.frame_bytes, op.blocks,
            op._context_budget, op.transport._reduce_signal_base, op.transport.lsa_multimem_enabled,
        )
        assert k_shape.pipeline_waves is True
        assert k_shape.rounds == rounds
        assert k_shape.cohorts == 1
        assert k_shape.buffered is True
        assert k_shape.stages == 5

        shapes = ((epn, Hp, H), (epn, Hp, H), (epn, H, Hp))
        grads = [torch.empty(sh, dtype=torch.float32, device="cuda") for sh in shapes]
        pools = [ExpertPool(sh, torch.float32) for sh in shapes]
        buf.prepare_expert_pools(pools)
        aliases = [expert_pool_compute_alias(p) for p in pools]
        pool_views = tuple(buf._expert_pool_view(p) for p in pools)

        for name, ref in single_domain_regime_plans(world, epn):
            rail, table = build_frame_tables(ref, op.frame_layout, op.transport)
            prepared = op.bind(rail, table)
            etc = ref.experts_to_copy.cpu()
            op._launch_validated(prepared, tuple(grads), pool_views)
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                op._launch_validated(prepared, tuple(grads), pool_views)
            for slow_rank in range(world):
                epoch = slow_rank + 1
                torch.cuda.synchronize()
                dist.barrier()
                # Keep the skew through the replica writes and into the graph.
                if rank == slow_rank:
                    torch.cuda._sleep(10_000_000)
                for p_idx in range(3):
                    for le in range(epn):
                        grads[p_idx][le].fill_(float(1000 * (p_idx + 1) + 10 * (rank * epn + le) + epoch))
                    for slot in range(epn):
                        e = int(etc[rank, slot].item())
                        val = float(100 * (rank + 1) + 7 * (slot + 1) + p_idx + epoch * 3) if e >= 0 else -777.0
                        aliases[p_idx][slot].fill_(val)
                graph.replay()

                checks = {}
                for p_idx in range(3):
                    for le in range(epn):
                        expert = rank * epn + le
                        expected = float(1000 * (p_idx + 1) + 10 * expert + epoch)
                        for src_r in range(world):
                            for s in range(epn):
                                if int(etc[src_r, s].item()) == expert:
                                    expected += float(100 * (src_r + 1) + 7 * (s + 1) + p_idx + epoch * 3)
                        checks[f"grad[{p_idx}][{le}]"] = (grads[p_idx][le] == expected).all()
                    for slot in range(epn):
                        e = int(etc[rank, slot].item())
                        expected = 0.0 if e >= 0 else -777.0
                        checks[f"pool[{p_idx}][{slot}]"] = (aliases[p_idx][slot] == expected).all()
                # Check local completion before any rank is allowed to refill the pools.
                results = torch.stack(list(checks.values())).tolist()
                failed = [key for key, ok in zip(checks, results, strict=True) if not ok]
                assert_all_ranks(not failed, rank, world, f"{name}/e{epoch}", f"mismatch in {failed}")
            graph.reset()
            del graph
    finally:
        buf.destroy()


@pytest.mark.parametrize("num_sms", [16, 24, 32])
@pytest.mark.parametrize("active_per_domain", [2, 64], ids=["two-packet", "paged"])
def test_short_rail_singleton_returns(dist_env, rdma_comm, num_sms, active_per_domain):
    """A single copy per expert still requires every remote stripe exactly once."""
    rank, world = dist_env
    width = rdma_comm.team_lsa.n_ranks
    if world != 2 * width or width != 64:
        pytest.skip("requires two 64-rank LSA domains")
    buf = make_rdma_test_buffer(world, num_sms=num_sms)
    graph = None
    try:
        transport = buf._transport
        words = (30 << 20) // 4  # 180 frames total, uneven across 64 rails.
        ctx = dict(rdma=transport, R=world, E=world, num_sms=num_sms, comm_windows={})
        op = RdmaGradReduce(ctx, gradient_payload(words, words, words))
        # Four cross-domain experts fit one page and require two PUTs
        # on three-frame rails. A full domain exchange reuses scratch pages.
        alloc = torch.eye(world, dtype=torch.int64)
        holders = torch.arange(world)
        holders = holders[holders % width < active_per_domain]
        alloc[holders, (holders + width) % world] = 1
        active = rank % width < active_per_domain
        peer = (rank + width) % world
        plan = rail_plan_from_allocation(alloc, width)
        rail, table = build_frame_tables(plan, op.frame_layout, transport)
        grads = tuple(torch.zeros((1, words), device="cuda") for _ in range(3))
        pools = tuple(transport.allocate((1, words), torch.float32) for _ in range(3))
        frame_words = op.frame_bytes // 4
        frames = torch.arange(words // frame_words, device="cuda", dtype=torch.float32)[:, None]
        for pool in pools:
            pool.tensor.zero_()
        op.reduce(rail, grads, pools, rdma_plan=table)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op.reduce(rail, grads, pools, rdma_plan=table)
        for epoch in range(3):
            if rank == (epoch * 31) % world:
                torch.cuda._sleep(100000)
            for i, (grad, pool) in enumerate(zip(grads, pools, strict=True)):
                grad.fill_(1 + rank)
                if active:
                    pool.tensor.view(-1, frame_words).copy_(frames + 100 * (rank + i * world + epoch + 1))
                else:
                    pool.tensor.fill_(-1)
            graph.replay()
            ok = torch.ones((), dtype=torch.bool, device="cuda")
            for i, (grad, pool) in enumerate(zip(grads, pools, strict=True)):
                expected = 1 + rank
                if active:
                    expected = expected + frames + 100 * (peer + i * world + epoch + 1)
                ok &= (grad.view(-1, frame_words) == expected).all()
                ok &= (pool.tensor == (0 if active else -1)).all()
            assert_all_ranks(ok.item(), rank, world, f"short rail {num_sms=} {epoch=}")
    finally:
        if graph is not None:
            graph.reset()
        buf.destroy()
