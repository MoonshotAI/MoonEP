"""
End-to-end smoke test for the public Buffer dispatch/combine API.

Verifies sync/async dispatch, separate prefetch, combine behavior, and the
public plan-reuse dispatch path.

Run with:
    torchrun --nproc_per_node=8 -m pytest tests/test_e2e.py
"""

from collections import Counter
from contextlib import ExitStack
import gc
import weakref

import pytest
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from moonep import Buffer, ExpertPool, ExpertSpec, MoonEPCommPlan, MoonEPHandle
from moonep.constants import MAX_PLANNING_EXPERTS
from moonep.planning import ceil_div
from moonep.transport import CommTransport
from tests.kernel_test_utils import (
    assert_all_ranks,
    assert_dedup_plan_semantic_equal_all_ranks,
    assert_kernel_graph_all_ranks,
    assert_tensor_equal_all_ranks,
    clone_dedup_plan_fields,
    dedup_plan_fields_equal,
    graph_checks_all_ranks,
    local_device_index,
)


def setup():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(local_device_index())
    return rank, dist.get_world_size()


def make_inputs(rank, S, H, K, num_experts, num_slots, seed=0):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed + rank)
    hidden = torch.randn(S, H, dtype=torch.bfloat16, device=dev, generator=g)
    weights = torch.rand(S, K, dtype=torch.float32, device=dev, generator=g)
    topk = torch.randint(0, num_experts, (S, K), dtype=torch.int32, device=dev, generator=g)
    tpe = torch.bincount(topk.flatten(), minlength=num_slots).to(torch.int32)
    return hidden, weights, topk, tpe


def weight_base(experts, H, Hp, offset, dev):
    expert = experts.to(dtype=torch.float32, device=dev).view(-1, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, Hp)
    return (offset + expert * 17.0 + row * 0.125 + col * 0.0078125).to(
        torch.bfloat16
    )


def make_prefetch_args(rank, epn, H, Hp):
    dev = "cuda"
    local_ids = torch.arange(rank * epn, (rank + 1) * epn, device=dev)
    args = {}
    for name, offset in (("gate", 0.0), ("up", 1.0), ("down", 2.0)):
        shape = (H, Hp) if name == "down" else (Hp, H)
        args[f"local_{name}_weight"] = weight_base(
            local_ids, H, Hp, offset, dev
        ).contiguous().view(epn, *shape)
        pool = ExpertPool((epn, *shape), torch.bfloat16)
        pool.local.zero_()
        args[f"{name}_prefetch_buffer"] = pool
    return args


def assert_prefetched(rank, H, Hp, prefetch_args, experts_to_copy):
    assert experts_to_copy.dim() == 2
    for b in range(experts_to_copy.shape[1]):
        expert = int(experts_to_copy[rank, b].item())
        if expert < 0:
            continue
        expert_id = torch.tensor([expert], device="cuda")
        for name, offset in (("gate", 0.0), ("up", 1.0), ("down", 2.0)):
            pool = prefetch_args[f"{name}_prefetch_buffer"].local
            expected = weight_base(expert_id, H, Hp, offset, pool.device)[0]
            assert torch.equal(pool[b], expected.view_as(pool[b])), (
                f"{name} prefetch buffer {b} does not match expert {expert}"
            )


def fill_prefetch_slots(prefetch_args, value):
    for name in ("gate", "up", "down"):
        prefetch_args[f"{name}_prefetch_buffer"].local.fill_(value)


def assert_prefetch_slots_equal(prefetch_args, value):
    for name in ("gate", "up", "down"):
        slots = prefetch_args[f"{name}_prefetch_buffer"].local
        assert torch.equal(slots, torch.full_like(slots, value)), (
            f"{name} prefetch slots changed without prefetch_weight"
        )


def grad_base(rank, epn, H, Hp, offset, dev):
    # Keep every partial sum integral and below 2**24 so a flat reference
    # checks both direct and two-stage FP32 reductions exactly.
    expert = (
        rank * epn + torch.arange(epn, dtype=torch.float32, device=dev)
    ).view(epn, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, Hp)
    return offset + expert * 17 + row * 16 + col


def reduce_base(R, epn, H, Hp, offset, dev):
    src = torch.arange(R, dtype=torch.float32, device=dev).view(R, 1, 1, 1)
    slot = torch.arange(epn, dtype=torch.float32, device=dev).view(1, epn, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, 1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, 1, Hp)
    return offset + (src * epn + slot + 1) + row * 8 + col


def make_grad_reduce_args(rank, R, epn, H, Hp, offsets):
    dev = "cuda"
    args = {}
    for i, name in enumerate(("gate", "up", "down")):
        shape = (H, Hp) if name == "down" else (Hp, H)
        args[f"local_{name}_grad"] = grad_base(
            rank, epn, H, Hp, offsets[i], dev
        ).contiguous().view(epn, *shape)
        pool = ExpertPool((epn, *shape), torch.float32)
        pool.local.copy_(reduce_base(R, epn, H, Hp, offsets[i + 3], dev)[rank].view_as(pool.local))
        args[f"{name}_reduce_buffer"] = pool
    torch.cuda.synchronize()
    dist.barrier(device_ids=[local_device_index()])
    return args


def expected_local_grad(rank, R, epn, H, Hp, grad_offset, reduce_offset, experts_to_copy):
    dev = "cuda"
    expected = grad_base(rank, epn, H, Hp, grad_offset, dev)
    reduce_vals = reduce_base(R, experts_to_copy.shape[1], H, Hp, reduce_offset, dev)
    local_start = rank * epn
    local_end = local_start + epn
    for src_rank in range(R):
        for b in range(experts_to_copy.shape[1]):
            expert = int(experts_to_copy[src_rank, b].item())
            if local_start <= expert < local_end:
                expected[expert - local_start].add_(reduce_vals[src_rank, b])
    return expected


def assert_grad_reduced(rank, R, epn, H, Hp, experts_to_copy, args, offsets):
    pairs = [
        ("gate", args["local_gate_grad"], args["gate_reduce_buffer"], offsets[0], offsets[3]),
        ("up", args["local_up_grad"], args["up_reduce_buffer"], offsets[1], offsets[4]),
        ("down", args["local_down_grad"], args["down_reduce_buffer"], offsets[2], offsets[5]),
    ]
    for name, local_grad, reduce_buffer, grad_offset, reduce_offset in pairs:
        expected = expected_local_grad(
            rank, R, epn, H, Hp, grad_offset, reduce_offset, experts_to_copy
        )
        assert torch.equal(local_grad, expected.view_as(local_grad)), f"{name} local grad reduce mismatch"

        original_reduce = reduce_base(
            R, experts_to_copy.shape[1], H, Hp, reduce_offset, reduce_buffer.local.device
        )
        for b in range(experts_to_copy.shape[1]):
            expert = int(experts_to_copy[rank, b].item())
            if expert >= 0:
                assert torch.equal(
                    reduce_buffer.local[b],
                    torch.zeros_like(reduce_buffer.local[b]),
                ), f"{name} consumed reduce slot ({rank}, {b}) was not cleared"
            else:
                assert torch.equal(
                    reduce_buffer.local[b],
                    original_reduce[rank, b].view_as(reduce_buffer.local[b]),
                ), f"{name} unused reduce slot ({rank}, {b}) changed"


def assert_raises_assertion(expected_substr, fn):
    try:
        fn()
    except AssertionError as exc:
        assert expected_substr in str(exc), (
            f"expected assertion containing {expected_substr!r}, got {exc!r}"
        )
    else:
        raise AssertionError(f"expected AssertionError containing {expected_substr!r}")


def test_unbound_expert_pool_local_view_lifetime(dist_env):
    pool = ExpertPool((2, 128), torch.float32)
    row = pool.local[1]
    del pool  # The tensor view now owns the last reference to the VMM storage.

    result = torch.empty_like(row)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.cuda._sleep(50_000_000)
        row.fill_(17)
        result.copy_(row)

    del row  # Release from the default stream while the side stream still uses it.
    stream.synchronize()
    torch.testing.assert_close(result, torch.full_like(result, 17))


@pytest.mark.parametrize("shared", [True, False], ids=["shared", "independent"])
@pytest.mark.parametrize("op", ["prefetch", "reduce"])
def test_interleaved_buffer_progress(dist_env, rdma_comm, shared, op):
    """Opposite stream skew must not strand a grid at each GPU's LSA barrier."""
    rank, world = dist_env
    if world != 2 or rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires two NVLink peers")
    # For this shape both kernels use more than half of an SM's shared memory.
    # Leave room for the delay kernel, but not for a second cooperative grid.
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // 2 + 1
    inputs = make_inputs(rank, 8, 128, 1, 1, 4)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    with ExitStack() as stack:
        transport = None
        if shared:
            transport = CommTransport(None, num_sms=sms)
            stack.callback(transport.destroy)
        calls = []
        for i in range(2):
            # None and WORLD name the same group, even with different transports.
            group = None if shared or i == 0 else dist.group.WORLD
            buf = Buffer(8, 128, 1, 4, world, num_sms=sms, token_padding=1, group=group,
                         weight=ExpertSpec.from_gate_shape("bf16", (64, 128)), grad=ExpertSpec("fp32"),
                         comm_stream_priority=i - 1, explicitly_destroy=True, _shared_transport=transport)
            stack.callback(buf.destroy)
            plan = buf.dispatch(*inputs)[-1]
            if op == "prefetch":
                fn = buf.prefetch_weight
                tensors = make_prefetch_args(rank, 2, 128, 64)
            else:
                fn = buf.reduce_grad
                tensors = make_grad_reduce_args(rank, world, 2, 128, 64, (0,) * 6)
            fn(plan, **tensors)  # Compile and bind disjoint pools before capture.
            calls.append((fn, plan, tensors))

        def submit(modes):
            root = torch.cuda.current_stream()
            for stream in streams:
                stream.wait_stream(root)
            handles = []
            for i, (fn, plan, tensors) in enumerate(calls):
                with torch.cuda.stream(streams[i]):
                    if i != rank:
                        torch.cuda._sleep(90_000_000)
                    handles.append(fn(plan, async_finish=modes[i], **tensors))
            # Fork both sources before launching and join only after both calls.
            for stream, handle in zip(streams, handles, strict=True):
                if handle is not None:
                    handle.wait(stream=stream)
                root.wait_stream(stream)

        def check(epoch, run):
            for i, (_, _, args) in enumerate(calls):
                value = 10 * epoch + 2 * i + rank
                if op == "prefetch":
                    args["local_gate_weight"].fill_(value)
                    args["gate_prefetch_buffer"].local.fill_(-1)
                else:
                    args["local_gate_grad"].zero_()
                    args["gate_reduce_buffer"].local.fill_(value)
            torch.cuda.synchronize()
            dist.barrier()
            run()
            checks = []
            for i, (_, _, args) in enumerate(calls):
                owner_value = 10 * epoch + 2 * i
                if op == "prefetch":
                    pool = args["gate_prefetch_buffer"].local
                    checks.append((pool[0] == (owner_value if rank == 1 else -1)).all())
                else:
                    pool = args["gate_reduce_buffer"].local
                    checks.append((pool[0] == (0 if rank == 1 else owner_value)).all())
                    checks.append((args["local_gate_grad"][0] == (owner_value + 1 if rank == 0 else 0)).all())
            assert_all_ranks(torch.stack(checks).all().item(), rank, world, f"{op} epoch {epoch}")

        torch.cuda._sleep(1)  # Materialize the delay kernel before either grid can block.
        for epoch, modes in enumerate(((True, True), (False, True), (True, False), (False, False)), 1):
            check(epoch, lambda: submit(modes))
        # Reuse the same streams in two distinct captures, then return to eager.
        for epoch, modes in enumerate(((True, True), (True, False)), 5):
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    submit(modes)
                check(epoch, graph.replay)
            finally:
                graph.reset()
        check(7, lambda: submit((True, True)))


@pytest.mark.rdma_smoke
def test_release_captured_plans(dist_env):
    """Keep frame bindings alive through replay and reclaim them after graph retirement."""
    rank, world = dist_env
    S, H, K, epn = 64, 512, 4, 8
    buf = Buffer(S, H, K, epn * world, world, explicitly_destroy=True,
                 weight=ExpertSpec.from_gate_shape(torch.bfloat16, (H, H)), grad=ExpertSpec(torch.float32))
    try:
        inputs = make_inputs(rank, S, H, K, 1, epn * world)
        weights = make_prefetch_args(rank, epn, H, H)
        grads = make_grad_reduce_args(rank, world, epn, H, H, (10, 20, 30, 40, 50, 60))

        def step():
            plan = buf.dispatch(*inputs)[-1]
            buf.prefetch_weight(plan, **weights)
            buf.reduce_grad(plan, **grads)
            return plan

        step()  # Warm up kernels and register pools outside capture.
        torch.cuda.synchronize()
        allocated, mismatches = [], []
        for epoch in range(1, 5):
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    plan = step()
                    with pytest.raises(RuntimeError, match="during CUDA Graph capture"):
                        buf.release_captured_plans()
                refs = [weakref.ref(buf._ctx[key].bind(plan.rail, plan)) for key in ("prefetch", "grad_reduce")]
                del plan
                gc.collect()
                assert all(ref() is not None for ref in refs)
                weights["local_gate_weight"].fill_(epoch)
                weights["gate_prefetch_buffer"].local.fill_(-1)
                grads["local_gate_grad"].zero_()
                grads["gate_reduce_buffer"].local.fill_(epoch)
                graph.replay()
                torch.cuda.synchronize()
                # Only expert 0 is active, with one replica on each non-owner.
                weight = weights["gate_prefetch_buffer"].local[0, 0, 0].item()
                grad = grads["local_gate_grad"][0, 0, 0].item()
                expected = (-1, epoch * (world - 1)) if rank == 0 else (epoch, 0)
                if (weight, grad) != expected:
                    mismatches.append((epoch, weight, grad, expected))
            finally:
                graph.reset()
            del graph
            buf.release_captured_plans()
            gc.collect()
            torch.cuda.empty_cache()
            assert all(ref() is None for ref in refs)
            allocated.append(torch.cuda.memory_allocated())
        # The cross-rank assertion allocates collective work buffers. Keep it
        # outside the memory samples so their retirement cannot affect the test.
        assert_all_ranks(not mismatches, rank, world, "replay", str(mismatches))
        assert max(allocated) == min(allocated), allocated
    finally:
        buf.destroy()


@pytest.mark.parametrize("routing", [
    "all_experts",
    "zero_token_slot",
    "empty_home_rank",
    "partial_and_empty_home_ranks",
    "single_active_expert",
])
def test_e2e(dist_env, routing):
    rank, R = dist_env
    S, H, K, epn = 256, 1024, 4, 8
    num_slots = epn * R
    num_experts = {
        "all_experts": num_slots,
        "zero_token_slot": num_slots - 1,
        "empty_home_rank": num_slots - epn,
        "partial_and_empty_home_ranks": epn - 1,
        "single_active_expert": 1,
    }[routing]
    Hp = 128
    buffer = Buffer(S, H, K, num_slots, R,
                    weight=ExpertSpec.from_gate_shape(torch.bfloat16, (Hp, H)), grad=ExpertSpec(torch.float32))
    sync_prefetch_args = make_prefetch_args(rank, epn, H, Hp)
    async_prefetch_args = make_prefetch_args(rank, epn, H, Hp)
    reuse_prefetch_args = make_prefetch_args(rank, epn, H, Hp)
    no_prefetch_args = make_prefetch_args(rank, epn, H, Hp)

    hidden, weights, topk, tpe = make_inputs(rank, S, H, K, num_experts, num_slots)
    assert tpe.shape == (num_slots,)
    assert torch.count_nonzero(tpe[num_experts:]) == 0

    # --- Sync reference ---
    (h_sync, w_sync, cu_sync, plan_sync) = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    ends = [0] + cu_sync.tolist()
    used = ends[-1]  # Includes per-expert padding, excludes the undefined capacity tail.
    ref_h = h_sync[:used].clone()
    ref_w = w_sync[:used].clone()
    cu_sync_cpu = cu_sync.clone()
    # Snapshot the plan's tensors so a later dispatch can't mutate them.
    assert isinstance(plan_sync, MoonEPCommPlan)
    plan_snapshot = plan_sync.clone()
    assert plan_snapshot.E == num_slots
    copies = plan_snapshot.experts_to_copy
    assert torch.all((copies == -1) | ((copies >= 0) & (copies < num_experts))), \
        "zero-token experts must not be prefetched"
    expert_ids = list(range(rank * epn, (rank + 1) * epn)) + copies[rank].tolist()
    padding = plan_snapshot.zero_fill_ranges[:, 1].tolist()
    assert ends[-1] - sum(padding) == S * K
    for slot, expert in enumerate(expert_ids):
        if expert < 0 or expert >= num_experts:
            assert ends[slot] == ends[slot + 1], "unused expert slot received tokens"
    if rank * epn >= num_experts:
        assert ends[epn] == 0 and bool((copies[rank] >= 0).any()), \
            "an empty home rank must still receive remote work"

    buffer.prefetch_weight(plan=plan_snapshot, **sync_prefetch_args)
    torch.cuda.synchronize()
    assert_prefetched(rank, H, Hp, sync_prefetch_args, plan_snapshot.experts_to_copy)

    # --- Async variant (fresh inputs to avoid NVL aliasing with sync run) ---
    hidden2, weights2, topk2, tpe2 = make_inputs(rank, S, H, K, num_experts, num_slots)
    assert torch.equal(hidden, hidden2)
    assert torch.equal(weights, weights2)

    h_a, w_a, cu_a, plan_a, dispatch_handle = buffer.dispatch(
        hidden2, weights2, topk2, tpe2, async_finish=True,
    )
    prefetch_handle = buffer.prefetch_weight(
        plan=plan_a, async_finish=True, **async_prefetch_args,
    )
    # Caller must explicitly wait before reading.
    dispatch_handle.wait()
    prefetch_handle.wait()
    h_a_snap = h_a[:used].clone()
    w_a_snap = w_a[:used].clone()
    torch.cuda.synchronize()
    assert_prefetched(rank, H, Hp, async_prefetch_args, plan_a.experts_to_copy)

    # Compare
    assert torch.equal(cu_sync_cpu, cu_a), "cu_seqlens mismatch"
    assert torch.equal(ref_h, h_a_snap), "dispatch hidden mismatch"
    assert torch.equal(ref_w, w_a_snap), "dispatch weights mismatch"
    for name in ("dst", "experts_to_copy", "zero_fill_ranges"):
        assert torch.equal(getattr(plan_snapshot, name), getattr(plan_a, name)), \
            f"plan.{name} mismatch"
    assert_dedup_plan_semantic_equal_all_ranks("dedup plan", plan_a, plan_snapshot, rank, R)

    # --- Public plan-reuse path: planning is skipped, caller passes the
    # saved plan back. ---
    reuse_dedup_before = clone_dedup_plan_fields(plan_snapshot)
    (h_reuse, w_reuse, cu_reuse, plan_reuse) = buffer.dispatch(
        hidden, plan=plan_snapshot,
    )
    buffer.prefetch_weight(plan=plan_snapshot, **reuse_prefetch_args)
    torch.cuda.synchronize()
    assert torch.equal(h_reuse[:used], ref_h), "plan-reuse hidden buffer mismatch"
    assert w_reuse is None, "plan-reuse hidden-only dispatch should not return weights buffer"
    assert cu_reuse is None, "plan-reuse path should skip planning outputs"
    assert plan_reuse is plan_snapshot, "plan-reuse should echo the input plan back"
    assert_all_ranks(
        dedup_plan_fields_equal(plan_snapshot, reuse_dedup_before), rank, R,
        "plan-reuse dispatch", "saved dedup structures changed",
    )
    assert_prefetched(rank, H, Hp, reuse_prefetch_args, plan_snapshot.experts_to_copy)

    # --- Public plan-reuse path without prefetch: same hidden scatter, but
    # prefetch slots must remain untouched. This matches backward redispatch.
    sentinel = 7.0
    fill_prefetch_slots(no_prefetch_args, sentinel)
    no_prefetch_dedup_before = clone_dedup_plan_fields(plan_snapshot)
    (h_no_prefetch, w_no_prefetch, cu_no_prefetch, plan_no_prefetch) = buffer.dispatch(
        hidden, plan=plan_snapshot,
    )
    torch.cuda.synchronize()
    assert torch.equal(h_no_prefetch[:used], ref_h), "no-prefetch hidden buffer mismatch"
    assert w_no_prefetch is None, "no-prefetch hidden-only dispatch should not return weights buffer"
    assert cu_no_prefetch is None, "no-prefetch plan-reuse path should skip planning outputs"
    assert_all_ranks(
        dedup_plan_fields_equal(plan_snapshot, no_prefetch_dedup_before), rank, R,
        "no-prefetch plan-reuse dispatch", "saved dedup structures changed",
    )
    assert plan_no_prefetch is plan_snapshot, "no-prefetch plan-reuse should echo the input plan back"
    assert_prefetch_slots_equal(no_prefetch_args, sentinel)

    (h_no_weights, _, _, _) = buffer.dispatch(
        hidden, plan=plan_snapshot,
    )
    torch.cuda.synchronize()
    assert torch.equal(h_no_weights[:used], ref_h), "dispatch without weights hidden mismatch"

    (h_no_prefetch_async, _, _, _, ev_no_prefetch) = buffer.dispatch(
        hidden, plan=plan_snapshot, async_finish=True,
    )
    ev_no_prefetch.wait()
    torch.cuda.synchronize()
    assert torch.equal(h_no_prefetch_async[:used], ref_h), "async no-prefetch hidden mismatch"

    # --- Combine: compare sync vs async for the symmetric path ---
    # Use sync_dispatch's NVL population as the "expert output" proxy.
    # Re-run sync dispatch first to restore NVL buffer to a known state.
    h_for_combine, w_for_combine, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )

    out_sync, _, _ = buffer.combine(plan=plan_snapshot, hidden_nvsh=h_for_combine)
    out_sync_snap = out_sync.clone()
    torch.cuda.synchronize()

    # An independent expert-dependent reference also checks token routing on
    # empty home ranks. Small integer outputs keep the BF16 sum exact.
    expert_output = torch.zeros_like(h_for_combine)
    for slot, expert in enumerate(expert_ids):
        start, end = ends[slot], ends[slot + 1] - padding[slot]
        if end > start:
            expert_output[start:end].fill_(expert % 7 + 1)
    out_reference, _, _ = buffer.combine(plan=plan_snapshot, hidden_nvsh=expert_output)
    expected = ((topk % 7) + 1).sum(dim=1, keepdim=True).expand(S, H).to(torch.bfloat16)
    assert torch.equal(out_reference, expected), "expert-dependent combine output mismatch"

    h_for_combine, w_for_combine, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    out_with_weights, gathered_weights, _ = buffer.combine(
        plan=plan_snapshot,
        hidden_nvsh=h_for_combine,
        route_weights_nvs=w_for_combine,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_sync_snap, out_with_weights), "combine weight-gather hidden mismatch"
    assert torch.equal(gathered_weights, weights), "combine route_weights_sk gather mismatch"

    # --- zero_copy round-trip: dispatch returns NVL views, the "FFN" is an
    # identity on the shard, combine consumes the views in place. Must match
    # the zero_copy=False result bit-exactly.
    h_zc, w_zc, _, plan_zc = buffer.dispatch(
        hidden, weights, topk, tpe, zero_copy=True, router_weights_zero_copy=True,
    )
    assert h_zc.data_ptr() == buffer._require_ctx()['hidden_buf_local'].data_ptr(), \
        "dispatch(zero_copy=True) must return the NVL shard view"
    assert torch.equal(h_zc[:used], h_for_combine[:used]), \
        "zero_copy dispatch hidden view mismatch vs copied tensor"
    assert torch.equal(w_zc[:used], w_for_combine[:used]), \
        "zero_copy dispatch weights view mismatch vs copied tensor"
    out_zc, gathered_weights_zc, _ = buffer.combine(
        plan=plan_zc,
        hidden_nvsh=h_zc,
        route_weights_nvs=w_zc,
        zero_copy=True,
        router_weights_zero_copy=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_sync_snap, out_zc), "zero_copy combine hidden mismatch"
    assert torch.equal(gathered_weights_zc, weights), \
        "zero_copy combine route_weights_sk gather mismatch"
    assert_raises_assertion(
        "alias",
        lambda: buffer.combine(
            plan=plan_zc,
            hidden_nvsh=h_for_combine,
            zero_copy=True,
        ),
    )

    # --- Combine + sync grad_reduce ---
    h_for_combine, _, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    grad_offsets = (1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0)
    grad_args = make_grad_reduce_args(rank, R, epn, H, Hp, grad_offsets)
    out_grad_sync, _, _ = buffer.combine(
        plan=plan_snapshot,
        hidden_nvsh=h_for_combine,
    )
    buffer.reduce_grad(plan=plan_snapshot, **grad_args)
    torch.cuda.synchronize()
    assert torch.equal(out_sync_snap, out_grad_sync), "sync grad_reduce combine output mismatch"
    assert_grad_reduced(rank, R, epn, H, Hp, plan_snapshot.experts_to_copy, grad_args, grad_offsets)

    # Re-run dispatch to re-populate NVL for async combine
    h_for_combine, _, _, _ = buffer.dispatch(
        hidden, weights, topk, tpe,
    )
    async_grad_offsets = (11000.0, 12000.0, 13000.0, 14000.0, 15000.0, 16000.0)
    async_grad_args = make_grad_reduce_args(rank, R, epn, H, Hp, async_grad_offsets)
    out_async, _, combine_handle = buffer.combine(
        plan=plan_snapshot,
        hidden_nvsh=h_for_combine,
        async_finish=True,
    )
    reduce_ev = buffer.reduce_grad(
        plan=plan_snapshot,
        async_finish=True,
        **async_grad_args,
    )
    combine_handle.wait()
    reduce_ev.wait()
    torch.cuda.synchronize()

    assert torch.equal(out_sync_snap, out_async), "combine output mismatch"
    assert_grad_reduced(
        rank, R, epn, H, Hp, plan_snapshot.experts_to_copy, async_grad_args, async_grad_offsets
    )

    if rank == 0:
        print("[test_e2e] PASS: public API sync/async, separate prefetch, and plan reuse match.")

    buffer.destroy()


if __name__ == "__main__":
    test_e2e(setup(), "all_experts")
    dist.destroy_process_group()


@pytest.mark.rdma_smoke
@pytest.mark.parametrize("extra", [pytest.param(0, id="one-per-rank"), 1, 2])
def test_uneven_experts(dist_env, extra):
    rank, ranks = dist_env
    experts = ranks + extra
    slots = (experts + ranks - 1) // ranks
    start, end = rank * experts // ranks, (rank + 1) * experts // ranks
    S, H = 32, 128
    weight = ExpertSpec.from_gate_shape(torch.bfloat16, (H, H))
    buf = Buffer(S, H, 1, experts, ranks, num_sms=4, token_padding=8,
                 weight=weight, grad=ExpertSpec(torch.float32))
    local_ids = torch.arange(start, end, device="cuda")
    # Independent oracle for the transport table; unowned and unused slots map to -1.
    real_by_slot = [-1] * (ranks * slots + 1)
    for r in range(ranks):
        home = range(r * experts // ranks, (r + 1) * experts // ranks)
        real_by_slot[r * slots:r * slots + len(home)] = home
    real_by_slot = torch.tensor(real_by_slot, device="cuda")
    prefetch, reduce = {}, {}
    for name in ("gate", "up", "down"):
        prefetch[f"local_{name}_weight"] = local_ids[:, None, None].expand(-1, H, H).to(torch.bfloat16).contiguous()
        prefetch[f"{name}_prefetch_buffer"] = ExpertPool((slots, H, H), torch.bfloat16)
        reduce[f"local_{name}_grad"] = torch.zeros((end - start, H, H), device="cuda")
        reduce[f"{name}_reduce_buffer"] = ExpertPool((slots, H, H), torch.float32)
    x = torch.ones((S, H), dtype=torch.bfloat16, device="cuda")
    for async_finish in (False, True):
        ids = ((torch.arange(S, dtype=torch.int32, device="cuda") + rank) % experts).view(S, 1)
        if not async_finish:
            ids.fill_(experts - 1)  # A single active expert forces replicas on its peers.
        counts = torch.bincount(ids.flatten(), minlength=experts).int()
        result = buf.dispatch(x, topk_experts_sk=ids, tokens_per_expert=counts, async_finish=async_finish)
        hidden, _, ends, plan = result[:4]
        event = buf.prefetch_weight(plan=plan, async_finish=async_finish, **prefetch)
        if async_finish:
            result[-1].wait()
            event.wait()
        replicas = real_by_slot[plan.experts_to_copy[rank].long()]
        padding = torch.cat((plan.zero_fill_ranges[:end - start, 1], plan.zero_fill_ranges[slots:, 1]))
        group_ids = torch.cat((local_ids, replicas))
        assert ends.numel() == padding.numel() == end - start + slots
        # K=1 and identical counts per sender leave exactly S real rows on every rank.
        sizes = ends.diff(prepend=ends.new_zeros(1)) - padding
        assert sizes.sum().item() == S
        assert ((group_ids[sizes > 0] >= 0) & (group_ids[sizes > 0] < experts)).all()
        for slot, expert in enumerate(replicas.tolist()):
            if expert >= 0:
                for name in ("gate", "up", "down"):
                    assert (prefetch[f"{name}_prefetch_buffer"].local[slot] == expert).all()
        reused, _, reuse_ends, _, done = buf.dispatch(x, plan=plan.clone(), async_finish=True)
        done.wait()
        assert reuse_ends is None
        used = ends[-1].item()
        torch.testing.assert_close(reused[:used], hidden[:used])
        begin = 0
        for stop, expert in zip(ends.tolist(), group_ids.tolist(), strict=True):
            reused[begin:stop].mul_(expert + 1)
            begin = stop
        combined, _, done = buf.combine(plan=plan, hidden_nvsh=reused, async_finish=True)
        done.wait()
        torch.testing.assert_close(combined, x * (ids + 1))
        for name in ("gate", "up", "down"):
            reduce[f"local_{name}_grad"].zero_()
            reduce[f"{name}_reduce_buffer"].local.fill_(1)
        copies = replicas.new_empty(ranks * slots)
        dist.all_gather_into_tensor(copies, replicas)
        done = buf.reduce_grad(plan=plan, async_finish=True, **reduce)
        done.wait()
        expected = (copies == local_ids[:, None]).sum(1).float()
        for name in ("gate", "up", "down"):
            torch.testing.assert_close(reduce[f"local_{name}_grad"], expected[:, None, None].expand(-1, H, H))
    buf.destroy()


class _CountTorchOps(TorchDispatchMode):
    def __init__(self):
        self.counts = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[func] += 1
        return func(*args, **(kwargs or {}))


def _graph_work(graph):
    from cuda.bindings import driver as cu

    handle = cu.CUgraph(graph.raw_cuda_graph())
    status, _, count = cu.cuGraphGetNodes(handle, 0)
    assert status == cu.CUresult.CUDA_SUCCESS
    status, nodes, _ = cu.cuGraphGetNodes(handle, count)
    assert status == cu.CUresult.CUDA_SUCCESS
    work = Counter()
    for node in nodes:
        status, kind = cu.cuGraphNodeGetType(node)
        assert status == cu.CUresult.CUDA_SUCCESS
        work[kind] += 1
        if kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            status, params = cu.cuGraphKernelNodeGetParams(node)
            assert status == cu.CUresult.CUDA_SUCCESS
            status, name = cu.cuFuncGetName(params.func)
            assert status == cu.CUresult.CUDA_SUCCESS
            if b"2at6native" in name:
                work[name] += 1
    return work


@pytest.mark.rdma_smoke
def test_uneven_planning_graph(dist_env):
    """Replay strided routes against an explicitly rectangular reference with the same GPU work."""
    rank, ranks = dist_env
    # Span warp and Phase-D CTA boundaries when the planner's slot limit permits.
    width = min(34, MAX_PLANNING_EXPERTS // ranks)
    experts = (width - 1) * ranks + 1
    S, H, K = 769, 128, 3  # More than one 2048-entry NVLink planning tile.
    slot_ids = [r * width + i for r in range(ranks)
                for i in range((r + 1) * experts // ranks - r * experts // ranks)]
    to_slots = torch.tensor(slot_ids, device="cuda", dtype=torch.int32)
    hidden = torch.arange(S, device="cuda", dtype=torch.bfloat16)[:, None].expand(-1, H).contiguous() + rank
    buffers, graphs, inputs, outputs, ops = [], [], [], [], []
    try:
        for E in (experts, ranks * width):
            buf = Buffer(S, H, K, E, ranks, num_sms=4, token_padding=8,
                         weight=ExpertSpec.from_gate_shape(torch.bfloat16, (H, H)), grad=None)
            buffers.append(buf)
            # Non-contiguous top-k and a compact histogram with a four-byte storage offset.
            ids = torch.zeros((K, S + 1), device="cuda", dtype=torch.int32)[:, 1:].T
            counts = torch.zeros(E + 1, device="cuda", dtype=torch.int32)[1:]
            counts[0] = S * K
            inputs.append((ids, counts))
            args = dict(topk_experts_sk=ids, tokens_per_expert=counts, zero_copy=True, async_finish=True)
            buf.dispatch(hidden, **args)[-1].wait()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            graphs.append(graph)
            with torch.cuda.graph(graph), _CountTorchOps() as calls:
                rows, _, ends, plan, done = buf.dispatch(hidden, **args)
                done.wait()
            outputs.append((rows, ends, plan))
            ops.append(calls.counts)
        with graph_checks_all_ranks(rank, ranks, "uneven planning graph"):
            assert not (ops[0] - ops[1]), ops[0] - ops[1]
            assert _graph_work(graphs[0]) == _graph_work(graphs[1])
        local = (rank + 1) * experts // ranks - rank * experts // ranks
        for hot in (True, False):
            routes = torch.arange(S * K, device="cuda", dtype=torch.int32).view(S, K)
            routes = torch.full_like(routes, experts - 1) if hot else (routes + rank) % experts
            for graph, (ids, counts), values in zip(graphs, inputs, (routes, to_slots[routes.long()]), strict=True):
                ids.copy_(values)
                counts.copy_(torch.bincount(values.flatten(), minlength=counts.numel()))
                graph.replay()
            rows, ends, plan = outputs[0]
            ref_rows, ref_ends, ref = outputs[1]
            for name in ("dst", "experts_to_copy", "zero_fill_ranges"):
                torch.testing.assert_close(getattr(plan, name), getattr(ref, name))
            torch.testing.assert_close(ends, torch.cat((ref_ends[:local], ref_ends[width:])))
            used = int(ends[-1])
            torch.testing.assert_close(rows[:used], ref_rows[:used])
    finally:
        for graph in graphs:
            graph.reset()
        for buf in buffers:
            buf.destroy()


@pytest.mark.rdma_smoke
def test_async_avoids_record_stream(dist_env):
    """Async APIs avoid Tensor.record_stream while preserving storage lifetime."""
    rank, ranks = dist_env
    S, H, Hp, K = 64, 128, 128, 2
    epn = 2
    num_experts = ranks * epn
    weight = ExpertSpec.from_gate_shape(torch.bfloat16, (Hp, H))
    buf = Buffer(
        S, H, K, num_experts, ranks, num_sms=4, token_padding=8,
        weight=weight, grad=ExpertSpec(torch.float32),
        explicitly_destroy=True,
    )
    buf_ref = weakref.ref(buf)
    graph = None
    try:
        hidden, route_w, topk_i32, tpe_i32 = make_inputs(rank, S, H, K, num_experts, num_experts, seed=17)
        topk_i64 = topk_i32.long()
        tpe_i64 = tpe_i32.long()

        # Sync reference.
        ref_prefetch = make_prefetch_args(rank, epn, H, Hp)
        ref_h, ref_w, ref_cu, ref_plan = buf.dispatch(hidden, route_w, topk_i32, tpe_i32)
        buf.prefetch_weight(plan=ref_plan, **ref_prefetch)
        ref_comb, _, _ = buf.combine(plan=ref_plan, hidden_nvsh=ref_h)
        ref_bwd_h, _, _, _ = buf.dispatch(ref_comb, plan=ref_plan)
        ref_dhidden, ref_dw, _ = buf.combine(
            plan=ref_plan, hidden_nvsh=ref_bwd_h, route_weights_nvs=ref_w,
        )
        ref_grad = make_grad_reduce_args(rank, ranks, epn, H, Hp, (100.0, 200.0, 300.0, 400.0, 500.0, 600.0))
        buf.reduce_grad(plan=ref_plan, **ref_grad)
        torch.cuda.synchronize()

        async_prefetch = make_prefetch_args(rank, epn, H, Hp)
        async_grad = make_grad_reduce_args(rank, ranks, epn, H, Hp, (100.0, 200.0, 300.0, 400.0, 500.0, 600.0))
        buf.prepare_expert_pools([
            async_prefetch["gate_prefetch_buffer"],
            async_prefetch["up_prefetch_buffer"],
            async_prefetch["down_prefetch_buffer"],
            async_grad["gate_reduce_buffer"],
            async_grad["up_reduce_buffer"],
            async_grad["down_reduce_buffer"],
        ])

        def churn_allocator(like_tensors):
            # Allocate & overwrite matching shapes on the compute stream before wait().
            # If any in-flight comm tensor had been freed early, its block could be clobbered.
            for t in like_tensors:
                torch.empty_like(t).fill_(0x5A if t.dtype != torch.bfloat16 else 99.0)

        with _CountTorchOps() as calls:
            # Dispatch and prefetch retain independent arguments even on the same stream.
            x = hidden.clone()
            input_ref = weakref.ref(x)
            h_a, w_a, cu_a, plan_a, dispatch_handle = buf.dispatch(
                x, route_w.clone(), topk_i64.int(), tpe_i64.int(), async_finish=True,
            )
            del x
            prefetch_handle = buf.prefetch_weight(plan=plan_a, async_finish=True, **async_prefetch)
            assert isinstance(dispatch_handle, MoonEPHandle)
            assert not isinstance(dispatch_handle, torch.cuda.Event)
            churn_allocator((hidden, route_w, topk_i32, tpe_i32))
            prefetch_handle.wait()
            assert input_ref() is not None
            dispatch_handle.wait()
            assert input_ref() is None

            comb_a, _, ev_comb = buf.combine(plan=plan_a, hidden_nvsh=h_a, async_finish=True)
            churn_allocator((h_a,))
            ev_comb.wait()

            # Dropping the dispatch handle must order reuse of the temporary input.
            def start_bwd_dispatch():
                g_out = comb_a.clone()
                h, _, _, _, _dropped_ev = buf.dispatch(g_out, plan=plan_a, async_finish=True)
                ev = buf.prefetch_weight(plan=plan_a, async_finish=True, **async_prefetch)
                return h, ev

            bwd_h_a, ev_bwd_disp = start_bwd_dispatch()
            churn_allocator((comb_a,))
            ev_bwd_disp.wait()

            # Both combine and reduce_grad use the same plan.
            def start_bwd_combine_and_reduce(pl):
                dh, dw, ev_c = buf.combine(
                    plan=pl, hidden_nvsh=bwd_h_a.clone(), route_weights_nvs=w_a.clone(),
                    async_finish=True,
                )
                ev_r = buf.reduce_grad(plan=pl, async_finish=True, **async_grad)
                return dh, dw, ev_c, ev_r

            dhidden_a, dw_a, ev_bwd_comb, ev_reduce = start_bwd_combine_and_reduce(plan_a)
            plan_dst = weakref.ref(plan_a.dst)
            del plan_a
            churn_allocator((bwd_h_a, w_a))
            ev_bwd_comb.wait()
            assert plan_dst() is not None
            churn_allocator((bwd_h_a, ref_plan.experts_to_copy))
            ev_reduce.wait()
            assert plan_dst() is None

            # A later consumer can wait on the same handle after the origin released its pins.
            rows, _, _, _, handle = buf.dispatch(hidden, plan=ref_plan, async_finish=True)
            with pytest.raises(TypeError):
                torch.cuda.current_stream().wait_event(handle)
            handle.wait()
            consumer = torch.cuda.Stream()
            with torch.cuda.stream(consumer):
                handle.wait(stream=consumer)
                other_rows = rows.clone()

            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_h, _, _, _, captured = buf.dispatch(hidden, plan=ref_plan, async_finish=True)
                del captured  # destructor must rejoin the capture stream without blocking the host
            graph.replay()

        assert torch.ops.aten.record_stream.default not in calls.counts, calls.counts
        torch.cuda.synchronize()
        assert torch.equal(cu_a, ref_cu)
        used = int(ref_cu[-1].item())
        assert torch.equal(h_a[:used], ref_h[:used])
        assert torch.equal(w_a[:used], ref_w[:used])
        assert torch.equal(comb_a, ref_comb)
        assert torch.equal(bwd_h_a[:used], ref_bwd_h[:used])
        assert torch.equal(dhidden_a, ref_dhidden)
        assert torch.equal(dw_a, ref_dw)
        assert torch.equal(g_h[:used], ref_h[:used])
        assert torch.equal(other_rows[:used], ref_h[:used])
        assert_prefetched(rank, H, Hp, async_prefetch, ref_plan.experts_to_copy)
        assert_grad_reduced(
            rank, ranks, epn, H, Hp, ref_plan.experts_to_copy, async_grad,
            (100.0, 200.0, 300.0, 400.0, 500.0, 600.0),
        )
    finally:
        if graph is not None:
            graph.reset()
        buf.destroy()
    del buf
    gc.collect()
    assert buf_ref() is None


@pytest.mark.rdma_smoke
@pytest.mark.parametrize("uneven", [False, True])
def test_heterogeneous_token_quotas_e2e(dist_env, uneven):
    """Full forward/backward e2e under heterogeneous per-rank quotas on NVLink and RDMA."""
    rank, ranks = dist_env
    if ranks < 2:
        pytest.skip("requires at least two EP ranks")
    H, Hp, K = 128, 128, 4
    # Keep the half-quota split feasible without headroom even when ranks > 257.
    S = max(64, ceil_div(ranks - 1, K))
    epn = 3
    num_slots = ranks * epn
    num_experts = num_slots - 1 if uneven else num_slots
    N = S * K
    q_slow = [N // 2] + [N + (N - N // 2) // (ranks - 1) + (1 if i < (N - N // 2) % (ranks - 1) else 0)
                         for i in range(ranks - 1)]
    buf = Buffer(
        S, H, K, num_experts, ranks, num_sms=4, token_padding=16,
        token_quotas=q_slow,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (Hp, H)),
        grad=ExpertSpec(torch.float32),
        explicitly_destroy=True,
    )
    try:
        hidden, route_w, topk, tpe = make_inputs(rank, S, H, K, num_experts, num_experts, seed=321)

        def check_rows(ends, plan, expected):
            # Both quota vectors sum to ranks * N, so every rank must fill its quota.
            actual = int((ends[-1] - plan.zero_fill_ranges[:, 1].sum()).item())
            assert_all_ranks(actual == expected, rank, ranks, "quota", f"{actual=} != {expected=}")

        # Move the slow rank to the other end of the group for one microbatch.
        override = torch.tensor(q_slow[::-1], device="cuda", dtype=torch.int32)
        quota_ref = weakref.ref(override)
        rows, weights, ends, saved, done = buf.dispatch(
            hidden, route_w, topk, tpe, token_quotas=override, async_finish=True,
        )
        del override
        assert quota_ref() is not None
        done.wait()
        assert quota_ref() is None
        check_rows(ends, saved, q_slow[-1 - rank])

        # Omitting the override must restore the configured quotas on the same Buffer.
        h_nv, w_nv, cu, plan = buf.dispatch(hidden, route_w, topk, tpe)
        assert buf.token_quotas == tuple(q_slow)
        check_rows(cu, plan, q_slow[rank])

        # Combine forward
        comb, comb_w, _ = buf.combine(plan=plan, hidden_nvsh=h_nv, route_weights_nvs=w_nv)
        torch.testing.assert_close(comb, (hidden.float() * K).to(torch.bfloat16), rtol=0, atol=0.05)
        torch.testing.assert_close(comb_w, route_w, rtol=0, atol=0)

        # Recompute with the earlier plan after its input tensor is gone and another
        # fresh dispatch has run. Only the padded prefix has defined contents.
        reused, reused_w, reused_ends, _ = buf.dispatch(hidden, route_w, plan=saved)
        assert reused_ends is None
        used = int(ends[-1].item())
        torch.testing.assert_close(reused[:used], rows[:used], rtol=0, atol=0)
        torch.testing.assert_close(reused_w[:used], weights[:used], rtol=0, atol=0)

        # The same quotas supplied at dispatch and construction must be bitwise
        # equivalent, including the expert placement that fixes the reduction order.
        q = torch.tensor(q_slow, device="cuda", dtype=torch.int32)
        dyn_h, dyn_w, dyn_cu, dyn_plan = buf.dispatch(hidden, route_w, topk, tpe, token_quotas=q)
        dyn_comb, dyn_comb_w, _ = buf.combine(dyn_plan, dyn_h, dyn_w)
        used = int(cu[-1].item())
        for name, actual, expected in (
            ("ends", dyn_cu, cu),
            ("dst", dyn_plan.dst, plan.dst),
            ("replicas", dyn_plan.experts_to_copy, plan.experts_to_copy),
            ("dispatch", dyn_h[:used], h_nv[:used]),
            ("weights", dyn_w[:used], w_nv[:used]),
            ("combine", dyn_comb, comb),
            ("combine_weights", dyn_comb_w, comb_w),
        ):
            assert_tensor_equal_all_ranks(name, actual.view(torch.uint8), expected.view(torch.uint8), rank, ranks)

        # Plan-reuse dispatch (combine backward) + combine (dispatch backward)
        grad_nv, _, _, _ = buf.dispatch(comb, plan=dyn_plan)
        grad_sh, _, _ = buf.combine(plan=dyn_plan, hidden_nvsh=grad_nv)
        torch.testing.assert_close(
            grad_sh, (comb.float() * K).to(torch.bfloat16), rtol=0, atol=0.1
        )

        # Prefetch + grad_reduce on even experts (helper uses uniform epn layout)
        if not uneven:
            pf_args = make_prefetch_args(rank, epn, H, Hp)
            buf.prefetch_weight(plan=plan, **pf_args)
            torch.cuda.synchronize()
            assert_prefetched(rank, H, Hp, pf_args, plan.experts_to_copy)

            gr_offsets = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
            gr_args = make_grad_reduce_args(rank, ranks, epn, H, Hp, gr_offsets)
            buf.reduce_grad(plan=dyn_plan, **gr_args)
            torch.cuda.synchronize()
            assert_grad_reduced(rank, ranks, epn, H, Hp, plan.experts_to_copy, gr_args, gr_offsets)
            buf.release_expert_pools([
                pf_args["gate_prefetch_buffer"], pf_args["up_prefetch_buffer"], pf_args["down_prefetch_buffer"],
                gr_args["gate_reduce_buffer"], gr_args["up_reduce_buffer"], gr_args["down_reduce_buffer"],
            ])
    finally:
        buf.destroy()


@pytest.mark.parametrize("H", [8, 64, 136, 512, 1088, 3584])
def test_non_zero_copy_epilogue_prologue_modes_and_alignments(dist_env, H):
    """Verify bit-exact parity across all zero_copy/weights combinations, H widths, and 16B-only alignment."""
    rank, ranks = dist_env
    S, K, epn = 65, 4, 2
    E = ranks * epn
    buf = Buffer(
        S, H, K, E, ranks, num_sms=4, token_padding=16,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, H)),
        grad=None,
        explicitly_destroy=True,
    )
    try:
        ctx = buf._require_ctx()
        NvS = int(ctx["NvS"])
        gen = torch.Generator(device="cuda").manual_seed(7700 + rank + H)
        hidden = torch.randint(-16, 17, (S, H), dtype=torch.bfloat16, device="cuda", generator=gen)
        weights = torch.rand((S, K), dtype=torch.float32, device="cuda", generator=gen)

        # Keep both paired and mixed destinations. Only distinct ranks guarantee no duplicates.
        k_idx = torch.arange(K, device="cuda")
        route_patterns = {
            "paired": ((rank + k_idx // 2) % ranks * epn + k_idx % epn).expand(S, -1),
            "mixed": (torch.arange(S, device="cuda")[:, None] + k_idx[None, :]) % E,
        }
        if ranks >= K:
            route_patterns["distinct"] = ((rank + k_idx) % ranks * epn).expand(S, -1)
        for pattern, routes in route_patterns.items():
            routes = routes.int().contiguous()
            tpe = torch.bincount(routes.flatten(), minlength=E).int()
            # Reference: zero_copy=True, router_weights_zero_copy=True
            h_zc, w_zc, cu, plan = buf.dispatch(
                hidden, weights, routes, tpe,
                zero_copy=True, router_weights_zero_copy=True,
            )
            used = int(cu[-1])
            if pattern == "distinct":
                assert_all_ranks(plan.dup_counts[0] == 0, rank, ranks, "expected no duplicate groups")
            elif pattern == "paired":
                assert_all_ranks(plan.dup_counts[0] > 0, rank, ranks, "expected duplicate groups")
            ref_h = h_zc[:used].clone()
            ref_w = w_zc[:used].clone()
            ref_out, ref_w_sk, _ = buf.combine(
                plan=plan, hidden_nvsh=h_zc, route_weights_nvs=w_zc,
                zero_copy=True, router_weights_zero_copy=True,
            )
            ref_out = ref_out.clone()
            ref_w_sk = ref_w_sk.clone()

            # Update the returned tensors in place to preserve zero-copy views.
            # Use a different delta from the alignment case that follows without a dispatch.
            delta = 2
            expected_h = ref_out + delta * K
            expected_w = ref_w_sk + delta
            for zc in (False, True):
                for wzc in (False, True):
                    h_got, w_got, _, _ = buf.dispatch(
                        hidden, weights, plan=plan,
                        zero_copy=zc, router_weights_zero_copy=wzc,
                    )
                    case = f"{pattern} H={H} zc={zc} wzc={wzc}"
                    assert_all_ranks(torch.equal(h_got[:used], ref_h), rank, ranks, f"dispatch hidden {case}")
                    assert_all_ranks(torch.equal(w_got[:used], ref_w), rank, ranks, f"dispatch weights {case}")
                    h_got[:used].add_(delta)
                    w_got[:used].add_(delta)
                    out_got, w_sk_got, _ = buf.combine(
                        plan=plan, hidden_nvsh=h_got, route_weights_nvs=w_got,
                        zero_copy=zc, router_weights_zero_copy=wzc,
                    )
                    assert_all_ranks(torch.equal(out_got, expected_h), rank, ranks, f"combine hidden {case}")
                    assert_all_ranks(torch.equal(w_sk_got, expected_w), rank, ranks, f"combine weights {case}")

            # A 16-byte offset forces the 128-bit path on devices with wider loads.
            # and 4B-aligned-not-16B-aligned route_weights_nvs.
            # Change both inputs so stale shard values cannot pass. Small integer BF16
            # sums are exact, so adding one per choice increases the token sum by K.
            raw_h = torch.zeros((NvS * H + 8,), dtype=torch.bfloat16, device="cuda")
            h_16b = raw_h[8:].view(NvS, H)  # offset +16B -> % 16 == 0, % 32 == 16
            assert h_16b.data_ptr() % 16 == 0 and h_16b.data_ptr() % 32 == 16
            h_16b[:used].copy_(ref_h + 1)
            raw_w = torch.zeros((NvS + 1,), dtype=torch.float32, device="cuda")
            w_4b = raw_w[1:]  # offset +4B -> % 4 == 0, % 16 != 0
            assert w_4b.data_ptr() % 4 == 0 and w_4b.data_ptr() % 16 != 0
            w_4b[:used].copy_(ref_w + 1)
            out_16b, w_sk_4b, _ = buf.combine(
                plan=plan, hidden_nvsh=h_16b, route_weights_nvs=w_4b,
                zero_copy=False, router_weights_zero_copy=False,
            )
            assert_all_ranks(torch.equal(out_16b, ref_out + K), rank, ranks, f"16B hidden {pattern} H={H}")
            assert_all_ranks(torch.equal(w_sk_4b, ref_w_sk + 1), rank, ranks, f"4B weights {pattern} H={H}")
    finally:
        buf.destroy()


@pytest.mark.rdma_smoke
def test_non_zero_copy_cuda_graph_uses_zero_ce_memcpy(dist_env):
    """Non-zero-copy BF16 and MXFP8 dispatch/combine graphs must emit zero CE memcpy nodes."""
    from moonep import mxfp8

    rank, ranks = dist_env
    S, H, K, epn = 128, 1024, 4, 2
    E = ranks * epn
    buf = Buffer(
        S, H, K, E, ranks, num_sms=4, token_padding=16,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, H)),
        grad=None,
        explicitly_destroy=True,
    )
    max_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    graphs = []
    try:
        gen = torch.Generator(device="cuda").manual_seed(8800 + rank)
        hidden = torch.randint(-8, 9, (S, H), dtype=torch.bfloat16, device="cuda", generator=gen)
        weights = torch.rand((S, K), dtype=torch.float32, device="cuda", generator=gen)
        routes = ((torch.arange(S, device="cuda")[:, None] + torch.arange(K, device="cuda")[None, :] // 2) % E).int().contiguous()
        tpe = torch.bincount(routes.flatten(), minlength=E).int()
        _, _, cu, plan = buf.dispatch(hidden, weights, routes, tpe)
        used = int(cu[-1])

        # Warmup and capture BF16 non-zero-copy dispatch + combine
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            h_w, w_w, _, _ = buf.dispatch(hidden, weights, plan=plan, zero_copy=False, router_weights_zero_copy=False)
            buf.combine(plan=plan, hidden_nvsh=h_w, route_weights_nvs=w_w, zero_copy=False, router_weights_zero_copy=False)
        torch.cuda.synchronize()

        g_bf16 = torch.cuda.CUDAGraph(keep_graph=True)
        graphs.append(g_bf16)
        with torch.cuda.graph(g_bf16, stream=stream):
            h_g, w_g, _, _ = buf.dispatch(hidden, weights, plan=plan, zero_copy=False, router_weights_zero_copy=False)
            y_g, yw_g, _ = buf.combine(plan=plan, hidden_nvsh=h_g, route_weights_nvs=w_g, zero_copy=False, router_weights_zero_copy=False)

        assert_kernel_graph_all_ranks(
            g_bf16, rank, ranks, "BF16 dispatch/combine graph",
            dedup_sms=max_sms,
            require_pdl_edges=[
                (b"InterRankSyncKernel", (b"DispatchKernel", b"RdmaDispatchKernel")),
                ((b"DispatchKernel", b"RdmaDispatchKernel"), b"DispatchEpilogueKernel"),
                (b"DispatchEpilogueKernel", b"InterRankSyncKernel"),
                (b"InterRankSyncKernel", b"CombinePrologueKernel"),
                (b"CombinePrologueKernel", (b"CombineKernel", b"RdmaCombineKernel")),
            ],
        )
        for _ in range(3):
            g_bf16.replay()
        torch.cuda.synchronize()
        with graph_checks_all_ranks(rank, ranks, "BF16 replay outputs"):
            assert torch.equal(y_g, (hidden.float() * K).to(torch.bfloat16))
            assert torch.equal(yw_g, weights)

        # Also verify MXFP8 dispatch + weights emits zero CE memcpy nodes
        with torch.cuda.stream(stream):
            mx_data = torch.randint(0, 128, (S, H), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
            mx_scales = torch.randint(1, 200, mxfp8.scale_shape(S, H), dtype=torch.uint8, device="cuda")
            buf.dispatch((mx_data, mx_scales), weights, plan=plan, zero_copy=False, router_weights_zero_copy=False)
        torch.cuda.synchronize()

        g_mx = torch.cuda.CUDAGraph(keep_graph=True)
        graphs.append(g_mx)
        with torch.cuda.graph(g_mx, stream=stream):
            mx_out, mx_w_out, _, _ = buf.dispatch(
                (mx_data, mx_scales), weights, plan=plan, zero_copy=False, router_weights_zero_copy=False,
            )
        assert_kernel_graph_all_ranks(
            g_mx, rank, ranks, "MXFP8 dispatch graph",
            require_pdl_edges=[
                (b"InterRankSyncKernel", (b"DispatchKernel", b"RdmaDispatchKernel")),
                ((b"DispatchKernel", b"RdmaDispatchKernel"), b"Mxfp8DispatchEpilogueKernel"),
            ],
        )
        g_mx.replay()
        torch.cuda.synchronize()
        assert_all_ranks(torch.equal(mx_w_out[:used], w_g[:used]), rank, ranks, "MXFP8 replay weights")
    finally:
        for g in graphs:
            g.reset()
        buf.destroy()
