import os
import subprocess
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from cutlass import BFloat16, Uint8

from moonep import api
from moonep.expert_layout import _expert_range
from moonep.planning import _check_dedup_encoding_bounds
from moonep.rdma_combine import RdmaCombine


def test_rdma_combine_rejects_misaligned_hidden_size():
    with pytest.raises(AssertionError, match="multiple of 8"):
        RdmaCombine(dict(H=132, K=1, rdma=Mock()), dispatcher=Mock())


@pytest.mark.parametrize(("experts", "ranks"), [(257, 24), (6, 4), (4, 4), (12, 3)])
def test_home_shards_balance_nvlink_domains(experts, ranks):
    shards = [_expert_range(experts, ranks, r) for r in range(ranks)]
    assert all(shards)
    assert [i for shard in shards for i in shard] == list(range(experts))
    for width in range(1, ranks + 1):
        if ranks % width == 0:
            totals = [sum(map(len, shards[r:r + width])) for r in range(0, ranks, width)]
            assert max(totals) - min(totals) <= 1


def test_buffer_rejects_fewer_experts_than_ranks():
    weight = api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128))
    with pytest.raises(AssertionError, match="E >= EP"):
        api.Buffer(8, 128, 1, 3, 4, weight=weight, grad=None)


@pytest.mark.parametrize(("experts", "ranks", "slots"), [(5120, 2, 5120), (4096, 3, 4098)])
def test_buffer_rejects_excess_expert_slots_before_allocation(monkeypatch, experts, ranks, slots):
    monkeypatch.setattr(api, "CommTransport", Mock(side_effect=AssertionError("unexpected transport creation")))
    weight = api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128))
    with pytest.raises(ValueError, match=rf"{slots} padded expert slots.*limit of 4096"):
        api.Buffer(8, 128, 1, experts, ranks, num_sms=4, token_padding=1, weight=weight, grad=None)


def test_buffer_uses_expert_count_per_split_group(dist_env):
    rank, world = dist_env
    if world != 4:
        pytest.skip("requires two simultaneous two-rank EP groups")
    group = dist.split_group(split_ranks=[[0, 1], [2, 3]])
    num_experts = 4 if rank < 2 else 7
    buffer = api.Buffer(8, 128, 1, num_experts, group.size(), group=group,
                        weight=api.ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=None)
    try:
        assert buffer._require_ctx()["num_experts"] == num_experts
    finally:
        buffer.destroy()
        dist.destroy_process_group(group)


@pytest.mark.rdma_smoke
def test_saved_plan_rejects_different_expert_layout(dist_env, monkeypatch):
    _, ranks = dist_env
    if ranks < 2:
        pytest.skip("requires an uneven expert layout")
    tokens, hidden_size = 8, 128
    hidden = torch.zeros((tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    buffers, plans = [], []
    try:
        for experts in (2 * ranks, 2 * ranks - 1):
            buf = api.Buffer(tokens, hidden_size, 1, experts, ranks, num_sms=4, token_padding=8,
                             weight=api.ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=api.ExpertSpec("fp32"))
            buffers.append(buf)
            # In the even layout, overload rank 0's second home row. The uneven rank 0 has only one.
            hot = 1 if experts == 2 * ranks else 0
            routes = torch.full((tokens, 1), hot, dtype=torch.int32, device="cuda")
            counts = torch.bincount(routes.flatten(), minlength=experts).int()
            _, _, _, plan = buf.dispatch(hidden, topk_experts_sk=routes, tokens_per_expert=counts)
            assert plan.E == experts
            plans.append(plan)
        assert plans[0].experts_to_copy.shape == plans[1].experts_to_copy.shape
        assert (plans[0].experts_to_copy[1:] == 1).any()

        def unexpected_work(*args, **kwargs):
            pytest.fail("incompatible plan reached communication or pool binding")

        monkeypatch.setattr(api, "launch_inter_rank_sync", unexpected_work)
        monkeypatch.setattr(api.Buffer, "_validate_expert_pairs", unexpected_work)
        for buf, foreign in zip(buffers, reversed(plans), strict=True):
            for saved, async_finish in ((foreign, False), (foreign.clone(), True)):
                assert saved.E == foreign.E
                for op, args in ((buf.dispatch, {"hidden_sh": hidden}), (buf.combine, {}),
                                 (buf.prefetch_weight, {}), (buf.reduce_grad, {})):
                    with pytest.raises(ValueError, match="plan expert layout"):
                        op(plan=saved, async_finish=async_finish, **args)
    finally:
        for buf in buffers:
            buf.destroy()


@pytest.mark.parametrize("ranks", [65, 96, 128, 129, 257, 512])
def test_planning_supports_rank_count(ranks):
    _check_dedup_encoding_bounds(dict(R=ranks, S=1, K=1, NvS=128))


def test_planning_rejects_rank_count_above_limit():
    with pytest.raises(AssertionError, match=r"R <= 512, got 513"):
        _check_dedup_encoding_bounds(dict(R=513, S=1, K=1, NvS=128))


@pytest.mark.parametrize(
    ("num_sms", "error", "match"),
    [
        (0, ValueError, ">= 4"),
        (-1, ValueError, ">= 4"),
        (1, ValueError, ">= 4"),
        (3, ValueError, ">= 4"),
        (1.5, TypeError, "float"),
        (True, TypeError, "bool"),
    ],
)
def test_sm_budget_rejects_invalid_num_sms(
    monkeypatch, num_sms, error, match
):
    monkeypatch.setattr(
        api.torch.cuda,
        "current_device",
        lambda: pytest.fail("invalid num_sms should fail before CUDA access"),
    )

    with pytest.raises(error, match=match):
        api._sm_budget(num_sms)


def test_sm_budget_rejects_num_sms_above_device_count(monkeypatch):
    monkeypatch.setattr(api.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(
        api.torch.cuda,
        "get_device_properties",
        lambda device: (
            SimpleNamespace(multi_processor_count=8)
            if device == 3
            else pytest.fail(f"unexpected device: {device}")
        ),
    )

    with pytest.raises(
        ValueError,
        match=r"num_sms \(9\) must not exceed the device SM count \(8\)",
    ):
        api._sm_budget(9)


@pytest.mark.parametrize(("device_sms", "requested", "expected"), [
    (8, 4, 4), (8, 8, 8), (8, None, 8), (64, None, 16), (64, 24, 24), (64, 32, 32),
])
def test_sm_budget(monkeypatch, device_sms, requested, expected):
    monkeypatch.setattr(api.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(api.torch.cuda, "get_device_properties",
                        lambda _device: SimpleNamespace(multi_processor_count=device_sms))
    assert api._sm_budget(requested) == (expected, device_sms)


def test_single_domain_selects_nvlink_window_transport(monkeypatch):
    class ChoseNvlink(Exception):
        pass

    created = []

    class FakeTransport:
        def __init__(self, group, *, num_sms, num_contexts, timing=None, allocator=None):
            assert allocator is alloc
            assert num_contexts == 0
            self.enabled = False
            self.world_size = 128
            self.lsa_size = 128
            self.num_domains = 1
            self.device = torch.cuda.current_device()
            self._prefetch_contexts = 0
            self._attached_buffers = set()
            self._windows = {}
            self.destroyed = False
            created.append(self)

        def destroy(self):
            self.destroyed = True

    def expect_nvlink(*args, transport, **kwargs):
        assert transport is created[0] and not transport.enabled
        raise ChoseNvlink

    monkeypatch.setattr(api.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(api, "_sm_budget", lambda _: (32, 64))
    monkeypatch.setattr(api, "_require_nccl_group", lambda group: group)
    monkeypatch.setattr(api, "CommTransport", FakeTransport)
    monkeypatch.setattr(api, "_create_context", expect_nvlink)
    alloc = object()
    with pytest.raises(ChoseNvlink):
        api.Buffer(1, 128, 1, 128, 128, allocator=alloc,
                   weight=api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)), grad=None)
    assert len(created) == 1 and created[0].destroyed


@pytest.mark.parametrize("backend_cfg", ["gloo", "cpu:gloo", "cpu:gloo,cuda:gloo"])
def test_rejects_non_nccl_group(monkeypatch, backend_cfg):
    from moonep import buffer as buffer_mod

    fake_group = object()
    monkeypatch.setattr(buffer_mod.dist, "is_available", lambda: True)
    monkeypatch.setattr(buffer_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(buffer_mod.dist, "get_backend_config", lambda _g: backend_cfg)
    monkeypatch.setattr(buffer_mod.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(api.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(api, "_sm_budget", lambda _: (32, 64))

    with pytest.raises(ValueError, match="CUDA NCCL backend"):
        buffer_mod.ExpertPool((2, 16), torch.bfloat16, group=fake_group)

    with pytest.raises(ValueError, match="CUDA NCCL backend"):
        api.Buffer(1, 128, 1, 128, 128, group=fake_group,
                   weight=api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)), grad=None)


@pytest.mark.parametrize("backend_cfg", ["nccl", "cpu:gloo,cuda:nccl"])
def test_accepts_nccl_group(monkeypatch, backend_cfg):
    from moonep import buffer as buffer_mod

    fake_group = object()
    monkeypatch.setattr(buffer_mod.dist, "is_available", lambda: True)
    monkeypatch.setattr(buffer_mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(buffer_mod.dist, "get_backend_config", lambda _g: backend_cfg)
    assert buffer_mod._require_nccl_group(fake_group) is fake_group


@pytest.mark.parametrize("invalid", [None, -1, False, 0.0, "auto"])
def test_invalid_gin_context_count(monkeypatch, invalid):
    from moonep.transport import CommTransport

    with pytest.raises(ValueError, match="num_contexts must be a non-negative integer"):
        CommTransport(None, num_sms=32, num_contexts=invalid)

    shared = object.__new__(CommTransport)
    shared._closed = False
    shared.group = None
    shared.world_size = 1
    shared.device = 0
    shared.enabled = True
    shared.num_channels = 128
    shared._attached_buffers = set()
    shared._windows = {}
    monkeypatch.setattr(api.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(api, "_sm_budget", lambda _: (32, 64))
    monkeypatch.setattr(api, "_require_nccl_group", lambda group: group)
    with pytest.raises(ValueError, match="num_contexts must be a non-negative integer"):
        api.Buffer(
            1, 128, 1, 128, 1, num_contexts=invalid,
            weight=api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)), grad=None,
            _shared_transport=shared,
        )


def test_rdma_ops_slice_borrowed_buffers_by_bytes():
    from moonep.rdma_grad_reduce import RdmaGradReduce
    from moonep.rdma_prefetch import RdmaPrefetch
    from moonep.transport import CommWindow

    device = torch.cuda.current_device()
    fake_transport = SimpleNamespace(
        world_size=4, lsa_size=2, num_domains=2, device=device,
        num_contexts=4, _prefetch_contexts=4, comm_arg=None,
    )
    ctx = dict(rdma=fake_transport, E=8, num_sms=8, comm_windows={})
    weight = api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128))
    scale = api.ExpertSpec.from_gate_shape(torch.uint8, (128, 4))
    (_, _, _, layout, frame_bytes, _, scratch_bytes, control_bytes, total_control_bytes) = (
        RdmaPrefetch._plan_workspace(ctx, weight, scale_payload=scale)
    )
    assert control_bytes < total_control_bytes

    def make_window(backing: torch.Tensor) -> CommWindow:
        handle = SimpleNamespace(is_valid=True, user_ptr=backing.data_ptr(), size=backing.nbytes, handle=1)
        return CommWindow(backing, handle, fake_transport)

    # Non-1D and non-uint8 borrowed window views must still slice by exact byte counts.
    scratch_backing = torch.empty((1, (scratch_bytes + 64) // 4), dtype=torch.int32, device="cuda")
    scratch_view = make_window(scratch_backing).bind(scratch_backing)
    control_backing = torch.full((1, total_control_bytes + 64), 0xAA, dtype=torch.uint8, device="cuda")
    control_view = make_window(control_backing).bind(control_backing)

    op = RdmaPrefetch(ctx, weight, scale_payload=scale, scratch=scratch_view, control=control_view)
    full_size = (layout.frame_capacity + layout.foreign_capacity) * frame_bytes
    expected_scratch_bytes = scratch_bytes if (layout.D == 1 or full_size > scratch_view.nbytes) else full_size
    assert op.scratch.tensor.shape == (expected_scratch_bytes,) and op.scratch.tensor.dtype == torch.uint8
    assert op.control.tensor.shape == (control_bytes,) and op.control.tensor.dtype == torch.uint8
    assert ctx["comm_windows"]["prefetch_weight_control"].tensor.shape == (total_control_bytes,)

    op.control.tensor.fill_(0x55)
    assert bool((control_backing[0, :control_bytes] == 0x55).all())
    assert bool((control_backing[0, control_bytes:total_control_bytes] == 0xAA).all())

    grad = api.ExpertSpec.from_gate_shape(torch.float32, (128, 128))
    reduce_scratch_bytes, reduce_control_bytes = RdmaGradReduce.workspace_sizes(ctx, grad)
    r_scratch_backing = torch.empty((1, (reduce_scratch_bytes + 64) // 4), dtype=torch.int32, device="cuda")
    r_control_backing = torch.empty((1, (reduce_control_bytes + 64) // 4), dtype=torch.int32, device="cuda")
    reduce_op = RdmaGradReduce(
        ctx, grad,
        scratch=make_window(r_scratch_backing).bind(r_scratch_backing),
        control=make_window(r_control_backing).bind(r_control_backing),
    )
    assert reduce_op._scratch.tensor.shape == (reduce_scratch_bytes,) and reduce_op._scratch.tensor.dtype == torch.uint8
    assert reduce_op._control.tensor.shape == (reduce_control_bytes,) and reduce_op._control.tensor.dtype == torch.uint8


@pytest.mark.parametrize(("requested", "reported", "usable"), [(65, 68, 65), (5, 4, 4), (1, 4, 1), (None, 0, 0)])
def test_gin_contexts_fit_both_device_and_signal_shadow_storage(requested, reported, usable):
    from moonep.transport import _usable_gin_contexts

    assert _usable_gin_contexts(requested, reported) == usable


@pytest.mark.parametrize(("ibstat", "expected"), [
    (b"CA type: MT4131\n", 17),
    (b"CA type: MT4129\n", 33),
    (b"CA 'mlx5_8'\n\tCA type: MT4129\nCA 'mlx5_bond0x'\n\tCA type: MT4131\n", 17),
    (b"CA type: MT4131\nCA type: MT4129\n", 17),
    (b"CA 'MT4129'\n\tCA type: MT41290\nCA 'MT4131'\n\tCA type: MT41310\n", 65),
    (b"CA type: MT4123\n", 65),
    (b"", 65),
    (FileNotFoundError(), 65),
    (subprocess.CalledProcessError(1, ["ibstat"]), 65),
    (subprocess.TimeoutExpired(["ibstat"], 5), 65),
])
def test_default_gin_contexts(monkeypatch, ibstat, expected):
    from moonep.transport import _default_gin_contexts

    probe = Mock(side_effect=ibstat if isinstance(ibstat, Exception) else None, return_value=ibstat)
    monkeypatch.setattr(subprocess, "check_output", probe)
    _default_gin_contexts.cache_clear()
    try:
        for _ in range(2):
            assert _default_gin_contexts() == expected
        probe.assert_called_once()
    finally:
        _default_gin_contexts.cache_clear()


def test_buffer_retries_nvlink_pool_after_one_rank_fails(dist_env, rdma_comm, monkeypatch):
    from moonep import ExpertPool
    from moonep.transport import CommWindow

    rank, world = dist_env
    if world < 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != world or rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires multiple ranks in a single node-local NVLink domain")
    monkeypatch.setenv("MOONEP_MEM_HANDLE_TYPE", "fd")
    group = torch.distributed.group.WORLD
    weights = tuple(torch.empty((2, 128, 128), dtype=torch.bfloat16, device="cuda") for _ in range(3))
    pool = ExpertPool(weights[0].shape, weights[0].dtype, group)
    buffer = api.Buffer(8, 128, 2, 2 * world, world, group=group, num_sms=8,
                        weight=api.ExpertSpec.from_tensors(*weights), grad=None)
    before = set(buffer._transport._windows.values())
    bind = CommWindow.bind

    def fail_once_on_rank1(window, tensor):
        if rank == 1 and tensor is pool.local:
            raise RuntimeError("injected bind failure on EP rank 1")
        return bind(window, tensor)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(CommWindow, "bind", fail_once_on_rank1)
            with pytest.raises(RuntimeError, match="EP rank 1"):
                buffer.prepare_expert_pools([pool])
        assert pool not in buffer._expert_pools
        assert set(buffer._transport._windows.values()) == before
        buffer.prepare_expert_pools([pool])
        assert pool in buffer._expert_pools
        window = buffer._expert_pool_view(pool).window
        assert window.is_valid

        # Eager prefetch also binds pools on first use.
        eager_pools = [ExpertPool(w.shape, w.dtype, group) for w in weights]
        routes = torch.zeros((8, 2), dtype=torch.int32, device="cuda")
        _, _, _, plan = buffer.dispatch(
            torch.zeros((8, 128), device="cuda", dtype=torch.bfloat16), topk_experts_sk=routes,
            tokens_per_expert=routes.flatten().bincount(minlength=world * 2).int(),
        )
        done = buffer.prefetch_weight(
            plan=plan, local_gate_weight=weights[0], local_up_weight=weights[1], local_down_weight=weights[2],
            gate_prefetch_buffer=eager_pools[0], up_prefetch_buffer=eager_pools[1],
            down_prefetch_buffer=eager_pools[2], async_finish=True,
        )
        assert all(p in buffer._expert_pools for p in eager_pools)
        eager_windows = [buffer._expert_pool_view(p).window for p in eager_pools]
        buffer.release_expert_pools(eager_pools)
        assert done.query()
        assert all(not w.is_valid for w in eager_windows)
        assert set(buffer._expert_pools) == {pool}
        assert window.is_valid
    finally:
        buffer.destroy()


@pytest.mark.parametrize("shared", [False, True], ids=["owned", "shared"])
def test_nvlink_destroy_retains_planning_epoch_until_drain(dist_env, rdma_comm, monkeypatch, shared):
    if rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires a single NCCL LSA domain")
    rank, world = dist_env
    group = dist.group.WORLD
    transport = api.CommTransport(group, num_sms=4) if shared else None
    buf = None
    try:
        buf = api.Buffer(8, 16, 1, world, world, num_sms=4, token_padding=8, group=group,
                         weight=api.ExpertSpec.from_gate_shape("bf16", (16, 16)), grad=None,
                         _shared_transport=transport)
        epoch_ref = weakref.ref(buf._ctx['planner'].histogram.epoch)
        # Keep the allocation safe even when testing a broken teardown order.
        epoch_storage = epoch_ref().detach()
        routes = torch.full((8, 1), rank, device='cuda', dtype=torch.int32)
        counts = torch.zeros(world, device='cuda', dtype=torch.int32)
        counts[rank] = 8
        hidden = torch.zeros((8, 16), device='cuda', dtype=torch.bfloat16)
        done = buf.dispatch(hidden, topk_experts_sk=routes, tokens_per_expert=counts, async_finish=True)[-1]

        alive_at_drain = []
        synchronize = buf._transport.synchronize

        def observe_drain():
            alive_at_drain.append(epoch_ref() is not None)
            synchronize()

        with monkeypatch.context() as patch:
            patch.setattr(buf._transport, 'synchronize', observe_drain)
            buf.destroy()
        assert alive_at_drain and alive_at_drain[0]
        assert epoch_ref() is None
        assert done.query()
        assert epoch_storage.item() == 1
    finally:
        if buf is not None:
            buf.destroy()
        if transport is not None:
            transport.destroy()


def test_nvlink_unpadded_hidden_and_unicast_planning_fallback(dist_env, rdma_comm, monkeypatch):
    from moonep import transport as transport_mod
    from moonep.buffer import pad_to_granularity

    rank, world = dist_env
    if rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires a single NCCL LSA domain")
    monkeypatch.setattr(transport_mod, "_default_gin_contexts", lambda: pytest.fail("unexpected ibstat probe"))
    lsa_barriers = []
    create_dev_comm = transport_mod.nccl.Communicator.create_dev_comm

    def record_dev_comm(comm, requirements):
        lsa_barriers.append(requirements.lsa_barrier_count)
        return create_dev_comm(comm, requirements)

    monkeypatch.setattr(transport_mod.nccl.Communicator, "create_dev_comm", record_dev_comm)
    S, H, K, epn = 256, 1088, 4, 4
    E = epn * world
    buf = api.Buffer(
        S, H, K, E, world, num_sms=8, token_padding=128,
        weight=api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, H)), grad=None,
        explicitly_destroy=True,
    )
    try:
        ctx = buf._require_ctx()
        assert not buf.rdma_enabled and buf.num_contexts == 0 and buf.allocated_gin_contexts == 0
        assert lsa_barriers == [4]
        assert len(buf._buffer_windows) == 2
        NvS = int(ctx["NvS"])
        assert tuple(ctx["hidden_buf"].shape) == (NvS, H)
        expected_bytes = pad_to_granularity(NvS * H * 2)
        assert ctx["comm_windows"]["hidden"].window.backing.nbytes == expected_bytes
        assert expected_bytes < 16384 * H * 2  # No dim0 VMM alignment blowup for H=1088.

        g = torch.Generator(device="cuda").manual_seed(123 + rank)
        hidden = torch.randn(S, H, dtype=torch.bfloat16, device="cuda", generator=g)
        weights = torch.rand(S, K, dtype=torch.float32, device="cuda", generator=g)
        topk = torch.randint(0, E, (S, K), dtype=torch.int32, device="cuda", generator=g)
        tpe = torch.bincount(topk.flatten(), minlength=E).to(torch.int32)

        h_mc, w_mc, cu_mc, plan_mc = buf.dispatch(hidden, weights, topk, tpe)
        out_mc, wout_mc, _ = buf.combine(plan=plan_mc, hidden_nvsh=h_mc, route_weights_nvs=w_mc)
        torch.testing.assert_close(out_mc, (hidden.float() * K).to(torch.bfloat16), rtol=0, atol=0.05)
        torch.testing.assert_close(wout_mc, weights, rtol=0, atol=0)

        # Overwrite peer planning tables with a different routing so any stale
        # data in unicast mode fails immediately.
        topk_other = (topk + 1) % E
        tpe_other = torch.bincount(topk_other.flatten(), minlength=E).to(torch.int32)
        buf.dispatch(hidden, weights, topk_other, tpe_other)
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])

        # Exercise the unicast planning path (multicast=False).
        buf._transport.lsa_multimem_enabled = False
        h_uc, w_uc, cu_uc, plan_uc = buf.dispatch(hidden, weights, topk, tpe)
        out_uc, wout_uc, _ = buf.combine(plan=plan_uc, hidden_nvsh=h_uc, route_weights_nvs=w_uc)
        torch.testing.assert_close(plan_uc.dst, plan_mc.dst, rtol=0, atol=0)
        torch.testing.assert_close(cu_uc, cu_mc, rtol=0, atol=0)
        torch.testing.assert_close(plan_uc.experts_to_copy, plan_mc.experts_to_copy, rtol=0, atol=0)
        torch.testing.assert_close(out_uc, out_mc, rtol=0, atol=0)
        torch.testing.assert_close(wout_uc, wout_mc, rtol=0, atol=0)
    finally:
        buf.destroy()


@pytest.mark.parametrize("handle_mode", ["auto", "fd"])
def test_nvlink_expert_pool_compute_alias_roundtrip(dist_env, rdma_comm, monkeypatch, handle_mode):
    from moonep import ExpertPool
    from tests.kernel_test_utils import expert_pool_compute_alias

    rank, world = dist_env
    if world < 2 or rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires multiple ranks in a single NCCL LSA domain")
    monkeypatch.setenv("MOONEP_MEM_HANDLE_TYPE", handle_mode)
    S, H, Hp, K, epn = 64, 128, 128, 2, 2
    E = epn * world
    buf = api.Buffer(
        S, H, K, E, world, num_sms=8, token_padding=16,
        weight=api.ExpertSpec.from_gate_shape(torch.bfloat16, (Hp, H)),
        grad=api.ExpertSpec(torch.float32),
        explicitly_destroy=True,
    )
    try:
        # Overload rank 0's experts so every other rank receives replicas.
        topk = torch.zeros((S, K), dtype=torch.int32, device="cuda")
        tpe = torch.bincount(topk.flatten(), minlength=E).to(torch.int32)
        hidden = torch.ones((S, H), dtype=torch.bfloat16, device="cuda")
        _, _, _, plan = buf.dispatch(hidden, topk_experts_sk=topk, tokens_per_expert=tpe)

        local_weights = tuple(
            torch.full((epn, Hp, H) if i < 2 else (epn, H, Hp), float(rank * 10 + i + 1),
                       dtype=torch.bfloat16, device="cuda")
            for i in range(3)
        )
        weight_pools = tuple(ExpertPool(w.shape, w.dtype) for w in local_weights)
        if handle_mode == "fd":
            assert all(isinstance(p.shareable_handle, int) for p in weight_pools)
        weight_aliases = tuple(expert_pool_compute_alias(p) for p in weight_pools)
        for alias in weight_aliases:
            alias.fill_(-1)
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])

        buf.prefetch_weight(
            plan=plan,
            local_gate_weight=local_weights[0], local_up_weight=local_weights[1], local_down_weight=local_weights[2],
            gate_prefetch_buffer=weight_pools[0], up_prefetch_buffer=weight_pools[1], down_prefetch_buffer=weight_pools[2],
        )
        torch.cuda.synchronize()
        etc = plan.experts_to_copy.cpu()
        for slot in range(epn):
            expert = int(etc[rank, slot].item())
            if expert >= 0:
                owner = expert // epn
                for i, alias in enumerate(weight_aliases):
                    expected = torch.full_like(alias[slot], float(owner * 10 + i + 1))
                    torch.testing.assert_close(alias[slot], expected, rtol=0, atol=0)

        # Shared read-only gate/up sources into distinct pools must succeed,
        # while overlapping destination pools must still be rejected.
        for alias in weight_aliases[:2]:
            alias.fill_(-2)
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        buf.prefetch_weight(
            plan=plan,
            local_gate_weight=local_weights[0], local_up_weight=local_weights[0], local_down_weight=local_weights[2],
            gate_prefetch_buffer=weight_pools[0], up_prefetch_buffer=weight_pools[1], down_prefetch_buffer=weight_pools[2],
        )
        torch.cuda.synchronize()
        for slot in range(epn):
            expert = int(etc[rank, slot].item())
            if expert >= 0:
                owner = expert // epn
                expected = torch.full_like(weight_aliases[0][slot], float(owner * 10 + 1))
                torch.testing.assert_close(weight_aliases[0][slot], expected, rtol=0, atol=0)
                torch.testing.assert_close(weight_aliases[1][slot], expected, rtol=0, atol=0)
        with pytest.raises(ValueError, match="projection bindings must not overlap"):
            buf.prefetch_weight(
                plan=plan,
                local_gate_weight=local_weights[0], local_up_weight=local_weights[1], local_down_weight=local_weights[2],
                gate_prefetch_buffer=weight_pools[0], up_prefetch_buffer=weight_pools[0], down_prefetch_buffer=weight_pools[2],
            )

        local_grads = tuple(
            torch.zeros((epn, Hp, H) if i < 2 else (epn, H, Hp), dtype=torch.float32, device="cuda")
            for i in range(3)
        )
        reduce_pools = tuple(ExpertPool(g.shape, g.dtype) for g in local_grads)
        reduce_aliases = tuple(expert_pool_compute_alias(p) for p in reduce_pools)
        for i, alias in enumerate(reduce_aliases):
            alias.fill_(float(rank + 1 + i))
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])

        # Overlapping writable gradient sources and non-FP32 reduce pools remain forbidden.
        with pytest.raises(ValueError, match="projection bindings must not overlap"):
            buf.reduce_grad(
                plan=plan,
                local_gate_grad=local_grads[0], local_up_grad=local_grads[0], local_down_grad=local_grads[2],
                gate_reduce_buffer=reduce_pools[0], up_reduce_buffer=reduce_pools[1], down_reduce_buffer=reduce_pools[2],
            )
        with pytest.raises(ValueError, match="shapes and dtypes must match"):
            buf.reduce_grad(
                plan=plan,
                local_gate_grad=local_grads[0], local_up_grad=local_grads[1], local_down_grad=local_grads[2],
                gate_reduce_buffer=weight_pools[0], up_reduce_buffer=reduce_pools[1], down_reduce_buffer=reduce_pools[2],
            )

        buf.reduce_grad(
            plan=plan,
            local_gate_grad=local_grads[0], local_up_grad=local_grads[1], local_down_grad=local_grads[2],
            gate_reduce_buffer=reduce_pools[0], up_reduce_buffer=reduce_pools[1], down_reduce_buffer=reduce_pools[2],
        )
        torch.cuda.synchronize()
        for i, (grad, alias, pool) in enumerate(zip(local_grads, reduce_aliases, reduce_pools, strict=True)):
            for le in range(epn):
                expert = rank * epn + le
                expected_sum = sum(
                    float(src + 1 + i)
                    for src in range(world)
                    for slot in range(epn)
                    if int(etc[src, slot].item()) == expert
                )
                torch.testing.assert_close(grad[le], torch.full_like(grad[le], expected_sum), rtol=0, atol=0)
            for slot in range(epn):
                if int(etc[rank, slot].item()) >= 0:
                    torch.testing.assert_close(alias[slot], torch.zeros_like(alias[slot]), rtol=0, atol=0)
                    torch.testing.assert_close(pool.local[slot], torch.zeros_like(pool.local[slot]), rtol=0, atol=0)
    finally:
        buf.destroy()


def test_external_expert_pool_allocator(monkeypatch):
    from moonep import buffer as mod

    monkeypatch.setattr(mod, "_require_nccl_group", lambda group: group)
    monkeypatch.setattr(mod, "_use_fabric_for_group", lambda group: pytest.fail("unexpected export"))
    monkeypatch.setattr(mod.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod.torch.cuda, "current_device", lambda: 0)
    backing = torch.zeros(256, dtype=torch.uint8)
    monkeypatch.setattr(mod.torch, "full", lambda *a, **kw: torch.tensor(1))
    monkeypatch.setattr(mod.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(mod.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(mod, "_collective_setup", lambda *args: nullcontext())
    monkeypatch.setattr(mod, "allocate_window", lambda alloc, n, device: alloc(n))
    pool = mod.ExpertPool((3, 16), torch.bfloat16, group=object(), allocator=lambda size: backing)
    assert pool.local.shape == (3, 16)
    assert pool.local.data_ptr() == backing.data_ptr()
    assert pool.allocation_nbytes == 256
    with pytest.raises(RuntimeError, match="externally allocated"):
        _ = pool.shareable_handle


def test_invalid_external_window(monkeypatch):
    from moonep import buffer as mod

    monkeypatch.setattr(mod, "get_vmm_granularity", lambda: 256)
    with pytest.raises(ValueError, match="allocator"):
        mod.allocate_window(lambda n: torch.empty(n, device="cpu"), 17, 0)


def test_mixed_expert_pool_allocators(dist_env, monkeypatch):
    from moonep import ExpertPool

    rank, world = dist_env
    if world < 2:
        pytest.skip("requires at least two EP ranks")
    monkeypatch.setenv("MOONEP_MEM_HANDLE_TYPE", "fd")
    allocator = Mock(side_effect=AssertionError("mixed mode must fail before allocation"))
    with pytest.raises(ValueError, match="all EP ranks"):
        ExpertPool((2, 128), torch.bfloat16, allocator=allocator if rank == 1 else None)


@pytest.mark.parametrize("failure", ["second_window", "invalid_tensor", "offset", "pool"])
def test_external_allocator_one_rank_failure(dist_env, failure):
    import nccl.core as nccl
    from moonep import ExpertPool
    from moonep.transport import CommTransport

    rank, world = dist_env
    if world < 2:
        pytest.skip("requires at least two EP ranks")
    calls = 0
    inject = failure != "pool"

    def allocator(size):
        nonlocal calls
        calls += 1
        if inject and calls == 2 and rank == 1:
            if failure == "invalid_tensor":
                return torch.empty(size, dtype=torch.uint8)
            if failure == "offset":
                from moonep.buffer import get_vmm_granularity

                gran = get_vmm_granularity()
                raw = nccl.torch.empty(size + gran, dtype=torch.uint8, device=torch.cuda.current_device())
                # Rewrap the aligned slice so storage_offset() alone cannot detect it.
                return torch.from_dlpack(raw[gran:])
            raise RuntimeError("injected failure on EP rank 1")
        return nccl.torch.empty(size, dtype=torch.uint8, device=torch.cuda.current_device())

    group = dist.group.WORLD
    transport = CommTransport(group, num_sms=8, allocator=allocator)
    try:
        weight = api.ExpertSpec.from_gate_shape("bf16", (128, 128))

        def build():
            return api.Buffer(8, 128, 1, 2 * world, world, group=group, num_sms=8,
                              weight=weight, grad=None, _shared_transport=transport)

        if failure == "pool":
            buf = build()
            calls = 1
            inject = True
            before = set(transport._windows)
            with pytest.raises(RuntimeError, match="EP rank 1"):
                ExpertPool((2, 128, 128), torch.bfloat16, group, allocator=allocator)
            assert set(transport._windows) == before
        else:
            with pytest.raises((RuntimeError, ValueError), match="EP rank 1|allocator must return"):
                build()
            assert not transport._windows
            buf = build()
        try:
            pool = ExpertPool((2, 128, 128), torch.bfloat16, group, allocator=allocator)
            buf.prepare_expert_pools([pool])
            binding = buf._expert_pool_view(pool)
            binding.tensor.fill_(rank + 1)
            assert torch.all(pool.local == rank + 1)
            assert binding.window.is_valid
        finally:
            buf.destroy()
        assert not transport._windows
    finally:
        transport.destroy()


@pytest.mark.parametrize(
    ("quotas", "error", "match"),
    [
        ("1234", TypeError, "Sequence"),
        (123, TypeError, "Sequence"),
        ([8, 8, 8], ValueError, "length"),
        ([8, 8, 8, True], TypeError, "int"),
        ([8, 8, 8, 8.0], TypeError, "int"),
        ([-1, 11, 11, 11], ValueError, "non-negative"),
        ([7, 8, 8, 8], ValueError, r"sum\(token_quotas\)"),
        ([0, 12, 10, 10], ValueError, r"\(R - 1\) \* max\(token_quotas\) <= sum\(token_quotas\)"),
        ([0, 11, 11, 10], ValueError, r"\(R - 1\) \* max\(token_quotas\) <= sum\(token_quotas\)"),
        ([0, 0, 16, 16], ValueError, r"\(R - 1\) \* max\(token_quotas\) <= sum\(token_quotas\)"),
        ([8, 13, 8, 8], ValueError, r"\(R - 1\) \* max\(token_quotas\) <= sum\(token_quotas\)"),
        (torch.tensor([[8, 8], [8, 8]], dtype=torch.int32), ValueError, "1D"),
        (torch.tensor([8.0, 8.0, 8.0, 8.0]), TypeError, "integer dtype"),
        (torch.tensor([True, True, True, True]), TypeError, "integer dtype"),
    ],
)
def test_normalize_token_quotas_rejects_invalid_inputs(quotas, error, match):
    with pytest.raises(error, match=match):
        api._normalize_token_quotas(quotas, R=4, N=8)


def test_normalize_token_quotas_valid_forms():
    assert api._normalize_token_quotas(None, R=4, N=8) == ((8, 8, 8, 8), 8)
    assert api._normalize_token_quotas(None, R=4, N=8, max_token_quota=11) == ((8, 8, 8, 8), 11)
    assert api._normalize_token_quotas([2, 10, 10, 10], R=4, N=8) == ((2, 10, 10, 10), 10)
    # Uniform headroom across all ranks (e.g. 1.5x N): sum = 48 >= 3 * 12 = 36.
    assert api._normalize_token_quotas([12, 12, 12, 12], R=4, N=8) == ((12, 12, 12, 12), 12)
    # Single slow GPU + arbitrary uniform headroom on healthy ranks: sum = 48 == 3 * 16.
    assert api._normalize_token_quotas([0, 16, 16, 16], R=4, N=8) == ((0, 16, 16, 16), 16)
    assert api._normalize_token_quotas([4, 14, 14, 14], R=4, N=8) == ((4, 14, 14, 14), 14)
    # Asymmetric headroom at exact boundary: sum = 36 == 3 * 12.
    assert api._normalize_token_quotas([8, 12, 8, 8], R=4, N=8) == ((8, 12, 8, 8), 12)
    # Exact no-headroom boundary: (R - 1) * q_max == sum == R * N (3 * 12 == 4 * 9).
    assert api._normalize_token_quotas([0, 12, 12, 12], R=4, N=9) == ((0, 12, 12, 12), 12)
    # R == 1 and R == 2 naturally satisfy (R - 1) * q_max <= sum for any non-negative quotas.
    assert api._normalize_token_quotas([12], R=1, N=8) == ((12,), 12)
    assert api._normalize_token_quotas([0, 20], R=2, N=8) == ((0, 20), 20)
    t = torch.tensor([6, 10, 10, 10], dtype=torch.int64)
    assert api._normalize_token_quotas(t, R=4, N=8) == ((6, 10, 10, 10), 10)


@pytest.mark.parametrize("capacity, error", [(7, ValueError), (9, ValueError), (2**31, ValueError),
                                             (True, TypeError), (10.0, TypeError)])
def test_max_token_quota_rejects_invalid_capacity(capacity, error):
    with pytest.raises(error, match="max_token_quota"):
        api._normalize_token_quotas([2, 10, 10, 10], R=4, N=8, max_token_quota=capacity)


def test_dispatch_rejects_invalid_quota_inputs_before_launch(dist_env, monkeypatch):
    _, world = dist_env
    if world < 2:
        pytest.skip("strided quota needs multiple ranks")
    buf = api.Buffer(8, 128, 1, world, world, num_sms=4, token_padding=1, max_token_quota=12,
                     weight=api.ExpertSpec.from_gate_shape("bf16", (128, 128)), grad=None)
    try:
        assert buf.token_quotas == (8,) * world
        assert buf.max_token_quota == buf.hidden_nvsh_buffer_view.size(0) == 12
        assert world % buf.lsa_size == 0
        monkeypatch.setattr(buf, "_launch", Mock(side_effect=AssertionError("unexpected launch")))
        hidden = torch.zeros((8, 128), dtype=torch.bfloat16, device="cuda")
        q = torch.full((world,), 8, dtype=torch.int32, device="cuda")
        routes = torch.zeros((8, 1), dtype=torch.int32, device="cuda")
        counts = torch.zeros_like(q)
        counts[0] = 8
        for wrong in (q.cpu(), q.long(), q[:, None], q[:-1], q.repeat(2)[::2]):
            with pytest.raises(ValueError, match="token_quotas"):
                buf.dispatch(hidden, None, routes, counts, token_quotas=wrong, async_finish=True)
        with pytest.raises(TypeError, match="token_quotas"):
            buf.dispatch(hidden, None, routes, counts, token_quotas=[8] * world)
        plan, _ = api.allocate_planning_outputs(buf._require_ctx())
        with pytest.raises(ValueError, match="saved plan"):
            buf.dispatch(hidden, plan=plan, token_quotas=q)
        smaller, _ = api.allocate_planning_outputs(dict(buf._require_ctx(), NvS=8))
        with pytest.raises(ValueError, match="plan NvS"):
            buf.dispatch(hidden, plan=smaller)
    finally:
        buf.destroy()


def test_token_quotas_collective_mismatch_and_construction(dist_env):
    rank, world = dist_env
    if world < 2:
        pytest.skip("requires at least two EP ranks")
    S, H, K, E = 8, 128, 2, 2 * world
    N = S * K
    weight = api.ExpertSpec.from_gate_shape(torch.bfloat16, (128, H))

    # Over-bound quotas violating (R - 1) * max(token_quotas) <= sum(token_quotas) must fail cleanly.
    if world >= 3:
        over_bound = [0, 0] + [world * N] * (world - 2)
        with pytest.raises(ValueError, match=r"\(R - 1\) \* max\(token_quotas\) <= sum\(token_quotas\)"):
            api.Buffer(
                S, H, K, E, world, num_sms=4, token_padding=8,
                token_quotas=over_bound,
                weight=weight, grad=None, explicitly_destroy=True,
            )

    # Both inputs must be locally valid and distinct even when world - 1 > N.
    mismatched = [N + 1] * world if rank == 0 else [N] * world
    with pytest.raises(ValueError, match="agree on token_quotas"):
        api.Buffer(
            S, H, K, E, world, num_sms=4, token_padding=8,
            token_quotas=mismatched,
            weight=weight, grad=None, explicitly_destroy=True,
        )

    with pytest.raises(ValueError, match="max_token_quota"):
        api.Buffer(S, H, K, E, world, num_sms=4, max_token_quota=N + rank, weight=weight, grad=None)

    custom = [N - 1] + [N + 1] * (world - 1)
    buf = api.Buffer(
        S, H, K, E, world, num_sms=4, token_padding=8,
        token_quotas=custom, weight=weight, grad=None, explicitly_destroy=True,
    )
    try:
        assert buf.token_quotas == tuple(custom)
        assert buf.max_token_quota == max(custom)
    finally:
        buf.destroy()

    default_buf = api.Buffer(
        S, H, K, E, world, num_sms=4, token_padding=8,
        weight=weight, grad=None, explicitly_destroy=True,
    )
    try:
        assert default_buf.token_quotas == (N,) * world
        assert default_buf.max_token_quota == N
    finally:
        default_buf.destroy()
