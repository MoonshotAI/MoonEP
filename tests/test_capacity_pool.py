"""Run with torchrun --standalone --nproc-per-node=2 -m pytest -q tests/test_capacity_pool.py."""

from types import SimpleNamespace

import pytest
import torch

from moonep import Buffer, ExpertSpec, api
from tests.kernel_test_utils import graph_checks_all_ranks


def _pool(capacities, *, dtype=torch.bfloat16, grad=None):
    return Buffer.create_capacity_pool(
        capacities=capacities, H=128, K=2, E=8, num_ep_ranks=2, num_sms=4, token_padding=16,
        weight=ExpertSpec.from_gate_shape(dtype, (128, 128)), grad=grad,
    )


@pytest.fixture
def host_group(monkeypatch):
    stream = object()

    def agree(gathered, config, group=None):
        gathered[:] = [config, config]

    monkeypatch.setattr(api, "_require_nccl_group", lambda group: group)
    monkeypatch.setattr(api.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(api.torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(api.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(api.dist, "all_gather_object", agree)
    return stream


@pytest.mark.parametrize("tiers", [(), (0,), (-1, 4), (True, 4), (2.5, 4), b"16"])
def test_invalid_capacity_tiers(host_group, tiers):
    with pytest.raises(ValueError, match="capacities"):
        _pool(tiers)


@pytest.mark.parametrize(("dtype", "grad"), [(torch.bfloat16, ExpertSpec("fp32")), (torch.float8_e4m3fn, None)])
def test_capacity_pool_requires_bf16_inference(host_group, dtype, grad):
    with pytest.raises(ValueError, match="inference"):
        _pool((16, 32), dtype=dtype, grad=grad)


def test_inconsistent_capacity_tiers(host_group, monkeypatch):
    def mismatch(gathered, config, group=None):
        gathered[:] = [config, ("different tiers",)]

    monkeypatch.setattr(api.dist, "all_gather_object", mismatch)
    with pytest.raises(ValueError, match="agree"):
        _pool((16, 32))


def test_capacity_pool_rollback(host_group, monkeypatch):
    destroyed = []

    def init(buf, size, *args, **kwargs):
        if size == 16:
            raise RuntimeError("injected allocation failure")
        buf.size = size
        buf._transport = object()
        buf._destroyed = False

    def destroy(buf):
        destroyed.append(buf.size)
        buf._destroyed = True

    monkeypatch.setattr(Buffer, "__init__", init)
    monkeypatch.setattr(Buffer, "destroy", destroy)
    with pytest.raises(RuntimeError, match="injected allocation failure"):
        _pool((16, 32, 64))
    assert destroyed == [32, 64]


def test_capacity_pool_dispatch_guards(host_group, monkeypatch):
    # No collective or kernel should be reached with an unsafe usage mode.
    buf = object.__new__(Buffer)
    buf._capacity_stream = host_group
    buf._ctx = {"N": 32, "K": 2, "NvS": 160}
    buf._destroyed = False
    try:
        for flag in ("async_finish", "zero_copy", "router_weights_zero_copy"):
            with pytest.raises(ValueError, match="synchronous copy-out"):
                buf.dispatch(None, **{flag: True})
        with pytest.raises(ValueError, match="default quotas"):
            buf.dispatch(None, token_quotas=torch.tensor([32, 32]))
        # 16 and 17 tokens round to the same padded capacity.
        with pytest.raises(ValueError, match="capacity tier"):
            buf.dispatch(None, plan=SimpleNamespace(N=34, K=2, NvS=160))
        with monkeypatch.context() as capture:
            capture.setattr(api.torch.cuda, "is_current_stream_capturing", lambda: True)
            with pytest.raises(RuntimeError, match="eager execution"):
                buf.dispatch(None)
        monkeypatch.setattr(api.torch.cuda, "current_stream", lambda: object())
        with pytest.raises(RuntimeError, match="creating CUDA stream"):
            buf.dispatch(None)
    finally:
        buf._destroyed = True


def test_capacity_pool_round_trip(dist_env, rdma_comm):
    rank, ranks = dist_env
    if ranks != 2 or rdma_comm.n_lsa_teams != 1:
        pytest.skip("requires two ranks in one NVLink domain")
    pool = _pool((64, 16, 32, 16))
    try:
        with graph_checks_all_ranks(rank, ranks, "capacity views"):
            assert set(pool) == {16, 32, 64}
            assert len({buf.hidden_nvsh_buffer_view.data_ptr() for buf in pool.values()}) == 1
            assert len({buf.router_weight_buffer_view.data_ptr() for buf in pool.values()}) == 3
            for size, buf in pool.items():
                # Four local and four replica slots can each add up to 15 alignment rows.
                rows = (size * 2 + 8 * 15 + 15) // 16 * 16
                assert buf.hidden_nvsh_buffer_view.shape == (rows, 128)
                assert buf.router_weight_buffer_view.shape == (rows,)
            with pytest.raises(RuntimeError, match="owner"):
                pool[64].destroy()

        # Send both choices to the peer. Change payloads on every step to expose stale data.
        results = []
        for step, size in enumerate((16, 64, 32, 16)):
            buf = pool[size]
            x = torch.arange(size * 128, device="cuda").reshape(size, 128)
            x = (x % 7 + rank * 8 + step * 16).to(torch.bfloat16)
            ids = torch.tensor([0, 1], device="cuda", dtype=torch.int32).repeat(size, 1)
            ids += (1 - rank) * 4
            weights = torch.tensor([0.25, 0.75], device="cuda").repeat(size, 1)
            counts = torch.zeros(8, device="cuda", dtype=torch.int32)
            start = (1 - rank) * 4
            counts[start:start + 2] = size
            rows, routes, _, plan = buf.dispatch(x, weights, ids, counts)
            weighted = (rows * routes[:, None]).to(torch.bfloat16)
            output, gathered, _ = buf.combine(plan, weighted, routes)
            results.append((x, weights, output, gathered))

        with graph_checks_all_ranks(rank, ranks, "capacity round trips"):
            for x, weights, output, gathered in results:
                torch.testing.assert_close(output, x, rtol=0, atol=0)
                torch.testing.assert_close(gathered, weights, rtol=0, atol=0)
    finally:
        for size in sorted(pool):
            pool[size].destroy()
    for buf in pool.values():
        assert buf.destroyed
        buf.destroy()
