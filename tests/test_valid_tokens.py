"""Run with torchrun --standalone --nproc-per-node=2 -m pytest -q tests/test_valid_tokens.py."""

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, ExpertSpec
from moonep.planning import allocate_planning_outputs
from tests.kernel_test_utils import graph_checks_all_ranks


@pytest.fixture
def cpu_buffer(monkeypatch):
    # Exercise the real dispatch validation without allocating a communicator.
    buf = object.__new__(Buffer)
    ctx = {
        "S": 4, "K": 2, "R": 2, "E": 4, "N": 8, "NvS": 8, "num_experts": 4,
        "rank": 0, "meta_buf": torch.empty(0), "rdma": None, "token_quotas": (8, 8),
    }
    monkeypatch.setattr(buf, "_require_ctx", lambda: ctx)
    return buf


@pytest.mark.parametrize("length,error", [(-1, ValueError), (5, ValueError), (True, TypeError), (1.0, TypeError)])
def test_invalid_source_length(cpu_buffer, length, error):
    ids = torch.zeros(4, 2, dtype=torch.int32)
    counts = torch.zeros(4, dtype=torch.int32)
    with pytest.raises(error, match="num_valid_tokens"):
        cpu_buffer.dispatch(None, topk_experts_sk=ids, tokens_per_expert=counts, num_valid_tokens=length)


@pytest.mark.parametrize("length", [None, 0, 3, 4])
def test_valid_tokens_plan_clone(cpu_buffer, length):
    ctx = cpu_buffer._require_ctx()
    plan, _ = allocate_planning_outputs(ctx, num_valid_tokens=length)
    saved = plan.clone()
    assert saved.num_valid_tokens == length
    assert saved.dst.numel() == saved.N == ctx["S"] * ctx["K"]
    assert saved.dst.data_ptr() != plan.dst.data_ptr()
    saved._check_expert_layout(ctx)
    if length is not None:
        with pytest.raises(ValueError, match="matching S and K"):
            saved._check_expert_layout(dict(ctx, S=8, K=1))


def test_valid_tokens_reject_unsupported_modes(cpu_buffer):
    ctx = cpu_buffer._require_ctx()
    assert cpu_buffer.supports_valid_tokens
    plan, _ = allocate_planning_outputs(ctx, num_valid_tokens=0)
    with pytest.raises(ValueError, match="saved plan"):
        cpu_buffer.dispatch(None, plan=plan, num_valid_tokens=0)
    with pytest.raises(ValueError, match="BF16"):
        cpu_buffer.dispatch((None, None), num_valid_tokens=1)
    with pytest.raises(ValueError, match="BF16"):
        cpu_buffer.dispatch((None, None), plan=plan)
    with pytest.raises(ValueError, match="quotas"):
        cpu_buffer.dispatch(None, num_valid_tokens=1, token_quotas=torch.tensor([8, 8], dtype=torch.int32))
    ctx["token_quotas"] = (7, 9)
    assert not cpu_buffer.supports_valid_tokens
    with pytest.raises(ValueError, match="quotas"):
        cpu_buffer.dispatch(None, num_valid_tokens=1)
    with pytest.raises(ValueError, match="quotas"):
        cpu_buffer.dispatch(None, plan=plan)
    ctx.update(token_quotas=(8, 8), rdma=object())
    assert not cpu_buffer.supports_valid_tokens
    with pytest.raises(ValueError, match="NVLink"):
        cpu_buffer.dispatch(None, num_valid_tokens=0)
    with pytest.raises(ValueError, match="NVLink"):
        cpu_buffer.dispatch(None, plan=plan)


@pytest.mark.parametrize(("K", "token_padding"), [(2, 1), (2, 16), (3, 16)])
def test_valid_tokens_round_trip(dist_env, K, token_padding):
    rank, ranks = dist_env
    if ranks < 2:
        pytest.skip("requires at least two EP ranks")
    S, H, epn = 64, 128, 4
    E = ranks * epn
    buf = Buffer(
        S, H, K, E, ranks, num_sms=4, token_padding=token_padding,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (H, H)),
        grad=None, explicitly_destroy=True,
    )
    try:
        if buf.rdma_enabled:
            pytest.skip("requires a single NVLink domain")
        # Reuse the same storage through shrinking, empty and full steps.
        # All active experts belong to rank zero, even when it has no input.
        idle_source = [0] + [S] * (ranks - 1)
        steps = ([S] * ranks, [3] + [17] * (ranks - 1), [0] + [1] * (ranks - 1),
                 idle_source, [0] * ranks, None)
        for lengths in steps:
            T = S if lengths is None else lengths[rank]
            x = torch.full((S, H), float("nan"), dtype=torch.bfloat16, device="cuda")
            rng = torch.Generator(device="cuda").manual_seed(123 + rank)
            x[:T] = torch.randint(1, 6, (T, H), device="cuda", generator=rng)
            weights = torch.full((S, K), float("nan"), dtype=torch.float32, device="cuda")
            weights[:T] = torch.randint(1, 5, (T, K), device="cuda", generator=rng) * 0.25
            ids = torch.full((S, K), -1, dtype=torch.int32, device="cuda")
            ids[:T] = (torch.arange(T, device="cuda")[:, None] + torch.arange(K, device="cuda") + rank) % epn
            counts = torch.bincount(ids[:T].flatten(), minlength=E).int()
            kwargs = {} if lengths is None else {"num_valid_tokens": T}
            rows, routes, ends, plan = buf.dispatch(x, weights, ids, counts, **kwargs)

            # Check every expert across the EP group, excluding alignment rows.
            local = torch.arange(rank * epn, (rank + 1) * epn, device="cuda")
            experts = torch.cat((local, plan.experts_to_copy[rank].long()))
            sizes = torch.diff(ends, prepend=ends.new_zeros(1))
            valid = sizes - plan.zero_fill_ranges[:, 1]
            received = torch.zeros_like(counts)
            received.scatter_add_(0, experts.clamp_min(0), valid)
            global_counts = counts.clone()
            dist.all_reduce(global_counts)
            dist.all_reduce(received)
            total = S * K * ranks if lengths is None else sum(lengths) * K
            with graph_checks_all_ranks(rank, ranks, f"dispatch {lengths}"):
                assert torch.equal(received, global_counts)
                assert valid.sum() <= (total + ranks - 1) // ranks
                assert (valid >= 0).all() and (valid[experts < 0] == 0).all()
                assert torch.equal(sizes, (valid + token_padding - 1) // token_padding * token_padding)
                used = int(ends[-1])
                assert torch.isfinite(rows[:used]).all() and torch.isfinite(routes[:used]).all()
                if lengths == idle_source and rank == 0:
                    assert valid.sum() > 0

            if lengths == idle_source:
                # Reuse must recover T (even zero) from the saved plan.
                plan = plan.clone()
                new_x = x * 2
                new_rows, new_routes, new_ends, _ = buf.dispatch(new_x, weights, plan=plan)
                with graph_checks_all_ranks(rank, ranks, "valid plan reuse"):
                    assert new_ends is None
                    torch.testing.assert_close(new_rows[:used], rows[:used] * 2, rtol=0, atol=0)
                    torch.testing.assert_close(new_routes[:used], routes[:used], rtol=0, atol=0)
                x, rows, routes = new_x, new_rows, new_routes

            # A different multiplier per expert checks slot order, payloads
            # and per-route weights against a token-major reference.
            factors = torch.repeat_interleave(experts + 1, sizes)
            result = torch.full_like(rows, float("nan"))
            result[:used] = rows[:used] * (factors * routes[:used])[:, None]
            combined, returned_weights, _ = buf.combine(plan, result, routes)
            expected = torch.zeros_like(x)
            expected[:T] = x[:T] * ((ids[:T] + 1) * weights[:T]).sum(1, keepdim=True)
            expected_weights = torch.zeros_like(weights)
            expected_weights[:T] = weights[:T]
            with graph_checks_all_ranks(rank, ranks, f"combine {lengths}"):
                torch.testing.assert_close(combined, expected, rtol=0, atol=0)
                torch.testing.assert_close(returned_weights, expected_weights, rtol=0, atol=0)
    finally:
        buf.destroy()
