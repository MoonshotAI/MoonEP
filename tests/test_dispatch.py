"""Dispatch kernel correctness tests.

Run with:
    torchrun --nproc_per_node=8 -m pytest -s tests/test_dispatch.py
"""

from dataclasses import replace

import pytest
import torch

from tests.kernel_test_utils import (
    KernelCase,
    assert_all_ranks,
    assert_dedup_plan_semantic_equal_all_ranks,
    case_params,
    clone_dedup_plan_fields,
    dedup_plan_fields_equal,
    dedup_plan_invariant_errors,
    gather_tensor,
    init_case,
    make_topk,
)
from tests.rdma_planning_reference import launch_planning as launch_planning_reference


DISPATCH_CASES = [
    KernelCase("balanced", S=256, K=8, epn=16, H=128, num_sms=32),
    KernelCase(
        "tiny_k1_no_padding",
        S=1,
        K=1,
        epn=1,
        H=8,
        num_sms=4,
        token_padding=1,
    ),
    KernelCase(
        "all_local",
        S=64,
        K=4,
        epn=8,
        H=64,
        num_sms=8,
        token_padding=16,
        routing="all_local",
    ),
    KernelCase(
        "all_remote",
        S=64,
        K=4,
        epn=8,
        H=64,
        num_sms=8,
        token_padding=16,
        routing="all_remote",
        min_R=2,
    ),
    KernelCase(
        "duplicate_topk",
        S=32,
        K=4,
        epn=4,
        H=64,
        num_sms=8,
        token_padding=8,
        routing="duplicate_topk",
        min_R=2,
    ),
    KernelCase(
        "duplicate_topk_k32",
        S=8,
        K=32,
        epn=4,
        H=64,
        num_sms=8,
        token_padding=8,
        routing="duplicate_topk",
        min_R=2,
    ),
    KernelCase(
        "single_expert_split",
        S=9,
        K=2,
        epn=4,
        H=64,
        num_sms=8,
        token_padding=8,
        routing="single_expert",
        min_R=2,
    ),
]

ZERO_FILL_CASES = [
    KernelCase(
        "local_padding",
        S=17,
        K=3,
        epn=8,
        H=64,
        num_sms=8,
        token_padding=16,
        routing="all_local",
    ),
    KernelCase(
        "remote_padding",
        S=17,
        K=3,
        epn=8,
        H=64,
        num_sms=8,
        token_padding=16,
        routing="all_remote",
        min_R=2,
    ),
]

LARGE_DISPATCH_CASES = [
    KernelCase(
        "large_hidden_stride_spotcheck",
        S=8192,
        K=16,
        epn=14,
        H=7168,
        num_sms=32,
    )
]


def _traceable_hidden(rank, S, H):
    hidden = torch.zeros(S, H, dtype=torch.bfloat16, device="cuda")
    hidden_i16 = hidden.view(torch.int16)
    s_idx = torch.arange(S, dtype=torch.int32, device="cuda")
    hidden_i16[:, 0] = s_idx.to(torch.int16)
    if H > 1:
        hidden_i16[:, 1] = torch.full((S,), rank, dtype=torch.int16, device="cuda")
    return hidden


def _traceable_weights(rank, S, K):
    weights_i32 = (
        torch.arange(S * K, dtype=torch.int32, device="cuda")
        .reshape(S, K)
        .add_(rank * S * K)
    )
    return weights_i32.view(torch.float32)


def _plan_and_dispatch(
    ctx,
    case,
    rank,
    R,
    hidden,
    weights,
    *,
    hidden_user=None,
    weights_user=None,
):
    from moonep.dispatch import launch_dispatch
    from moonep.dispatch_epilogue import launch_dispatch_epilogue
    from moonep.planning import allocate_planning_outputs, launch_planning

    topk, tpe = make_topk(case, rank, R)
    plan, _cu = allocate_planning_outputs(ctx)
    launch_planning(ctx, topk.reshape(-1).contiguous(), tpe, _cu, plan)
    ref_plan, ref_cu = allocate_planning_outputs(ctx)
    launch_planning_reference(ctx, topk.reshape(-1).contiguous(), tpe, ref_cu, ref_plan)
    launch_dispatch(ctx, hidden, weights, plan, build_plan=True)
    assert_dedup_plan_semantic_equal_all_ranks(
        "dispatch dedup plan", plan, ref_plan, rank, R
    )
    dedup_errors = dedup_plan_invariant_errors(case, ctx, plan)
    assert_all_ranks(
        not dedup_errors,
        rank,
        R,
        f"{case.name} dispatch dedup plan invariants",
        "; ".join(dedup_errors[:5]),
    )
    # In-place duplicate expansion on the NVL shard, then the master-style
    # zero_copy=False boundary copies into user tensors.
    launch_dispatch_epilogue(ctx, plan)
    if hidden_user is None:
        hidden_user = torch.empty_like(ctx["hidden_buf_local"])
    hidden_user.copy_(ctx["hidden_buf_local"])
    if weights is not None:
        if weights_user is None:
            weights_user = torch.empty(
                (int(ctx["NvS"]),),
                dtype=torch.float32,
                device=hidden_user.device,
            )
        weights_user.copy_(ctx["weights_buf_local"].view(torch.float32))
    else:
        weights_user = None
    return plan.dst, plan, hidden_user, weights_user


def _verify_dispatch_by_dst(ctx, case, rank, R, dst, hidden_user,
                            check_weights=True, weights_user=None,
                            max_checks=None, copy_to_cpu=True):
    nvs_stride = int(ctx["NvS"])
    all_dst = gather_tensor(dst.reshape(case.S, case.K).contiguous(), R).cpu()

    if copy_to_cpu:
        hidden_i16 = hidden_user.view(torch.int16).cpu()
        weights_i32 = weights_user.view(torch.int32).cpu() if weights_user is not None else None
    else:
        hidden_i16 = hidden_user.view(torch.int16)
        weights_i32 = weights_user.view(torch.int32) if weights_user is not None else None

    errors = []
    checked = 0
    for src_r in range(R):
        for s in range(case.S):
            for k in range(case.K):
                dst_val = int(all_dst[src_r, s, k].item())
                raw_dst = -dst_val - 1 if dst_val < 0 else dst_val
                dest_rank = raw_dst // nvs_stride
                local_off = raw_dst % nvs_stride
                if dest_rank != rank:
                    continue

                expected_s = s & 0xFFFF
                if expected_s >= 0x8000:
                    expected_s -= 0x10000
                actual_s = int(hidden_i16[local_off, 0].item())
                actual_r = int(hidden_i16[local_off, 1].item()) if case.H > 1 else src_r
                if actual_s != expected_s or actual_r != src_r:
                    errors.append(
                        f"hidden src=({src_r},{s},{k}) loff={local_off}: "
                        f"expected s/r={expected_s}/{src_r}, got {actual_s}/{actual_r}"
                    )

                if check_weights:
                    if weights_i32 is None:
                        errors.append("weights_user missing while check_weights=True")
                        continue
                    expected_w = src_r * case.S * case.K + s * case.K + k
                    actual_w = int(weights_i32[local_off].item())
                    if actual_w != expected_w:
                        errors.append(
                            f"weight src=({src_r},{s},{k}) loff={local_off}: "
                            f"expected {expected_w}, got {actual_w}"
                        )

                checked += 1
                if max_checks is not None and checked >= max_checks:
                    return errors, checked
    return errors, checked


def _zero_row_errors(zero_fill_ranges, hidden_user, weights_user=None):
    """Every row covered by plan.zero_fill_ranges must be zero (hidden and,
    when given, the matching weight slot). The [last_padded_end, NvS) tail is
    deliberately NOT covered (master behavior: undefined, read via
    cu_seqlens)."""
    hidden_cpu = hidden_user.cpu()
    weights_cpu = weights_user.cpu() if weights_user is not None else None
    ranges = zero_fill_ranges.cpu()

    errors = []
    rows = 0
    for g in range(ranges.shape[0]):
        pad_start = int(ranges[g, 0].item())
        n_pad = int(ranges[g, 1].item())
        for j in range(n_pad):
            local_off = pad_start + j
            rows += 1
            if not torch.all(hidden_cpu[local_off] == 0):
                errors.append(f"hidden padding loff={local_off} is nonzero")
            if weights_cpu is not None and float(weights_cpu[local_off].item()) != 0.0:
                value = int(weights_cpu.view(torch.int32)[local_off].item()) & 0xFFFFFFFF
                errors.append(
                    f"weight padding loff={local_off} is 0x{value:08x}"
                )
    return errors, rows


@pytest.mark.parametrize("case", case_params(DISPATCH_CASES))
def test_dispatch_scatters_hidden_and_weights_by_dst(dist_env, case):
    rank, R = dist_env
    ctx = init_case(case, R)
    hidden = _traceable_hidden(rank, case.S, case.H)
    weights = _traceable_weights(rank, case.S, case.K)

    dst, _plan, hidden_user, weights_user = _plan_and_dispatch(
        ctx, case, rank, R, hidden, weights
    )
    torch.cuda.synchronize()

    errors, checked = _verify_dispatch_by_dst(
        ctx, case, rank, R, dst, hidden_user=hidden_user, weights_user=weights_user
    )
    assert_all_ranks(
        checked > 0 and not errors,
        rank,
        R,
        f"{case.name} dispatch scatter",
        "; ".join(errors[:5]) or f"checked={checked}",
    )


def test_dispatch_tiled_128bit_duplicate_rows(dist_env, monkeypatch):
    # Exercise the two-load tile even on devices that support wider accesses.
    monkeypatch.setattr("moonep.dispatch_epilogue.use_256b_access", lambda *_: False)
    rank, R = dist_env
    case = KernelCase("tiled_duplicates", S=16, K=4, epn=4, H=2048, num_sms=4,
                      token_padding=1, routing="all_local")
    ctx = init_case(case, R)
    buffer = ctx["_buffer"]
    topk, counts = make_topk(case, rank, R)
    for zero_copy in (True, False):
        hidden = torch.randn(case.S, case.H, dtype=torch.bfloat16, device="cuda")
        out, _, _, plan = buffer.dispatch(hidden, None, topk, counts, zero_copy=zero_copy)
        # Every token stays on this rank and fans out to all four experts.
        offsets = torch.where(plan.dst < 0, -plan.dst - 1, plan.dst) - rank * ctx["NvS"]
        expected = hidden.repeat_interleave(case.K, dim=0)
        ok = plan.dup_counts[0].item() == case.S and torch.equal(out[offsets], expected)
        assert_all_ranks(ok, rank, R, f"tiled duplicate rows (zero_copy={zero_copy})")


@pytest.mark.parametrize("case", case_params(ZERO_FILL_CASES))
def test_dispatch_dedup_plan_clears_padding_with_weights(dist_env, case):
    rank, R = dist_env
    ctx = init_case(case, R)
    hidden = torch.randn(case.S, case.H, dtype=torch.bfloat16, device="cuda")
    weights = torch.rand(case.S, case.K, dtype=torch.float32, device="cuda")

    ctx["hidden_buf_local"].fill_(7)
    ctx["weights_buf_local"].fill_(0x55555555)
    hidden_user = torch.empty(
        (int(ctx["NvS"]), case.H),
        dtype=torch.bfloat16,
        device="cuda",
    )
    hidden_user.fill_(7)
    weights_user = torch.empty(
        (int(ctx["NvS"]),),
        dtype=torch.float32,
        device="cuda",
    )
    weights_user.view(torch.int32).fill_(0x55555555)
    torch.cuda.synchronize()

    _dst, plan, hidden_user, weights_user = _plan_and_dispatch(
        ctx,
        case,
        rank,
        R,
        hidden,
        weights,
        hidden_user=hidden_user,
        weights_user=weights_user,
    )
    torch.cuda.synchronize()

    errors, rows = _zero_row_errors(plan.zero_fill_ranges, hidden_user, weights_user)
    assert_all_ranks(
        rows > 0 and not errors,
        rank,
        R,
        f"{case.name} dispatch padding zero-fill",
        "; ".join(errors[:5]) or f"padding_rows={rows}",
    )


def test_dispatch_saved_plan_hidden_only_reuses_dst_and_skips_weights(dist_env):
    from moonep.dispatch import launch_dispatch
    from moonep.dispatch_epilogue import launch_dispatch_epilogue
    from moonep.planning import allocate_planning_outputs, launch_planning

    rank, R = dist_env
    case = KernelCase(
        "saved_plan",
        S=17,
        K=3,
        epn=8,
        H=64,
        num_sms=8,
        token_padding=16,
        routing="all_remote",
        min_R=2,
    )
    ctx = init_case(case, R)

    hidden_a = _traceable_hidden(rank, case.S, case.H)
    weights_a = _traceable_weights(rank, case.S, case.K)
    topk_a, tpe_a = make_topk(case, rank, R)
    plan_a, _cu = allocate_planning_outputs(ctx)
    launch_planning(ctx, topk_a.reshape(-1).contiguous(), tpe_a, _cu, plan_a)
    dst_a = plan_a.dst
    launch_dispatch(ctx, hidden_a, weights_a, plan_a, build_plan=True)
    launch_dispatch_epilogue(ctx, plan_a)
    torch.cuda.synchronize()
    dedup_a_snapshot = clone_dedup_plan_fields(plan_a)

    case_b = replace(case, routing="all_local")
    hidden_b = torch.randn(case.S, case.H, dtype=torch.bfloat16, device="cuda")
    weights_b = torch.rand(case.S, case.K, dtype=torch.float32, device="cuda")
    topk_b, tpe_b = make_topk(case_b, rank, R)
    plan_b, _cu = allocate_planning_outputs(ctx)
    launch_planning(ctx, topk_b.reshape(-1).contiguous(), tpe_b, _cu, plan_b)
    launch_dispatch(ctx, hidden_b, weights_b, plan_b, build_plan=True)
    launch_dispatch_epilogue(ctx, plan_b)
    torch.cuda.synchronize()
    weights_after_b = ctx["weights_buf_local"].clone()

    launch_dispatch(ctx, hidden_a, None, plan_a, build_plan=False)
    launch_dispatch_epilogue(ctx, plan_a)
    hidden_user = torch.empty_like(ctx["hidden_buf_local"])
    hidden_user.copy_(ctx["hidden_buf_local"])
    torch.cuda.synchronize()

    scatter_errors, checked = _verify_dispatch_by_dst(
        ctx, case, rank, R, dst_a, check_weights=False, hidden_user=hidden_user
    )
    padding_errors, padding_rows = _zero_row_errors(plan_a.zero_fill_ranges, hidden_user)
    weights_unchanged = torch.equal(ctx["weights_buf_local"], weights_after_b)
    dedup_unchanged = dedup_plan_fields_equal(plan_a, dedup_a_snapshot)
    errors = scatter_errors + padding_errors
    if not weights_unchanged:
        errors.append("weights_buf_local changed during hidden-only dispatch")
    if not dedup_unchanged:
        errors.append("saved plan dedup structures changed during reuse dispatch")

    assert_all_ranks(
        checked > 0 and padding_rows > 0 and not errors,
        rank,
        R,
        "saved-plan hidden-only dispatch",
        "; ".join(errors[:5]) or f"checked={checked}, padding_rows={padding_rows}",
    )


def test_nvlink_dispatch_wide_row_padding_and_reuse(dist_env):
    rank, R = dist_env
    if torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin < 194_048:
        pytest.skip("wide dispatch needs two full payload slots and a half-row zero tile")
    # At 14 ranks the token queue pushes H=38528 over the shared memory budget.
    # The smaller peer table on four ranks fits that row. H=38552 forces
    # the same fallback there and gives the two zero stores different sizes.
    case = KernelCase("wide_row", S=128, K=1, epn=1, H=38528 if R == 14 else 38552,
                      num_sms=16, token_padding=7, routing="all_remote", min_R=2)
    ctx = init_case(case, R)
    buf = ctx["_buffer"]
    topk, counts = make_topk(case, rank, R)
    src = (rank - 1) % R
    tokens = torch.arange(case.S, device="cuda", dtype=torch.int32)
    plan = None
    for sign in (1, -1):
        ctx["hidden_buf_local"].fill_(7)
        ctx["weights_buf_local"].fill_(0x55555555)
        hidden = ((tokens + 1) * sign).bfloat16()[:, None].expand(-1, case.H).contiguous()
        weights = ((tokens + rank * case.S) * sign).float()[:, None]
        if plan is None:
            values, slots, _, plan = buf.dispatch(hidden, weights, topk, counts)
        else:
            values, slots, _, _ = buf.dispatch(hidden, weights, plan=plan)

        offsets = gather_tensor(plan.dst, R)[src] - rank * ctx["NvS"]
        assert_all_ranks(torch.equal(offsets.sort().values, tokens), rank, R, "wide dispatch destinations")
        expected_weights = ((tokens + src * case.S) * sign).float()
        ok = torch.equal(values[offsets], hidden) and torch.equal(slots[offsets], expected_weights)
        assert_all_ranks(ok, rank, R, "wide dispatch payload and weights")
        errors, rows = _zero_row_errors(plan.zero_fill_ranges, values, slots)
        assert_all_ranks(rows == 5 and not errors, rank, R, "wide dispatch padding", "; ".join(errors[:5]))


@pytest.mark.parametrize("case", case_params(LARGE_DISPATCH_CASES))
def test_dispatch_large_hidden_stride_spotcheck(dist_env, case):
    rank, R = dist_env
    ctx = init_case(case, R)
    hidden = _traceable_hidden(rank, case.S, case.H)
    weights = _traceable_weights(rank, case.S, case.K)

    dst, _plan, hidden_user, weights_user = _plan_and_dispatch(
        ctx, case, rank, R, hidden, weights
    )
    torch.cuda.synchronize()

    errors, checked = _verify_dispatch_by_dst(
        ctx, case, rank, R, dst, hidden_user=hidden_user,
        weights_user=weights_user, max_checks=256, copy_to_cpu=False
    )
    assert_all_ranks(
        checked > 0 and not errors,
        rank,
        R,
        f"{case.name} dispatch large-stride spotcheck",
        "; ".join(errors[:5]) or f"checked={checked}",
    )


def test_dispatch_rejects_bad_inputs(dist_env):
    from moonep.dispatch import launch_dispatch
    from moonep.dispatch_epilogue import launch_dispatch_epilogue
    from moonep.planning import allocate_planning_outputs, launch_planning

    rank, R = dist_env
    case = KernelCase("bad_inputs", S=4, K=2, epn=2, H=8, num_sms=4, token_padding=1)
    ctx = init_case(case, R)
    topk, tpe = make_topk(case, rank, R)
    hidden = _traceable_hidden(rank, case.S, case.H)
    weights = torch.rand(case.S, case.K, dtype=torch.float32, device="cuda")
    plan, _cu = allocate_planning_outputs(ctx)
    launch_planning(ctx, topk.reshape(-1).contiguous(), tpe, _cu, plan)

    with pytest.raises(ValueError, match="hidden_sh"):
        launch_dispatch(ctx, hidden.float(), weights, plan, build_plan=True)
    with pytest.raises(ValueError, match="hidden_sh"):
        launch_dispatch(
            ctx,
            hidden[: case.S // 2].contiguous(),
            weights,
            plan,
            build_plan=True,
        )
    with pytest.raises(ValueError, match="hidden_sh"):
        launch_dispatch(
            ctx, hidden.t().contiguous().t(), weights, plan, build_plan=True,
        )
    with pytest.raises(ValueError, match="weights"):
        launch_dispatch(ctx, hidden, weights.double(), plan, build_plan=True)
    with pytest.raises(ValueError, match="weights"):
        launch_dispatch(
            ctx,
            hidden,
            weights[:, : case.K - 1].contiguous(),
            plan,
            build_plan=True,
        )
    bad_plan = plan.clone()
    object.__setattr__(bad_plan, "dst", plan.dst.long())
    with pytest.raises(AssertionError, match="dst"):
        launch_dispatch(ctx, hidden, weights, bad_plan, build_plan=True)
    # CuTe's FFI accepts equal-width integers of either signedness; the launcher
    # still enforces the plan's signed int32 contract for encoded destinations.
    object.__setattr__(bad_plan, "dst", plan.dst.to(torch.uint32))
    with pytest.raises(AssertionError, match="dst"):
        launch_dispatch(ctx, hidden, weights, bad_plan, build_plan=True)
    bad_epilogue_plan = plan.clone()
    object.__setattr__(
        bad_epilogue_plan,
        "dup_loffs",
        plan.dup_loffs.flatten()[:-1].contiguous(),
    )
    with pytest.raises(ValueError, match="dup_loffs"):
        launch_dispatch_epilogue(ctx, bad_epilogue_plan)


def test_nvlink_fresh_planning_graph_replay(dist_env):
    """Fresh NVLink planning and both builders remain capturable and reusable."""
    rank, world = dist_env
    case = KernelCase('fresh_graph', S=17, K=3, epn=4, H=128, num_sms=4,
                      token_padding=8, routing='all_remote', min_R=2)
    ctx = init_case(case, world)
    buffer = ctx['_buffer']
    topk, counts = make_topk(case, rank, world)
    hidden = torch.zeros((case.S, case.H), dtype=torch.bfloat16, device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        buffer.dispatch(hidden, topk_experts_sk=topk, tokens_per_expert=counts)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output, _, _, plan = buffer.dispatch(
            hidden, topk_experts_sk=topk, tokens_per_expert=counts)
    for epoch in range(3):
        new_topk, new_counts = make_topk(
            replace(case, routing='all_local' if epoch == 1 else 'all_remote'), rank, world)
        topk.copy_(new_topk)
        counts.copy_(new_counts)
        hidden.fill_(rank * 4 + epoch + 1)
        graph.replay()
        assert plan.rail is not None and plan.rdma is None
        from moonep.planning import allocate_planning_outputs
        ref_plan, ref_cu = allocate_planning_outputs(ctx)
        launch_planning_reference(ctx, topk.reshape(-1).contiguous(), counts, ref_cu, ref_plan)
        assert_all_ranks(torch.equal(plan.dst, ref_plan.dst), rank, world,
                         'captured fresh NVLink routes')
        gathered = gather_tensor(output, world)
        raw = torch.where(plan.dst >= 0, plan.dst, -plan.dst-1).long()
        expected = hidden[:, None, :].expand(case.S, case.K, case.H).reshape(-1, case.H)
        assert_all_ranks(torch.equal(gathered[raw // ctx['NvS'], raw % ctx['NvS']], expected), rank, world,
                         'captured fresh NVLink payload')
        errors = dedup_plan_invariant_errors(case, ctx, plan)
        assert_all_ranks(not errors, rank, world, 'captured fresh NVLink dedup', '; '.join(errors[:5]))
    torch.cuda.synchronize()
    del graph
