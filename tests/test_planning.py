"""Planning kernel correctness tests.

Run with:
    torchrun --nproc_per_node=8 -m pytest -s tests/test_planning.py
"""

import pytest
from moonep.constants import MAX_PLANNING_EXPERTS
from tests.kernel_test_utils import (
    DEFAULT_TOKEN_PADDING,
    KernelCase,
    assert_all_ranks,
    assert_tensor_equal_all_ranks,
    case_params,
    init_case,
    make_topk,
    planning_invariant_errors,
    skip_if_unsupported_world_size,
)
from tests.rdma_planning_reference import launch_planning as launch_planning_reference


PLANNING_CASES = [
    KernelCase(
        "balanced_epn16",
        S=256,
        K=8,
        epn=16,
        H=128,
        num_sms=32,
        token_padding=DEFAULT_TOKEN_PADDING,
    ),
    KernelCase(
        "4096_experts",
        S=17, K=3, epn=1024, H=16, num_sms=4, token_padding=4,
        routing="duplicate_topk", min_R=4, max_R=4,
    ),
    KernelCase("tiny_s1_k1", S=1, K=1, epn=1, H=16, num_sms=4, token_padding=8),
    KernelCase(
        "tiny_biased_with_prefetch",
        S=3,
        K=5,
        epn=3,
        H=16,
        num_sms=4,
        token_padding=32,
        routing="biased",
        bias_ratio=1.0,
        seed=9002,
        min_R=2,
    ),
    KernelCase(
        "no_padding",
        S=33,
        K=2,
        epn=2,
        H=16,
        num_sms=4,
        token_padding=1,
        routing="biased",
        bias_ratio=1.0,
        seed=10001,
    ),
    KernelCase(
        "non_power_mild_bias",
        S=17,
        K=3,
        epn=3,
        H=16,
        num_sms=4,
        token_padding=16,
        routing="biased",
        bias_ratio=0.5,
        seed=10501,
    ),
    KernelCase(
        "small_balanced_with_prefetch",
        S=17,
        K=3,
        epn=3,
        H=16,
        num_sms=4,
        token_padding=16,
        seed=11001,
    ),
    KernelCase(
        "near_degenerate_bias",
        S=64,
        K=2,
        epn=5,
        H=32,
        num_sms=32,
        routing="biased",
        bias_ratio=5.0,
        seed=12001,
    ),
    KernelCase(
        "typical_bias",
        S=32,
        K=4,
        epn=4,
        H=32,
        num_sms=32,
        token_padding=64,
        routing="biased",
        bias_ratio=1.0,
        seed=13001,
    ),
    KernelCase(
        "heavy_bias",
        S=96,
        K=3,
        epn=7,
        H=48,
        num_sms=4,
        routing="biased",
        bias_ratio=2.0,
        seed=14001,
    ),
    KernelCase(
        "routes_epn256",
        S=1024,
        K=1,
        epn=256,
        H=16,
        num_sms=8,
        token_padding=1,
    ),
    KernelCase(
        "routes_full_tiles_epn1024",
        S=2048,
        K=1,
        epn=1024,
        H=16,
        num_sms=4,
        token_padding=1,
        min_R=4,
    ),
    KernelCase(
        "routes_full_tiles_epn640",
        S=1536,
        K=1,
        epn=640,
        H=16,
        num_sms=4,
        token_padding=1,
        min_R=4,
    ),
    KernelCase(
        "routes_repeated_cta_one_token_tail",
        S=8193, K=1, epn=4, H=16, num_sms=4, token_padding=1, routing="single_expert",
    ),
    KernelCase(
        "experts_gt_block_size",
        S=256,
        K=1,
        epn=1025,
        H=16,
        num_sms=8,
        token_padding=1,
        max_R=2,
    ),
    KernelCase(
        "all_local",
        S=32,
        K=4,
        epn=8,
        H=32,
        num_sms=8,
        token_padding=16,
        routing="all_local",
    ),
    KernelCase(
        "all_remote_with_prefetch_slots",
        S=32,
        K=4,
        epn=8,
        H=32,
        num_sms=8,
        token_padding=16,
        routing="all_remote",
        min_R=2,
    ),
    KernelCase(
        "duplicate_topk",
        S=16,
        K=4,
        epn=4,
        H=32,
        num_sms=8,
        token_padding=8,
        routing="duplicate_topk",
        min_R=2,
    ),
    KernelCase(
        "single_expert_exact_padding",
        S=8,
        K=2,
        epn=4,
        H=16,
        num_sms=4,
        token_padding=8,
        routing="single_expert",
    ),
    KernelCase(
        "single_expert_padding_tail",
        S=9,
        K=2,
        epn=4,
        H=16,
        num_sms=4,
        token_padding=8,
        routing="single_expert",
    ),
]


def _align_up(x, alignment):
    return ((x + alignment - 1) // alignment) * alignment


def _token_routes(case, R):
    from moonep.planning.fused import RdmaPlanningKernel

    N = case.S * case.K
    padding = case.token_padding
    NvS = _align_up(N + (padding - 1) * 2 * case.epn, padding)
    return RdmaPlanningKernel(
        R, R, case.E(R), N, False, routing=(N, case.K, NvS, padding), num_sms=case.num_sms,
    ).tokens


def test_planning_token_route_coverage(monkeypatch):
    # Exercise the full shape matrix independently of the host's GPU budget.
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    routes = [
        _token_routes(case, R)
        for R in (2, 4, 8)
        for case in PLANNING_CASES
        if case.min_R <= R <= case.rank_limit
    ]

    assert max(t.E for t in routes) == MAX_PLANNING_EXPERTS
    assert any(t.N < t.tile for t in routes)
    assert any(t.tiles == t.ctas - t.solver_blocks > 1 and t.N % t.tile == 0 for t in routes)
    # The same token CTA must handle a full tile and then re-enter for a tail.
    assert any(t.tiles > t.ctas - t.solver_blocks and t.N % t.tile == 1 for t in routes)


@pytest.mark.parametrize("case", case_params(PLANNING_CASES))
def test_planning_matches_reference_and_invariants(dist_env, case):
    from moonep.planning import allocate_planning_outputs, launch_planning

    rank, R = dist_env
    skip_if_unsupported_world_size(case, R)

    ctx = init_case(case, R)
    topk, tpe = make_topk(case, rank, R)

    plan, cu_seqlens = allocate_planning_outputs(ctx)
    assert (
        launch_planning(ctx, topk.reshape(-1).contiguous(), tpe, cu_seqlens, plan)
        is None
    )
    dst = plan.dst
    experts_to_copy = plan.experts_to_copy
    ref_plan, ref_cu_seqlens = allocate_planning_outputs(ctx)
    launch_planning_reference(ctx, topk.reshape(-1).contiguous(), tpe, ref_cu_seqlens, ref_plan)

    assert_tensor_equal_all_ranks("cu_seqlens", cu_seqlens, ref_cu_seqlens, rank, R)
    assert_tensor_equal_all_ranks(
        "zero_fill_ranges", plan.zero_fill_ranges, ref_plan.zero_fill_ranges, rank, R
    )
    assert_tensor_equal_all_ranks(
        "experts_to_copy", experts_to_copy, ref_plan.experts_to_copy, rank, R
    )
    assert_tensor_equal_all_ranks(
        "dst", dst.reshape(case.S, case.K), ref_plan.dst.reshape(case.S, case.K), rank, R
    )

    errors = planning_invariant_errors(case, ctx, dst, cu_seqlens, experts_to_copy)
    assert_all_ranks(
        not errors,
        rank,
        R,
        f"{case.name} planning invariants",
        "; ".join(errors[:5]),
    )


@pytest.mark.parametrize("token_padding", [1, 16])
@pytest.mark.parametrize("mode", ["half_slow", "zero_slow", "headroom"])
def test_planning_heterogeneous_quotas(dist_env, token_padding, mode):
    import torch
    from moonep import Buffer, ExpertSpec
    from moonep.planning import allocate_planning_outputs, ceil_div, launch_planning

    rank, R = dist_env
    if R < 2:
        pytest.skip("requires at least two EP ranks")
    K, epn, H = 4, 4, 128
    # Without headroom a nonzero reduction needs at least R - 1 tokens per rank.
    S = max(60, ceil_div(R - 1, K))
    E = R * epn
    N = S * K  # 240 for R in {2, 4}, so zero_slow hits the exact boundary.
    if mode == "half_slow":
        quotas = [N // 2] + [
            N + (N - N // 2) // (R - 1) + (1 if i < (N - N // 2) % (R - 1) else 0)
            for i in range(R - 1)
        ]
    elif mode == "zero_slow":
        max_drop = (N // (R - 1)) * (R - 1)
        quotas = [N - max_drop] + [N + max_drop // (R - 1)] * (R - 1)
    else:
        quotas = [N - 32] + [N + 64] * (R - 1)

    buf = Buffer(
        S, H, K, E, R, num_sms=4, token_padding=token_padding,
        token_quotas=quotas,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, H)), grad=None,
        explicitly_destroy=True,
    )
    graph = None
    try:
        ctx = buf._require_ctx()
        if ctx.get("rdma") is not None:
            pytest.skip("NVLink planning test")
        gen = torch.Generator(device="cuda").manual_seed(777 + rank)
        topk = torch.randint(0, E, (S, K), dtype=torch.int32, device="cuda", generator=gen)
        tpe = torch.bincount(topk.flatten(), minlength=E).to(torch.int32)
        plan, cu = allocate_planning_outputs(ctx)
        launch_planning(ctx, topk.reshape(-1), tpe, cu, plan)
        torch.cuda.synchronize()

        # Capture planning into a CUDA graph and replay across changing routing inputs.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch_planning(ctx, topk.reshape(-1), tpe, cu, plan)

        ref_plan, ref_cu = allocate_planning_outputs(ctx)
        for _ in range(3):
            topk.copy_(torch.randint(0, E, (S, K), dtype=torch.int32, device="cuda", generator=gen))
            tpe.copy_(torch.bincount(topk.flatten(), minlength=E).to(torch.int32))
            graph.replay()
            torch.cuda.synchronize()
            launch_planning_reference(ctx, topk.reshape(-1), tpe, ref_cu, ref_plan)
            assert_tensor_equal_all_ranks("cu_seqlens", cu, ref_cu, rank, R)
            assert_tensor_equal_all_ranks("zero_fill_ranges", plan.zero_fill_ranges, ref_plan.zero_fill_ranges, rank, R)
            assert_tensor_equal_all_ranks("experts_to_copy", plan.experts_to_copy, ref_plan.experts_to_copy, rank, R)
            assert_tensor_equal_all_ranks("dst", plan.dst.reshape(S, K), ref_plan.dst.reshape(S, K), rank, R)
    finally:
        if graph is not None:
            graph.reset()
        buf.destroy()
