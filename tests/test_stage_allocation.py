"""Stage selection and exact SmemAllocator byte-accounting tests for dispatch/combine."""

from unittest.mock import Mock

import pytest
import torch

from moonep.combine import CombineKernel
from moonep.dispatch import DispatchKernel
from moonep.rdma_combine import RdmaCombine, RdmaCombineKernel, _combine_stages
from moonep.rdma_dispatch import RdmaDispatchKernel, _dispatch_stages

SMEM_OPTIN_BYTES = 227 * 1024  # Fixed per-block capacity for the boundary cases below.
SMEM_BUDGET = SMEM_OPTIN_BYTES - 1024


def test_nvlink_dispatch_split_zero_tile():
    # An extra 128 B of header alignment would exceed the opt-in limit
    # with a full zero row. Weighted reuse needs the same two peer tables.
    for weighted, fresh in ((True, True), (False, True), (True, False), (False, False)):
        kernel = DispatchKernel(38528, 14, 128, 1, 2, 128, 16, weighted, fresh, True,
                                SMEM_BUDGET, prefetch=(14, (16,)) if fresh else ())
        assert kernel.stages == 2
        assert kernel.zero_elems == (19264 if weighted or fresh else 38528)
        assert kernel._smem_bytes(kernel.H, 2) == (193024 if weighted or fresh else SMEM_BUDGET)

    # Both MXFP8 loaders split the physical row including its scale words.
    for alignment in (4, 16):
        kernel = DispatchKernel(74752, 4, 128, 1, 2, 128, 16, True, True, True, SMEM_BUDGET,
                                prefetch=(4, (16,)), mx_alignment=alignment)
        assert (kernel.H, kernel.zero_elems, kernel.stages) == (38544, 19272, 2)
        assert kernel._smem_bytes(kernel.H, 2) == 192_912


def test_nvlink_dispatch_and_combine_stage_selection():
    # NVLink dispatch: [2, 16], dual-pair whenever >= 4 stages fit (stages divisible by pairs).
    dk_small = DispatchKernel(128, 64, 4096, 8, 16, 4096 * 8, 32, True, True, True, SMEM_BUDGET, prefetch=(64 * 8, (16,)))
    assert dk_small.pairs == 2 and dk_small.stages == DispatchKernel.MAX_STAGES

    dk_7168 = DispatchKernel(7168, 64, 4096, 8, 16, 4096 * 8, 32, True, False, True, SMEM_BUDGET)
    assert dk_7168.pairs == 2 and dk_7168.stages == 14 and dk_7168.stages % dk_7168.pairs == 0
    smem_14 = dk_7168._smem_bytes(7168, 14)
    assert DispatchKernel(7168, 64, 4096, 8, 16, 4096 * 8, 32, True, False, True, smem_14 - 1).stages == 12

    dk_7168_sm24 = DispatchKernel(7168, 64, 4096, 8, 16, 4096 * 8, 24, True, False, True, SMEM_BUDGET)
    assert dk_7168_sm24.pairs == 2 and dk_7168_sm24.stages == 14
    dk_mx_sm16 = DispatchKernel(3584, 64, 4096, 8, 16, 4096 * 8, 16, True, False, True, SMEM_BUDGET, mx_alignment=16)
    assert dk_mx_sm16.pairs == 4 and dk_mx_sm16.stages == 32 and dk_mx_sm16.chunk == 8
    dk_mx_sm24 = DispatchKernel(3584, 64, 4096, 8, 16, 4096 * 8, 24, True, False, True, SMEM_BUDGET, mx_alignment=16)
    assert dk_mx_sm24.pairs == 4 and dk_mx_sm24.stages == 32 and dk_mx_sm24.chunk == 5
    dk_mx_sm32 = DispatchKernel(3584, 64, 4096, 8, 16, 4096 * 8, 32, True, False, True, SMEM_BUDGET, mx_alignment=16)
    assert dk_mx_sm32.pairs == 4 and dk_mx_sm32.stages == 32 and dk_mx_sm32.chunk == 4
    # Compact MXFP8 and BF16 rows support four independent loader pairs.
    dk_mx_2048 = DispatchKernel(2048, 64, 12288, 16, 16, 12288 * 16, 16, True, False, True, SMEM_BUDGET, mx_alignment=16)
    assert dk_mx_2048.pairs == 4 and dk_mx_2048.stages == 32
    dk_bf_1024 = DispatchKernel(1024, 64, 24576, 16, 16, 24576 * 16, 16, True, False, True, SMEM_BUDGET)
    assert dk_bf_1024.pairs == 4 and dk_bf_1024.stages == 32

    with pytest.raises(RuntimeError, match="smem budget"):
        DispatchKernel(65536, 64, 4096, 8, 16, 4096 * 8, 32, True, False, True, SMEM_BUDGET)

    # NVLink combine: 4 lanes (2 ACC warps/lane) for 512 <= H <= 2048 when >= 8 stages/lane fit;
    # dual-lane otherwise whenever >= 4 stages/lane fit; single-lane fallback on large H.
    ck_small = CombineKernel(128, 64, 4096, 8, 4096 * 8, 32, True, SMEM_BUDGET, True)
    assert ck_small.lanes == 2 and ck_small.acc_warps == 4 and ck_small.stages_o == 2 and ck_small.stages_l == CombineKernel.MAX_STAGES
    assert ck_small.weight_warps == 2

    ck_2048 = CombineKernel(2048, 64, 12288, 16, 12288 * 16, 16, True, SMEM_BUDGET, True)
    assert ck_2048.lanes == 4 and ck_2048.acc_warps == 2 and ck_2048.stages_o == 2 and ck_2048.stages_l >= 8
    assert ck_2048.weight_warps == 4 and ck_2048.num_warps == 20
    ck_1024 = CombineKernel(1024, 64, 24576, 16, 24576 * 16, 16, True, SMEM_BUDGET, True)
    assert ck_1024.lanes == 4 and ck_1024.acc_warps == 2 and ck_1024.stages_l == CombineKernel.MAX_STAGES

    ck_7168 = CombineKernel(7168, 64, 4096, 8, 4096 * 8, 32, True, SMEM_BUDGET, True)
    assert ck_7168.lanes == 2 and ck_7168.acc_warps == 4 and ck_7168.stages_o == 1 and ck_7168.stages_l == 7
    smem_7 = ck_7168._smem_bytes(7168, 7)
    assert CombineKernel(7168, 64, 4096, 8, 4096 * 8, 32, True, smem_7 - 1, True).stages_l == 6

    ck_wide = CombineKernel(16384, 64, 4096, 8, 4096 * 8, 32, True, SMEM_BUDGET, True)
    assert ck_wide.lanes == 1 and ck_wide.stages_o == 2 and ck_wide.stages_l == 5

    # The per-lane chunk queue makes a second output slot too large only
    # when the peer table for weights is present.
    weighted = CombineKernel(28896, 8, 8, 2, 16, 16, True, SMEM_BUDGET)
    assert (weighted.lanes, weighted.stages_l, weighted.stages_o) == (1, 2, 1)
    assert weighted._smem_bytes(28896, 2, stages_o=2) == 231_552
    assert weighted._smem_bytes(28896, 2) <= SMEM_BUDGET
    unweighted = CombineKernel(28896, 8, 8, 2, 16, 16, False, SMEM_BUDGET)
    assert (unweighted.lanes, unweighted.stages_l, unweighted.stages_o) == (1, 2, 2)

    with pytest.raises(RuntimeError, match="smem budget"):
        CombineKernel(65536, 64, 4096, 8, 4096 * 8, 32, True, SMEM_BUDGET, True)


def test_rdma_dispatch_and_combine_stage_selection():
    # RDMA dispatch: bounded at 16 for small H, 12 for (H=7168, K=8), 15 for (H=7168, K=16) at pairs=1 and 14 at pairs=2.
    assert _dispatch_stages(128, 8192, 8, 128, 64, 128, SMEM_OPTIN_BYTES) == RdmaDispatchKernel.MAX_STAGES
    assert _dispatch_stages(3584, 8192, 16, 128, 64, 128, SMEM_OPTIN_BYTES) == RdmaDispatchKernel.MAX_STAGES
    assert _dispatch_stages(7168, 8192, 8, 128, 64, 128, SMEM_OPTIN_BYTES) == 12
    assert _dispatch_stages(7168, 8192, 16, 128, 64, 128, SMEM_OPTIN_BYTES) == 15
    assert _dispatch_stages(7168, 8192, 16, 128, 64, 64, SMEM_OPTIN_BYTES) == 14
    assert RdmaDispatchKernel(7168, 8192, 16, 8192 * 16, 128, 64, 64, 17, True, False, 14).pairs == 2
    assert RdmaDispatchKernel(1024, 24576, 16, 24576 * 16, 64, 8, 64, 17, True, False, 16).pairs == 1
    assert RdmaDispatchKernel(1024, 24576, 16, 24576 * 16, 64, 8, 64, 17, True, False, 16, mx_alignment=16).send_batch == 51
    assert RdmaDispatchKernel(7168, 8192, 8, 8192 * 8, 128, 64, 64, 17, True, False, 12).pairs == 1
    assert RdmaDispatchKernel(7168, 8192, 16, 8192 * 16, 128, 64, 96, 17, True, False, 14).pairs == 1
    assert RdmaDispatchKernel(7168, 8192, 16, 8192 * 16, 64, 8, 64, 17, True, False, 14).pairs == 1
    with pytest.raises(ValueError, match="at least two"):
        _dispatch_stages(65536, 8192, 8, 128, 64, 128, SMEM_OPTIN_BYTES)

    # Wide rows can lose a stage when each CTA owns more channels.
    assert _combine_stages(128, 8192, 8, 128, 64, 128, 32, True, SMEM_OPTIN_BYTES) == RdmaCombineKernel.MAX_STAGES
    assert _combine_stages(128, 8192, 32, 128, 64, 128, 32, True, SMEM_OPTIN_BYTES) == RdmaCombineKernel.MAX_STAGES
    assert _combine_stages(3584, 8192, 16, 128, 64, 128, 32, True, SMEM_OPTIN_BYTES) == 30
    assert _combine_stages(7168, 8192, 8, 128, 64, 128, 32, True, SMEM_OPTIN_BYTES) == 14
    assert _combine_stages(7168, 8192, 16, 128, 64, 128, 32, True, SMEM_OPTIN_BYTES) == 14
    assert _combine_stages(7168, 8192, 8, 64, 8, 128, 16, True, SMEM_OPTIN_BYTES) == 13
    rc_2048_bwd = RdmaCombineKernel(2048, 12288, 16, 12288 * 16, 64, 8, 64, 17, 128, 16, True, 32, True)
    assert rc_2048_bwd.LANES == 1 and rc_2048_bwd.META_WARPS == 4 and rc_2048_bwd.WARPS == 27
    rc_1024_fwd = RdmaCombineKernel(1024, 24576, 16, 24576 * 16, 64, 8, 64, 17, 128, 16, False, 32, True)
    assert rc_1024_fwd.LANES == 2 and rc_1024_fwd.BATCH == 64 and rc_1024_fwd.record_bytes == 2048 and rc_1024_fwd.CACHE_COUNTS
    rc_1024_bwd = RdmaCombineKernel(1024, 24576, 16, 24576 * 16, 64, 8, 64, 17, 128, 16, True, 32, True)
    assert rc_1024_bwd.LANES == 2 and rc_1024_bwd.BATCH == 64 and rc_1024_bwd.record_bytes == 2048 and rc_1024_bwd.META_WARPS == 6 and rc_1024_bwd.WARPS == 31
    smem_30 = RdmaCombineKernel.smem_bytes_for_stages(3584, 8192, 16, 128, 64, 128, 32, True, 30)
    assert _combine_stages(3584, 8192, 16, 128, 64, 128, 32, True, smem_30 + 1024 - 1) == 29
    with pytest.raises(ValueError, match="shared memory budget"):
        _combine_stages(131072, 8192, 8, 128, 64, 128, 32, True, SMEM_OPTIN_BYTES)

    # Only the weighted kernel needs to drop the optional count cache here.
    for weighted, cached_bytes in ((False, 231_328), (True, 231_488)):
        shape = (38080, 4096, 2, 4, 2, 16, 4, weighted)
        assert RdmaCombineKernel.smem_bytes_for_stages(*shape, 1) == cached_bytes
        stages = _combine_stages(*shape, SMEM_OPTIN_BYTES)
        kernel = RdmaCombineKernel(38080, 4096, 2, 8192, 4, 2, 16, 4, 16, 4, weighted, stages,
                                   smem_budget=SMEM_BUDGET)
        assert stages == 1 and kernel.CACHE_COUNTS == (not weighted)


@pytest.mark.parametrize("hidden,choices,weighted_bytes", [
    (8, 32, 144), (128, 1, 272), (136, 3, 288), (512, 4, 1040), (1024, 16, 2112),
])
def test_rdma_combine_wire_layout_by_weight_mode(hidden, choices, weighted_bytes):
    args = hidden, 65, choices, 65 * choices, 4, 2, 16
    dispatch = RdmaDispatchKernel(*args, 1, False, False, 2)
    for weighted in (False, True):
        combine = RdmaCombineKernel(*args, 1, 0, 4, weighted, 4)
        assert combine.record_bytes == (2 * hidden + 127) // 128 * 128
        assert combine.wire_bytes == (weighted_bytes if weighted else 2 * hidden)
        assert combine.wire_bytes <= dispatch.record_bytes
        if weighted:
            assert combine.weight_offset == 2 * hidden
            assert combine.weight_offset + 4 * choices <= combine.wire_bytes
        assert combine.wire_bytes % 16 == 0


@pytest.mark.parametrize("with_weights,expected_bytes", [(True, 228_800), (False, 228_640)])
def test_rdma_combine_falls_back_to_plan_counts(with_weights, expected_bytes):
    shape = (37888, 8192, 2, 4, 2, 16, 4, with_weights)
    stages = _combine_stages(*shape, SMEM_OPTIN_BYTES)
    assert stages == 1
    assert RdmaCombineKernel.smem_bytes_for_stages(*shape, stages) == expected_bytes + 4096
    kernel = RdmaCombineKernel(37888, 8192, 2, 16384, 4, 2, 16, 4, 16, 4, with_weights, stages,
                               smem_budget=SMEM_BUDGET)
    assert not kernel.CACHE_COUNTS
    assert kernel.smem_bytes == expected_bytes
    assert kernel.MERGE_BATCH == 16
    # A tighter budget can coalesce the 32 completion events per channel
    # down to one. The incoming and metadata barriers must remain distinct.
    minimum = expected_bytes - 31 * 4 * 8
    for limit, batch in ((expected_bytes - 1, 32), (minimum, 512)):
        stages = _combine_stages(*shape, limit + 1024)
        kernel = RdmaCombineKernel(37888, 8192, 2, 16384, 4, 2, 16, 4, 16, 4, with_weights, stages,
                                   smem_budget=limit)
        assert kernel.MERGE_BATCH == batch
        assert kernel.MERGE_EVENTS == 512 // batch + 1 + int(with_weights)
        assert kernel.smem_bytes <= limit
    with pytest.raises(ValueError, match="shared memory budget"):
        _combine_stages(*shape, minimum + 1024 - 1)


@pytest.mark.parametrize("hidden,choices,tokens,ranks,width,sms", [
    (38464, 1, 32, 2, 1, 16), (38416, 2, 1024, 4, 2, 4),
    (38464, 32, 2049, 4, 1, 4), (16640, 1, 64, 2, 1, 16),
])
def test_rdma_combine_minimum_budget(hidden, choices, tokens, ranks, width, sms):
    # One input tile and two output rows. Only the metadata barriers
    # and merge events depend on whether the collective gathers weights.
    row = (2 * hidden + 127) // 128 * 128
    for weighted in (False, True):
        minimum = 128 + 3 * row + (1 + weighted) * 8 * 16 + 4 * (2 + weighted) * 8
        assert minimum <= SMEM_BUDGET
        shape = hidden, tokens, choices, ranks, width, sms * 4, sms, weighted
        with pytest.raises(ValueError, match="shared memory budget"):
            _combine_stages(*shape, minimum + 1024 - 1)
        stages = _combine_stages(*shape, minimum + 1024)
        kernel = RdmaCombineKernel(hidden, tokens, choices, tokens * choices, ranks, width,
                                   sms * 4, 1, 0, sms, weighted, stages, smem_budget=minimum)
        assert stages == 1 and kernel.smem_bytes == minimum
        assert not kernel.CACHE_COUNTS and kernel.MERGE_BATCHES == 1
        assert kernel.READY_STAGES == 8
        assert kernel.record_bytes == row


@pytest.mark.parametrize("sms,weighted,batch,expected", [
    (16, True, 32, 231_168),
    (16, False, 16, 231_328),
    (32, True, 16, 231_168),
])
def test_rdma_combine_merge_batch_fits_wide_rows(sms, weighted, batch, expected):
    shape = (38400, 20480, 1, 4, 1, sms * 4, sms, weighted)
    stages = _combine_stages(*shape, SMEM_OPTIN_BYTES)
    kernel = RdmaCombineKernel(38400, 20480, 1, 20512, 4, 1, sms * 4, 1, 0, sms, weighted, stages,
                               smem_budget=SMEM_BUDGET)
    assert stages == 1 and not kernel.CACHE_COUNTS and kernel.READY_STAGES == 8
    assert kernel.MERGE_BATCH == batch and kernel.smem_bytes == expected


def test_rdma_combine_defers_stage_selection_to_compile(monkeypatch):
    # A dispatch-only Buffer can be constructed even if neither mode fits.
    import moonep.rdma_combine as rdma_combine_mod

    props = Mock(shared_memory_per_block_optin=SMEM_OPTIN_BYTES)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    seen = []
    monkeypatch.setattr(rdma_combine_mod, "_compiled_combine", lambda *args: seen.append(args) or "kernel")
    transport = Mock(lsa_multimem_enabled=False, lsa_size=2, num_contexts=17, _prefetch_contexts=17, _combine_signal_base=0)
    dispatcher = Mock(channels=16, tokens_per_channel=256, send=Mock(), recv=Mock())
    ctx = {
        "H": 38528,
        "S": 4096,
        "K": 2,
        "NvS": 8192,
        "R": 4,
        "num_sms": 4,
        "device": torch.device("cpu"),
        "rdma": transport,
        "hidden_buf_local": torch.empty(1),
    }
    combine = RdmaCombine(ctx, dispatcher)
    for weighted in (False, True):
        with pytest.raises(ValueError, match="shared memory budget"):
            combine.compiled_kernels(weighted)
    assert not seen
    combine.local_stages = 7
    assert combine.compiled_kernels(False) == "kernel"
    assert seen[-1][-4:] == (False, 7, False, SMEM_BUDGET)
    assert combine.compiled_kernels(True) == "kernel"
    assert seen[-1][-4:] == (True, 7, False, SMEM_BUDGET)


def test_rdma_combine_launch_validates_smem_before_inplace_prologue(monkeypatch):
    # A failed launch must keep a zero-copy input available for a retry.
    import moonep.rdma_combine as rdma_combine_mod

    assert RdmaCombineKernel.smem_bytes_for_stages(38416, 256, 2, 4, 2, 16, 4, False, 1) == 231_232
    assert RdmaCombineKernel.smem_bytes_for_stages(
        38416, 256, 2, 4, 2, 16, 4, True, 1, allow_count_cache=False,
    ) == 231_264

    props = Mock(shared_memory_per_block_optin=SMEM_OPTIN_BYTES)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)

    events = []

    def fake_prologue(ctx, _plan):
        events.append("prologue")
        # Simulate combine_prologue summing duplicate row 1 into primary row 0 in place.
        ctx["hidden_buf_local"][0] = (
            ctx["hidden_buf_local"][0].float() + ctx["hidden_buf_local"][1].float()
        ).to(torch.bfloat16)

    def fake_kernel(*_args):
        events.append("core")

    compile_calls = []

    def fake_compile(*args):
        compile_calls.append(args)
        return fake_kernel

    monkeypatch.setattr(rdma_combine_mod, "launch_combine_prologue", fake_prologue)
    monkeypatch.setattr(rdma_combine_mod, "_compiled_combine", fake_compile)

    transport = Mock(lsa_multimem_enabled=False, lsa_size=2, num_contexts=17, _prefetch_contexts=17, _combine_signal_base=0, comm_arg=0)
    dispatcher = Mock(
        channels=16,
        tokens_per_channel=16,
        send=Mock(window_handle=0, offset=0),
        recv=Mock(window_handle=0, offset=0),
    )
    hidden = torch.zeros((4, 38416), dtype=torch.bfloat16)
    hidden[0].fill_(1.0)
    hidden[1].fill_(2.0)
    ctx = {
        "H": 38416,
        "S": 256,
        "K": 2,
        "N": 512,
        "NvS": 4,
        "R": 4,
        "num_sms": 4,
        "device": torch.device("cpu"),
        "rdma": transport,
        "hidden_buf_local": hidden,
        "comm_arg": transport.comm_arg,
        "comm_windows": {"hidden": Mock(window_handle=0), "meta": Mock(window_handle=0)},
        "grid_sync_bar": torch.zeros(1, dtype=torch.int32),
    }
    plan = Mock(
        R=4, N=512, K=2, NvS=4,
        dst=torch.zeros((256, 2), dtype=torch.int32),
        rdma=Mock(channels=16, ranks_per_domain=2, tensors=lambda: ()),
    )
    output = torch.empty((256, 38416), dtype=torch.bfloat16)
    output_weights = torch.empty((256, 2), dtype=torch.float32)

    combine = RdmaCombine(ctx, dispatcher)
    combine._capacity = SMEM_OPTIN_BYTES - 512
    for weights in (None, output_weights):
        with pytest.raises(ValueError, match="shared memory budget"):
            combine.launch(plan, output, weights)
    assert events == []
    assert torch.equal(hidden[0], torch.full((38416,), 1.0, dtype=torch.bfloat16))

    # Restore the budget. Retrying must merge duplicates exactly once.
    combine._capacity = SMEM_OPTIN_BYTES
    combine.launch(plan, output, None)
    assert events == ["prologue", "core"]
    assert len(compile_calls) == 1
    assert compile_calls[0][-4:] == (False, 1, False, SMEM_BUDGET)
    assert torch.equal(hidden[0], torch.full((38416,), 3.0, dtype=torch.bfloat16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_smem_formulas_match_cute_allocator_exact_bytes():
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cuda.bindings import driver as cuda
    from cutlass import BFloat16, Int32, Int64, Uint8

    from moonep._launch import compile_kernel, fake_tensor

    class _Probe:
        def __init__(self, kind, p, smem):
            self.kind = kind
            self.p = p
            self.smem = smem

        @cute.jit
        def __call__(self, out: cute.Tensor, stream: cuda.CUstream):
            self.kernel(out).launch(grid=(1, 1, 1), block=(32, 1, 1), smem=self.smem, stream=stream)

        @cute.kernel
        def kernel(self, out: cute.Tensor):
            a = utils.SmemAllocator()
            p = self.p
            if cutlass.const_expr(self.kind == "nvl_dispatch"):
                _ = a.allocate_array(Int64, num_elems=2 * p["stages"])
                _ = a.allocate_tensor(Int32, cute.make_layout((p["stages"],)), byte_alignment=16)
                _ = a.allocate_tensor(Int64, cute.make_layout((p["R"],)), byte_alignment=16)
                if cutlass.const_expr(p["with_weights"] or p["build_plan"]):
                    _ = a.allocate_tensor(Int64, cute.make_layout((p["R"],)), byte_alignment=16)
                _ = a.allocate_tensor(BFloat16, cute.make_ordered_layout((p["H"], p["stages"]), order=(0, 1)), byte_alignment=128)
                _ = a.allocate_tensor(BFloat16, cute.make_layout((p["zero_elems"],)), byte_alignment=128)
            elif cutlass.const_expr(self.kind == "nvl_combine"):
                _ = a.allocate_array(Int64, num_elems=p["lanes"] * 2 * p["stages"])
                _ = a.allocate_array(Int64, num_elems=p["lanes"] * 2 * p["stages_o"])
                _ = a.allocate_array(Int64, num_elems=p["lanes"] * 2 * p["chunk_stages"])
                _ = a.allocate_tensor(Int32, cute.make_layout((p["lanes"] * p["chunk_stages"],)), byte_alignment=16)
                _ = a.allocate_tensor(Int64, cute.make_layout((p["R"],)), byte_alignment=16)
                if cutlass.const_expr(p["with_weights"]):
                    _ = a.allocate_tensor(Int64, cute.make_layout((p["R"],)), byte_alignment=16)
                _ = a.allocate_tensor(BFloat16, cute.make_ordered_layout((p["H"], p["stages"], p["lanes"]), order=(0, 1, 2)), byte_alignment=128)
                _ = a.allocate_tensor(BFloat16, cute.make_ordered_layout((p["H"], p["stages_o"], p["lanes"]), order=(0, 1, 2)), byte_alignment=128)
            elif cutlass.const_expr(self.kind == "rdma_dispatch"):
                _ = a.allocate_array(Int64, num_elems=p["stages"])
                _ = a.allocate_array(Int64, num_elems=p["stages"])
                _ = a.allocate_array(Int64, num_elems=p["ready_slots"])
                _ = a.allocate_tensor(Int32, cute.make_layout(p["ready_slots"]))
                _ = a.allocate_tensor(Int32, cute.make_layout(p["stages"]))
                _ = a.allocate_tensor(Int64, cute.make_layout(p["L"]))
                _ = a.allocate_tensor(Int64, cute.make_layout(p["L"]))
                _ = a.allocate_tensor(Int32, cute.make_layout(p["stages"] * (p["record_bytes"] // 4)), byte_alignment=128)
            else:
                _ = a.allocate_array(Int64, num_elems=2 * p["total_stages"])
                _ = a.allocate_array(Int64, num_elems=4 * p["lanes"])
                _ = a.allocate_tensor(BFloat16, cute.make_layout(p["total_stages"] * p["H"]), byte_alignment=128)
                _ = a.allocate_tensor(Int32, cute.make_layout(p["lanes"] * 2 * (p["record_bytes"] // 4)), byte_alignment=128)
                if cutlass.const_expr(p["with_weights"]):
                    _ = a.allocate_array(Int64, num_elems=2 * p["ready_stages"])
                _ = a.allocate_array(Int64, num_elems=p["lanes"] * 2 * p["ready_stages"])
                if cutlass.const_expr(p["cache_counts"]):
                    _ = a.allocate_tensor(Uint8, cute.make_layout(p["count_slots"]))
                _ = a.allocate_array(Int64, num_elems=p["merge_slots"])
            used = a.calculate_total_usage()
            if cute.arch.thread_idx()[0] == 0:
                out[0] = Int32(used)

    out = torch.empty((1,), dtype=torch.int32, device="cuda")
    sig = fake_tensor(Int32, (1,), assumed_align=4)

    cases = []
    for H, R, epn, w, bp in ((7168, 64, 8, True, True), (136, 7, 5, True, True), (128, 4, 2, False, False),
                             (38528, 14, 1, True, True), (38552, 4, 1, True, False)):
        pf = (R * epn, (16,)) if bp else ()
        dk = DispatchKernel(H, R, 4096, 8, 2 * epn, 4096 * 8, 32, w, bp, True, SMEM_BUDGET, prefetch=pf)
        cases.append(("nvl_dispatch", dict(H=H, R=R, zero_elems=dk.zero_elems, with_weights=w,
                                           build_plan=bp, stages=dk.stages), dk._smem_bytes(H, dk.stages)))
    dk_mx = DispatchKernel(3584, 64, 4096, 8, 16, 4096 * 8, 16, True, False, True, SMEM_BUDGET, mx_alignment=16)
    cases.append(("nvl_dispatch", dict(H=dk_mx.H, R=64, zero_elems=dk_mx.zero_elems, with_weights=True,
                                       build_plan=False, stages=dk_mx.stages), dk_mx._smem_bytes(dk_mx.H, dk_mx.stages)))
    for H, R, w, sms in ((7168, 64, True, 32), (7168, 64, True, 24), (7168, 64, True, 16), (3584, 64, True, 24), (2048, 64, True, 16), (1024, 64, True, 16), (136, 7, True, 32), (128, 4, False, 24)):
        ck = CombineKernel(H, R, 4096, 8, 4096 * 8, sms, w, SMEM_BUDGET, True)
        cases.append((
            "nvl_combine",
            dict(H=H, R=R, with_weights=w, stages=ck.stages_l, lanes=ck.lanes, stages_o=ck.stages_o, chunk_stages=ck.CHUNK_STAGES),
            ck._smem_bytes(H, ck.stages_l),
        ))
    for H, S, K, R, L, ch, st, mx in (
        (7168, 8192, 8, 128, 64, 128, 12, None),
        (7168, 8192, 16, 128, 64, 64, 14, None),
        (136, 65, 16, 8, 2, 12, 9, None),
        (1024, 24576, 16, 64, 8, 64, 16, 4),
        (1024, 13056, 16, 128, 64, 64, 16, 16),
    ):
        rd = RdmaDispatchKernel(H, S, K, S * K + 128, R, L, ch, 17, True, False, st, mx_alignment=mx)
        cases.append(("rdma_dispatch", dict(stages=rd.stages, ready_slots=rd.ready_slots, L=L, record_bytes=rd.record_bytes), rd.smem_bytes))
    for H, S, K, R, L, ch, sms, w, st in (
        (3584, 8192, 16, 128, 64, 128, 32, True, 30),
        (7168, 8192, 8, 64, 8, 128, 16, True, 13),
        (2048, 12288, 16, 64, 8, 64, 16, True, 32),
        (1024, 24576, 16, 64, 8, 64, 16, True, 32),
        (1024, 24576, 16, 64, 8, 64, 16, False, 32),
        (136, 65, 32, 128, 64, 128, 32, False, 7),
        (7168, 65536, 8, 128, 64, 128, 32, True, 5),
        (38336, 20480, 1, 4, 1, 64, 16, True, 1),
        (38464, 32, 1, 2, 1, 64, 16, True, 1),
        (38416, 1024, 2, 4, 2, 16, 4, True, 1),
    ):
        rc = RdmaCombineKernel(H, S, K, S * K + 128, R, L, ch, 17, 128, sms, w, st, True, SMEM_BUDGET)
        cases.append(("rdma_combine", dict(H=H, total_stages=rc.total_load_stages, lanes=rc.LANES,
                                           record_bytes=rc.record_bytes, with_weights=w, ready_stages=rc.READY_STAGES,
                                           cache_counts=rc.CACHE_COUNTS, count_slots=rc.COUNT_SLOTS,
                                           merge_slots=rc.CHANNELS_PER_CTA * rc.MERGE_EVENTS), rc.smem_bytes))

    for kind, params, expected in cases:
        compile_kernel(_Probe(kind, params, expected), sig)(out)
        torch.cuda.synchronize()
        assert int(out.item()) == expected, f"{kind} {params}: allocator={out.item()} != formula={expected}"
