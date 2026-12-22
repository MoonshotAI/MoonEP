"""Direct MXFP8 dispatch and reuse of the same plan for BF16 backward."""
import pytest
import torch

from moonep import Buffer, ExpertSpec, mxfp8
from tests.kernel_test_utils import assert_all_ranks, graph_checks_all_ranks
from tests.test_e2e import _graph_work


def _swizzle(scales):
    rows, cols = scales.shape
    padded = scales.new_zeros(((rows + 127) // 128 * 128, (cols + 3) // 4 * 4))
    padded[:rows, :cols] = scales
    return padded.view(-1, 4, 32, padded.size(1) // 4, 4).transpose(1, 3).reshape(padded.shape)


def _unswizzle(scales):
    return scales.view(-1, scales.size(1) // 4, 32, 4, 4).transpose(1, 3).reshape(scales.shape)


def test_mxfp8_shape_validation():
    data = torch.empty((160, 1088), dtype=torch.float8_e4m3fn)
    scales = torch.empty((256, 36), dtype=torch.uint8)
    assert mxfp8.payload_bytes(1088) == 1152
    with pytest.raises(ValueError, match="divisible by 32"):
        mxfp8.payload_bytes(40)
    mxfp8.validate((data, scales), 160, 1088, data.device)
    unaligned_data = torch.empty(data.numel() + 1, dtype=data.dtype)[1:].view_as(data)
    unaligned_scales = torch.empty(scales.numel() + 1, dtype=scales.dtype)[1:].view_as(scales)
    for pair in ((data,), (data.view(torch.uint8), scales), (data, scales.float()),
                 (data, scales[:, :-1]), (data, scales[:160]),
                 (unaligned_data, scales), (data, unaligned_scales)):
        with pytest.raises(ValueError, match="MXFP8"):
            mxfp8.validate(pair, 160, 1088, data.device)


@pytest.mark.parametrize("row_stride", [1, 129, 128])
def test_input_views_preserve_single_token_storage(row_stride):
    def aligned_slice(size, alignment):
        # Rebase the storage at byte 1, then recover an aligned pointer. A
        # widening dtype view would reject the resulting odd storage offset.
        raw = torch.empty(size + alignment, dtype=torch.uint8)
        view = torch.from_dlpack(raw[1:])[alignment - 1:]
        assert view.storage_offset() % 4 and view.data_ptr() % alignment == 0
        return view

    data = aligned_slice(128, 16).view(torch.float8_e4m3fn).as_strided((1, 128), (row_stride, 1))
    scales = aligned_slice(128 * 4, 4).view(128, 4)
    mxfp8.validate((data, scales), 1, 128, data.device)

    q, sf = mxfp8.byte_views((data, scales))
    assert q.dtype == torch.uint8 and q.shape == (1, 128)
    assert sf.dtype == torch.uint8 and sf.shape == (128 * 4,)
    assert q.data_ptr() == data.data_ptr()
    assert sf.data_ptr() == scales.data_ptr()


@pytest.mark.rdma_smoke
@pytest.mark.parametrize("width,tokens", [
    (1088, 1023),         # Partial scale tile, 63 or 64 rows per RDMA channel.
    (7168, 16 * 35 + 1),  # Two domains, 35 rows per PUT, empty or one-row tail.
])
def test_mixed_dispatch(dist_env, width, tokens):
    rank, ranks = dist_env
    choices, experts = 4, ranks * 2
    buf = Buffer(tokens, width, choices, experts, ranks, num_sms=4, token_padding=128,
                 weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, width)), grad=None,
                 explicitly_destroy=True)
    graph = baseline = None
    try:
        generator = torch.Generator(device="cuda").manual_seed(132)
        # All ranks construct the same byte reference, including non-finite FP8 encodings.
        data = torch.randint(256, (tokens * ranks, width), dtype=torch.uint8, device="cuda", generator=generator)
        sf = torch.randint(255, (tokens * ranks, width // 32), dtype=torch.uint8, device="cuda", generator=generator)
        local = slice(rank * tokens, (rank + 1) * tokens)
        pair = data[local].view(torch.float8_e4m3fn), _swizzle(sf[local])
        ids = torch.arange(tokens, dtype=torch.int32, device="cuda")
        # Two slots on each of two peers, including remote and local duplicate rows.
        first = (ids * 2 + rank * 2) % experts
        routes = (first[:, None] + torch.arange(choices, dtype=torch.int32, device="cuda")) % experts
        counts = torch.bincount(routes.flatten(), minlength=experts).int()
        # Give every (source rank, token, choice) a unique, nonzero FP32 weight.
        start = 1 + rank * tokens * choices
        weights = torch.arange(
            start, start + tokens * choices, dtype=torch.float32, device="cuda",
        ).view(tokens, choices)
        tags = torch.zeros((tokens, width), device="cuda", dtype=torch.int16)
        tags[:, 0] = rank + 1
        tags[:, 1] = ids
        with pytest.raises(ValueError, match="copy-out"):
            buf.dispatch(pair, weights, routes, counts, zero_copy=True)

        result, w, ends, plan, ready = buf.dispatch(pair, weights, routes, counts, async_finish=True)
        # Reuse the window immediately. Both formats expand duplicates with
        # the same plan, so check the tags against the separately routed weights.
        rows, ref_w, _, _, backward = buf.dispatch(tags.view(torch.bfloat16), weights, plan=plan, async_finish=True)
        ready.wait()
        backward.wait()
        n = int(ends[-1])
        source, token = rows[:n, :2].view(torch.int16).long().unbind(1)
        valid = (source > 0) & (source <= ranks) & (token >= 0) & (token < tokens)
        padding = (source == 0) & (token == 0)
        # Check every rank before indexing the reference or entering the next collective.
        tags_ok = (valid | padding).all() & valid.any() & padding.any()
        assert_all_ranks(0 < n <= len(rows) and tags_ok, rank, ranks, "BF16 source tags")
        src = (source - 1) * tokens + token
        weight_src = (w[:n].long() - 1) // choices
        weights_ok = torch.where(valid, weight_src == src, w[:n] == 0).all()
        assert_all_ranks(weights_ok, rank, ranks, "MXFP8 weight sources and padding",
                         "expected the tagged token on valid rows and zero weight on padding")
        assert_all_ranks(torch.equal(w[:n], ref_w[:n]), rank, ranks, "MXFP8 weights")
        expected = data[src.clamp_min(0)]
        expected_sf = sf[src.clamp_min(0)]
        expected[~valid] = 0
        expected_sf[~valid] = 0

        def check(received, expected_data=expected):
            q, scales = received
            layout_ok = (q.dtype == torch.float8_e4m3fn and q.shape == rows.shape and q.is_contiguous()
                         and scales.dtype == torch.uint8 and scales.shape == mxfp8.scale_shape(len(rows), width)
                         and scales.is_contiguous())
            assert_all_ranks(layout_ok, rank, ranks, "MXFP8 output layout")
            assert_all_ranks(torch.equal(q[:n].view(torch.uint8), expected_data), rank, ranks, "MXFP8 data")
            actual_sf = _unswizzle(scales)[:n]
            scales_ok = torch.equal(actual_sf[:, :width // 32], expected_sf) and not actual_sf[:, width // 32:].any()
            assert_all_ranks(scales_ok, rank, ranks, "MXFP8 scales and padding")

        check(result)
        combined, _, _ = buf.combine(plan=plan, hidden_nvsh=torch.ones_like(rows))
        assert_all_ranks(torch.all(combined == choices), rank, ranks, "BF16 combine after MXFP8 dispatch")
        cached, no_weights, no_ends, _ = buf.dispatch(pair, plan=plan.clone())
        assert_all_ranks(no_weights is None and no_ends is None, rank, ranks, "cached MXFP8 dispatch outputs")
        check(cached)
        check(result)
        if width == 1088:
            # Exercise multiple warp iterations and a partial final vector
            # on the 4B-aligned path using the same cached plan.
            sliced = pair[0].new_empty(pair[0].numel() + 4)[4:].view_as(pair[0])
            sliced.copy_(pair[0])
            # A stale tail in a reused RDMA send slot must differ from this input.
            sliced.view(torch.uint8)[:, -64:] ^= 1
            slice_expected = expected.clone()
            slice_expected[valid, -64:] ^= 1
            from_slice, _, _, _ = buf.dispatch((sliced, pair[1]), plan=plan)
            check(from_slice, slice_expected)

        # Compare graph nodes against BF16 without copy-out. Only the
        # existing sync, dispatch and epilogue kernels should be present.
        baseline = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(baseline):
            buf.dispatch(tags.view(torch.bfloat16), weights, plan=plan, zero_copy=True, router_weights_zero_copy=True)
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            replayed, _, _, _ = buf.dispatch(pair, plan=plan)
        with graph_checks_all_ranks(rank, ranks, "no pack/unpack kernel"):
            assert _graph_work(graph) == _graph_work(baseline)
            graph.instantiate()
        # Replays must use the new payload, even though the plan is unchanged.
        for bit in (1, 128):
            data.bitwise_xor_(bit)
            sf.bitwise_xor_(bit)
            pair[1].copy_(_swizzle(sf[local]))
            graph.replay()
            expected[valid] = data[src[valid]]
            expected_sf[valid] = sf[src[valid]]
            check(replayed)
    finally:
        for captured in (graph, baseline):
            if captured is not None:
                captured.reset()
        buf.destroy()


@pytest.mark.rdma_smoke
def test_mxfp8_partial_output_tile(dist_env):
    """Reuse a BF16 plan for one token, two copies and no complete scale tile."""
    rank, ranks = dist_env
    width = 128
    buf = Buffer(1, width, 2, ranks * 2, ranks, num_sms=4, token_padding=1,
                 weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, width)), grad=None,
                 explicitly_destroy=True)
    try:
        routes = torch.arange(2, device="cuda", dtype=torch.int32)[None] + 2 * ((rank + 1) % ranks)
        counts = torch.bincount(routes.flatten(), minlength=ranks * 2).int()
        tag = rank % 15 + 1  # Exactly representable in both BF16 and E4M3.
        tags = torch.full((1, width), tag, device="cuda", dtype=torch.bfloat16)
        ref, _, _, plan = buf.dispatch(tags, None, routes, counts)
        # A sliced input may satisfy the original 4B contract but be
        # unsuitable for a bulk load. It must still dispatch directly.
        data = torch.empty(width + 4, dtype=torch.float8_e4m3fn, device="cuda")[4:]
        data = data.as_strided((1, width), (1, 1))
        data.copy_(tags)
        scales = _swizzle(torch.full((1, 4), tag, dtype=torch.uint8, device="cuda"))
        (q, sf), _, _, _ = buf.dispatch((data, scales), plan=plan)
        expected = torch.zeros_like(scales)
        expected[:2] = ref[:, :4].to(torch.uint8)
        correct = torch.equal(q.float(), ref.float()) and torch.equal(_unswizzle(sf), expected)
        assert_all_ranks(correct, rank, ranks, "MXFP8 single token and tail scale rows")
    finally:
        buf.destroy()
