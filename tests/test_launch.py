"""Exercise Tensor arguments and stream/device context at the TVM FFI boundary."""
from unittest.mock import patch

import pytest
import torch
import tvm_ffi
from cuda.bindings import driver as cuda
import cutlass
from cutlass import Int32, Int64
import cutlass.cute as cute

from moonep._common import griddepcontrol_launch_dependents, griddepcontrol_wait
from moonep._launch import compile_kernel, fake_tensor, is_pdl_supported


@cute.kernel
def _copy_kernel(src: cute.Pointer, dst: cute.Pointer, increment: Int32):
    i = cute.arch.thread_idx()[0]
    dst[i] = src[i] + increment


@cute.jit
def _copy(srcs: tuple, dst: cute.Tensor, increment: Int32, stream: cuda.CUstream):
    _copy_kernel(srcs[0].iterator, dst.iterator, increment).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
    )


@cute.jit
def _copy_high_word(src: cute.Tensor, dst: cute.Tensor, offsets: tuple, stream: cuda.CUstream):
    _copy_kernel(src.iterator, dst.iterator, Int32(offsets[0] >> 32)).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
    )


@cute.kernel
def _copy_second_rank_kernel(src: cute.Tensor, dst: cute.Tensor):
    i = cute.arch.thread_idx()[0]
    dst[i] = src[1, i]


@cute.jit
def _copy_second_rank(src: cute.Tensor, dst: cute.Tensor, stream: cuda.CUstream):
    _copy_second_rank_kernel(src, dst).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
    )


def _compile():
    tensor = fake_tensor(Int32, (32,), assumed_align=4)
    return compile_kernel(_copy, (tensor,), tensor, Int32(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_tensor_tuple_offsets_and_switching_streams():
    compiled = _compile()
    # CuTe wraps the packed function when the installed TVM FFI supports keyword arguments.
    packed = compiled if isinstance(compiled, tvm_ffi.Function) else compiled.__tvm_ffi_object__()
    assert isinstance(packed, tvm_ffi.Function)
    src = torch.arange(33, dtype=torch.int32, device='cuda')[1:]
    dst_base = torch.full((33,), -1, dtype=torch.int32, device='cuda')
    dst = dst_base[1:]
    torch.cuda.synchronize()
    for increment in (1, 7, -3):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            src.add_(1)
            compiled((src,), dst, increment)
        stream.synchronize()
        torch.testing.assert_close(dst, src + increment)
        assert dst_base[0].item() == -1

    # A new capture stream must receive this launch; capture/replay should
    # contain one node, even though compilation/warmup used other streams.
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        compiled((src,), dst, 11)
    result = cuda.cuGraphGetNodes(cuda.CUgraph(graph.raw_cuda_graph()), 0)
    assert result[0] == cuda.CUresult.CUDA_SUCCESS
    assert result[-1] == 1
    src.add_(5)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(dst, src + 11)


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason='FFI device guard requires two GPUs')
def test_tensor_arguments_switch_and_restore_device():
    original = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        compiled = _compile()
        src = torch.arange(32, dtype=torch.int32, device='cuda:0')
        dst = torch.empty_like(src)
        compiled((src,), dst, 1)
        torch.cuda.synchronize(0)
        torch.cuda.set_device(1)
        compiled((src,), dst, 9)
        assert torch.cuda.current_device() == 1
        torch.cuda.synchronize(0)
        torch.testing.assert_close(dst, src + 9)
        # The real data tensors must agree on their device, including tuples.
        wrong_device_dst = torch.empty(32, dtype=torch.int32, device='cuda:1')
        with pytest.raises(ValueError, match='device'):
            compiled((src,), wrong_device_dst, 0)
        assert torch.cuda.current_device() == 1
        other_src = src.to('cuda:1')
        torch.cuda.set_device(0)
        compiled((other_src,), wrong_device_dst, 3)
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(wrong_device_dst, other_src + 3)
    finally:
        torch.cuda.set_device(original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_compiled_tensor_constraints():
    compiled = _compile()
    dst = torch.empty(32, dtype=torch.int32, device='cuda')
    # These violations must be rejected before the fixed-size kernel launches.
    invalid_sources = (
        torch.empty(32, dtype=torch.float32, device='cuda'),
        torch.empty(31, dtype=torch.int32, device='cuda'),
        torch.empty(64, dtype=torch.int32, device='cuda')[::2],
    )
    for src in invalid_sources:
        with pytest.raises((ValueError, TypeError)):
            compiled((src,), dst, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_tuple_keeps_64bit_offsets_and_checks_alignment():
    tensor = fake_tensor(Int32, (32,), assumed_align=16)
    compiled = compile_kernel(_copy_high_word, tensor, tensor, (Int64(0),))
    src = torch.arange(33, dtype=torch.int32, device='cuda')
    dst = torch.empty_like(src[:32])
    compiled(src[:32], dst, (5 << 32,))
    torch.testing.assert_close(dst, src[:32] + 5)
    with pytest.raises(ValueError, match='aligned'):
        compiled(src[1:], dst, (5 << 32,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_rank_strided_tensor_constraints():
    compiled = compile_kernel(
        _copy_second_rank,
        fake_tensor(Int32, (2, 32), stride=(64, 1)),
        fake_tensor(Int32, (32,)),
    )
    storage = torch.arange(128, dtype=torch.int32, device='cuda').view(2, 64)
    src = storage[:, :32]
    dst = torch.empty(32, dtype=torch.int32, device='cuda')
    compiled(src, dst)
    torch.testing.assert_close(dst, src[1])

    # Shape and dtype match, but dropping rank padding must be rejected before
    # a kernel compiled with the larger stride can read past the allocation.
    dst.fill_(-1)
    with pytest.raises(ValueError, match='stride'):
        compiled(src.contiguous(), dst)
    torch.testing.assert_close(dst, torch.full_like(dst, -1))


def test_is_pdl_supported():
    assert is_pdl_supported(torch.device('cpu')) is False
    with patch('torch.cuda.is_available', return_value=False):
        assert is_pdl_supported() is False
        assert is_pdl_supported(0) is False
    with patch('torch.cuda.is_available', return_value=True):
        with patch('torch.cuda.get_device_capability', return_value=(8, 0)):
            assert is_pdl_supported(0) is False
        with patch('torch.cuda.get_device_capability', return_value=(8, 9)):
            assert is_pdl_supported(0) is False
        with patch('torch.cuda.get_device_capability', return_value=(9, 0)):
            assert is_pdl_supported(0) is True
        with patch('torch.cuda.get_device_capability', return_value=(10, 0)):
            assert is_pdl_supported(torch.device('cuda:0')) is True
        with patch('torch.cuda.get_device_capability', side_effect=AttributeError('major')):
            assert is_pdl_supported(0) is False
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        assert is_pdl_supported() is (major >= 9)


class _PdlPrimaryKernel:
    def __init__(self, use_pdl: bool):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(self, src: cute.Tensor, buf: cute.Tensor, stream: cuda.CUstream):
        self.kernel(src.iterator, buf.iterator).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream,
        )

    @cute.kernel
    def kernel(self, src: cute.Pointer, buf: cute.Pointer):
        i = cute.arch.thread_idx()[0]
        v = src[i]
        buf[i] = v + Int32(1)
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()
        # Post-trigger write must become visible after the dependent's wait.
        buf[i] = v + Int32(2)


class _PdlSecondaryKernel:
    def __init__(self, use_pdl: bool):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(self, buf: cute.Tensor, dst: cute.Tensor, stream: cuda.CUstream):
        self.kernel(buf.iterator, dst.iterator).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, buf: cute.Pointer, dst: cute.Pointer):
        i = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        dst[i] = buf[i] * Int32(3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_pdl_eager_and_cuda_graph_programmatic_edge():
    use_pdl = is_pdl_supported()
    sig = fake_tensor(Int32, (32,), assumed_align=4)
    primary = compile_kernel(_PdlPrimaryKernel(use_pdl), sig, sig)
    secondary = compile_kernel(_PdlSecondaryKernel(use_pdl), sig, sig)

    src = torch.arange(32, dtype=torch.int32, device='cuda')
    buf = torch.zeros_like(src)
    dst = torch.zeros_like(src)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        primary(src, buf)
        secondary(buf, dst)
    stream.synchronize()
    torch.testing.assert_close(dst, (src + 2) * 3)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        primary(src, buf)
        secondary(buf, dst)
    try:
        handle = cuda.CUgraph(graph.raw_cuda_graph())
        code, _, node_count = cuda.cuGraphGetNodes(handle, 0)
        assert int(code) == 0 and node_count == 2
        code, _, _, _, edge_count = cuda.cuGraphGetEdges(handle, 0)
        assert int(code) == 0 and edge_count == 1
        code, _, _, edge_data, actual = cuda.cuGraphGetEdges(handle, edge_count)
        assert int(code) == 0 and actual == 1
        if use_pdl:
            assert int(edge_data[0].type) == int(
                cuda.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
            )
            assert int(edge_data[0].from_port) == int(
                cuda.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
            )

        src.add_(10)
        buf.zero_()
        dst.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(dst, (src + 2) * 3)
    finally:
        graph.reset()
