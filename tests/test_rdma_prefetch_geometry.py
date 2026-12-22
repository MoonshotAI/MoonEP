"""RDMA prefetch launch and peer-table boundaries on a single GPU."""
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import pytest
import torch
from cuda.bindings import driver as cuda
from cutlass import Int64
from cutlass.cute.runtime import make_ptr

from moonep.nccl_ffi import inspect_kernel
from moonep.rdma_prefetch import RdmaPrefetchKernel, _pipeline_layout, compiled_prefetch


@pytest.mark.parametrize('ranks,width,frame_bytes,capacity,expected', [
    (16, 8, 98304, 232448, (13, 16384, 128, 1, 5, 213632)),
    (64, 64, 98304, 232448, (7, 16384, 0, 2, 5, 232192)),
    (128, 64, 98304, 232448, (7, 16384, 128, 2, 5, 232320)),
    (140, 70, 98304, 232448, (7, 16384, 128, 2, 5, 232448)),  # Last width that fits seven stages.
    (142, 71, 98304, 232448, (6, 16384, 128, 2, 5, 199808)),
    (512, 256, 12288, 232448, (7, 12288, 128, 2, 5, 182656)),
])
def test_prefetch_ring_budget(ranks, width, frame_bytes, capacity, expected):
    assert _pipeline_layout(ranks, width, (32768,) * 3, frame_bytes, capacity, slots=1, blocks=16) == expected


def test_prefetch_peer_table_at_capacity():
    # With no local-source pointers in the table, seven stages fit exactly.
    sizes = (2 << 20,) * 3
    ring = _pipeline_layout(64, 64, sizes, 512 << 10, 232448, slots=32, blocks=16)
    assert ring == (7, 16384, 0, 2, 98, 232448)
    assert _pipeline_layout(64, 64, sizes, 512 << 10, 232447, slots=32, blocks=16)[0] == 6


def test_fused_ring_accounts_for_six_peer_tables():
    sizes = (32768,) * 6

    stages, tile, desc, payload_warps, rt_words, smem = _pipeline_layout(128, 64, sizes, sum(sizes), 232448, slots=1, blocks=16)
    base_bytes = 8 * 64 * 8
    header = ((desc + base_bytes + payload_warps * stages * 8 + rt_words * 4 + 127) // 128) * 128
    assert (stages, tile, desc, payload_warps, rt_words, smem) == (
        6, 16384, 128, 2, 5, header + payload_warps * stages * 16384,
    )
    assert _pipeline_layout(128, 64, sizes, sum(sizes), smem - 1, slots=1, blocks=16)[0] == stages - 1
    # Verify width=256 with 6 projections and row_table fits 6 stages/warp.
    ring256 = _pipeline_layout(512, 256, sizes, sum(sizes), 232448, slots=4, blocks=16)
    assert ring256[:5] == (6, 16384, 128, 2, 14) and ring256[-1] <= 232448
    # Verify fallback to payload_warps=1 when only a single 16 KiB tile fits.
    tiny = _pipeline_layout(64, 32, (32768,) * 3, 98304, 20 << 10, slots=4, blocks=16)
    assert tiny[:5] == (1, 16384, 128, 1, 14) and tiny[-1] <= (20 << 10)


@pytest.mark.parametrize("ranks,width,blocks,expected_stages,expected_pw", [
    (64, 64, 16, 6, 2),
    (64, 64, 24, 6, 2),
    (64, 8, 16, 13, 1),
    (64, 8, 24, 13, 1),
    (128, 64, 16, 6, 2),
    (128, 64, 24, 13, 1),
    (128, 64, 32, 13, 1),
    (128, 64, 64, 13, 1),
    (128, 64, 136, 13, 1),
])
def test_unified_lane_tiles_fits_all_sm_counts(ranks, width, blocks, expected_stages, expected_pw):
    sizes = (4 * 32768,) * 3 + (16384,) * 3
    frame = 512 << 10
    ring = _pipeline_layout(ranks, width, sizes, frame, 232448, slots=1, blocks=blocks)
    assert ring[0] == expected_stages and ring[1] == 16384 and ring[3] == expected_pw and ring[-1] <= 232448
    kernel = RdmaPrefetchKernel(ranks, width, ranks, 4, sizes, frame, blocks, 0, min(blocks, 4), True, ring=ring)
    assert kernel.stages == expected_stages and kernel.tile == 16384 and kernel.payload_warps == expected_pw
    assert kernel.producers == blocks * expected_pw and kernel.row_table_words == 5


def test_prefetch_ring_requires_one_stage():
    with pytest.raises(ValueError, match="One RDMA prefetch tile exceeds"):
        _pipeline_layout(142, 71, (32768,) * 3, 98304, 16384, slots=1, blocks=16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel occupancy")
def test_wide_domain_prefetch_launch_fits_device():
    # cuKernelGetFunction needs the device's primary context on this thread.
    torch.empty(1, device='cuda')
    sizes = (32768,) * 3  # BF16 gate, up and down projections, each 128 x 128.
    width = 71  # Non-power-of-two domain with a long peer table.
    args = (2 * width, width, 2 * width, 1, sizes, sum(sizes), 32, 256, 4, True)
    shape = RdmaPrefetchKernel(*args)
    native = compiled_prefetch(*args)
    assert compiled_prefetch(*args, capacity=shape.smem) is native
    with inspect_kernel(native) as function:
        status, limit = cuda.cuFuncGetAttribute(cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                               function)
        assert status == cuda.CUresult.CUDA_SUCCESS and shape.smem <= limit
        status, blocks = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(function, shape.THREADS, shape.smem)
        assert status == cuda.CUresult.CUDA_SUCCESS and blocks >= 1


class _LocalWindow:
    """Back each logical peer with a distinct 64-byte row on one GPU."""

    def __init__(self, base):
        self.base = base

    def __extract_mlir_values__(self):
        return self.base.__extract_mlir_values__()

    def __new_from_mlir_values__(self, values):
        return _LocalWindow(self.base.__new_from_mlir_values__(values))

    @cute.jit
    def lsa_pointer(self, offset, peer):
        return (self.base + peer * 8).toint() + offset

    @cute.jit
    def tensor(self, dtype, layout, *, offset=0):
        return cute.make_tensor(
            cute.make_ptr(dtype, self.base.toint() + offset, cute.AddressSpace.gmem, assumed_align=8),
            layout,
        )


class _BaseTableProbe(RdmaPrefetchKernel):
    @cute.jit
    def __call__(self, backing, output, stream):
        self.probe(backing, output).launch(grid=(1, 1, 1), block=(self.THREADS, 1, 1), stream=stream)

    @cute.kernel
    def probe(self, backing, output):
        tid = cute.arch.thread_idx()[0]
        size = cutlass.const_expr(self.base_words)
        bases = utils.SmemAllocator().allocate_tensor(Int64, cute.make_layout(size), byte_alignment=16)
        for i in cutlass.range(tid, size, self.THREADS):
            bases[i] = -1
        cute.arch.sync_threads()
        windows = ()
        for i in cutlass.range_constexpr(5):
            windows += (_LocalWindow(backing + i * self.G * 8),)
        self.init_bases(bases, windows[2:], windows[1], windows[0], tid)
        cute.arch.sync_threads()
        result = cute.make_tensor(output, cute.make_layout(size))
        for i in cutlass.range(tid, size, self.THREADS):
            result[i] = bases[i]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA peer address table")
@pytest.mark.parametrize('width', [192, 193, 256])
def test_prefetch_initializes_every_peer(width):
    probe = _BaseTableProbe(2 * width, width, 2 * width, 1, (16,) * 3, 48, 1, 0, 1, False)
    control_words = max(width * 8, probe.offsets_start // 8 + width * 3)
    backing = torch.empty((max(5 * width * 8, control_words),), dtype=torch.int64, device='cuda')
    peer = torch.arange(width, device='cuda')
    offsets = 16 * ((peer[:, None] + torch.arange(3, device='cuda')) % 4)
    start = probe.offsets_start // 8
    backing[start : start + width * 3].view(width, 3).copy_(offsets)
    assert probe.base_words == 5 * width
    output = backing.new_empty(5 * width)
    args = (make_ptr(Int64, backing.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int64, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    cute.compile(probe, *args)(*args)

    banks = backing.data_ptr() + 64 * torch.arange(5 * width, device='cuda').view(5, width)
    banks[2:] += offsets.T
    assert torch.equal(output, banks.flatten())
