"""Check the RDMA gradient wave schedule for logical LSA domains on one GPU."""

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cuda.bindings import driver as cuda
from cutlass import Int32, Int64
from cutlass.cute.runtime import from_dlpack

from moonep.rdma_grad_reduce import RdmaGradReduceKernel, _rail_schedule
from moonep.planning.frame_schedule import frame_end


class _WaveCoverage(RdmaGradReduceKernel):
    @cute.jit
    def __call__(self, visits: cute.Tensor, counts: cute.Tensor, stream: cuda.CUstream):
        self.probe(visits, counts).launch(grid=(self.cohorts, 1, 1), block=(self.G, 1, 1), stream=stream)

    @cute.kernel
    def probe(self, visits: cute.Tensor, counts: cute.Tensor):
        expert, rail = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
        first = frame_end(rail, self.T, Int32(self.G))
        last = frame_end(rail + 1, self.T, Int32(self.G))
        unit = Int64(((self.T + self.G - 1) // self.G) * self.frame)
        if expert == 0 and rail == 0:
            counts[0] = self.wave_count(False, False)
        # A plan with pool returns can have more waves than a singleton.
        for mode in cutlass.range_constexpr(2):
            waves = self.wave_count(True, mode == 1)
            if expert == 0 and rail == 0:
                counts[mode + 1] = waves
            for frame in cutlass.range(first, last):
                begin = Int64(frame) * self.frame
                end = cutlass.min(Int64(sum(self.sizes)), begin + self.frame)
                count = Int32(0)
                for w in cutlass.range(waves):
                    _, lo, hi = self.interval(expert, rail, first, last, Int32(1), Int32(0), unit, w, waves)
                    count += Int32((lo <= begin) & (end <= hi))
                visits[mode, expert, frame] = count


@pytest.mark.parametrize("domains,width,blocks,size_mib,expected", [
    (1, 64, 16, 6, 1),
    (1, 64, 16, 12, 2),
    (1, 64, 16, 96, 2),
    (1, 64, 16, 97, 4),
    (1, 64, 24, 48, 2),
    (1, 64, 32, 96, 2),
    (1, 64, 32, 97, 4),
    (1, 64, 33, 96, 4),
    (1, 16, 32, 48, 4),
    (1, 17, 32, 48, 2),
    (1, 4, 16, 48, 4),
    (8, 8, 16, 48, 3),
    (8, 8, 16, 128, 4),
    (8, 8, 16, 129, 8),
    (8, 8, 24, 128, 4),
    (8, 8, 32, 128, 4),
    (8, 8, 32, 129, 8),
    (8, 8, 40, 128, 8),
    (2, 64, 24, 96, 2),
    (2, 64, 24, 97, 8),
    (2, 64, 24, 128, 8),
    (2, 64, 24, 129, 8),
    (2, 64, 40, 90, 8),
])
def test_ordered_reduction_rounds(domains, width, blocks, size_mib, expected):
    schedule = _rail_schedule(width, size_mib << 20, 512 << 10, blocks, blocks, domains)
    assert schedule.rounds == expected
    assert 1 <= schedule.singleton_rounds <= schedule.rounds


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA frame schedule")
@pytest.mark.parametrize("blocks", [16, 24, 32, 136])
@pytest.mark.parametrize("width,projection_bytes,singleton_waves", [
    (2, (20 << 20) + 16, 4),  # Four turns for one cohort, with a short final frame.
    (8, 30 << 20, 4),         # A 90 MiB expert on eight-rank rails.
    (48, 40 << 20, 3),        # Four waves would cut the second cycle short.
    (48, 48 << 20, 6),        # A payload above the small-payload threshold keeps both cycles.
    (64, 84 << 20, 8),        # One context needs two turns with four cohorts at 32 blocks.
    (80, 512, 5),             # First domain width with more cohorts than the four-wave budget.
    (128, 512, 8),            # Rail 64 owns the only frame. Expert 0 needs wave 4.
])
def test_grad_wave_coverage(blocks, width, projection_bytes, singleton_waves):
    sizes = (projection_bytes,) * 3
    frame = min(sum(sizes), 512 << 10)
    probe = _WaveCoverage(2 * width, width, 2 * width, sizes, frame, blocks, 1, 0, False)
    expected_singleton = probe.singleton_rounds
    if blocks == 32:
        assert expected_singleton == singleton_waves
    _check_wave_coverage(probe)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA frame schedule")
@pytest.mark.parametrize("blocks,normal_cohorts", [(16, 4), (24, 8), (32, 4)])
def test_short_rail_wave_coverage(blocks, normal_cohorts):
    # With two contexts, two packets cover even the longer three-frame stripes.
    sizes = (30 << 20,) * 3
    frame = 512 << 10
    probe = _WaveCoverage(128, 64, 128, sizes, frame, blocks, 2, 0, False)
    assert probe.short_rails and probe.groups == probe.cohorts == probe.rounds == 2
    _check_wave_coverage(probe)
    limited = _rail_schedule(64, sum(sizes), frame, blocks, 1)
    assert limited.pipelined and not limited.short_rails
    assert limited.contexts == 1 and limited.cohorts == normal_cohorts


def _check_wave_coverage(probe):
    visits = torch.full((2, probe.cohorts, probe.T), -1, dtype=torch.int32, device="cuda")
    counts = visits.new_empty(3)
    args = (from_dlpack(visits), from_dlpack(counts), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    cute.compile(probe, *args)(*args)
    torch.testing.assert_close(visits, torch.ones_like(visits))
    assert counts.tolist() == [1, probe.singleton_rounds, probe.rounds]
