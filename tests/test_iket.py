"""Check IKET role attribution and phase validation without collecting a GPU trace."""

import json
from types import SimpleNamespace

import pytest
import torch

from benchmarks import analyze_iket, profile_iket


@pytest.mark.parametrize('extra', [[], ['--max-ts-cnt-per-warp', '16384']])
def test_iket_tracker_options(tmp_path, monkeypatch, extra):
    for name, value in dict(RANK='0', WORLD_SIZE='2', LOCAL_RANK='0', MASTER_PORT='29620').items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('SMODEL_INJECTION_CONFIG', raising=False)
    monkeypatch.delenv('MOONEP_IKET_BASE_PORT', raising=False)
    calls = []
    monkeypatch.setattr(profile_iket.subprocess, 'call', lambda cmd, **kw: calls.append(cmd) or 0)
    with pytest.raises(SystemExit) as exc:
        profile_iket.main(['rank', '--output', str(tmp_path), *extra])
    assert exc.value.code == 0
    command, = calls
    assert command[command.index('profile') + 1:command.index('--postprocess')] == extra
    assert json.loads((tmp_path / 'rank000' / 'rank.json').read_text()) == dict(rank=0, world=2, local_rank=0)


def test_iket_launch_forwards_tracker_options(tmp_path, monkeypatch):
    workers = []

    def launch(args, rank_args, world, *, rank_cmd_fn):
        workers.append(rank_args)

    monkeypatch.setattr(profile_iket, 'launch_case', launch)
    profile_iket.main([
        'launch', '--local-size', '2', '--ranks-per-domain', '1', '--output', str(tmp_path),
        '--max-ts-cnt-per-warp', '16384', '--master-addr', 'example.invalid',
    ])
    rank_args, = workers
    assert 'example.invalid' not in rank_args and '--master-addr' not in rank_args
    worker = profile_iket._parser().parse_args(rank_args)
    assert worker.mode == 'rank' and worker.max_ts_cnt_per_warp == 16384 and worker.sms is None


@pytest.mark.parametrize('sms, tokens, hidden, width, pairs, lanes, acc, meta', [
    (16, 4096, 1024, 32, 2, 2, 2, 2),
    (24, 8192, 2048, 32, 1, 1, 4, 4),
    (16, 24576, 1024, 32, 2, 2, 2, 6),
    (16, 16384, 1024, 8, 1, 2, 2, 6),
    (32, 24576, 1024, 8, 1, 2, 2, 4),
    (16, 1023, 1088, 8, 1, 1, 2, 2),
])
def test_iket_warp_layouts(monkeypatch, sms, tokens, hidden, width, pairs, lanes, acc, meta):
    from moonep.rdma_combine import _combine_stages

    capacity = 192 * 1024
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda _: SimpleNamespace(shared_memory_per_block_optin=capacity))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    ranks, k, channels = 2 * width, 16, sms * 4
    transport = SimpleNamespace(lsa_size=width, num_contexts=17, _combine_signal_base=channels)
    combine = SimpleNamespace(
        channels=channels, sms=sms, lsa_multimem=False,
        _stages_for=lambda weighted: _combine_stages(hidden, tokens, k, ranks, width, channels, sms, weighted, capacity),
    )
    ctx = dict(H=hidden, S=tokens, K=k, NvS=tokens * k, R=ranks, device=0, rdma=transport,
               rdma_dispatch=SimpleNamespace(channels=channels), rdma_combine=combine)
    layouts = profile_iket._warp_layouts(ctx, ['dispatch', 'combine'], sms)
    dw = min(meta, 4)
    dispatch = ['load', 'scatter'] * pairs + ['pack'] * 4 + ['send'] * 4 + ['weights'] * dw
    payload = (['load'] + ['reduce'] * acc + ['store']) * lanes
    for profile, expected in (
        ('dispatch', dispatch),
        ('unweighted', payload + ['put'] + ['merge'] * 16),
        ('weighted', payload + ['put'] + ['weights'] * meta + ['merge'] * 16),
    ):
        warps = len(expected)
        assert analyze_iket._warp_roles(profile, warps, 16, layouts[profile], {}) == expected
        with pytest.raises(AssertionError, match='warp count mismatch'):
            analyze_iket._warp_roles(profile, warps - 1, 16, layouts[profile], {})
        # Captures taken before layout metadata was added disambiguate the
        # two 14-warp dispatch and 27-warp combine shapes from their markers.
        markers = {'put': 'put.wait_counter', 'scatter': 'phase.scatter', 'weights': 'phase.weights'}
        by_warp = {(0, w): [(0, 100, markers.get(role, ''))] for w, role in enumerate(expected)}
        assert analyze_iket._warp_roles(profile, warps, 16, None, by_warp) == expected


def test_iket_legacy_roles_and_invalid_markers():
    events = {(0, w): [(0, 100, 'dispatch')] for w in range(12)}
    assert analyze_iket._warp_roles('dispatch', 12, 16, None, events) == (
        ['send'] * 4 + ['local'] * 4 + ['recv'] * 4
    )
    with pytest.raises(AssertionError, match='phase mismatch'):
        analyze_iket._check_role('dispatch', 'pack', {'phase.scatter'}, 0, 0, 3)
    with pytest.raises(AssertionError, match='missing put.wait_counter'):
        analyze_iket._check_role('weighted', 'put', {'phase.remote'}, 0, 0, 8)


@pytest.mark.parametrize('payload_warps', [None, 1, 2])
def test_iket_fused_prefetch_pages(tmp_path, payload_warps):
    # Only warp 0 carries the payload markers, even with two payload warps.
    phases = {
        0: ('scatter', 'local', 'gather.home', 'gather.foreign'),
        2: ('send', 'send.first_ready', 'send.first_put'),
        3: ('drain', 'entry.rail'),
        4: ('receive',),
        5: ('publish',),
    }
    strings, locations, ranges = [], [], []
    for cta in range(2):
        for warp in range(6):
            locations.append(dict(ctaId=[cta, 0, 0], warpId=warp))
            names = ['prefetch', 'prefetch.entry', 'prefetch.exit',
                     'prefetch.entry.reset', 'prefetch.entry.sync', 'prefetch.entry.bases']
            if cta == 0 or warp in (0, 5):
                names.extend('prefetch.' + part for part in phases.get(warp, ()))
            for name in names:
                strings.append(name)
                for start in (100, 300):
                    ranges.append(dict(rangeNameIdx=len(strings) - 1, startTs=start, endTs=start + 100,
                                       warpLocIdxs=[len(locations) - 1]))
    launch = dict(kernelName='RdmaPrefetchKernel', gridDimX=2, gridDimY=1, gridDimZ=1,
                  blockDimX=192, blockDimY=1, blockDimZ=1, ranges=ranges)
    decoded = dict(stringTable=strings, locationTable=locations, graphLaunches={'0': [launch]})
    workload = dict(communication_ctas=2, communication_warps=6, frame_groups=1, issuer_ctas=[0],
                    prefetch_pages=2, plan=dict(origin='online_dispatch'), source_files_sha256={},
                    projections=['gate', 'up', 'down'], expert_bytes=192, projection_bytes=[64] * 3)
    if payload_warps is not None:
        workload['payload_warps'] = payload_warps
    clock = dict(rank=0, gpu_sample_ns=100, offset_ns=0, uncertainty_ns=1, workload=workload)
    args = SimpleNamespace(communication_ctas=2, world=1, stream_json=False)
    path = tmp_path / 'decoded.json'
    path.write_text(json.dumps(decoded))
    analyze_iket._analyze_prefetch(args, [(path, clock)], tmp_path)
    coverage = json.loads((tmp_path / 'coverage.json').read_text())
    assert coverage['payload_warps'] == payload_warps
    assert coverage['records'][0]['clock'] == dict(rank=0, gpu_sample_ns=100, offset_ns=0, uncertainty_ns=1)
    assert coverage['records'][0]['phase_ns']['cta1.warp0.prefetch.gather.foreign'] == 200
    # A range on the first page must not hide a missing second-page range.
    ranges.pop()
    path.write_text(json.dumps(decoded))
    with pytest.raises(AssertionError, match='one interval per prefetch page'):
        analyze_iket._analyze_prefetch(args, [(path, clock)], tmp_path)
