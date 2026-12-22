import gzip
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from benchmarks import bench_comm
from benchmarks.utils.cupti_utils import DEFAULT_METRIC_KEYS, parse_metrics, resolve_metrics
from benchmarks.utils.maxvio import (
    SEED, TARGETS, calibrate, case_name, describe_workloads, max_vio, plan_filename, select_bias, workload_shapes,
)
from benchmarks.plot_pm import _metric_metadata, export_pm
from benchmarks.utils.pm_clock import clock_offset_bounds, split_clock_barriers


def test_bisection_uses_integer_expert_hits():
    # The nearest realizable peak to Max VIO 1.025 is 40 or 41 out of 80 hits.
    def sample(sigma):
        peak = min(80, 20 + round(9 * sigma))
        quotient, remainder = divmod(80 - peak, 3)
        return [peak, *(quotient + int(i < remainder) for i in range(3))]

    sigma, counts = select_bias(80, 1, 4, 1.025, sample)
    assert counts == sample(sigma)
    assert abs(max_vio(counts) - 1.025) <= 0.0250001
    assert select_bias(80, 1, 4, 0., sample) == (0., [20] * 4)
    with pytest.raises(ValueError, match='target Max VIO'):
        select_bias(80, 2, 4, 1.5, sample)


@pytest.mark.parametrize('target', TARGETS)
def test_positive_targets_stay_on_sampled_routes(target):
    draws = {}

    def sample(sigma):
        # Even the smallest positive sigma leaves a 20% observed imbalance.
        peak = min(640, 12 + round(200 * sigma))
        q, rem = divmod(640 - peak, 63)
        draws[sigma] = [peak, *(q + int(i < rem) for i in range(63))]
        return draws[sigma]

    bias, counts = select_bias(640, 1, 64, target, sample)
    assert min(draws) == 1e-12
    assert counts == draws[bias]
    assert max_vio(counts) == pytest.approx(max(0.2, target))


def test_offline_small_target_replays_seeded_samples():
    import torch
    from tests.generate_topk_routing import generate_topk_routing

    shape = (64, 2, 8, 2)
    bias, counts = calibrate(*shape, 0.01, 'cpu')
    assert bias > 0
    expected = torch.zeros(8, dtype=torch.int64)
    for rank in range(2):
        rows, _ = generate_topk_routing(*shape, bias, 'cpu', SEED, rank)
        expected += torch.bincount(rows.flatten(), minlength=8)
    assert counts == expected.tolist()


def test_default_matrix_and_saved_plan_names():
    args = Namespace(sweep=True, max_vios=None, hidden=1024, topk=8, max_vio=None, bias=None)
    assert TARGETS == (0.01, 0.2, 5.0, 10.0, 30.0)
    shapes = workload_shapes(args)
    assert shapes == [(h, k, v, None) for h in (3584, 7168) for k in (8, 16) for v in TARGETS]
    args.max_vios = '5,30'
    assert len(workload_shapes(args)) == 8
    args.max_vios = '5,5'
    with pytest.raises(ValueError, match='distinct'):
        workload_shapes(args)
    args.sweep, args.max_vios = False, None
    assert workload_shapes(args) == [(1024, 8, 0.01, None)]
    args.max_vio = 5.
    assert plan_filename(args, 128) == case_name(128, 8, 5) + '.json.gz' == 'ep128_k8_vio5.json.gz'
    args.max_vio, args.bias = None, 0.1
    assert plan_filename(args, 64) == 'ep64_k8_b0.1.json.gz'


def test_bench_comm_default_and_single_route_dry_run(capsys):
    def planned(extra):
        argv = ['launch', '--output', 'unused', '--transport', 'rdma', '--nvlink-domain-size', '2',
                '--nnodes', '2', '--local-size', '2', '--dry-run', *extra]
        bench_comm.main(argv)
        return json.loads(capsys.readouterr().out)

    defaults, _ = bench_comm.parse_workload([])
    assert (defaults.tokens, defaults.experts, defaults.hp) == (8192, 896, 3072)
    full = planned([])
    assert full['scope'] == 'core'
    assert full['resource_reuse'] == 'transport'
    assert full['save_per_rank'] is False
    assert full['nvlink_domain_size'] == 2
    assert 'hardware' not in full
    assert full['sweep_mode'] == 'shared'
    assert planned(['--save-per-rank'])['save_per_rank'] is True
    workloads = [case for launch in full['launches'] for case in launch['workloads']]
    assert [(r['hidden'], r['topk'], r['target_max_vio']) for r in workloads] == [
        (h, k, t) for h in (3584, 7168) for k in (8, 16) for t in TARGETS
    ]

    sub = planned(['--hidden', '2048', '--topk', '8'])
    assert [c for l in sub['launches'] for c in l['workloads']] == [
        dict(hidden=2048, topk=8, target_max_vio=t) for t in TARGETS
    ]
    vios = planned(['--max-vios', '5,30'])
    assert {c['target_max_vio'] for l in vios['launches'] for c in l['workloads']} == {5., 30.}
    single = planned(['--max-vio', '10'])
    assert [c for l in single['launches'] for c in l['workloads']] == [
        dict(hidden=3584, topk=16, target_max_vio=10.)
    ]
    by_bias = planned(['--bias', '0.1'])
    assert [c for l in by_bias['launches'] for c in l['workloads']] == [
        dict(hidden=3584, topk=16, bias=0.1)
    ]


def test_pm_selection_matches_public_sweep(monkeypatch, tmp_path):
    base = ['launch', '--output', str(tmp_path), '--operators', 'combine',
            '--hidden', '1024', '--topk', '4', '--max-vios', '0.2,1']
    for flags in (['--pm-cases', 'unknown'], ['--pm', '--pm-ops', 'planning']):
        with pytest.raises(SystemExit) as exc:
            bench_comm.main([*base, '--dry-run', *flags])
        assert exc.value.code == 2

    cases = []

    def capture(_, argv, world):
        worker, _ = bench_comm.parse_workload(argv)
        cases.append((worker.max_vio, worker.pm))

    monkeypatch.setattr(bench_comm, 'launch_case', capture)
    bench_comm.main([*base, '--sweep-mode', 'isolated', '--pm-cases', 'h1024_k4_vio1'])
    assert cases == [(0.2, False), (1., True)]


@pytest.mark.parametrize('slow_ranks,error', [('0,4', 'out of range'), ('1,1', 'duplicate')])
def test_bench_comm_rejects_invalid_slow_ranks(slow_ranks, error):
    args, _ = bench_comm.parse_workload(['--slow-ranks', slow_ranks])
    with pytest.raises(ValueError, match=error):
        bench_comm.validate_world(args, 4)


@pytest.mark.parametrize('scope,width,tokens,slow_ranks,reduction,headroom,expected', [
    ('global', 2, 8192, '0,1', '0.3333333333', 0, [43691, 43691, 87381, 87381]),
    ('domain', 4, 8, '0,1,4', '0.08', 1, [59, 59, 70, 70, 59, 67, 67, 66]),
])
def test_bench_comm_redistributes_group_total(scope, width, tokens, slow_ranks, reduction, headroom, expected):
    from moonep.api import _normalize_token_quotas

    args, _ = bench_comm.parse_workload([
        '--tokens', str(tokens), '--topk', '8', '--slow-ranks', slow_ranks,
        '--slow-quota-reduction', reduction, '--quota-scope', scope, '--quota-headroom', str(headroom),
    ])
    world, N = len(expected), args.tokens * args.topk
    bench_comm.validate_world(args, world)
    quotas = bench_comm._build_token_quotas(args, world, width, N)
    assert quotas == expected
    assert _normalize_token_quotas(quotas, world, N) == (tuple(expected), max(expected))


def test_bench_comm_singleton_domain_quotas():
    args, _ = bench_comm.parse_workload(['--slow-ranks', '0', '--slow-quota-reduction', '0.25'])
    with pytest.raises(ValueError, match='--quota-scope global'):
        bench_comm._build_token_quotas(args, 4, 1, 64)
    args.quota_scope = 'global'
    assert bench_comm._build_token_quotas(args, 4, 1, 64) == [48, 70, 69, 69]


@pytest.mark.parametrize('topology', [
    ['--quota-scope', 'global'], ['--transport', 'nvlink'], ['--nvlink-domain-size', '4'],
])
def test_bench_comm_dry_run_rejects_unequal_peers_of_zero_quota(capsys, topology):
    with pytest.raises(SystemExit) as exc:
        bench_comm.main([
            'launch', '--nnodes', '1', '--local-size', '4', '--node-rank', '0', '--dry-run',
            '--tokens', '8', '--topk', '8', '--slow-ranks', '0', '--slow-quota-reduction', '1',
            '--quota-headroom', '1', *topology,
        ])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert 'S=8, K=8' in error and '3 * 87 > 259' in error
    assert 'equal positive quotas' in error and '--quota-round-up' in error


@pytest.mark.parametrize('mode', ['shared', 'isolated'])
def test_bench_comm_checks_all_topks_before_launch(monkeypatch, tmp_path, capsys, mode):
    # K=8 gives [1, 21, 21, 21]. Only K=16 fails, with [1, 43, 42, 42].
    monkeypatch.setattr(bench_comm, 'launch_case', lambda *_: pytest.fail('unexpected worker launch'))
    with pytest.raises(SystemExit) as exc:
        bench_comm.main([
            'launch', '--nnodes', '1', '--local-size', '4', '--node-rank', '0', '--output', str(tmp_path),
            '--tokens', '2', '--slow-ranks', '0', '--slow-quota-reduction', '0.96',
            '--quota-scope', 'global', '--sweep-mode', mode,
        ])
    assert exc.value.code == 2
    assert 'S=2, K=16' in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_bench_comm_round_up_without_torch(monkeypatch, tmp_path):
    from moonep.api import _normalize_token_quotas

    argv = [
        '--nnodes', '1', '--local-size', '4', '--node-rank', '0', '--tokens', '8', '--topk', '8',
        '--slow-ranks', '0', '--slow-quota-reduction', '1', '--quota-scope', 'global', '--quota-round-up',
    ]
    # Preview the quotas without site-packages. Do not publish the worker command in the plan.
    output = subprocess.check_output([
        sys.executable, '-E', '-S', '-m', 'benchmarks.bench_comm', 'launch', '--dry-run', *argv,
    ], cwd=Path(__file__).resolve().parents[1])
    preview = json.loads(output)
    assert preview['token_quotas_by_topk'] == {'8': [0, 86, 86, 86]}
    assert 'command' not in preview['launches'][0]
    # Capture the actual worker arguments in memory and check their round trip.
    workers = []
    monkeypatch.setattr(bench_comm, 'launch_case', lambda _, args, world: workers.append(args))
    bench_comm.main(['launch', '--output', str(tmp_path), *argv])
    worker_args, = workers
    args, _ = bench_comm.parse_workload(worker_args)
    quotas = bench_comm._build_token_quotas(args, 4, 2, 64)
    assert quotas == [0, 86, 86, 86]
    assert _normalize_token_quotas(quotas, 4, 64) == (tuple(quotas), 86)
    args.quota_headroom = 1
    assert bench_comm._build_token_quotas(args, 4, 2, 64) == [0, 87, 87, 87]


def test_bench_comm_defers_unknown_lsa_width(capsys):
    argv = ['--tokens', '8', '--topk', '8', '--slow-ranks', '0', '--slow-quota-reduction', '0.5',
            '--ranks-per-domain', '2']
    launch = ['launch', '--nnodes', '1', '--local-size', '4', '--node-rank', '0', '--dry-run', *argv]
    bench_comm.main(launch)
    preview = json.loads(capsys.readouterr().out)
    assert preview['nvlink_domain_size'] is None
    assert preview['token_quotas_by_topk'] == {'8': None}
    with pytest.raises(SystemExit):
        bench_comm.main([*launch, '--nvlink-domain-size', '2'])
    assert '3 * 96 > 256' in capsys.readouterr().err
    args, _ = bench_comm.parse_workload(argv)
    assert bench_comm._build_token_quotas(args, 4, 4, 64) == [32, 75, 75, 74]
    with pytest.raises(ValueError, match='--quota-scope global'):
        bench_comm._build_token_quotas(args, 4, 2, 64)


def test_bench_comm_headroom_without_redistribution():
    args, _ = bench_comm.parse_workload(['--quota-headroom', '1'])
    assert bench_comm._build_token_quotas(args, 1, 1, 64) == [65]
    args.quota_headroom = 2**29
    with pytest.raises(ValueError, match='exceeds int32 max'):
        bench_comm._build_token_quotas(args, 4, None, 64)


@pytest.mark.parametrize('reuse,buffer_count,transport_count', [
    ('transport', 2, 1), ('buffer', 2, 2), ('none', len(TARGETS) + 1, len(TARGETS) + 1),
])
@pytest.mark.parametrize('width,extra,expected', [
    (4, ['--nvlink-domain-size', '4', '--ranks-per-domain', '2'], [48, 70, 69, 69, 64, 64, 64, 64]),
    (2, [], [48, 80, 64, 64]),
])
def test_bench_comm_prepares_only_physical_quotas(monkeypatch, reuse, buffer_count, transport_count,
                                                 width, extra, expected):
    from unittest.mock import Mock
    from benchmarks.utils.comm_resources import BenchResources
    from moonep.api import _normalize_token_quotas

    args, _ = bench_comm.parse_workload([
        '--tokens', '8', '--topk', '8', '--slow-ranks', '0', '--slow-quota-reduction', '0.25', *extra,
    ])
    world = len(expected)
    bench_comm.validate_world(args, world)
    transport = Mock(return_value=Mock(lsa_size=width, num_domains=world // width, enabled=True))
    buffer = Mock()
    monkeypatch.setattr('moonep.transport.CommTransport', transport)
    monkeypatch.setattr('moonep.Buffer', buffer)
    resources = BenchResources(None, world, reuse=reuse, expected_lsa_size=args.nvlink_domain_size)
    try:
        # All routing tiers of one shape, followed by a shape change.
        for case in bench_comm.resolve_cases(args)[:len(TARGETS) + 1]:
            bench_comm._prepare_case_buffer(args, resources, case, 'bf16', False)
            resources.external = object()  # Simulate registered expert pools.
            resources.finish_case()
    finally:
        resources.close()
    assert buffer.call_count == buffer.return_value.destroy.call_count == buffer_count
    assert transport.call_count == transport.return_value.destroy.call_count == transport_count
    assert buffer.return_value.release_captured_plans.call_count == (0 if reuse == 'none' else len(TARGETS) + 1)
    for call in buffer.call_args_list:
        assert call.kwargs['_shared_transport'] is transport.return_value
        quotas = call.kwargs['token_quotas']
        assert _normalize_token_quotas(quotas, world, 64)[0] == tuple(expected)


def test_nvlink_domain_size_nccl_env(capsys):
    # Node 3 owns ranks 6 and 7, both in the second four-rank domain.
    bench_comm.main([
        'launch', '--nnodes', '4', '--local-size', '2', '--node-rank', '3',
        '--nvlink-domain-size', '4', '--max-vio', '0.2', '--dry-run',
    ])
    plan = json.loads(capsys.readouterr().out)
    assert plan['world'] == 8
    assert plan['nvlink_domain_size'] == 4
    for r in ('6', '7'):
        assert plan['nccl_environment_overrides'][r]['set'] == {
            'NCCL_MNNVL_ENABLE': '1',
            'NCCL_MNNVL_CROSS_CLIQUE': '0',
            'NCCL_MNNVL_CLIQUE_ID': '1',
        }

    # Pure NVLink unsets stale clique variables.
    bench_comm.main([
        'launch', '--nnodes', '2', '--local-size', '4', '--node-rank', '0',
        '--transport', 'nvlink', '--max-vio', '0.2', '--dry-run',
    ])
    nvl_plan = json.loads(capsys.readouterr().out)
    assert set(nvl_plan['nccl_environment_overrides']['0']['unset']) == {
        'NCCL_MNNVL_CLIQUE_ID', 'NCCL_MNNVL_CROSS_CLIQUE',
    }


@pytest.mark.parametrize('profiler', [False, True])
@pytest.mark.parametrize('auto_hca', [False, True])
def test_launcher_network_settings_are_not_recorded(monkeypatch, tmp_path, auto_hca, profiler):
    from benchmarks import profile_iket

    workers = []

    def select_hca(local):
        assert auto_hca
        return dict(method='data-direct' if local == 0 else 'pci-numa',
                    selected=dict(nic=f'example-adapter-{local}'))

    def spawn(cmd, *, env, start_new_session):
        workers.append((cmd, env))
        return Namespace(poll=lambda: 0)

    monkeypatch.setenv('NCCL_IB_HCA', 'example-adapter')
    monkeypatch.setenv('NCCL_IB_DATA_DIRECT', '0')
    monkeypatch.setattr(bench_comm, '_select_hca', select_hca)
    monkeypatch.setattr(bench_comm.subprocess, 'Popen', spawn)
    launch = profile_iket.main if profiler else bench_comm.main
    launch([
        'launch', '--local-size', '2', '--nvlink-domain-size', '1', '--master-addr', 'example.invalid',
        '--output', str(tmp_path), '--hidden', '512', '--topk', '2', '--max-vio', '0.2',
        *([] if auto_hca else ['--no-auto-hca']),
    ])
    assert len(workers) == 2
    for rank, (cmd, env) in enumerate(workers):
        assert env['NCCL_IB_HCA'] == (f'=example-adapter-{rank}' if auto_hca else 'example-adapter')
        assert env['NCCL_IB_DATA_DIRECT'] == ('1' if auto_hca and rank == 0 else '0')
        assert env['MASTER_ADDR'] == 'example.invalid'
        assert env['NCCL_MNNVL_CLIQUE_ID'] == str(rank)
        assert '--master-addr' not in cmd
        assert cmd[cmd.index('--hidden') + 1] == '512'
    metadata = tmp_path / 'launch' / 'node00'
    assert json.loads((metadata / 'complete.json').read_text())['valid']
    for path in metadata.glob('*.json'):
        text = path.read_text()
        for value in ('example-adapter', 'example.invalid', str(tmp_path), 'command', 'NCCL_'):
            assert value not in text


def test_auto_transport_explains_how_to_skip_adapter_selection(monkeypatch, tmp_path):
    def unavailable(local):
        raise bench_comm.subprocess.CalledProcessError(1, ['selector'])

    monkeypatch.setattr(bench_comm, '_select_hca', unavailable)
    with pytest.raises(RuntimeError, match='--no-auto-hca'):
        bench_comm.main(['launch', '--output', str(tmp_path), '--max-vio', '0.2'])


def test_pcie_metric_resolution():
    assert parse_metrics('rx,tx,pcie_read,pcie_write') == ['rx', 'tx', 'rdma_tx', 'rdma_rx']
    assert parse_metrics('nvlink_rx,nvlink_tx') == ['rx', 'tx']
    for invalid in ('unsupported_tx', 'pcie_read,rdma_tx', ''):
        with pytest.raises(ValueError, match='Choose distinct metrics'):
            parse_metrics(invalid)
    metrics, meta = resolve_metrics(DEFAULT_METRIC_KEYS)
    assert metrics['rdma_tx'] == 'pcie__read_bytes.sum'
    assert metrics['rdma_rx'] == 'pcie__write_bytes.sum'
    assert meta['rdma_tx']['label'] == 'RDMA proxy TX (PCIe read)'
    assert meta['rdma_rx']['label'] == 'RDMA proxy RX (PCIe write)'
    assert _metric_metadata(DEFAULT_METRIC_KEYS, meta) == meta
    with pytest.raises(ValueError, match='Unsupported PM metric'):
        _metric_metadata(['unknown'], {'unknown': 'pcie__read_bytes.sum'})


@pytest.mark.parametrize('counter', ['unrecognized_counter', 'pcie__write_bytes.sum'])
def test_pm_rejects_unrecognized_or_mismatched_counters(counter):
    with pytest.raises(ValueError, match='Unsupported PM counter'):
        _metric_metadata(['rdma_tx'], {'rdma_tx': counter})
    with pytest.raises(ValueError, match='Unsupported PM counter'):
        _metric_metadata(['rdma_tx'], {'rdma_tx': dict(cupti_name=counter, label='ignored')})


@pytest.mark.parametrize(('schema', 'alignment'), [
    (3, 'rank-start'), (4, 'rank-start'), (4, 'readiness-end'), (4, 'rank0-clock'),
])
def test_plot_pm_export_clock_origins(tmp_path: Path, schema, alignment):
    cupti_metrics, metric_meta = resolve_metrics(['rx', 'tx', 'rdma_tx', 'rdma_rx'])
    # Legacy inputs can carry device-specific labels and fully qualified names.
    for key in ('rdma_tx', 'rdma_rx'):
        cupti_metrics[key] = 'PCI.TriageCompute.' + cupti_metrics[key]
        metric_meta[key].update(cupti_name=cupti_metrics[key], label='private-label')
    metric_order = list(cupti_metrics.keys())
    pm_dir = tmp_path / 'cases' / 'h1024_k4_vio0.2' / 'dispatch_fwd_core' / 'pm'
    pm_dir.mkdir(parents=True)
    # 5 contiguous 10 us intervals covering kernel [100_000, 130_000]
    samples = [
        [90_000, 100_000, 0.0, 0.0, 0.0, 0.0],
        [100_000, 110_000, 1e6, 2e6, 3e5, 4e5],
        [110_000, 120_000, 1.5e6, 2.5e6, 3.5e5, 4.5e5],
        [120_000, 130_000, 1e6, 1e6, 2e5, 2e5],
        [130_000, 140_000, 0.0, 0.0, 0.0, 0.0],
    ]
    for rank in range(2):
        # The peer's clock has an unrelated epoch. Its real workload starts 10 us early.
        clock_shift = rank * 2**60
        shift = clock_shift - rank * 10_000
        events = [dict(kind=0, start=100_000 + shift, end=130_000 + shift, name='unrelated_barrier_impl')]
        if alignment == 'readiness-end':
            events[0]['start'] += 10_000
            events.insert(0, dict(kind=0, start=100_000 + shift, end=110_000 + shift, name='inter_rank_sync'))
        rec = dict(
            schema=schema, check='PASS', rank=rank, world=2, ranks_per_domain=1,
            operator='dispatch_fwd', scope_mode='core',
            config=dict(hidden=1024, topk=4, max_vio=0.2, output=str(tmp_path)),
            hardware=dict(hostname='example.invalid', gpu_name='private-device'),
            interval_ns=10000, passes=1, sampling_mode='simultaneous', timestamp_domain='gpu',
            metric_order=metric_order, metrics=metric_meta,
            kernel_us=30.0, activity_records=events,
            samples=[[a + shift, b + shift, *values] for a, b, *values in samples],
        )
        if alignment == 'rank0-clock':
            rec['clock_calibration'] = dict(
                capture_id='same-replay',
                before=[[clock_shift + 40_000, clock_shift + 45_000], [clock_shift + 60_000, clock_shift + 63_000]],
                after=[[clock_shift + 160_000, clock_shift + 165_000], [clock_shift + 180_000, clock_shift + 185_000]],
            )
        if schema == 3:
            rec['metrics'] = cupti_metrics
            rec['samples'] = [
                dict(start_ns=a, end_ns=b, values=dict(zip(metric_order, values)))
                for a, b, *values in rec['samples']
            ]
        with gzip.open(pm_dir / f'rank{rank}.json.gz', 'wt') as f:
            json.dump(rec, f)

    out = tmp_path / 'report'
    meta = export_pm(pm_dir, out)
    assert meta['verified'] is True
    assert 'hardware' not in meta
    assert meta['config'] == dict(hidden=1024, topk=4, max_vio=0.2)
    assert str(tmp_path) not in json.dumps(meta)
    assert meta['metrics_meta']['rdma_tx']['cupti_name'] == 'pcie__read_bytes.sum'
    assert meta['metrics_meta']['rdma_rx']['label'] == 'RDMA proxy RX (PCIe write)'
    for path in out.iterdir():
        text = gzip.decompress(path.read_bytes()).decode() if path.suffix == '.gz' else path.read_text()
        for value in ('example.invalid', 'private-label', 'private-device'):
            assert value not in text
    assert (out / 'verification.json').exists()
    assert (out / 'summary.json').exists()
    assert (out / 'pm_samples.json.gz').exists()
    assert (out / 'counters.csv').exists()
    assert meta['alignment']['method'] == alignment
    with gzip.open(out / 'pm_samples.json.gz', 'rt') as f:
        traces = json.load(f)['ranks']
    peer = traces['1']
    assert [b[2:] for b in peer['bins']] == [b[2:] for b in traces['0']['bins']]
    assert peer['bins'][0][0] == 2**60 + 90_000
    assert peer['start_ns'] - peer['origin_ns'] == (0 if alignment == 'rank-start' else -10_000)
    if alignment == 'rank0-clock':
        rs = json.loads((out / 'summary.json').read_text())['ranks']
        assert rs['0']['clock_offset_bounds_ns'] == [0, 0]
        assert rs['1']['clock_offset_bounds_ns'] == [-2**60 - 3000, -2**60 + 3000]
        assert meta['alignment']['max_uncertainty_ns'] == 3000
        del rec['clock_calibration']
        with gzip.open(pm_dir / 'rank1.json.gz', 'wt') as f:
            json.dump(rec, f)
        with pytest.raises(ValueError, match='mixed calibrated and uncalibrated'):
            export_pm(pm_dir, tmp_path / 'mixed')


def test_pm_clock_rejects_mismatched_replays_and_clock_steps():
    root = dict(capture_id='a', before=[[10, 20], [30, 40]], after=[[100, 110], [120, 130]])
    window = dict(start=50, end=90)
    with pytest.raises(ValueError, match='different capture'):
        clock_offset_bounds(root, dict(root, capture_id='b'), window, 1)
    with pytest.raises(ValueError, match='no common GPU clock offset'):
        clock_offset_bounds(root, dict(root, after=[[200, 210], [220, 230]]), window, 1)


def test_pm_clock_bracket_uses_only_calibration_graph_nodes():
    names = ['sync', 'sync', 'sync', 'copy', 'compute', 'sync', 'sync']
    records = [dict(start=1000 + i * 100, end=1110 + i * 100, graph=1 if i < 5 else 2,
                    graph_node=(i + 1) if i < 5 else (i - 4), context=1, stream=3 if i < 5 else 7,
                    name=name, kind=int(name == 'copy'), device=0) for i, name in enumerate(names)]
    workload, clock = split_clock_barriers([dict(records[0], graph=0), *records], 'one-replay')
    assert workload == records[2:-2]
    # CUPTI start/end timestamps of adjacent same-stream nodes may overlap.
    assert clock_offset_bounds(clock, clock, dict(start=workload[0]['start'], end=workload[-1]['end']), 0) == [0, 0]
    with pytest.raises(ValueError, match='separate post-workload'):
        split_clock_barriers([dict(r, graph=1) for r in records], 'one-replay')
    with pytest.raises(ValueError, match='distinct graph nodes'):
        split_clock_barriers(records[:3] + [dict(records[0], start=1240, end=1260)] + records[3:], 'one-replay')


def test_bench_comm_mxfp8_dispatch(capsys):
    bench_comm.main([
        'launch', '--transport', 'rdma', '--nvlink-domain-size', '2', '--nnodes', '2', '--local-size', '2',
        '--operators', 'dispatch_fwd,dispatch_mxfp8', '--scope', 'both', '--dry-run',
    ])
    plan = json.loads(capsys.readouterr().out)
    assert plan['operators'] == ['dispatch_fwd', 'dispatch_mxfp8']
    assert plan['scope'] == 'both'
    assert 'dispatch_mxfp8' in bench_comm.parse_operators('all')
    assert bench_comm.parse_operators('dispatch') == ['dispatch_fwd', 'dispatch_bwd']
    assert bench_comm._group_ops_by_weight_dtype(plan['operators']) == [('bf16', plan['operators'])]
    assert bench_comm._api_owns_presync('dispatch_mxfp8', 'api')
    assert not bench_comm._api_owns_presync('dispatch_mxfp8', 'core')
    with pytest.raises(SystemExit):
        bench_comm.main(['launch', '--operators', 'dispatch_mxfp8', '--hidden', '1096', '--dry-run'])


@pytest.mark.parametrize('h,scale_cols', [(128, 4), (1088, 36)])
def test_bench_comm_mxfp8_payload(h, scale_cols):
    import torch

    tokens = torch.arange(129)
    tokens[32:35] = torch.tensor([254, 254**2, 254**3])  # Exercise each higher digit in isolation.
    tokens[64] = 64 * 32768  # EP128, rank 64, local token 0.
    tokens[96] = 1 << 30
    tokens[128] = tokens[0]
    hidden = bench_comm._token_tags(tokens, h)
    hidden[127].zero_()
    data, scales = bench_comm._mxfp8_input(hidden)
    assert data.dtype == torch.float8_e4m3fn and torch.equal(data.float(), hidden.float())
    assert scales.dtype == torch.uint8 and scales.shape == (256, scale_cols)
    rows = scales.view(2, scale_cols // 4, 32, 4, 4).transpose(1, 3).reshape(scales.shape)
    # Both payloads must distinguish token 0 from token 4 and rank 64's token 0.
    assert data[:127].view(torch.uint8).unique(dim=0).size(0) == 127
    assert rows[:127].unique(dim=0).size(0) == 127
    valid = rows[:127, :h // 32]
    assert ((valid > 0) & (valid < 255)).all()
    assert (valid[0, 1::4] != valid[32, 1::4]).all()
    assert valid[0].unique().numel() == h // 32
    assert not rows[127].any() and torch.equal(rows[128], rows[0])
    assert not rows[129:].any() and not rows[:, h // 32:].any()
    # Only valid scale bytes count towards logical bandwidth.
    assert bench_comm._dispatch_logical_bytes(129, h, 4, is_mx=True) == 129 * 4 * (h + h // 32)
    assert bench_comm._dispatch_logical_bytes(129, h, 4, is_mx=False) == 129 * 4 * h * 2


@pytest.mark.parametrize('tokens,topk', [(496, 4), (1, 32)])
def test_bench_comm_route_weight_tags(tokens, topk):
    import torch

    # The old modulo-31 weights repeated across ranks at S=496 and across
    # choices 0 and 31 of the same token at K=32.
    world = 4
    for rank in range(world):
        tags, = bench_comm._route_weight_tags(rank, world, tokens, topk, 'cpu')
        start = rank * tokens * topk + 1
        expected = torch.arange(start, start + tokens * topk).view(tokens, topk)
        assert tags.dtype == torch.float32 and torch.equal(tags, expected)


def test_bench_comm_route_weight_tags_fp32_boundary():
    import torch

    # Exactly 2**24 routes still fit in one pass. Above that limit even
    # rank 0 needs a second pass, and a carry can occur within a rank.
    last, = bench_comm._route_weight_tags(127, 128, 4096, 32, 'cpu')
    assert last[-1, -1] == 2**24
    low0, high0 = bench_comm._route_weight_tags(0, 129, 4095, 32, 'cpu')
    low, high = bench_comm._route_weight_tags(128, 129, 4095, 32, 'cpu')
    assert all(t.dtype == torch.float32 for t in (low0, high0, low, high))
    assert (high0 == 1).all() and (high[:128] == 1).all() and (high[128:] == 2).all()
    assert low[127, -1] == 2**24
    assert torch.equal(low[128:], low0[:-128])


def test_bench_comm_quantized_prefetch_operators():
    from benchmarks.bench_comm import _group_ops_by_weight_dtype, parse_operators

    assert parse_operators('prefetch_all') == ['prefetch', 'prefetch_mxfp8', 'prefetch_mxfp4']
    assert 'prefetch_mxfp8' in parse_operators('all')
    assert 'prefetch_mxfp4' not in parse_operators('all')
    assert parse_operators('prefetch_mxfp4') == ['prefetch_mxfp4']
    grouped = _group_ops_by_weight_dtype(parse_operators('dispatch_fwd,prefetch,prefetch_mxfp8,prefetch_mxfp4'))
    assert grouped == [
        ('bf16', ['dispatch_fwd', 'prefetch']),
        ('mxfp8', ['prefetch_mxfp8']),
        ('mxfp4', ['prefetch_mxfp4']),
    ]


def test_profile_iket_prefetch_dry_run(capsys):
    from benchmarks import profile_iket

    profile_iket.main([
        'launch', '--operators', 'prefetch', '--nvlink-domain-size', '2',
        '--nnodes', '2', '--local-size', '2', '--node-rank', '0',
        '--max-vio', '0.2', '--output', 'unused', '--dry-run',
    ])
    envs = json.loads(capsys.readouterr().out)['nccl_environment_overrides']
    assert {r: env['NCCL_MNNVL_CLIQUE_ID'] for r, env in envs.items()} == {'0': '0', '1': '0'}


def test_profile_iket_rejects_max_vios(tmp_path: Path):
    from benchmarks import profile_iket

    with pytest.raises(SystemExit) as exc:
        profile_iket.main([
            'launch', '--operators', 'dispatch,combine',
            '--max-vios', '5,30', '--output', str(tmp_path),
        ])
    assert exc.value.code == 2


def test_profile_iket_dry_run_omits_runtime_arguments(capsys, tmp_path):
    from benchmarks import profile_iket

    profile_iket.main([
        'launch', '--operators', 'prefetch', '--output', str(tmp_path), '--master-addr', 'example.invalid',
        '--local-size', '2', '--nvlink-domain-size', '1', '--dry-run',
    ])
    output = capsys.readouterr().out
    assert 'example.invalid' not in output and str(tmp_path) not in output
    assert json.loads(output)['world'] == 2


def test_analyze_iket_workers_share_time_origin(tmp_path, monkeypatch):
    from benchmarks import analyze_iket

    # The raw GPU clocks show identical samples, but rank 1's calibration
    # places the same timestamp 500 ns later on the common time axis.
    sample = 2_000_000_000
    warps = 10
    decoded = tmp_path / 'decoded.json'
    decoded.write_text(json.dumps(dict(
        stringTable=['dispatch', 'phase.send', 'copy'],
        locationTable=[dict(ctaId=[0, 0, 0], warpId=w) for w in range(warps)],
        graphLaunches={'0': [dict(
            kernelName='dispatch', gridDimX=1, gridDimY=1, gridDimZ=1,
            blockDimX=32 * warps, blockDimY=1, blockDimZ=1,
            ranges=[dict(rangeNameIdx=0, startTs=sample + 100, endTs=sample + 200,
                         warpLocIdxs=list(range(warps))),
                    dict(rangeNameIdx=1, startTs=sample + 110, endTs=sample + 150, warpLocIdxs=[0]),
                    dict(rangeNameIdx=2, startTs=sample + 140, endTs=sample + 160, warpLocIdxs=[0])],
        )]},
    )))

    def read_rank(root, rank, world):
        return decoded, dict(
            rank=rank, offset_ns=500 * rank, gpu_sample_ns=sample, uncertainty_ns=1,
            workload=dict(operators=['dispatch'], source_sha256='same', communication_ctas=1, dispatch_ctas=1),
        )

    def run_worker(cmd, **kwargs):
        assert cmd[1:3] == ['-m', 'benchmarks.analyze_iket']
        analyze_iket.main(cmd[3:])

    monkeypatch.setattr(analyze_iket, 'read_rank', read_rank)
    monkeypatch.setattr(analyze_iket.subprocess, 'run', run_worker)
    analyze_iket.main([str(tmp_path), '--world', '2'])
    summaries = [
        json.loads((tmp_path / 'perfetto' / f'rank{rank:03d}' / 'dispatch.pftrace.gz.summary.json').read_text())
        for rank in range(2)
    ]
    assert summaries[0]['origin_ns'] == summaries[1]['origin_ns']
    assert summaries[1]['warps'][0]['start_ns'] - summaries[0]['warps'][0]['start_ns'] == 500
    for summary in summaries:
        warp = summary['warps'][0]
        crossing, = warp['boundary_crossings']
        assert [crossing['start_ns'], crossing['end_ns']] == warp['bounds_ns']['copy']


def test_analyze_iket_rejects_rank_for_prefetch(tmp_path: Path):
    from benchmarks import analyze_iket

    rank_dir = tmp_path / 'rank000'
    (rank_dir / 'profile' / 'iket' / 'pid_1').mkdir(parents=True)
    (rank_dir / 'rank.json').write_text(json.dumps(dict(rank=0, world=2)))
    (rank_dir / 'exit.json').write_text(json.dumps(dict(exit_code=0)))
    (rank_dir / 'profile' / 'iket' / 'pid_1' / 'iket.decoded_results.json').write_text('{}')
    clock = dict(
        rank=0, world=2, pid=1,
        gpu_sample_ns=100, gpu_to_root_ns=[10, 20],
    )
    (rank_dir / 'clock-rank0-pid1-before.json').write_text(json.dumps(clock))
    (rank_dir / 'clock-rank0-pid1-after.json').write_text(json.dumps(clock))
    (rank_dir / 'workload-pid1.json').write_text(
        json.dumps(dict(rank=0, world=2, graph_correctness=True, operators=['prefetch']))
    )

    with pytest.raises(ValueError, match='--rank is not supported for prefetch'):
        analyze_iket.main([str(tmp_path), '--rank', '0'])


def test_analyze_iket_checks_communication_ctas_for_prefetch(tmp_path: Path):
    from benchmarks import analyze_iket

    for rank in range(2):
        rank_dir = tmp_path / f'rank{rank:03d}'
        (rank_dir / 'profile' / 'iket' / 'pid_1').mkdir(parents=True)
        (rank_dir / 'rank.json').write_text(json.dumps(dict(rank=rank, world=2)))
        (rank_dir / 'exit.json').write_text(json.dumps(dict(exit_code=0)))
        (rank_dir / 'profile' / 'iket' / 'pid_1' / 'iket.decoded_results.json').write_text('{}')
        clock = dict(
            rank=rank, world=2, pid=1,
            gpu_sample_ns=100, gpu_to_root_ns=[10, 20],
        )
        (rank_dir / f'clock-rank{rank}-pid1-before.json').write_text(json.dumps(clock))
        (rank_dir / f'clock-rank{rank}-pid1-after.json').write_text(json.dumps(clock))
        (rank_dir / 'workload-pid1.json').write_text(
            json.dumps(dict(
                rank=rank, world=2, graph_correctness=True,
                operators=['prefetch'], communication_ctas=32,
            ))
        )

    with pytest.raises(AssertionError, match='Launch budget mismatch'):
        analyze_iket.main([str(tmp_path), '--communication-ctas', '16'])


@pytest.mark.parametrize(
    ('ctas', 'groups', 'issuer_ctas', 'expected_issuers'),
    [
        (5, 3, [0, 1, 2], [0, 1, 2]),
        (4, 2, None, [0, 2]),
    ],
)
def test_analyze_iket_prefetch_issuer_ctas(tmp_path: Path, ctas: int, groups: int, issuer_ctas, expected_issuers):
    from benchmarks import analyze_iket

    warps = 6
    string_table = []
    name_idx = {}

    def intern(name: str) -> int:
        if name not in name_idx:
            name_idx[name] = len(string_table)
            string_table.append(name)
        return name_idx[name]

    locations = []
    ranges = []
    issuer_set = set(expected_issuers)
    for cta in range(ctas):
        for warp in range(warps):
            loc_idx = len(locations)
            locations.append(dict(ctaId=[cta, 0, 0], warpId=warp))
            phases = ['prefetch', 'prefetch.entry', 'prefetch.exit']
            if warp == 0:
                phases.extend(('prefetch.load', 'prefetch.scatter', 'prefetch.local', 'prefetch.gather'))
            elif warp == 1:
                phases.append('prefetch.store')
            elif warp == 5:
                phases.append('prefetch.publish')
            elif cta in issuer_set:
                phases.append({2: 'prefetch.send', 3: 'prefetch.drain', 4: 'prefetch.receive'}[warp])
            for name in phases:
                ranges.append(dict(rangeNameIdx=intern(name), startTs=100, endTs=200, warpLocIdxs=[loc_idx]))

    decoded = dict(
        stringTable=string_table,
        locationTable=locations,
        graphLaunches={
            '0': [
                dict(
                    kernelName='rdma_prefetch_kernel',
                    gridDimX=ctas, gridDimY=1, gridDimZ=1,
                    blockDimX=warps * 32, blockDimY=1, blockDimZ=1,
                    ranges=ranges,
                )
            ]
        },
    )

    run_dir = tmp_path / 'run'
    out_dir = tmp_path / 'out'
    rank_dir = run_dir / 'rank000'
    (rank_dir / 'profile' / 'iket' / 'pid_1').mkdir(parents=True)
    (rank_dir / 'rank.json').write_text(json.dumps(dict(rank=0, world=1)))
    (rank_dir / 'exit.json').write_text(json.dumps(dict(exit_code=0)))
    (rank_dir / 'profile' / 'iket' / 'pid_1' / 'iket.decoded_results.json').write_text(json.dumps(decoded))
    clock = dict(rank=0, world=1, pid=1, hostname='example.invalid', gpu_sample_ns=100, gpu_to_root_ns=[10, 20])
    (rank_dir / 'clock-rank0-pid1-before.json').write_text(json.dumps(clock))
    (rank_dir / 'clock-rank0-pid1-after.json').write_text(json.dumps(clock))
    workload = dict(
        rank=0,
        world=1,
        graph_correctness=True,
        operators=['prefetch'],
        communication_ctas=ctas,
        communication_warps=warps,
        frame_groups=groups,
        prefetch_pages=1,
        projections=['gate', 'up', 'down'],
        projection_bytes=[64, 64, 64],
        expert_bytes=192,
        plan=dict(origin='online_dispatch', lsa_size=1, num_domains=1),
        source_files_sha256={'moonep/rdma_prefetch.py': 'deadbeef'},
    )
    if issuer_ctas is not None:
        workload['issuer_ctas'] = issuer_ctas
    (rank_dir / 'workload-pid1.json').write_text(json.dumps(workload))

    analyze_iket.main([str(run_dir), '--output', str(out_dir)])
    coverage = json.loads((out_dir / 'coverage.json').read_text())
    assert coverage['verified'] is True
    assert coverage['frame_groups'] == groups
    assert coverage['issuer_ctas'] == expected_issuers
    assert 'example.invalid' not in json.dumps(coverage)
    assert coverage['records'][0]['clock'] == dict(rank=0, gpu_sample_ns=100, offset_ns=15, uncertainty_ns=5)


def test_mx_scale_shape_padding():
    from benchmarks.utils.comm_resources import _mx_scale_shape

    # Pad rows to 128 and scale columns to four for both matrix orientations.
    assert _mx_scale_shape(1024, 1088) == (1024, 36)
    assert _mx_scale_shape(1088, 1024) == (1152, 32)
    assert _mx_scale_shape(1536, 2048) == (1536, 64)
    assert _mx_scale_shape(2048, 1536) == (2048, 48)


@pytest.mark.parametrize('route,mode,ncases', [
    (['--max-vio', '5'], 'shared', 1),
    (['--bias', '0.1'], 'isolated', 1),
    (['--max-vios', '0.01,5'], 'isolated', 8),
    (['--hidden', '2048', '--max-vios', '0.2,5'], 'shared', 4),
])
def test_route_rank_commands(monkeypatch, tmp_path, capsys, route, mode, ncases):
    argv = ['--sweep-mode', mode, '--output', str(tmp_path), *route]
    args, _ = bench_comm.parse_workload(argv, for_launch=True)
    bench_comm.main(['launch', '--dry-run', *argv])
    plan = json.loads(capsys.readouterr().out)
    launches = plan['launches']
    assert plan['sweep_mode'] == (mode if ncases > 1 else None)
    assert len(launches) == (ncases if mode == 'isolated' else 1)
    assert all(set(launch) == {'workloads'} for launch in launches)

    # Keep output paths, ports and worker commands out of the saved plan.
    workers = []
    monkeypatch.setattr(bench_comm, 'launch_case', lambda case, cmd, world: workers.append((case, cmd)))
    bench_comm.main(['launch', *argv])
    assert len({case.output for case, _ in workers}) == len(launches)
    assert len({case.master_port for case, _ in workers}) == len(launches)
    cases = []
    for launch, (_, cmd) in zip(launches, workers, strict=True):
        rank, _ = bench_comm.parse_workload(cmd)
        assert describe_workloads(rank) == launch['workloads']
        cases.extend(bench_comm.resolve_cases(rank))
    assert len(cases) == ncases
    assert cases == bench_comm.resolve_cases(args)


@pytest.mark.parametrize('mode', ['shared', 'isolated'])
def test_calibration_is_decided_after_launch(monkeypatch, tmp_path, mode):
    workers = []
    monkeypatch.setattr(bench_comm, 'launch_case', lambda case, cmd, world: workers.append(cmd))

    def launches(node):
        workers.clear()
        bench_comm.main(['launch', '--output', str(tmp_path / 'out'), '--sweep-mode', mode,
                         '--nnodes', '2', '--local-size', '1', '--node-rank', str(node),
                         '--max-vio', '0', '--routing-dir', str(tmp_path)])
        return list(workers)

    first = launches(0)
    # A file appearing between node launches must not change any rank command.
    (tmp_path / 'ep2_k16_vio0.json').write_text(json.dumps(dict(tokens=1024, experts=128)))
    assert launches(1) == first
    for cmd in first:
        args, _ = bench_comm.parse_workload(cmd)
        for case in bench_comm.resolve_cases(args):
            route = bench_comm._case_routing_args(args, case)
            assert route.routing_dir == tmp_path


def _check_calibration(rank, tmp_path):
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    from tests.generate_topk_routing import generate_topk_routing

    torch.cuda.set_device(rank)
    directory = tmp_path / str(rank)
    directory.mkdir()
    path = directory / (case_name(2, 4, 0) + '.json')
    spec = dict(ranks=2, tokens=1024, experts=128, topk=4, seed=1234, capacity=4096,
                target_maxvio=0, maxvio=0, bias=0, counts=[64] * 128)
    cache = {}

    def generate(group=None):
        args, _ = bench_comm.parse_workload(['--tokens', '1024', '--experts', '128', '--topk', '4',
                                             '--max-vio', '0',
                                             '--routing-dir', str(directory)])
        case = bench_comm.resolve_cases(args)[0]
        route = bench_comm._case_routing_args(args, case)
        _, _, total = bench_comm.generate_case(route, 2, rank, group=group, cache=cache)
        assert total.tolist() == spec['counts']
        return route.routing_source

    dist.init_process_group('gloo', init_method=(tmp_path / 'store').as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        # Only the non-reader sees a file. Both ranks must receive the failure.
        if rank == 1:
            path.write_text(json.dumps(spec))
        with pytest.raises(FileNotFoundError):
            generate()

        # Publish on rank 0 and remove the other copy while reusing the cache.
        if rank == 0:
            path.write_text(json.dumps(spec))
        else:
            path.unlink()
        assert generate() == 'file'
        assert generate() == 'file'
        assert len(cache) == 1
        assert generate(dist.new_group(backend='gloo')) == 'file'
        assert len(cache) == 2

        # Global rank 1 uses rank 0's draw in the singleton EP group.
        singleton = dist.new_group(ranks=[1], backend='gloo')
        if rank == 1:
            args = Namespace(tokens=512, topk=2, experts=8, max_vio=0.01, bias=None, routing_dir=None)
            rows, _, total = bench_comm.generate_case(args, 1, rank, group=singleton, cache=cache)
            bias, counts = calibrate(512, 2, 8, 1, 0.01, 'cuda')
            assert args.bias == bias > 0 and total.tolist() == counts
            assert args.realized_max_vio == max_vio(counts)
            assert torch.equal(rows, generate_topk_routing(512, 2, 8, 1, bias, 'cuda', SEED, 0)[0])
            snapshot = dict(ranks=1, tokens=512, topk=2, experts=8, capacity=1024, seed=SEED,
                            target_maxvio=0.01, bias=bias, counts=counts, maxvio=max_vio(counts))
            saved = directory / (case_name(1, 2, 0.01) + '.json')
            saved.write_text(json.dumps(snapshot))
            args.routing_dir = directory
            replayed, _, _ = bench_comm.generate_case(args, 1, rank, group=singleton, cache=cache)
            assert args.routing_source == 'file' and torch.equal(rows, replayed)

            # A positive target must not silently replay a round-robin snapshot.
            saved.write_text(json.dumps(dict(snapshot, bias=0, counts=[128] * 8, maxvio=0)))
            with pytest.raises(ValueError, match='Regenerate'):
                bench_comm.generate_case(args, 1, rank, group=singleton, cache=cache)
            args.routing_dir, args.max_vio, args.bias = None, None, 0
            explicit, _, _ = bench_comm.generate_case(args, 1, rank, group=singleton, cache=cache)
            assert args.routing_source == 'bias'
            assert torch.equal(explicit, generate_topk_routing(512, 2, 8, 1, 0, 'cuda', SEED, 0)[0])

        # Reject old adjusted routes on every rank, even after a cache hit.
        if rank == 0:
            path.write_text(json.dumps(dict(spec, balanced=True)))
        with pytest.raises(ValueError, match='Regenerate'):
            generate()

        # Replacing a file at the same path must invalidate the cached result.
        if rank == 0:
            counts = [63, 65] + spec['counts'][2:]
            path.write_text(json.dumps(dict(spec, counts=counts, maxvio=max_vio(counts))))
        with pytest.raises(ValueError, match='timed global counts differ'):
            generate()
        if rank == 0:
            path.write_text(json.dumps(dict(spec, experts=256)))
        with pytest.raises(ValueError, match='routing workload differs'):
            generate()
        if rank == 0:
            path.write_text('{')
        with pytest.raises(json.JSONDecodeError):
            generate()
    finally:
        dist.destroy_process_group()


def test_calibration_consensus(tmp_path):
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip('requires two CUDA devices for rank-local route generation')
    torch.multiprocessing.spawn(_check_calibration, args=(tmp_path,), nprocs=2)


def test_benchmark_reports_per_operator_contexts():
    ctx = dict(planner=Namespace(histogram=Namespace(gin_teams=7)),
               prefetch=Namespace(groups=12), grad_reduce=Namespace(groups=4))
    buf = Namespace(rdma_enabled=True, num_contexts=17, combine_num_contexts=24, _require_ctx=lambda: ctx)
    ops = ['planning', 'dispatch_fwd', 'combine_fwd', 'combine_bwd', 'prefetch_mxfp8', 'grad_reduce']
    assert [bench_comm._operator_contexts(buf, op) for op in ops] == [7, 17, 24, 24, 12, 4]
    buf.rdma_enabled = False
    assert all(bench_comm._operator_contexts(buf, op) == 0 for op in ops)


def test_multi_ep_plan_and_local_ops(capsys):
    bench_comm.main(['launch', '--local-size', '4', '--ep', '2,4', '--dry-run',
                     '--transport', 'nvlink', '--slow-ranks', '0', '--slow-quota-reduction', '0.25'])
    plan = json.loads(capsys.readouterr().out)
    assert plan['ep_sizes'] == [2, 4]
    launch, = plan['launches']
    assert [c['name'] for c in launch['workloads']] == [
        f'ep{ep}_h{h}_k{k}_vio{t:g}' for ep in (2, 4)
        for h in (3584, 7168) for k in (8, 16) for t in TARGETS
    ]
    for ep in (2, 4):
        for k in (8, 16):
            quotas = plan['token_quotas_by_ep'][str(ep)][str(k)]
            assert len(quotas) == ep and sum(quotas) == ep * 8192 * k
    local = ['dispatch_epilogue', 'combine_prologue']
    assert bench_comm.parse_operators('dedup,combine_prologue,dispatch_epilogue') == local
    for op in local:
        assert plan['operators'].count(op) == 1
        assert bench_comm._scopes(op, 16, 'both') == ('core',)
        assert not bench_comm._scopes(op, 1, 'core')
    assert bench_comm._scopes('planning', 16, 'both') == ('core',)
    assert bench_comm._scopes('dispatch_fwd', 16, 'both') == ('core', 'api')


@pytest.mark.parametrize('flags', [
    ['--ep', '0,4'], ['--ep', '2,2'], ['--ep', '4,8'], ['--ep', '2,'],
    ['--ep', '2,3'], ['--ep', '2,4', '--slow-ranks', '2'],
    ['--ep', '2,4', '--transport', 'rdma', '--nvlink-domain-size', '2'],
    ['--ep', '2,4', '--topk', '1', '--operators', 'dedup'],
])
def test_invalid_prefix_rejected_before_launch(flags, monkeypatch, tmp_path):
    monkeypatch.setattr(bench_comm, 'launch_case', lambda *_: pytest.fail('launched an invalid sweep'))
    with pytest.raises(SystemExit):
        bench_comm.main(['launch', '--local-size', '4', '--output', str(tmp_path), *flags])
    assert not list(tmp_path.iterdir())


def test_multi_ep_isolated_pm_targets(monkeypatch, tmp_path):
    workers = []

    def capture(_, argv, world):
        args, _ = bench_comm.parse_workload(argv)
        assert world == 4 and args.ep_sizes == [2, 4]
        workers.append((args.max_vio, args.pm, args.pm_case_set))

    monkeypatch.setattr(bench_comm, 'launch_case', capture)
    selected = 'ep2_h3584_k16_vio5'
    bench_comm.main(['launch', '--local-size', '4', '--ep', '2,4', '--output', str(tmp_path),
                     '--sweep-mode', 'isolated', '--hidden', '3584', '--topk', '16',
                     '--max-vios', '0.01,5', '--pm-cases', selected,
                     '--pm-ops', 'dedup', '--metrics', 'tx,rx'])
    assert workers == [(0.01, False, None), (5.0, True, {selected})]


@pytest.mark.parametrize('rdma', [False, True])
def test_forward_dispatch_builds_a_separate_plan(rdma):
    from unittest.mock import Mock
    import torch

    dispatcher, plan = Mock(), Mock()
    ctx = {'rdma_dispatch' if rdma else 'nvlink_dispatch': dispatcher,
           'hidden_buf_local': torch.empty(16, 32)}
    state = dict(buffer=Mock(), ctx=ctx, group=None, use_rdma=rdma, plan=plan,
                 S=8, H=32, K=2, Hp=128, hidden=torch.empty(8, 32),
                 weights=torch.empty(8, 2), dispatch_rows=16)
    launch, reset, *_ = bench_comm._make_op_harness('dispatch_fwd', 'core', state, 0, 2)
    for _ in range(2):
        if reset is not None:
            reset()
        launch()
    fresh = plan.clone.return_value
    assert fresh.dup_counts.zero_.call_count == (2 if rdma else 0)
    dispatcher.launch.assert_called_with(state['hidden'], state['weights'], fresh, build_plan=True)

    launch, reset, *_ = bench_comm._make_op_harness('dispatch_bwd', 'core', state, 0, 2)
    assert reset is None
    launch()
    dispatcher.launch.assert_called_with(state['hidden'], None, plan, build_plan=False)
    plan.clone.assert_called_once_with()
