"""Validate, export and plot CUPTI PM sampling captures across hardware platforms.

Supports both Schema v4 captures from ``benchmarks.bench_comm`` and
legacy Schema v3 captures. Runs purely on CPU without CUDA/CUPTI installed.
"""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

from benchmarks.utils.cupti_utils import METRIC_ALIASES, PM_METRICS, validate_activity_coverage
from benchmarks.utils.pm_clock import clock_offset_bounds


def _metric_metadata(order, metrics):
    """Validate old and new counter names and rebuild labels from the public set."""
    result = {}
    for key in order:
        logical = METRIC_ALIASES.get(key, key)
        if logical not in PM_METRICS or key not in metrics:
            raise ValueError('Unsupported PM metric in capture')
        name, label = PM_METRICS[logical]
        entry = metrics[key]
        actual = entry.get('cupti_name') if isinstance(entry, dict) else entry
        # Older captures used fully qualified PCIe names. A logical RDMA
        # key alone is insufficient to identify the underlying counter.
        if actual != name and not (name.startswith('pcie__') and actual == 'PCI.TriageCompute.' + name):
            raise ValueError('Unsupported PM counter in capture')
        result[key] = dict(cupti_name=name, label=label, unit='byte')
    return result


def _load_json(path: Path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def _discover_pm_dirs(root: Path):
    """Find one or more directories containing rank*.json(.gz) PM captures."""
    root = root.resolve()
    patterns = ('rank0.json*', 'rank000.json*')
    for directory in (root, root / 'pm'):
        if any(p.is_file() for pattern in patterns for p in directory.glob(pattern)):
            return [directory]
    found = sorted({p.parent for pattern in patterns for p in root.rglob(pattern) if p.parent.name == 'pm'})
    if not found:
        raise FileNotFoundError(f'No PM capture directories (pm/rank0.json[.gz]) found under {root}')
    return found


def _rank_file(pm_dir: Path, rank: int) -> Path:
    for name in (f'rank{rank}.json.gz', f'rank{rank}.json', f'rank{rank:03d}.json.gz', f'rank{rank:03d}.json'):
        candidate = pm_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'Missing PM capture for rank {rank} in {pm_dir}')


def _readiness_end(raw, kernels):
    """Recover the entry rendezvous in captures predating clock calibration."""
    presync = raw.get('presync_activity')
    if presync:
        return int(presync[0]['end']) if len(presync) == 1 else None
    # Full-API captures put the actual barrier inside the workload, sometimes
    # after a one-cycle PyTorch marker. Do not align to a later internal barrier.
    for r in sorted(kernels, key=lambda r: r['start']):
        name = r.get('name', '')
        if 'spin_kernel' in name:
            continue
        if 'inter_rank_sync' in name or ('deep_ep' in name and 'barrier_impl' in name):
            return int(r['end'])
        break
    return None


def _normalize_record(raw: dict) -> dict:
    """Normalize Schema v4 and legacy Schema v3 rank records into one representation."""
    schema = raw.get('schema')
    if schema not in (3, 4):
        raise ValueError(f'Unsupported PM capture schema={schema}; expected 3 or 4')
    if raw.get('timestamp_domain') != 'gpu' or raw.get('sampling_mode') != 'simultaneous':
        raise ValueError('Expected simultaneous PM capture with raw GPU timestamps')
    if raw.get('check') != 'PASS' or raw.get('passes') != 1:
        raise ValueError(f"Rank {raw.get('rank')} capture failed check or passes != 1")

    interval_ns = int(raw.get('interval_ns', 10000))
    metric_order = list(raw['metric_order'] if schema == 4 else raw['metrics'])
    metrics_meta = _metric_metadata(metric_order, raw['metrics'])
    if schema == 4:
        samples = [
            dict(start_ns=int(row[0]), end_ns=int(row[1]),
                 values={k: float(v) for k, v in zip(metric_order, row[2:], strict=True)})
            for row in raw['samples']
        ]
    else:
        samples = [
            dict(start_ns=int(s['start_ns']), end_ns=int(s['end_ns']),
                 values={k: float(s['values'][k]) for k in metric_order})
            for s in raw['samples']
        ]

    activities = [r for r in raw['activity_records'] if r.get('kind', 0) == 0]
    if not activities:
        raise ValueError(f"Rank {raw.get('rank')} has no Activity kernel records")
    window = dict(
        start=min(int(r['start']) for r in activities),
        end=max(int(r['end']) for r in activities),
    )
    # Legacy captures can include machine identity and launcher arguments.
    # Keep only the workload fields used for analysis.
    config = {key: value for key, value in (raw.get('config') or {}).items()
              if key in ('tokens', 'hidden', 'topk', 'experts', 'hp', 'max_vio', 'realized_max_vio',
                         'bias', 'sms', 'contexts', 'ranks_per_domain', 'transport', 'operator', 'scope', 'direction')}
    return dict(
        schema=schema,
        rank=int(raw['rank']),
        world=int(raw['world']),
        ranks_per_domain=int(raw.get('ranks_per_domain') or config.get('ranks_per_domain') or raw['world']),
        operator=raw.get('operator') or ' '.join(filter(None, (config.get('operator'), config.get('direction')))) or 'comm',
        scope=raw.get('scope_mode') or config.get('scope') or 'core',
        config=config,
        interval_ns=interval_ns,
        metric_order=metric_order,
        metrics_meta=metrics_meta,
        window=window,
        clock_calibration=raw.get('clock_calibration'),
        readiness_end_ns=_readiness_end(raw, activities),
        samples=samples,
        source_sha256=raw.get('source_sha256'),
    )


def export_pm(pm_dir: Path, output: Path, *, world: int | None = None):
    """Validate all ranks in ``pm_dir`` and export normalized summary + compressed traces."""
    output.mkdir(parents=True, exist_ok=True)
    first = _normalize_record(_load_json(_rank_file(pm_dir, 0)))
    world = world if world is not None else first['world']
    metric_order = first['metric_order']
    metrics_meta = first['metrics_meta']
    interval_ns = first['interval_ns']
    warnings = []
    rank_summaries = {}
    traces = {}
    root_clock = first['clock_calibration']
    max_uncertainty = 0
    all_have_readiness = True

    for rank in range(world):
        rec = first if rank == 0 else _normalize_record(_load_json(_rank_file(pm_dir, rank)))
        if rec['rank'] != rank or rec['world'] != world:
            raise ValueError(f'Rank/world mismatch in {pm_dir}: expected {rank}/{world}, got {rec["rank"]}/{rec["world"]}')
        if rec['metric_order'] != metric_order or rec['metrics_meta'] != metrics_meta:
            raise ValueError(f'Rank {rank}: PM metric configuration differs from rank 0')
        if rec['interval_ns'] != interval_ns:
            raise ValueError(f'Rank {rank}: PM interval_ns differs from rank 0')
        if first['source_sha256'] and rec['source_sha256'] and rec['source_sha256'] != first['source_sha256']:
            raise ValueError(f'Rank {rank}: source_sha256 differs from rank 0')

        window = rec['window']
        clock = rec['clock_calibration']
        if (clock is None) != (root_clock is None):
            raise ValueError(f'Rank {rank}: mixed calibrated and uncalibrated PM captures')
        if clock is not None:
            low, high = clock_offset_bounds(root_clock, clock, window, rank)
            # Keep samples in their original GPU domain. Subtract this local
            # origin to map them to rank 0's workload start using integer ns.
            origin = first['window']['start'] - (low + high) // 2
            max_uncertainty = max(max_uncertainty, (high - low + 1) // 2)
        else:
            origin = rec['readiness_end_ns']
            if origin is None:
                all_have_readiness = False
        per_metric = {}
        excluded_indices = None
        for key in metric_order:
            series = [dict(start_ns=s['start_ns'], end_ns=s['end_ns'], value=s['values'][key])
                      for s in rec['samples']]
            if any(not math.isfinite(s['value']) or s['value'] < 0 for s in series):
                raise ValueError(f'Rank {rank}: invalid negative/non-finite PM value for {key}')
            coverage = validate_activity_coverage(series, window, interval_ns=interval_ns)
            excluded = set(coverage['excluded_bootstrap_indices'])
            excluded_indices = excluded
            valid = [s for i, s in enumerate(series) if i not in excluded]
            complete = [s for s in valid if window['start'] <= s['start_ns'] and s['end_ns'] <= window['end']]
            boundary = [s for s in valid if s['end_ns'] > window['start'] and s['start_ns'] < window['end']
                        and (s['start_ns'] < window['start'] or s['end_ns'] > window['end'])]
            if not complete:
                raise ValueError(f'Rank {rank}: Activity window contains no complete PM intervals')
            widths = [s['end_ns'] - s['start_ns'] for s in complete]
            values = [s['value'] for s in complete]
            total_val = sum(values)
            if total_val == 0:
                warnings.append(f'rank{rank}: {key} has zero measured activity')
            per_metric[key] = dict(
                **metrics_meta[key],
                samples=len(complete),
                nonzero_samples=sum(v > 0 for v in values),
                sum=total_val,
                max=max(values),
                mean_gbps=(total_val / sum(widths)) if metrics_meta[key]['unit'] == 'byte' else None,
                dt_min_ns=min(widths),
                dt_max_ns=max(widths),
                dt_mean_ns=mean(widths),
                dt_median_ns=median(widths),
                workload_start_ns=window['start'],
                workload_end_ns=window['end'],
                workload_duration_us=(window['end'] - window['start']) / 1000.0,
                kernel_complete_interval_ns=sum(widths),
                boundary_bytes=sum(s['value'] for s in boundary),
                excluded_bootstrap_indices=sorted(excluded),
            )

        rank_summaries[str(rank)] = dict(
            rank=rank,
            ranks_per_domain=rec['ranks_per_domain'],
            workload_start_ns=window['start'],
            workload_end_ns=window['end'],
            workload_duration_us=(window['end'] - window['start']) / 1000.0,
            metrics=per_metric,
        )
        traces[str(rank)] = dict(
            start_ns=window['start'],
            end_ns=window['end'],
            origin_ns=origin,
            bins=[
                [s['start_ns'], s['end_ns'], *[s['values'][k] for k in metric_order]]
                for i, s in enumerate(rec['samples'])
                if i not in excluded_indices and window['start'] <= s['start_ns'] < s['end_ns'] <= window['end']
            ],
        )
        if clock is not None:
            rank_summaries[str(rank)]['clock_offset_bounds_ns'] = [low, high]

    if root_clock is not None:
        alignment = dict(method='rank0-clock', capture_id=root_clock['capture_id'],
                         reference_ns=first['window']['start'], max_uncertainty_ns=max_uncertainty)
    elif all_have_readiness:
        alignment = dict(method='readiness-end')
    else:
        alignment = dict(method='rank-start')
        for trace in traces.values():
            trace['origin_ns'] = trace['start_ns']
    for k, trace in traces.items():
        rank_summaries[k]['timeline_origin_ns'] = trace['origin_ns']
    metadata = dict(
        verified=True,
        world=world,
        ranks_per_domain=first['ranks_per_domain'],
        operator=first['operator'],
        scope=first['scope'],
        config=first['config'],
        interval_ns=interval_ns,
        metric_order=metric_order,
        metrics_meta=metrics_meta,
        timestamp_domain='gpu',
        alignment=alignment,
        sampling_mode='simultaneous',
        window='activity_kernel_complete_intervals',
        warnings=warnings,
    )
    (output / 'verification.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(dict(**metadata, ranks=rank_summaries), indent=2) + '\n')
    with gzip.open(output / 'pm_samples.json.gz', 'wt', compresslevel=3) as handle:
        json.dump(dict(**metadata, ranks=traces), handle, separators=(',', ':'))

    # Compact per-rank CSV summary for quick inspection.
    with (output / 'counters.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['rank', 'duration_us', *[f'{k}_MB' for k in metric_order], *[f'{k}_avg_GBps' for k in metric_order]])
        for rank in range(world):
            rs = rank_summaries[str(rank)]
            writer.writerow([
                rank,
                f"{rs['workload_duration_us']:.2f}",
                *[f"{rs['metrics'][k]['sum'] / 1e6:.3f}" for k in metric_order],
                *[f"{(rs['metrics'][k]['mean_gbps'] or 0.0):.2f}" for k in metric_order],
            ])
    return metadata


def plot_pm(output: Path, *, ranks: str | None = 'all', dpi: int = 160):
    """Plot raw 10 us PM timelines (interval midpoint) and per-rank counter totals."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator
    import numpy as np

    checks = json.loads((output / 'verification.json').read_text())
    if not checks.get('verified'):
        raise ValueError(f'Unverified PM directory: {output}')
    summary = json.loads((output / 'summary.json').read_text())
    with gzip.open(output / 'pm_samples.json.gz', 'rt') as handle:
        data = json.load(handle)
    if summary.get('alignment') != data.get('alignment') or checks.get('alignment') != data.get('alignment'):
        raise ValueError(f'Inconsistent PM alignment metadata in {output}; export the raw capture again')

    world = data['world']
    domain_size = max(1, data['ranks_per_domain'])
    all_ranks = list(range(world))
    if ranks is None or ranks == 'all':
        selected = all_ranks
    elif ranks == 'rep':
        selected = sorted({0, max(0, world // 2 - 1), world // 2, world - 1})
    else:
        selected = [int(r) for r in ranks.split(',') if r.strip()]
        if not selected or len(set(selected)) != len(selected) or any(r < 0 or r >= world for r in selected):
            raise ValueError(f'Choose distinct ranks in [0, {world}), "all", or "rep"')

    metric_order = data['metric_order']
    metrics_meta = _metric_metadata(metric_order, data['metrics_meta'])
    dense_overlay = len(selected) > 16
    cmap = plt.get_cmap('viridis')
    norm = plt.Normalize(0, max(1, world - 1))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)

    # Older pre-exported reports have only independent rank-local origins.
    alignment = data.get('alignment', dict(method='rank-start'))
    method = alignment['method']
    if method == 'rank0-clock':
        time_label = 'Time from rank 0 workload start (us)'
        alignment_note = f"rank 0 GPU clock, offset uncertainty <= {alignment['max_uncertainty_ns'] / 1000:.3f} us"
    elif method == 'readiness-end':
        time_label = 'Time from local entry barrier completion (us)'
        alignment_note = 'aligned by readiness phase (uncalibrated clocks)'
    elif method == 'rank-start':
        time_label = 'Time from this rank Activity window start (us)'
        alignment_note = 'independent rank-local origins'
    else:
        raise ValueError(f'Unknown exported PM alignment method: {method}')
    origin_key = 'start_ns' if method == 'rank-start' else 'origin_ns'
    view = [data['ranks'][str(r)] for r in selected]
    step_us = data['interval_ns'] / 1000.0
    first_us = min(t['start_ns'] - t[origin_key] for t in view) / 1000.0
    last_us = max(t['end_ns'] - t[origin_key] for t in view) / 1000.0
    left = min(0.0, step_us * math.floor(first_us / step_us))
    right = max(step_us, step_us * math.ceil(last_us / step_us))

    cfg = data.get('config') or {}
    case_parts = [f'EP{world}']
    if domain_size < world:
        case_parts.append(f'{world // domain_size}x{domain_size}')
    if cfg.get('hidden') is not None:
        case_parts.append(f"H{cfg['hidden']}")
    if cfg.get('topk') is not None:
        case_parts.append(f"K{cfg['topk']}")
    if cfg.get('max_vio') is not None:
        case_parts.append(f"VIO{cfg['max_vio']:g}")
    elif cfg.get('bias') is not None:
        case_parts.append(f"bias{cfg['bias']:g}")
    case_parts.append(f"{data['operator']} ({data['scope']})")
    title_head = ' '.join(case_parts)

    timeline_name = 'all_rank_timelines_aligned' if set(selected) == set(all_ranks) else 'selected_rank_timelines_aligned'
    with matplotlib.rc_context({'path.simplify': False}):
        fig, axes = plt.subplots(
            len(metric_order), 1, figsize=(14, 3.0 * len(metric_order)),
            constrained_layout=True, sharex=True, squeeze=False,
        )
        for rank in selected:
            trace = data['ranks'][str(rank)]
            origin = trace[origin_key]
            bins = trace['bins']
            # Subtract integer GPU timestamps before float conversion.
            x = np.asarray([(b[0] - origin) + (b[1] - origin) for b in bins], dtype=np.float64) / 2000.0
            widths = np.asarray([b[1] - b[0] for b in bins], dtype=np.float64)
            style = (dict(color=cmap(norm(rank)), alpha=0.42, linewidth=0.65)
                     if dense_overlay else dict(linewidth=1.0))
            for idx, (ax, key) in enumerate(zip(axes[:, 0], metric_order)):
                vals = np.asarray([b[idx + 2] for b in bins], dtype=np.float64)
                if metrics_meta[key]['unit'] == 'byte':
                    vals = vals / widths  # byte / ns == decimal GB/s
                ax.plot(x, vals, label=f'Rank {rank} (max {vals.max():.1f})', **style)

        for ax, key in zip(axes[:, 0], metric_order):
            unit_lbl = 'GB/s' if metrics_meta[key]['unit'] == 'byte' else '%'
            ax.axvline(0, color='#777777', linestyle='--', linewidth=0.6)
            ax.set_xlim(left, right)
            ax.set_ylim(bottom=0)
            ax.set_ylabel(f"{metrics_meta[key]['label']}\n({unit_lbl})")
            ax.set_xlabel(time_label)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=16, steps=[1, 2, 5, 10]))
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=12, steps=[1, 2, 5, 10]))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(axis='both', which='major', labelsize=8)
            ax.tick_params(axis='x', which='both', labelbottom=True)
            ax.grid(which='major', alpha=0.3, linewidth=0.6)
            ax.grid(which='minor', alpha=0.15, linewidth=0.4, linestyle=':')
            if not dense_overlay:
                ax.legend(loc='upper right', ncol=2, fontsize=8)

        if dense_overlay:
            cbar = fig.colorbar(sm, ax=axes[:, 0].tolist(), fraction=0.025, pad=0.015)
            cbar.set_label('Global rank (one curve per rank)')
            cbar.set_ticks(sorted({0, world - 1, *range(domain_size, world, domain_size)}))

        fig.suptitle(
            f'{title_head}\n'
            f'{len(selected)} ranks · raw {data["interval_ns"] / 1000:g} us intervals · '
            f'{alignment_note} · no smoothing',
            fontsize=12,
        )
        fig.savefig(output / f'{timeline_name}.png', dpi=dpi)
        fig.savefig(output / f'{timeline_name}.pdf')
        plt.close(fig)

    # Per-rank counter totals bar chart.
    fig, axes = plt.subplots(
        len(metric_order), 1, figsize=(14, 2.2 * len(metric_order)),
        sharex=True, constrained_layout=True, squeeze=False,
    )
    colors = ['#177f99' if (r // domain_size) % 2 == 0 else '#b46729' for r in all_ranks]
    for ax, key in zip(axes[:, 0], metric_order):
        is_byte = metrics_meta[key]['unit'] == 'byte'
        vals = [
            summary['ranks'][str(r)]['metrics'][key]['sum'] / 1e6 if is_byte
            else summary['ranks'][str(r)]['metrics'][key]['max']
            for r in all_ranks
        ]
        ax.bar(all_ranks, vals, width=0.9, color=colors)
        for boundary in range(domain_size, world, domain_size):
            ax.axvline(boundary - 0.5, color='#555555', linestyle='--', linewidth=0.8)
        ax.set_ylabel(f"{metrics_meta[key]['label']}\n({'Total MB' if is_byte else 'Peak %'})")
        ax.grid(axis='y', alpha=0.25)
    axes[-1, 0].set_xlabel(f'Global rank ({world // domain_size} domains x {domain_size} GPUs)')
    fig.suptitle(
        f'{title_head} — per-rank PM totals\n'
        'Complete intervals inside Activity window only; boundary bytes reported in summary.json',
        fontsize=12,
    )
    fig.savefig(output / 'all_rank_counters.png', dpi=dpi)
    fig.savefig(output / 'all_rank_counters.pdf')
    plt.close(fig)

    (output / 'plot_sources.json').write_text(json.dumps(dict(
        samples='pm_samples.json.gz',
        ranks=selected,
        metric_order=metric_order,
        metrics_meta=metrics_meta,
        interval_ns=data['interval_ns'],
        alignment={k: alignment[k] for k in ('method', 'reference_ns', 'max_uncertainty_ns') if k in alignment},
        xlim_us=[left, right],
        timestamp_semantics='interval midpoint',
        smoothing=False,
        resampling=False,
    ), indent=2) + '\n')
    return output / f'{timeline_name}.png'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path,
                    help='Single operator/pm directory or a bench_comm sweep root')
    ap.add_argument('--output', type=Path, required=True,
                    help='Output directory for validated summaries and plots')
    ap.add_argument('--world', type=int, default=None,
                    help='Override expected world size (default: inferred from rank0)')
    ap.add_argument('--ranks', default='all',
                    help='Ranks to plot: all (default), rep (4 representative), or comma-separated list')
    ap.add_argument('--no-plot', action='store_true',
                    help='Validate and export JSON/CSV without loading matplotlib/numpy')
    ap.add_argument('--dpi', type=int, default=160, help='PNG DPI (default: 160)')
    args = ap.parse_args(argv)

    pm_dirs = _discover_pm_dirs(args.root)
    base = args.root.resolve()
    outputs = []
    for pm_dir in pm_dirs:
        if len(pm_dirs) == 1:
            out_dir = args.output
        else:
            rel = pm_dir.parent.relative_to(base) if pm_dir.name == 'pm' else pm_dir.relative_to(base)
            out_dir = args.output / rel
        meta = export_pm(pm_dir, out_dir, world=args.world)
        plot_path = None if args.no_plot else plot_pm(out_dir, ranks=args.ranks, dpi=args.dpi).name
        outputs.append(dict(output=str(out_dir.relative_to(args.output)), operator=meta['operator'],
                            world=meta['world'], plot=plot_path))
    print(json.dumps(dict(verified=True, captures=len(outputs), outputs=outputs), indent=2), flush=True)


if __name__ == '__main__':
    main()
