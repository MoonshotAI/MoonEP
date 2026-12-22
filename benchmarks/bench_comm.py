"""Unified NVLink/RDMA communication benchmark with optional CUPTI PM sampling.

Subcommands:
    launch  Spawn one worker per local GPU and select nearby RDMA adapters.
            Use --no-auto-hca to leave adapter selection to NCCL.
    rank    Run a worker directly under torchrun.

Scientific timing protocol:
  - Phase 1 (Performance): Zero CUPTI instrumentation. Every operator is
    captured in a CUDA Graph with ``inner`` invocations:
        [optional input reset] -> GPU inter_rank_sync -> start_event -> op -> end_event
    The public dispatch/combine API supplies its own readiness sync. The start
    event follows that sync in the captured graph for both scopes. Warmup runs
    ``warmup_replays * inner`` calls to reach steady state. Samples run
    back-to-back with Python GC disabled and no CPU
    barriers between replays. Per-invocation max across ranks is averaged over
    ``inner`` calls; median (P50) is reported alongside P10, P90, and IQR/P50.
  - Phase 2 (Optional PM): After timing, collect 10 us CUPTI PM samples
    and raw GPU Activity windows (Schema v4). The optional RDMA
    proxy counters report link activity, including unrelated traffic. Plot with
    ``python -m benchmarks.plot_pm``.
"""

import argparse
import csv
import gc
import gzip
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

from benchmarks.utils.maxvio import (
    DEFAULT_EXPERTS,
    DEFAULT_INTERMEDIATE,
    DEFAULT_TOKENS,
    add_routing_args,
    describe_workloads,
    generate_case,
    select_workload_mode,
    workload_name,
    workload_shapes,
)


@dataclass(frozen=True)
class CaseSpec:
    name: str
    tokens: int
    hidden: int
    hp: int
    experts: int
    topk: int
    target_vio: float | None
    bias: float | None


def resolve_cases(args) -> list[CaseSpec]:
    return [
        CaseSpec(workload_name(h, k, target, bias), args.tokens, h, args.hp, args.experts, k, target, bias)
        for h, k, target, bias in workload_shapes(args)
    ]


def _case_name(args, ep, name):
    return f'ep{ep}_{name}' if len(args.ep_sizes) > 1 else name


LOCAL_OPERATORS = ('dispatch_epilogue', 'combine_prologue')
DISPATCH_OPERATORS = ('dispatch_fwd', 'dispatch_mxfp8', 'dispatch_bwd')

ALL_OPERATORS = (
    'planning',
    *DISPATCH_OPERATORS,
    *LOCAL_OPERATORS,
    'combine_fwd',
    'combine_bwd',
    'prefetch',
    'prefetch_mxfp8',
    'prefetch_mxfp4',
    'grad_reduce',
)

DEFAULT_OPERATORS = (
    'planning',
    *DISPATCH_OPERATORS,
    *LOCAL_OPERATORS,
    'combine_fwd',
    'combine_bwd',
    'prefetch',
    'prefetch_mxfp8',
    'grad_reduce',
)

PREFETCH_WEIGHT_DTYPES = {
    'prefetch': 'bf16',
    'prefetch_mxfp8': 'mxfp8',
    'prefetch_mxfp4': 'mxfp4',
}

OPERATOR_ALIASES = {
    'all': DEFAULT_OPERATORS,
    'dedup': LOCAL_OPERATORS,
    'dispatch': ('dispatch_fwd', 'dispatch_bwd'),
    'combine': ('combine_fwd', 'combine_bwd'),
    'prefetch_all': ('prefetch', 'prefetch_mxfp8', 'prefetch_mxfp4'),
}


def _scopes(op, topk, scope):
    if op in LOCAL_OPERATORS and topk == 1:
        return ()
    if op == 'planning' or op in LOCAL_OPERATORS:
        return ('core',)
    return ('core', 'api') if scope == 'both' else (scope,)


def _op_weight_dtype(op_name: str) -> str:
    return PREFETCH_WEIGHT_DTYPES.get(op_name, 'bf16')


def _operator_contexts(buffer, op_name):
    """Report the GIN budget used by this kernel, including automatic selection."""
    if op_name in LOCAL_OPERATORS or not buffer.rdma_enabled:
        return 0
    if op_name in OPERATOR_ALIASES['combine']:
        return buffer.combine_num_contexts
    ctx = buffer._require_ctx()
    if op_name == 'planning':
        return ctx['planner'].histogram.gin_teams
    if op_name in PREFETCH_WEIGHT_DTYPES:
        return ctx['prefetch'].groups
    if op_name == 'grad_reduce':
        return ctx['grad_reduce'].groups
    return buffer.num_contexts


def _group_ops_by_weight_dtype(operators: list[str]) -> list[tuple[str, list[str]]]:
    groups: dict[str, list[str]] = {}
    for op in operators:
        groups.setdefault(_op_weight_dtype(op), []).append(op)
    return list(groups.items())


def parse_operators(value: str) -> list[str]:
    result = []
    for token in (t.strip() for t in value.split(',') if t.strip()):
        expanded = OPERATOR_ALIASES.get(token, (token,))
        for op in expanded:
            if op not in ALL_OPERATORS:
                raise ValueError(
                    f'Unknown operator {token!r}; choose from: all,dispatch,combine,dedup,prefetch_all,'
                    + ','.join(ALL_OPERATORS)
                )
            if op not in result:
                result.append(op)
    if not result:
        raise ValueError('Select at least one operator')
    return result


def fmt4(x: float) -> str:
    if x == 0:
        return '0.000'
    d = math.floor(math.log10(abs(x))) + 1
    return f'{x:.{max(0, 4 - d)}f}'


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def write_json_gz(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with gzip.open(tmp, 'wt', compresslevel=3) as handle:
        json.dump(value, handle, separators=(',', ':'))
    tmp.replace(path)


def nccl_domain_env(global_rank: int, world_size: int, domain_size: int | None, transport: str):
    """Return NCCL native MNNVL environment overrides for one rank process.

    Returns ``(set_vars, unset_vars)``.
    """
    if transport == 'nvlink' or (domain_size is not None and domain_size == world_size):
        return {}, ('NCCL_MNNVL_CLIQUE_ID', 'NCCL_MNNVL_CROSS_CLIQUE')
    if domain_size is None:
        return {}, ()
    if domain_size < 1 or world_size % domain_size:
        raise ValueError(f'--nvlink-domain-size ({domain_size}) must divide world_size ({world_size})')
    return {
        'NCCL_MNNVL_ENABLE': '1',
        'NCCL_MNNVL_CROSS_CLIQUE': '0',
        'NCCL_MNNVL_CLIQUE_ID': str(global_rank // domain_size),
    }, ()


def build_parser(*, for_launch: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--output', type=Path, default=None,
                    help='Output directory for summary CSV/JSON, per-case perf, and optional PM data')
    ap.add_argument('--operators', default='all',
                    help='Operators: all (default), dispatch, combine, dedup, prefetch_all, or comma subset of '
                         + ','.join(ALL_OPERATORS))
    ap.add_argument('--scope', choices=('core', 'api', 'both'), default='core',
                    help='Planning and dedup are core only. Dedup is skipped for K=1.')
    ap.add_argument('--transport', choices=('auto', 'nvlink', 'rdma'), default='auto',
                    help='auto detects NCCL domains; nvlink requires 1 domain; rdma requires >=2 domains')
    ap.add_argument('--nvlink-domain-size', type=int, default=None,
                    help='Set the NVLink domain size via NCCL clique variables in launch mode')
    ap.add_argument('--ranks-per-domain', type=int, default=None,
                    help='Expected domain width when --nvlink-domain-size is omitted. Does not configure NCCL.')

    # Workload dimensions & Max VIO routing
    ap.add_argument('--ep', help='Comma-separated EP sizes using the first ranks of the job (default: all ranks)')
    ap.add_argument('--tokens', type=int, default=DEFAULT_TOKENS, help='Tokens per rank S (default: %(default)s)')
    ap.add_argument('--hidden', type=int, default=None, help='Restrict matrix to one hidden size H')
    ap.add_argument('--topk', type=int, default=None, help='Restrict matrix to one top-k K')
    ap.add_argument('--experts', type=int, default=DEFAULT_EXPERTS, help='Routed experts E (default: %(default)s)')
    ap.add_argument('--hp', type=int, default=DEFAULT_INTERMEDIATE,
                    help='Expert FFN intermediate dimension (default: %(default)s)')
    ap.add_argument('--sweep', action='store_true',
                    help='Run the 5-tier Max VIO matrix (default unless --max-vio/--bias is given)')
    add_routing_args(ap)

    # Kernel & resource lifecycle options
    ap.add_argument('--sms', type=int, help='Communication SM budget (defaults to the Buffer budget)')
    ap.add_argument('--contexts', type=int, default=0, help='NCCL GIN context budget for RDMA (0 selects automatically)')
    ap.add_argument('--resource-reuse', choices=('transport', 'buffer', 'none'), default='transport',
                    help='transport (default): 1 CommTransport across all (H,K) shapes & 1 Buffer per shape')
    ap.add_argument('--save-per-rank', action='store_true',
                    help='Save timing samples for all participating EP groups in ranks/rankNNN.json.gz')

    # Heterogeneous per-rank token quota options
    ap.add_argument('--slow-ranks', default=None,
                    help='Comma-separated EP ranks with reduced token quota (e.g. 0 or 0,2)')
    ap.add_argument('--slow-quota-reduction', type=float, default=0.0,
                    help='Fraction in [0, 1] of S*K shed from each slow rank (default: 0.0)')
    ap.add_argument('--quota-scope', choices=('domain', 'global'), default='domain',
                    help='Redistribute within the physical NCCL LSA domain (default, requires a non-slow '
                         'peer in each affected domain) or globally')
    ap.add_argument('--quota-headroom', type=int, default=0,
                    help='Extra slack tokens added to each non-slow rank quota (default: 0)')
    ap.add_argument('--quota-round-up', action='store_true',
                    help='Give all non-slow peers in each group the same rounded-up share of the shed tokens')

    # Scientific timing controls
    ap.add_argument('--samples', type=int, default=25, help='Measured graph replays per op (default: 25)')
    ap.add_argument('--inner', type=int, default=8, help='Isolated invocations per graph replay (default: 8)')
    ap.add_argument('--warmup-replays', type=int, default=16,
                    help='Steady-state warmup graph replays before timing (default: 16 => 128 calls)')
    ap.add_argument('--stability-warn-pct', type=float, default=5.0,
                    help='Flag UNSTABLE when IQR/P50 exceeds this percentage (default: 5.0)')

    # Optional PM sampling controls
    ap.add_argument('--pm', action='store_true',
                    help='Enable CUPTI PM sampling (Phase 2 after all uninstrumented perf finishes)')
    ap.add_argument('--pm-cases', default=None,
                    help='Comma-separated case names (e.g. h1024_k4_vio0.2) to sample PM; implies --pm')
    ap.add_argument('--pm-ops', default=None,
                    help='Profile a subset of --operators (implies --pm)')
    ap.add_argument('--metrics', default=None,
                    help='PM metrics (implies --pm, default: rx,tx,dram_read,dram_write,rdma_tx,rdma_rx for RDMA; '
                         'rx,tx,dram_read,dram_write for NVLink)')
    ap.add_argument('--pm-interval-ns', type=int, default=10000, help='PM sampling interval in ns (default: 10000)')
    ap.add_argument('--pm-max-samples', type=int, default=131072, help='PM sample buffer capacity (default: 131072)')
    ap.add_argument('--pm-hardware-bytes', type=int, default=128 << 20,
                    help='PM hardware ring buffer bytes (default: 128 MiB)')

    if for_launch:
        add_launch_args(ap)
        ap.add_argument('--sweep-mode', choices=('shared', 'isolated'), default='shared',
                        help='shared (default): reuse one process group across all cases; isolated: restart per case')
    return ap


def add_launch_args(parser):
    parser.add_argument('--nnodes', type=int, default=1)
    parser.add_argument('--node-rank', type=int, default=0)
    parser.add_argument('--local-size', type=int, default=2, help='Number of workers per node (default: %(default)s)')
    parser.add_argument('--master-addr', default=os.environ.get('MASTER_ADDR', '127.0.0.1'))
    parser.add_argument('--master-port', type=int, default=os.environ.get('MASTER_PORT', '29900'))
    parser.add_argument('--timeout', type=int, default=3600, help='Per-launch timeout in seconds (default: %(default)s)')
    parser.add_argument('--no-auto-hca', action='store_true',
                        help='Leave NCCL_IB_HCA and NCCL_IB_DATA_DIRECT unchanged')
    parser.add_argument('--dry-run', action='store_true',
                        help='Preview workloads and generated NCCL domain overrides without launching')


def parse_workload(argv, *, for_launch: bool = False):
    ap = build_parser(for_launch=for_launch)
    args = ap.parse_args(argv)
    select_workload_mode(ap, args)
    try:
        args.ep_sizes = [] if args.ep is None else [int(n) for n in args.ep.split(',')]
    except ValueError:
        ap.error('--ep must be a comma-separated list of integers')
    if len(set(args.ep_sizes)) != len(args.ep_sizes) or any(n < 1 for n in args.ep_sizes):
        ap.error('--ep must contain distinct positive sizes')

    if args.nvlink_domain_size is not None and args.nvlink_domain_size < 1:
        ap.error('--nvlink-domain-size must be positive')
    if args.ranks_per_domain is None and args.nvlink_domain_size is not None:
        args.ranks_per_domain = args.nvlink_domain_size
    if args.ranks_per_domain is not None and args.ranks_per_domain < 1:
        ap.error('--ranks-per-domain must be positive')
    if args.routing_dir is not None and args.bias is not None:
        ap.error('--routing-dir requires a target Max VIO')
    if args.bias is not None and (not math.isfinite(args.bias) or args.bias < 0):
        ap.error('--bias must be finite and nonnegative')
    if args.hp <= 0 or args.hp % 128:
        ap.error('--hp must be a positive multiple of 128')
    if args.contexts < 0:
        ap.error('--contexts must be non-negative')
    if args.sms is not None and args.sms < 1:
        ap.error('--sms must be positive')
    if min(args.tokens, args.experts, args.samples, args.inner, args.warmup_replays) < 1:
        ap.error('Dimension and timing parameters must be positive')
    if not (0.0 <= args.slow_quota_reduction <= 1.0):
        ap.error('--slow-quota-reduction must be in [0.0, 1.0]')
    if args.quota_headroom < 0:
        ap.error('--quota-headroom must be non-negative')
    if args.slow_ranks is not None:
        try:
            args.slow_rank_list = [int(t.strip()) for t in args.slow_ranks.split(',') if t.strip()]
        except ValueError:
            ap.error('--slow-ranks must be comma-separated integers')
    else:
        args.slow_rank_list = []

    try:
        args.operator_list = parse_operators(args.operators)
    except ValueError as exc:
        ap.error(str(exc))
    if 'dispatch_mxfp8' in args.operator_list and args.hidden is not None and args.hidden % 32:
        ap.error('dispatch_mxfp8 requires --hidden divisible by 32')
    try:
        cases = resolve_cases(args)
    except ValueError as exc:
        ap.error(str(exc))
    for case in cases:
        if case.hidden <= 0 or not 1 <= case.topk <= min(case.experts, 32):
            ap.error('Invalid hidden width or top-k')
        if case.target_vio is not None and not 0 <= case.target_vio <= case.experts / case.topk - 1:
            ap.error('Target Max VIO must be between 0 and experts / topk - 1')
        if not any(_scopes(op, case.topk, args.scope) for op in args.operator_list):
            ap.error(f'No selected operators run at K={case.topk}')

    args.pm = args.pm or args.pm_ops is not None or args.pm_cases is not None or args.metrics is not None
    if args.pm_cases is not None:
        args.pm_case_set = {c.strip() for c in args.pm_cases.split(',') if c.strip()}
        available = {_case_name(args, ep, c.name) for ep in args.ep_sizes or [None] for c in cases}
        if not args.pm_case_set or not args.pm_case_set <= available:
            ap.error('--pm-cases must name cases in the selected workload')
    else:
        args.pm_case_set = None

    if args.pm_ops is not None:
        try:
            args.pm_op_set = set(parse_operators(args.pm_ops))
        except ValueError as exc:
            ap.error(str(exc))
    else:
        args.pm_op_set = set(args.operator_list)

    if not args.pm_op_set.issubset(args.operator_list):
        ap.error('--pm-ops must be a subset of --operators')
    if args.pm and not any(_scopes(op, case.topk, args.scope) for case in cases for op in args.pm_op_set):
        ap.error('No selected PM operators run in these cases')
    if (args.pm or args.save_per_rank) and args.output is None and not getattr(args, 'dry_run', False):
        ap.error('--pm and --save-per-rank require --output')
    if for_launch and args.output is None and not args.dry_run:
        ap.error('launch mode requires --output (unless --dry-run)')

    from benchmarks.utils.cupti_utils import parse_metrics
    if args.metrics is not None:
        try:
            args.metric_keys = parse_metrics(args.metrics)
        except ValueError as exc:
            ap.error(str(exc))
    else:
        args.metric_keys = None  # Choose defaults after topology discovery.
    return args, ap


def validate_world(args, world: int):
    if world < 1:
        raise ValueError('world_size must be positive')
    if args.experts % world:
        raise ValueError(f'--experts ({args.experts}) must be divisible by world_size ({world})')
    if args.nvlink_domain_size is not None:
        if args.nvlink_domain_size < 1 or world % args.nvlink_domain_size:
            raise ValueError(f'--nvlink-domain-size ({args.nvlink_domain_size}) must divide world_size ({world})')
        if args.transport == 'rdma' and args.nvlink_domain_size == world:
            raise ValueError('RDMA requires at least two domains (--nvlink-domain-size < world_size)')
        if args.transport == 'nvlink' and args.nvlink_domain_size != world:
            raise ValueError('NVLink requires a single domain (--nvlink-domain-size == world_size)')
    if args.ranks_per_domain is not None and (args.ranks_per_domain < 1 or world % args.ranks_per_domain):
        raise ValueError(f'--ranks-per-domain ({args.ranks_per_domain}) must divide world_size ({world})')
    slow_ranks = getattr(args, 'slow_rank_list', ())
    for sr in slow_ranks:
        if not (0 <= sr < world):
            raise ValueError(f'--slow-ranks entry {sr} out of range [0, {world})')
    if len(set(slow_ranks)) != len(slow_ranks):
        raise ValueError('--slow-ranks contains duplicate rank IDs')


def _ep_groups(args, world):
    """Validate every prefix before any rank enters a collective."""
    groups = []
    for ep in getattr(args, 'ep_sizes', None) or [world]:
        if ep > world:
            raise ValueError(f'EP size {ep} exceeds world size {world}')
        config = argparse.Namespace(**vars(args))
        # A prefix shorter than the first clique occupies just one domain.
        if ep < world:
            for key in ('nvlink_domain_size', 'ranks_per_domain'):
                width = getattr(config, key)
                if width is not None:
                    setattr(config, key, min(ep, width))
        validate_world(config, ep)
        groups.append((ep, config))
    return groups


def _build_token_quotas(args, world: int, domain_size: int | None, N: int):
    """Build and check quotas, deferring domain redistribution until NCCL reports its width."""
    slow = set(args.slow_rank_list)
    if (not slow or args.slow_quota_reduction <= 0.0) and args.quota_headroom == 0:
        return None
    drop = round(N * args.slow_quota_reduction)
    width = domain_size if args.quota_scope == 'domain' and slow and drop else world
    if width is None:
        return None
    quotas = [N - drop if r in slow else N + args.quota_headroom for r in range(world)]
    # Split the group total once so remainders do not accumulate on the same peers.
    for start in range(0, world, width):
        peers = [r for r in range(start, start + width) if r not in slow]
        total_drop = (width - len(peers)) * drop
        if not total_drop:
            continue
        if not peers:
            hint = '. Use --quota-scope global to redistribute across domains' if len(slow) < world else ''
            raise ValueError(f'No non-slow peers available to absorb quota in ranks [{start}, {start + width}){hint}')
        add, rem = divmod(total_drop, len(peers))
        if args.quota_round_up and rem:
            add, rem = add + 1, 0
        for i, rank in enumerate(peers):
            quotas[rank] += add + (1 if i < rem else 0)

    # Construction conserves the original total or adds slack. Check the remaining
    # Buffer quota bounds here so launch and dry-run work without importing torch.
    total, peak = sum(quotas), max(quotas)
    if total > 2**31 - 1:
        raise ValueError(f'sum(token_quotas) ({total}) exceeds int32 max')
    if (world - 1) * peak > total:
        hint = 'Reduce --slow-quota-reduction or redistribute with --quota-scope global.'
        if 0 in quotas:
            hint = ('A zero quota requires equal positive quotas on all other ranks. '
                    'Use a single slow rank with --quota-scope global --quota-round-up '
                    'or reduce --slow-quota-reduction.')
        raise ValueError(f'token_quotas violate (R - 1) * max(token_quotas) <= sum(token_quotas) '
                         f'({world - 1} * {peak} > {total}). {hint}')
    return quotas


# ---------------------------------------------------------------------------
# Scientific Timing & PM Sampling Helpers (GPU rank process)
# ---------------------------------------------------------------------------

def _distributed_critical_samples(local_invocations, group=None):
    """Take per-invocation max across all ranks, then average over ``inner`` calls."""
    import torch
    import torch.distributed as dist

    if not local_invocations or not local_invocations[0]:
        raise ValueError('empty invocation timing matrix')
    inner = len(local_invocations[0])
    if any(len(row) != inner for row in local_invocations):
        raise ValueError('inconsistent inner invocation count')
    if any(not math.isfinite(v) or v <= 0 for row in local_invocations for v in row):
        raise ValueError('durations must be finite and positive')
    tensor = torch.tensor(local_invocations, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=group)
    return tensor.mean(dim=1).tolist()


def _summarize_samples(samples_us: list[float], stability_warn_pct: float) -> dict:
    ordered = sorted(samples_us)
    n = len(ordered)
    p50 = statistics.median(ordered)
    p10 = ordered[int((n - 1) * 0.10)]
    p25 = ordered[int((n - 1) * 0.25)]
    p75 = ordered[int((n - 1) * 0.75)]
    p90 = ordered[int((n - 1) * 0.90)]
    iqr_pct = (p75 - p25) / p50 * 100.0 if p50 > 0 else 0.0
    return dict(
        p50_us=p50,
        mean_us=statistics.mean(ordered),
        p10_us=p10,
        p25_us=p25,
        p75_us=p75,
        p90_us=p90,
        min_us=ordered[0],
        max_us=ordered[-1],
        iqr_pct=iqr_pct,
        unstable=iqr_pct > stability_warn_pct,
    )


def _api_owns_presync(operator, scope):
    return scope == 'api' and operator in (*DISPATCH_OPERATORS, 'combine_fwd', 'combine_bwd')


def _launch_with_readiness(launch, presync, api_presync, start=None):
    if api_presync:
        if start is None:
            launch()
            return
        from unittest.mock import patch
        from moonep.inter_rank_sync import launch_inter_rank_sync

        # During graph construction, place the event immediately after the real
        # API rendezvous. Replays then contain exactly one sync per invocation.
        def sync_and_record(ctx):
            launch_inter_rank_sync(ctx)
            start.record()

        with patch('moonep.api.launch_inter_rank_sync', sync_and_record):
            launch()
    else:
        presync()
        if start is not None:
            start.record()
        launch()


def _measure_op_graph(
    launch_fn,
    presync_fn,
    *,
    samples: int,
    inner: int,
    warmup_replays: int,
    api_presync=False,
    prepare_fn=None,
    post_sample_fn=None,
    group=None,
):
    """Capture an ``inner``-call CUDA Graph with readiness sync strictly outside events."""
    import torch
    import torch.distributed as dist

    # Eager JIT / cache warmup before graph capture.
    for _ in range(2):
        if prepare_fn is not None:
            prepare_fn()
        _launch_with_readiness(launch_fn, presync_fn, api_presync)
    torch.cuda.synchronize()
    dist.barrier(group=group)

    events = [
        (torch.cuda.Event(enable_timing=True, external=True),
         torch.cuda.Event(enable_timing=True, external=True))
        for _ in range(inner)
    ]
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        for begin, finish in events:
            if prepare_fn is not None:
                prepare_fn()
            _launch_with_readiness(launch_fn, presync_fn, api_presync, begin)
            finish.record()
    graph.instantiate()

    # Warm up the transport and GPU clocks before timing.
    for _ in range(warmup_replays):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    invocations = []
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(samples):
            graph.replay()
            torch.cuda.synchronize()
            invocations.append([a.elapsed_time(b) * 1000.0 for a, b in events])
    finally:
        if gc_was_enabled:
            gc.enable()

    # Drain GPU collective before any CPU collectives disturb proxy threads.
    presync_fn()
    torch.cuda.synchronize()
    critical_us = _distributed_critical_samples(invocations, group=group)
    dist.barrier(group=group)
    if post_sample_fn is not None:
        post_sample_fn()
        torch.cuda.synchronize()

    graph.reset()
    del graph, events
    return dict(
        critical_us=critical_us,
        local_invocations_us=invocations,
        local_samples_us=[sum(row) / len(row) for row in invocations],
    )


def _capture_op_pm(
    launch_fn,
    presync_fn,
    *,
    local_rank: int,
    rank: int,
    world: int,
    ranks_per_domain: int,
    operator: str,
    scope: str,
    config: dict,
    cupti_metrics: dict,
    metric_meta: dict,
    interval_ns: int,
    max_samples: int,
    hardware_bytes: int,
    prestart_warmup_replays: int,
    prepare_fn=None,
    post_fn=None,
    source_sha256: str | None = None,
    group=None,
    clock_sync_fn=None,
):
    """Capture 10 us CUPTI PM + raw GPU Activity window in Schema v4 format."""
    import torch
    import torch.distributed as dist
    from benchmarks.utils.cupti_utils import CuptiActivity, PMSampler, validate_activity_coverage
    from benchmarks.utils.pm_clock import capture_id, enqueue_clock_barriers, split_clock_barriers

    metric_order = list(cupti_metrics.keys())
    token = capture_id(group) if clock_sync_fn is not None else None
    with ExitStack() as stack:
        activity = stack.enter_context(CuptiActivity(gpu_timestamps=True))
        capture_graph = torch.cuda.CUDAGraph(keep_graph=True)
        start = torch.cuda.Event(enable_timing=True, external=True)
        end = torch.cuda.Event(enable_timing=True, external=True)
        with torch.cuda.graph(capture_graph):
            enqueue_clock_barriers(clock_sync_fn)
            if prepare_fn is not None:
                prepare_fn()
            _launch_with_readiness(launch_fn, presync_fn, _api_owns_presync(operator, scope), start)
            end.record()
        capture_graph.instantiate()
        capture_graph.replay()
        torch.cuda.synchronize()

        post_clock_graph = None
        if clock_sync_fn is not None:
            post_clock_graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(post_clock_graph):
                enqueue_clock_barriers(clock_sync_fn)
            post_clock_graph.instantiate()
            post_clock_graph.replay()
            torch.cuda.synchronize()

        sampler = stack.enter_context(PMSampler(
            local_rank, cupti_metrics, interval_ns=interval_ns,
            max_samples=max_samples, hardware_bytes=hardware_bytes,
        ))
        dist.barrier(group=group)

        # Recover steady-state throughput after CUPTI PM session initialization.
        for _ in range(prestart_warmup_replays):
            capture_graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)

        sampler.start()
        for _ in range(2):
            capture_graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)
        activity.clear()
        dist.barrier(group=group)

        capture_graph.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)
        if post_clock_graph is not None:
            post_clock_graph.replay()
            torch.cuda.synchronize()
        raw_activities = activity.records()
        dist.barrier(group=group)
        samples = sampler.stop()

        event_us = start.elapsed_time(end) * 1000.0
        if post_clock_graph is not None:
            post_clock_graph.reset()
            del post_clock_graph
        capture_graph.reset()
        del capture_graph

    if post_fn is not None:
        post_fn()
        torch.cuda.synchronize()

    clock = None
    if token is not None:
        raw_activities, clock = split_clock_barriers(raw_activities, token)
    kernels = [r for r in raw_activities if r['kind'] == 0]
    presync_act = [r for r in kernels if 'inter_rank_sync' in r['name']]
    if presync_act:
        ready_start = presync_act[-1]['start']
        target_act = [r for r in kernels if 'inter_rank_sync' not in r['name'] and r['start'] >= ready_start]
    else:
        target_act = [r for r in kernels if 'inter_rank_sync' not in r['name']]
    if not target_act:
        raise RuntimeError(f'PM capture for {operator} ({scope}) recorded no target kernel Activity')
    window = dict(
        start=min(r['start'] for r in target_act),
        end=max(r['end'] for r in target_act),
    )
    activity_us = (window['end'] - window['start']) / 1000.0
    trace = [dict(start_ns=s['start_ns'], end_ns=s['end_ns'], value=s['values'][metric_order[0]])
             for s in samples]
    coverage = validate_activity_coverage(trace, window, interval_ns=interval_ns)

    compact_samples = [
        [int(s['start_ns']), int(s['end_ns']), *[s['values'][k] for k in metric_order]]
        for s in samples
    ]
    return dict(
        schema=4,
        check='PASS',
        rank=rank,
        world=world,
        ranks_per_domain=ranks_per_domain,
        operator=operator,
        scope_mode=scope,
        config=config,
        interval_ns=interval_ns,
        passes=1,
        sampling_mode='simultaneous',
        timestamp_domain='gpu',
        metric_order=metric_order,
        metrics=metric_meta,
        kernel_us=activity_us,
        event_bracket_us=event_us,
        event_minus_activity_us=event_us - activity_us,
        activity_records=target_act,
        presync_activity=presync_act,
        clock_calibration=clock,
        workload_coverage=coverage,
        source_sha256=source_sha256,
        samples=compact_samples,
    )


# ---------------------------------------------------------------------------
# Operator Harness Construction (NVLink & RDMA, core & api)
# ---------------------------------------------------------------------------

_TOKEN_BITS = 31  # Buffer bounds the global row count to signed int32.


def _token_tags(tokens, h):
    """Repeat the global token ID as +/-1 bits, reserving zero for padding."""
    import torch

    bit = torch.arange(h, device=tokens.device) % _TOKEN_BITS
    return (((tokens[:, None] >> bit) & 1) * 2 - 1).to(torch.bfloat16)


def _route_weight_tags(rank, world, tokens, topk, device):
    """Encode (source rank, token, choice) in exact FP32 digits, reserving zero for padding."""
    import torch

    count = tokens * topk
    start = rank * count
    routes = torch.arange(start, start + count, device=device).view(tokens, topk)
    # Split before converting to FP32. All ranks must run the same number of
    # dispatches, including ranks whose own route IDs fit in the first digit.
    base = 1 << 24
    yield (routes % base + 1).float()
    if world * count > base:
        yield (routes // base + 1).float()


def _prepare_case_buffer(args, resources, case: CaseSpec, weight_dtype, need_grad):
    # A logical --ranks-per-domain hint need not match the physical LSA team.
    quotas = _build_token_quotas(args, resources.R, resources.lsa_size, case.tokens * case.topk)
    return resources.prepare(
        case.tokens, case.hidden, case.topk, case.experts, case.hp,
        weight_dtype=weight_dtype, need_grad=need_grad, token_quotas=quotas,
    )


def _case_routing_args(args, case):
    return argparse.Namespace(
        tokens=case.tokens, topk=case.topk, experts=case.experts,
        max_vio=case.target_vio, bias=case.bias, routing_dir=args.routing_dir,
    )


def _build_case_context(
    args, resources, world, rank, case, routing_cache, group=None,
    *, weight_dtype='bf16', op_list=None, buffer_need_grad=None,
):
    """Prepare Buffer, routing, reference dispatch plan, and expert tensors for one case."""
    import torch
    import torch.distributed as dist
    from moonep.inter_rank_sync import launch_inter_rank_sync

    S, H, K, E, Hp = case.tokens, case.hidden, case.topk, case.experts, case.hp
    dev = torch.device(f'cuda:{torch.cuda.current_device()}')
    if group is None:
        group = resources.group
    active_ops = args.operator_list if op_list is None else op_list
    need_grad = ('grad_reduce' in active_ops) if buffer_need_grad is None else bool(buffer_need_grad)
    buffer = _prepare_case_buffer(args, resources, case, weight_dtype, need_grad)
    ctx = buffer._require_ctx()
    use_rdma = buffer.rdma_enabled
    tr = ctx['transport']
    ranks_per_domain = tr.lsa_size

    route_args = _case_routing_args(args, case)
    topk, local_counts, global_counts = generate_case(route_args, world, rank, group=group, cache=routing_cache)
    realized_vio = route_args.realized_max_vio
    effective_bias = route_args.bias

    # Deterministic input payload for exact correctness validation.
    tokens = rank * S + torch.arange(S, device=dev)
    choices = torch.arange(K, device=dev)
    hidden = _token_tags(tokens, H)
    weights = ((tokens[:, None] + choices) % 31).float() / 32.0

    expert_output, dispatch_weights_ref, cu_seqlens, plan = buffer.dispatch(
        hidden, route_weights_sk=weights, topk_experts_sk=topk,
        tokens_per_expert=local_counts,
    )
    torch.cuda.synchronize()
    dist.barrier(group=group)

    # The final VM-group end includes segment padding. Rows after it are workspace.
    dispatch_rows = int(cu_seqlens[-1].item())
    # Local kernels move different amounts on different ranks. Report the
    # mean payload over the participating EP group, as in the PPU benchmark.
    dup_counts = plan.dup_counts.to(device='cpu', dtype=torch.int64)
    dist.all_reduce(dup_counts, group=group)
    groups, duplicates = dup_counts.tolist()

    # Prepare combine inputs/references.
    NvS = int(ctx['NvS'])
    combine_out_ref, combine_w_ref, _ = buffer.combine(
        plan=plan, hidden_nvsh=expert_output, route_weights_nvs=dispatch_weights_ref,
    )
    combine_out_ref = combine_out_ref.clone()
    combine_w_ref = combine_w_ref.clone()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    # Expert weight / scale / grad tensors (reused across Max VIO tiers of same shape).
    need_experts = any(op in active_ops for op in (*PREFETCH_WEIGHT_DTYPES, 'grad_reduce'))
    expert_tensors = resources.experts(need_grad=('grad_reduce' in active_ops)) if need_experts else None

    epn = E // world
    etc_cpu = plan.experts_to_copy.cpu()
    valid = etc_cpu >= 0
    total_copies = int(valid.sum().item())
    max_recv = int(valid.sum(dim=1).max().item())
    if bool(valid.any()):
        owners = etc_cpu[valid].long() // epn
        max_send = int(torch.bincount(owners, minlength=world).max().item())
        distinct_experts = torch.unique(etc_cpu[valid].long())
        max_distinct_send = int(torch.bincount(distinct_experts // epn, minlength=world).max().item())
        dst_ranks = torch.arange(world).unsqueeze(1).expand_as(etc_cpu)[valid]
        xdom_edges = int(((dst_ranks // ranks_per_domain) != (owners // ranks_per_domain)).sum().item())
    else:
        max_send = 0
        max_distinct_send = 0
        xdom_edges = 0
    prefetch_max_send = max_send
    two_stage_experts = int(plan.rail.two_stage.cpu().sum().item())

    def presync():
        launch_inter_rank_sync(ctx)

    active_quotas = buffer.token_quotas
    return dict(
        buffer=buffer, ctx=ctx, use_rdma=use_rdma, group=group,
        ranks_per_domain=ranks_per_domain, num_domains=tr.num_domains,
        lsa_size=tr.lsa_size,
        S=S, H=H, K=K, E=E, Hp=Hp, epn=epn, NvS=NvS,
        target_vio=case.target_vio, realized_vio=realized_vio, bias=effective_bias,
        routing_source=route_args.routing_source,
        plan_sha256=None,
        topk=topk, local_counts=local_counts, plan=plan,
        hidden=hidden, weights=weights,
        dispatch_rows=dispatch_rows, dispatch_weights_ref=dispatch_weights_ref,
        dup_group_count=groups / world, dup_loff_count=duplicates / world,
        expert_output=expert_output,
        combine_out_ref=combine_out_ref, combine_w_ref=combine_w_ref,
        expert_tensors=expert_tensors,
        max_recv=max_recv, max_send=max_send, max_distinct_send=max_distinct_send,
        xdom_edges=xdom_edges, total_copies=total_copies,
        two_stage_experts=two_stage_experts, prefetch_max_send=prefetch_max_send,
        quota_min=min(active_quotas), quota_max=max(active_quotas),
        presync=presync,
    )


def _dispatch_logical_bytes(tokens, hidden, topk, *, is_mx):
    """Count each routed activation and its valid scales, excluding padding and metadata."""
    return tokens * topk * (hidden + hidden // 32 if is_mx else hidden * 2)


def _mxfp8_input(hidden):
    """Encode the deterministic BF16 token tags and their padding as an MXFP8 pair."""
    import torch
    from benchmarks.utils.comm_resources import _mx_scale_shape

    rows, h = hidden.shape
    scales = torch.zeros(_mx_scale_shape(rows, h), dtype=torch.uint8, device=hidden.device)
    bits = torch.arange(_TOKEN_BITS, dtype=torch.int32, device=hidden.device)
    tokens = ((hidden[:, :_TOKEN_BITS] > 0).int() << bits).sum(dim=1, dtype=torch.int32)
    # Four base-254 digits cover all 31 bits. Offset each digit by its block
    # index so every full scale word identifies the token and varies by column.
    blocks = torch.arange(h // 32, dtype=torch.int32, device=hidden.device)
    digits = (tokens[:, None] // (254 ** (blocks % 4))) % 254
    codes = (digits + blocks) % 254 + 1
    scales[:rows, :h // 32] = codes.masked_fill_(hidden[:, :1] == 0, 0)
    tiles = scales.view(scales.size(0) // 128, 4, 32, scales.size(1) // 4, 4)
    return hidden.to(torch.float8_e4m3fn), tiles.transpose(1, 3).reshape(scales.shape)


def _make_op_harness(op_name: str, scope: str, state: dict, rank: int, world: int, group=None):
    """Build (launch_fn, prepare_fn, post_fn, validate_fn, logical_bytes) for an operator."""
    import torch
    import torch.distributed as dist
    from moonep.combine import launch_combine
    from moonep.combine_prologue import launch_combine_prologue
    from moonep.dispatch_epilogue import launch_dispatch_epilogue
    from moonep.planning import allocate_planning_outputs, launch_planning

    buffer = state['buffer']
    ctx = state['ctx']
    if group is None:
        group = state['group']
    use_rdma = state['use_rdma']
    plan = state['plan']
    S, H, K, Hp = state['S'], state['H'], state['K'], state['Hp']
    dev = state['hidden'].device

    def check_all(cond: bool, label: str):
        flag = torch.tensor(int(cond), dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if not flag.item():
            raise RuntimeError(f'{op_name} ({scope}) validation failed: {label} (rank={rank})')

    if op_name == 'planning':
        plan_scratch, ends_scratch = allocate_planning_outputs(ctx)
        topk_flat = state['topk'].reshape(-1)
        counts = state['local_counts']

        def launch():
            launch_planning(ctx, topk_flat, counts, ends_scratch, plan_scratch)

        def validate():
            check_all(torch.equal(plan_scratch.dst, plan.dst), 'planning dst')

        return launch, None, None, validate, 0

    if op_name in DISPATCH_OPERATORS:
        from moonep import mxfp8

        is_mx = op_name == 'dispatch_mxfp8'
        with_weights = op_name != 'dispatch_bwd'
        w_in = state['weights'] if with_weights else None
        h_in = _mxfp8_input(state['hidden']) if is_mx else state['hidden']
        logical_bytes = _dispatch_logical_bytes(S, H, K, is_mx=is_mx)
        rows = state['dispatch_rows']

        def check_dispatch(hidden, weights):
            reference = state['expert_output'][:rows]
            if is_mx:
                data, scales = hidden
                # BenchResources uses 128-token padding, so this prefix ends
                # on a complete scale tile, even for a partial input tile.
                ref_data, ref_scales = _mxfp8_input(reference)
                check_all(torch.equal(data[:rows].view(torch.uint8), ref_data.view(torch.uint8)), 'dispatch data')
                check_all(torch.equal(scales[:rows], ref_scales), 'dispatch scales')
            else:
                check_all(torch.equal(hidden[:rows], reference), 'dispatch hidden')
            if with_weights:
                check_all(torch.equal(weights[:rows], state['dispatch_weights_ref'][:rows]), 'dispatch weights')

        fresh = op_name == 'dispatch_fwd'
        prepare = None
        if scope == 'core':
            # Keep routing fixed and measure only dispatch. Forward builds
            # the duplicate, frame and channel tables on its own plan so
            # later benchmarks can still reuse the original reference plan.
            core_plan = plan.clone() if fresh else plan
            dispatcher = ctx['rdma_dispatch' if use_rdma else 'nvlink_dispatch']
            if fresh:
                # Ensure the clone cannot satisfy validation with stale tables.
                core_plan.primary_loffs.fill_(-1)
                core_plan.rail.two_stage.fill_(-1)
            if use_rdma and fresh:
                core_plan.rdma.send_index.fill_(-2)  # -1 is a valid empty route.
                core_plan.rdma.recv_counts.fill_(-1)
                # Planning normally resets these atomic cursors. A standalone
                # RDMA dispatch needs that reset before every timed/PM replay.
                # NVLink resets both counters inside its dispatch kernel.
                prepare = core_plan.dup_counts.zero_

            def launch(weights=w_in):
                dispatcher.launch(h_in, weights, core_plan, build_plan=fresh)

            output = mxfp8.allocate_output(ctx['NvS'], H, dev) if is_mx else ctx['hidden_buf_local']
            out_holder = [output, buffer.router_weight_buffer_view]

            def post():
                launch_dispatch_epilogue(ctx, core_plan, mxfp8_out=output if is_mx else None)
        else:
            post = None
            out_holder = [None, None]
            routing = (dict(topk_experts_sk=state['topk'], tokens_per_expert=state['local_counts'])
                       if fresh else dict(plan=plan))

            def launch(weights=w_in):
                h_out, w_out, _, _ = buffer.dispatch(
                    h_in, route_weights_sk=weights, **routing,
                )
                out_holder[0], out_holder[1] = h_out, w_out

        def validate():
            check_dispatch(*out_holder)
            if fresh and scope == 'core':
                # Atomic group reservations can permute the compact tables.
                # Compare the canonical row map, counts and forwarding flags.
                check_all(torch.equal(core_plan.dup_counts, plan.dup_counts)
                          and torch.equal(core_plan.primary_loffs, plan.primary_loffs)
                          and torch.equal(core_plan.rail.two_stage, plan.rail.two_stage),
                          'dispatch plan')
                if use_rdma:
                    check_all(torch.equal(core_plan.rdma.send_index, plan.rdma.send_index)
                              and torch.equal(core_plan.rdma.recv_counts, plan.rdma.recv_counts),
                              'dispatch channel tables')
            if is_mx:
                padding = state['expert_output'][:rows, 0] == 0
                for tags in _route_weight_tags(rank, world, S, K, dev):
                    # Only the BF16 hidden output aliases the window. Send negative
                    # tags for MXFP8 so stale BF16 weights in RDMA send slots fail too.
                    _, reference, _, _ = buffer.dispatch(
                        state['hidden'], route_weights_sk=tags, plan=plan, zero_copy=True,
                    )
                    expected = (-reference[:rows]).masked_fill_(padding, 0)
                    probe = -tags
                    buffer.router_weight_buffer_view.fill_(float('nan'))
                    _launch_with_readiness(lambda: launch(probe), state['presync'], _api_owns_presync(op_name, scope))
                    check_all(torch.equal(out_holder[1][:rows], expected), 'dispatch weight tags')

        return launch, prepare, post, validate, logical_bytes

    if op_name in ('dispatch_epilogue', 'combine_prologue'):
        if scope != 'core':
            raise ValueError(f'{op_name} is a core-only operator')
        prologue = op_name == 'combine_prologue'
        kernel = launch_combine_prologue if prologue else launch_dispatch_epilogue
        # Both kernels read one primary per group. Expansion writes each
        # duplicate, while reduction reads duplicates and stores the primary.
        rows = (1 + int(prologue)) * state['dup_group_count'] + state['dup_loff_count']
        logical_bytes = rows * H * 2
        used = state['dispatch_rows']
        reference = state['expert_output'][:used]
        local = ctx['hidden_buf_local'][:used]

        def launch():
            kernel(ctx, plan)

        if prologue:
            def prepare():
                # Reduction overwrites its own inputs on every invocation.
                local.copy_(reference)
        else:
            local.copy_(reference)
            duplicates = plan.dup_loffs[:int(plan.dup_counts[1].item())].long()

            def prepare():
                # Poison only the destinations. The primary rows stay intact.
                local.index_fill_(0, duplicates, float('nan'))

        def validate():
            if prologue and used:
                # Each copy has the same +/-1 tags. An exact primary sum
                # equals its tag times the number of rows mapped to it.
                factors = torch.bincount(plan.primary_loffs[:used], minlength=used).clamp_min_(1)
                factors = factors.to(torch.bfloat16)
                # Limit temporary storage for large hidden states.
                ok = True
                for start in range(0, used, 4096):
                    part = slice(start, start + 4096)
                    ok &= torch.equal(local[part], reference[part] * factors[part, None])
            else:
                ok = torch.equal(local, reference)
            check_all(ok, 'local duplicate rows')

        return launch, prepare, None, validate, logical_bytes

    if op_name in ('combine_fwd', 'combine_bwd'):
        with_weights = (op_name == 'combine_bwd')
        logical_bytes = S * K * H * 2
        if scope == 'core':
            output = torch.empty_like(state['hidden'])
            output_w = torch.empty_like(state['weights']) if with_weights else None

            # Prepare combine input buffers once before capture (read-only during core combine).
            ctx['hidden_buf_local'].copy_(state['expert_output'])
            if with_weights:
                ctx['weights_buf_local'].copy_(state['dispatch_weights_ref'].view(torch.int32))
            launch_combine_prologue(ctx, plan)
            torch.cuda.synchronize()
            dist.barrier(group=group)

            if use_rdma:
                rdma_comb = ctx['rdma_combine']

                def launch():
                    rdma_comb.launch_core(plan, output, output_w)
            else:
                def launch():
                    launch_combine(ctx, output, plan.dst, output_sk=output_w)

            def validate():
                check_all(torch.equal(output, state['combine_out_ref']), 'combine hidden')
                if with_weights:
                    check_all(torch.equal(output_w, state['combine_w_ref']), 'combine weights')

            return launch, None, None, validate, logical_bytes
        else:
            w_in = state['dispatch_weights_ref'] if with_weights else None
            out_holder = [None, None]

            def launch():
                h_out, w_out, _ = buffer.combine(
                    plan=plan, hidden_nvsh=state['expert_output'],
                    route_weights_nvs=w_in,
                )
                out_holder[0], out_holder[1] = h_out, w_out

            def validate():
                check_all(torch.equal(out_holder[0], state['combine_out_ref']), 'combine API hidden')
                if with_weights:
                    check_all(torch.equal(out_holder[1], state['combine_w_ref']), 'combine API weights')

            return launch, None, None, validate, logical_bytes

    if op_name in PREFETCH_WEIGHT_DTYPES:
        weights_local, pools, scales_local, scale_pools, _, _ = state['expert_tensors']
        layout = buffer._expert_layout
        per_expert_bytes = sum(layout.weight._row_bytes) + (
            sum(layout.scale._row_bytes) if layout.scale is not None else 0
        )
        logical_bytes = max(state['prefetch_max_send'], state['max_recv']) * per_expert_bytes
        if scope == 'core':
            op = ctx['prefetch']
            prepared = op.bind(plan.rail, plan)
            sources = (*weights_local, *(scales_local or ()))
            destinations = (*pools, *(scale_pools or ()))
            pool_views = tuple(buffer._expert_pool_view(pool) for pool in destinations)

            def launch():
                op._launch_validated(prepared, sources, pool_views)
        else:
            scale_kwargs = (
                dict(
                    local_gate_scale=scales_local[0],
                    local_up_scale=scales_local[1],
                    local_down_scale=scales_local[2],
                    gate_scale_prefetch_buffer=scale_pools[0],
                    up_scale_prefetch_buffer=scale_pools[1],
                    down_scale_prefetch_buffer=scale_pools[2],
                )
                if scales_local is not None else {}
            )

            def launch():
                buffer.prefetch_weight(
                    plan=plan,
                    local_gate_weight=weights_local[0],
                    local_up_weight=weights_local[1],
                    local_down_weight=weights_local[2],
                    gate_prefetch_buffer=pools[0],
                    up_prefetch_buffer=pools[1],
                    down_prefetch_buffer=pools[2],
                    **scale_kwargs,
                )

        return launch, None, None, None, logical_bytes

    if op_name == 'grad_reduce':
        _, _, _, _, grads_local, reduce_buffers = state['expert_tensors']
        # 3 FP32 projections (gate, up, down)
        logical_bytes = 3 * state['max_send'] * H * Hp * 4
        op = ctx['grad_reduce']
        prepared = op.bind(plan.rail, plan)
        occupied = int((plan.experts_to_copy[rank] >= 0).sum().item())

        def prepare():
            if occupied:
                for p_idx, pool in enumerate(reduce_buffers):
                    pool.local[:occupied].fill_(1.0 + p_idx)

        if scope == 'core':
            bindings = tuple(buffer._expert_pool_view(pool) for pool in reduce_buffers)

            def launch():
                op._launch_validated(prepared, grads_local, bindings)
        else:
            def launch():
                buffer.reduce_grad(
                    plan=plan,
                    local_gate_grad=grads_local[0],
                    local_up_grad=grads_local[1],
                    local_down_grad=grads_local[2],
                    gate_reduce_buffer=reduce_buffers[0],
                    up_reduce_buffer=reduce_buffers[1],
                    down_reduce_buffer=reduce_buffers[2],
                )
        return launch, prepare, None, None, logical_bytes

    raise ValueError(f'Unsupported operator: {op_name}')


# ---------------------------------------------------------------------------
# Rank Worker
# ---------------------------------------------------------------------------

def _run_group(args, group, world, rank, local_rank, summary_rows, per_rank_records, *, measure, profile):
    """Run an EP prefix. Only members enter its communication collectives."""
    import torch
    from benchmarks.utils.comm_resources import BenchResources

    cases = [replace(c, name=_case_name(args, world, c.name)) for c in resolve_cases(args)]
    cases.sort(key=lambda c: (c.tokens, c.hidden, c.topk, c.experts, c.hp))
    pm_cases = [c for c in cases if args.pm_case_set is None or c.name in args.pm_case_set]
    if not pm_cases:
        profile = False
        if not measure:
            return {}, {}

    resources = BenchResources(
        group, world, num_sms=args.sms, transport=args.transport,
        reuse=args.resource_reuse,
        num_contexts=args.contexts, expected_lsa_size=args.nvlink_domain_size or args.ranks_per_domain,
    )
    routing_cache = {}

    if rank == 0:
        print(
            f"=== bench_comm: ep={world} transport={args.transport} "
            f"domain={args.nvlink_domain_size or 'auto'} scope={args.scope} "
            f"reuse={args.resource_reuse} cases={len(cases)} ops={','.join(args.operator_list)} "
            f"samples={args.samples}x{args.inner} warmup={args.warmup_replays}x{args.inner} "
            f"pm={profile} ===",
            flush=True,
        )
        hdr = (
            f"{'case':<18} {'op':<15} {'scope':<5} {'vio':>6} {'p50_us':>9} "
            f"{'p10_us':>9} {'p90_us':>9} {'iqr%':>6} {'logical GB/s':>12} {'flag':<8}"
        )
        print(hdr, flush=True)
        print('-' * len(hdr), flush=True)

    op_groups = _group_ops_by_weight_dtype(args.operator_list)

    try:
        # ------------------------------------------------------------------
        # Phase 1: Pure Uninstrumented Performance Measurement (no CUPTI)
        # ------------------------------------------------------------------
        for group_idx, (weight_dtype, group_ops) in enumerate(op_groups if measure else ()):
            for case in cases:
                cname = case.name
                state = _build_case_context(
                    args, resources, world, rank, case, routing_cache, group=group,
                    weight_dtype=weight_dtype, op_list=group_ops,
                )
                for op_name in group_ops:
                    for scope in _scopes(op_name, case.topk, args.scope):
                        launch_fn, prepare_fn, post_fn, validate_fn, logical_bytes = _make_op_harness(
                            op_name, scope, state, rank, world, group=group,
                        )
                        measured = _measure_op_graph(
                            launch_fn, state['presync'],
                            samples=args.samples, inner=args.inner,
                            warmup_replays=args.warmup_replays,
                            api_presync=_api_owns_presync(op_name, scope),
                            prepare_fn=prepare_fn, post_sample_fn=post_fn, group=group,
                        )
                        if validate_fn is not None:
                            validate_fn()
                        launch_fn = prepare_fn = post_fn = validate_fn = None
                        stats = _summarize_samples(measured['critical_us'], args.stability_warn_pct)
                        gbps = (logical_bytes / stats['p50_us'] * 1e6 / 1e9) if (logical_bytes and stats['p50_us'] > 0) else 0.0
                        row = dict(
                            case=cname,
                            ep=world,
                            domains=state['num_domains'],
                            ranks_per_domain=state['ranks_per_domain'],
                            lsa_size=state['lsa_size'],
                            transport='rdma' if state['use_rdma'] else 'nvlink',
                            H=case.hidden, K=case.topk, S=case.tokens, E=case.experts, Hp=case.hp,
                            sms=resources.num_sms,
                            contexts=_operator_contexts(state['buffer'], op_name),
                            routing_source=state['routing_source'],
                            target_max_vio=case.target_vio,
                            realized_max_vio=state['realized_vio'],
                            bias=state['bias'],
                            operator=op_name,
                            scope=scope,
                            logical_bytes=logical_bytes,
                            gbps=gbps,
                            max_recv=state['max_recv'],
                            max_send=state['max_send'],
                            max_distinct_send=state['max_distinct_send'],
                            xdom_edges=state['xdom_edges'],
                            total_copies=state['total_copies'],
                            two_stage_experts=state['two_stage_experts'],
                            quota_min=state['quota_min'],
                            quota_max=state['quota_max'],
                            **stats,
                        )
                        summary_rows.append(row)
                        if args.save_per_rank and args.output is not None:
                            per_rank_records.append(dict(
                                case=cname, ep=world, operator=op_name, scope=scope,
                                critical_us=measured['critical_us'],
                                local_samples_us=measured['local_samples_us'],
                                local_invocations_us=measured['local_invocations_us'],
                            ))
                        if rank == 0:
                            flag = 'UNSTABLE' if stats['unstable'] else 'OK'
                            print(
                                f"{cname:<18} {op_name:<15} {scope:<5} {state['realized_vio']:>6.2f} "
                                f"{fmt4(stats['p50_us']):>9} {fmt4(stats['p10_us']):>9} "
                                f"{fmt4(stats['p90_us']):>9} {stats['iqr_pct']:>5.1f}% "
                                f"{fmt4(gbps):>12} {flag:<8}",
                                flush=True,
                            )
                state = None
                resources.finish_case()
            if group_idx + 1 < len(op_groups):
                resources.release_buffer()
                torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Phase 2: Optional CUPTI PM Sampling (reusing live transport/Buffer)
        # ------------------------------------------------------------------
        if profile:
            from benchmarks.utils.cupti_utils import DEFAULT_METRIC_KEYS, NVLINK_DEFAULT_METRIC_KEYS, resolve_metrics
            default_keys = DEFAULT_METRIC_KEYS if resources.lsa_size < world else NVLINK_DEFAULT_METRIC_KEYS
            metric_keys = args.metric_keys or default_keys
            cupti_metrics, metric_meta = resolve_metrics(metric_keys)
            if rank == 0:
                print(f"\n=== Phase 2: PM sampling (metrics={','.join(metric_keys)}) ===", flush=True)
            pm_prestart = args.warmup_replays * args.inner
            live_key = (
                (resources.shape[5], resources.shape[0], resources.shape[1],
                 resources.shape[2], resources.shape[3], resources.shape[4])
                if resources.shape is not None else None
            )
            pm_op_groups = [
                (wd, [op for op in gops if op in args.pm_op_set], 'grad_reduce' in gops)
                for wd, gops in op_groups
            ]
            pm_op_groups = [(wd, gops, bng) for wd, gops, bng in pm_op_groups if gops]
            # Visit the currently-live Buffer shape first to avoid an extra Buffer rebuild.
            pm_op_groups.sort(key=lambda item: 0 if live_key is not None and item[0] == live_key[0] else 1)
            for group_idx, (weight_dtype, group_ops, buffer_need_grad) in enumerate(pm_op_groups):
                ordered_cases = sorted(
                    pm_cases,
                    key=lambda c: (
                        0 if live_key == (weight_dtype, c.tokens, c.hidden, c.topk, c.experts, c.hp) else 1,
                        c.tokens, c.hidden, c.topk, c.experts, c.hp,
                    ),
                )
                for case in ordered_cases:
                    cname = case.name
                    state = _build_case_context(
                        args, resources, world, rank, case, routing_cache, group=group,
                        weight_dtype=weight_dtype, op_list=group_ops,
                        buffer_need_grad=buffer_need_grad,
                    )
                    for op_name in group_ops:
                        for scope in _scopes(op_name, case.topk, args.scope):
                            launch_fn, prepare_fn, post_fn, _, _ = _make_op_harness(
                                op_name, scope, state, rank, world, group=group,
                            )
                            cfg = dict(
                                ep=world, tokens=case.tokens, hidden=case.hidden, topk=case.topk,
                                experts=case.experts, hp=case.hp,
                                max_vio=case.target_vio, realized_max_vio=state['realized_vio'],
                                bias=state['bias'], sms=resources.num_sms,
                                contexts=_operator_contexts(state['buffer'], op_name),
                                routing_source=state['routing_source'],
                                ranks_per_domain=state['ranks_per_domain'],
                                transport='rdma' if state['use_rdma'] else 'nvlink',
                                operator=op_name, scope=scope,
                            )
                            record = _capture_op_pm(
                                launch_fn, state['presync'],
                                local_rank=local_rank, rank=rank, world=world,
                                ranks_per_domain=state['ranks_per_domain'],
                                operator=op_name, scope=scope, config=cfg,
                                cupti_metrics=cupti_metrics, metric_meta=metric_meta,
                                interval_ns=args.pm_interval_ns,
                                max_samples=args.pm_max_samples,
                                hardware_bytes=args.pm_hardware_bytes,
                                prestart_warmup_replays=pm_prestart,
                                prepare_fn=prepare_fn, post_fn=post_fn,
                                clock_sync_fn=state['presync'] if world > 1 else None, group=group,
                            )
                            launch_fn = prepare_fn = post_fn = None
                            pm_dir = args.output / 'cases' / cname / f'{op_name}_{scope}' / 'pm'
                            write_json_gz(pm_dir / f'rank{rank}.json.gz', record)
                            if rank == 0:
                                print(
                                    f"PM_PASS {cname} {op_name} ({scope}) "
                                    f"activity={record['kernel_us']:.2f} us samples={len(record['samples'])}",
                                    flush=True,
                                )
                    state = None
                    resources.finish_case()
                if group_idx + 1 < len(pm_op_groups):
                    resources.release_buffer()
                    torch.cuda.empty_cache()
    finally:
        resources.close()
    return resources.total, resources.counts


def run_rank(argv):
    args, _ = parse_workload(argv, for_launch=False)
    import torch
    import torch.distributed as dist

    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    groups = _ep_groups(args, world)
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(1)
    backend = 'cpu:gloo,cuda:nccl'
    if not dist.is_initialized():
        # Non-participants may wait for the entire subgroup sweep.
        dist.init_process_group(backend, timeout=timedelta(hours=2))

    summary_rows, per_rank_records = [], []
    timings, counts = Counter(), Counter()
    sweep_start = time.perf_counter()
    try:
        # Keep all timing ahead of CUPTI. A single group can reuse its live
        # transport for PM. Multiple groups release it before changing EP.
        phases = [(True, args.pm)]
        if args.pm and len(groups) > 1:
            phases = [(True, False), (False, True)]
        for measure, profile in phases:
            for ep, config in groups:
                group = dist.group.WORLD if ep == world else dist.new_group(list(range(ep)), backend=backend)
                if rank < ep:
                    try:
                        elapsed, calls = _run_group(
                            config, group, ep, rank, local_rank, summary_rows, per_rank_records,
                            measure=measure, profile=profile,
                        )
                        timings.update(elapsed)
                        counts.update(calls)
                    finally:
                        if ep < world:
                            dist.destroy_process_group(group)
                if ep < world:
                    # Wait on the CPU so idle ranks leave their GPUs unused.
                    dist.all_reduce(torch.zeros(1, device='cpu'))

        sweep_s = time.perf_counter() - sweep_start
        if args.save_per_rank and args.output is not None and per_rank_records:
            write_json_gz(args.output / 'ranks' / f'rank{rank:03d}.json.gz', dict(
                rank=rank, world=world, check='PASS', records=per_rank_records,
            ))
        if rank == 0:
            if args.output is not None and summary_rows:
                args.output.mkdir(parents=True, exist_ok=True)
                with (args.output / 'summary.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
                    writer.writeheader()
                    writer.writerows(summary_rows)
                write_json(args.output / 'summary.json', dict(
                    world=world, sweep_seconds=sweep_s, resource_reuse=args.resource_reuse,
                    host_timings=dict(timings), host_counts=dict(counts), rows=summary_rows,
                ))
            print(f"\n=== bench_comm done in {sweep_s:.2f}s (rows={len(summary_rows)}, "
                  f"resource_counts={dict(counts)}) ===", flush=True)
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Multi-Node / Single-Node Launcher
# ---------------------------------------------------------------------------

def _rank_workload_args(args) -> list[str]:
    base_keys = vars(build_parser(for_launch=False).parse_args([]))
    out = []
    for key in base_keys:
        val = getattr(args, key)
        if isinstance(val, bool):
            if val:
                out.append('--' + key.replace('_', '-'))
        elif val is not None:
            out.extend(['--' + key.replace('_', '-'), str(val)])
    return out


def _select_hca(local_rank: int):
    selector = Path(__file__).resolve().parent / 'utils' / 'select_rdma_hca.py'
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    physical = visible[local_rank] if visible[0] else str(local_rank)
    return json.loads(subprocess.check_output(
        [sys.executable, str(selector), '--gpu', physical, '--json'], text=True,
    ))


def launch_case(args, workload_args, world: int, *, rank_cmd_fn=None):
    root = args.output.resolve()
    node_dir = root / 'launch' / f'node{args.node_rank:02d}'
    node_dir.mkdir(parents=True, exist_ok=True)
    base_env = dict(
        os.environ,
        MASTER_ADDR=args.master_addr,
        MASTER_PORT=str(args.master_port),
        NODE_RANK=str(args.node_rank),
        WORLD_SIZE=str(world),
    )
    if args.pm:
        from benchmarks.utils.cupti_utils import subprocess_env
        base_env = subprocess_env(base_env)

    processes = {}
    cmd_fn = rank_cmd_fn or (lambda wargs: [sys.executable, '-u', '-m', 'benchmarks.bench_comm', 'rank', *wargs])
    try:
        for local in range(args.local_size):
            global_rank = args.node_rank * args.local_size + local
            rank_env = dict(base_env, LOCAL_RANK=str(local), RANK=str(global_rank))
            set_vars, unset_vars = nccl_domain_env(
                global_rank, world, args.nvlink_domain_size, args.transport,
            )
            for k in unset_vars:
                rank_env.pop(k, None)
            rank_env.update(set_vars)

            if (not args.no_auto_hca and args.transport != 'nvlink'
                    and (args.nvlink_domain_size is None or args.nvlink_domain_size < world)):
                try:
                    topology = _select_hca(local)
                except (OSError, subprocess.CalledProcessError) as error:
                    raise RuntimeError(
                        f'Automatic RDMA adapter selection failed for local rank {local}. '
                        'Use --no-auto-hca to let NCCL choose, or --transport nvlink for a single NVLink domain.'
                    ) from error
                rank_env['NCCL_IB_HCA'] = '=' + topology['selected']['nic']
                if 'method' in topology:
                    rank_env['NCCL_IB_DATA_DIRECT'] = '1' if topology['method'] == 'data-direct' else '0'

            # Keep diagnostics on the terminal. Results contain only workload
            # and timing data, independent of the launcher's environment.
            processes[global_rank] = subprocess.Popen(
                cmd_fn(workload_args), env=rank_env, start_new_session=True,
            )
        deadline = time.monotonic() + args.timeout
        while True:
            codes = {rank: proc.poll() for rank, proc in processes.items()}
            failed = {rank: code for rank, code in codes.items() if code not in (None, 0)}
            if failed:
                raise RuntimeError(f'Rank failures: {failed}')
            if None not in codes.values():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Local rank deadline exceeded')
            time.sleep(0.5)
        write_json(node_dir / 'complete.json', dict(valid=True, exit_codes=codes))
    finally:
        for p in processes.values():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in processes.values():
            if p.poll() is None:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def launch_world(args, ap):
    if args.local_size < 1:
        ap.error('--local-size must be positive')
    if args.nnodes < 1 or not (0 <= args.node_rank < args.nnodes):
        ap.error('Invalid --nnodes / --node-rank')
    world = args.nnodes * args.local_size
    try:
        _ep_groups(args, world)
    except ValueError as exc:
        ap.error(str(exc))
    return world


def run_launch(argv):
    args, ap = parse_workload(argv, for_launch=True)
    world = launch_world(args, ap)
    try:
        resolved = resolve_cases(args)
    except ValueError as exc:
        ap.error(str(exc))

    quotas = {}
    for ep, config in _ep_groups(args, world):
        width = ep if config.transport == 'nvlink' or ep == 1 else config.nvlink_domain_size
        quotas[ep] = {}
        for k in sorted({c.topk for c in resolved}):
            try:
                quotas[ep][k] = _build_token_quotas(config, ep, width, args.tokens * k)
            except ValueError as exc:
                ap.error(f'Invalid token quotas for EP={ep}, S={args.tokens}, K={k}: {exc}')

    sweep = args.sweep or len(resolved) > 1
    isolated = sweep and args.sweep_mode == 'isolated'
    launch_specs = resolved if isolated else [None]
    local_ranks = list(range(args.node_rank * args.local_size, (args.node_rank + 1) * args.local_size))
    cases, planned = [], []
    root = args.output or Path('.')
    for idx, spec in enumerate(launch_specs):
        case = argparse.Namespace(**vars(args))
        if spec is not None:
            case.sweep = False
            case.max_vios = None
            case.max_vio = spec.target_vio
            case.bias = spec.bias
            case.hidden = spec.hidden
            case.topk = spec.topk
            if args.pm_case_set is not None:
                names = {_case_name(args, ep, spec.name) for ep in args.ep_sizes or [world]}
                chosen = names & args.pm_case_set
                case.pm = bool(chosen)
                case.pm_cases = ','.join(sorted(chosen)) if chosen else None
                if not chosen:
                    case.pm_ops = case.metrics = None
        case.output = root / spec.name if spec is not None else root
        case.master_port = args.master_port + idx
        wargs = _rank_workload_args(case)
        workloads = describe_workloads(case)
        if args.ep_sizes:
            specs = resolve_cases(case)
            workloads = [dict(w, ep=ep, name=_case_name(args, ep, c.name))
                         for ep in args.ep_sizes for w, c in zip(workloads, specs, strict=True)]
        planned.append(dict(workloads=workloads))
        cases.append((case, wargs))

    plan = dict(
        transport=args.transport,
        world=world,
        nnodes=args.nnodes,
        local_size=args.local_size,
        node_rank=args.node_rank,
        ranks=local_ranks,
        ep_sizes=args.ep_sizes or [world],
        nvlink_domain_size=args.nvlink_domain_size,
        ranks_per_domain=args.ranks_per_domain,
        operators=args.operator_list,
        scope=args.scope,
        pm=args.pm,
        resource_reuse=args.resource_reuse,
        save_per_rank=args.save_per_rank,
        sweep_mode=args.sweep_mode if sweep else None,
        launches=planned,
    )
    if args.dry_run:
        if args.slow_rank_list or args.quota_headroom:
            if len(quotas) == 1:
                plan['token_quotas_by_topk'] = next(iter(quotas.values()))
            else:
                plan['token_quotas_by_ep'] = quotas
        plan['nccl_environment_overrides'] = {}
        for rank in local_ranks:
            overrides, unset = nccl_domain_env(rank, world, args.nvlink_domain_size, args.transport)
            plan['nccl_environment_overrides'][rank] = dict(set=overrides, unset=unset)
        print(json.dumps(plan, indent=2))
        return

    node_dir = root / 'launch' / f'node{args.node_rank:02d}'
    write_json(node_dir / 'plan.json', plan)
    for case, wargs in cases:
        launch_case(case, wargs, world)
    write_json(node_dir / 'complete.json', dict(valid=True, launches=len(cases)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('launch', 'rank'):
        cmd, rest = argv[0], argv[1:]
        (run_launch if cmd == 'launch' else run_rank)(rest)
    elif 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        # Direct torchrun compatibility: `torchrun ... -m benchmarks.bench_comm ...`
        run_rank(argv)
    else:
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument('command', choices=('launch', 'rank'),
                        help='launch: spawn local GPU workers; rank: run under torchrun')
        ap.parse_args(argv[:1])


if __name__ == '__main__':
    main()
