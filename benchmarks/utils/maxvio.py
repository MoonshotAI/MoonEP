"""Calibrate communication benchmark routes against realized global expert counts."""

import argparse
import json
import math
from pathlib import Path
import tempfile


TARGETS = (0.01, 0.2, 5.0, 10.0, 30.0)
SEED = 1234
DEFAULT_TOKENS = 8192
DEFAULT_EXPERTS = 896
DEFAULT_INTERMEDIATE = 3072
HIDDEN_SIZES = (3584, 7168)
TOPKS = (8, 16)


def _vio_label(target):
    return 'vio' + str(float(target)).removesuffix('.0')


def case_name(ranks, topk, target):
    return f'ep{ranks}_k{topk}_{_vio_label(target)}'


def max_vio(counts):
    return max(counts) * len(counts) / sum(counts) - 1


def calibrate(tokens, topk, experts, ranks, target, device):
    """Bisect sigma with the same global seed and per-rank draws as the timed workload."""
    import torch
    from tests.generate_topk_routing import generate_topk_routing

    def sample(bias):
        total = torch.zeros(experts, device=device, dtype=torch.int64)
        for rank in range(ranks):
            _, counts = generate_topk_routing(tokens, topk, experts, ranks, bias, device, SEED, rank)
            total += counts
        return total.tolist()

    return select_bias(tokens * topk * ranks, topk, experts, target, sample)


def select_bias(hits, topk, experts, target, sample):
    """Choose the closest observed peak, stopping at the nearest representable hit count."""
    if not math.isfinite(target) or not 0 <= target <= experts / topk - 1:
        raise ValueError(f'target Max VIO must be in [0, {experts / topk - 1:g}]')
    desired_peak = round((1 + target) * hits / experts)
    # Zero sigma selects round robin. Keep all positive targets on the same
    # seeded multinomial sampler, even below the observed imbalance.
    lo = 1e-12 if target > 0 else 0.0
    hi = 1.0
    best_bias = lo
    best = sample(lo)
    error = abs(max(best) - desired_peak)
    if error:
        while True:
            counts = sample(hi)
            peak = max(counts)
            if abs(peak - desired_peak) < error:
                best_bias, best, error = hi, counts, abs(peak - desired_peak)
            if not error or peak >= desired_peak:
                break
            lo, hi = hi, 2 * hi
            if hi > 16:
                raise ValueError(f'target {target:g} exceeds the measured routing range')
        for _ in range(32):
            if not error:
                break
            mid = (lo + hi) / 2
            counts = sample(mid)
            peak = max(counts)
            if abs(peak - desired_peak) < error:
                best_bias, best, error = mid, counts, abs(peak - desired_peak)
            if peak < desired_peak:
                lo = mid
            else:
                hi = mid
    return best_bias, best


def add_routing_args(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--max-vio', '--maxvio', type=float, help='run a single target global expert Max VIO')
    mode.add_argument('--bias', type=float, help='explicit sigma for reproducing an existing bias case')
    parser.add_argument('--max-vios', help='comma-separated targets for the matrix (default: 0.01,0.2,5,10,30)')
    parser.add_argument('--routing-dir', type=Path, help='read calibrated counts and sigma from benchmarks.utils.maxvio')


def select_workload_mode(parser, args):
    single = args.max_vio is not None or args.bias is not None
    if single and (args.sweep or args.max_vios is not None):
        parser.error('choose a single --max-vio or --bias, or use the Max VIO matrix')
    args.sweep = not single
    if args.sweep:
        args.sweep_shape = (args.hidden, args.topk)
    else:
        if args.hidden is None:
            args.hidden = HIDDEN_SIZES[0]
        if args.topk is None:
            args.topk = TOPKS[-1]


def workload_shapes(args):
    if args.sweep:
        targets = TARGETS if args.max_vios is None else tuple(map(float, args.max_vios.split(',')))
        if not targets or any(not math.isfinite(t) or t < 0 for t in targets) or len(set(targets)) != len(targets):
            raise ValueError('sweep targets must be distinct finite nonnegative Max VIO values')
        # Older callers populate hidden/topk with their single-case defaults even in matrix mode.
        hidden, topk = getattr(args, 'sweep_shape', (None, None))
        hidden_sizes = HIDDEN_SIZES if hidden is None else (hidden,)
        topks = TOPKS if topk is None else (topk,)
        return [(h, k, target, None) for h in hidden_sizes for k in topks for target in targets]
    if args.max_vios is not None:
        raise ValueError('--max-vios requires --sweep')
    target = TARGETS[0] if args.max_vio is None and args.bias is None else args.max_vio
    return [(args.hidden, args.topk, target, args.bias)]


def workload_name(hidden, topk, target, bias):
    suffix = _vio_label(target) if target is not None else f'bias{bias:g}'
    return f'h{hidden}_k{topk}_{suffix}'


def describe_workloads(args):
    cases = []
    for hidden, topk, target, bias in workload_shapes(args):
        case = dict(hidden=hidden, topk=topk)
        if target is None:
            case['bias'] = bias
        else:
            case['target_max_vio'] = target
        cases.append(case)
    return cases


def plan_filename(args, ranks):
    if args.max_vio is not None:
        return case_name(ranks, args.topk, args.max_vio) + '.json.gz'
    return f'ep{ranks}_k{args.topk}_b{args.bias:g}.json.gz'


def _load_calibration(args, ranks, group):
    """Share one file snapshot before any rank can skip or enter calibration collectives."""
    import torch
    import torch.distributed as dist

    if args.routing_dir is None:
        return None
    if args.max_vio is None:
        raise ValueError('--routing-dir requires a target Max VIO')
    path = args.routing_dir / (case_name(ranks, args.topk, args.max_vio) + '.json')
    snapshot = [None]
    if dist.get_rank(group) == 0:
        try:
            snapshot[0] = path.read_bytes()
        except OSError as exc:
            # Peers must receive the failure before the reader raises.
            snapshot[0] = exc
    dist.broadcast_object_list(snapshot, group_src=0, group=group, device=torch.device('cpu'))
    data = snapshot[0]
    if isinstance(data, OSError):
        raise data

    spec = json.loads(data)
    identity = dict(ranks=ranks, tokens=args.tokens, topk=args.topk, experts=args.experts,
                    seed=SEED, target_maxvio=args.max_vio, capacity=args.tokens * args.topk)
    if any(spec[key] != value for key, value in identity.items()):
        raise ValueError(f'routing workload differs from {path}')
    counts, bias = spec['counts'], spec['bias']
    if spec.get('balanced') or (args.max_vio > 0 and bias == 0):
        raise ValueError(
            f'Incompatible routing snapshot in {path}. Regenerate it with python -m benchmarks.utils.maxvio'
        )
    if (len(counts) != args.experts or sum(counts) != ranks * args.tokens * args.topk
            or not math.isfinite(bias) or bias < 0 or max_vio(counts) != spec['maxvio']):
        raise ValueError(f'calibration Max VIO disagrees with counts in {path}')
    return bias, tuple(counts)


def generate_case(args, ranks, rank, *, group=None, cache=None):
    """Generate the timed rank's routes and check the global counts outside capture.

    Cache routes across hidden sizes with the same workload and calibration.
    A replacement file can change the bias or counts without changing its path.
    """
    import torch.distributed as dist
    from tests.generate_topk_routing import generate_topk_routing

    if group is not None:
        rank = dist.get_rank(group)
        if rank < 0 or dist.get_world_size(group) != ranks:
            raise ValueError('routing group must contain the calling rank and match the EP size')
    if args.bias is None and args.max_vio is None:
        args.max_vio = TARGETS[0]

    calibration = _load_calibration(args, ranks, group)
    args.routing_source = 'file' if calibration is not None else (
        'online' if args.max_vio is not None else 'bias'
    )
    cache_key = (group, ranks, rank, args.tokens, args.topk, args.experts, args.max_vio,
                 args.bias if args.max_vio is None else None, calibration)
    if cache is not None and cache_key in cache:
        cached = cache[cache_key]
        args.bias = cached['bias']
        args.realized_max_vio = cached['realized_max_vio']
        return cached['route'], cached['local'], cached['total']

    def draw(bias):
        route, local = generate_topk_routing(args.tokens, args.topk, args.experts, ranks, bias, 'cuda', SEED, rank)
        total = local.cpu().long()
        dist.all_reduce(total, group=group)
        return route, local, total

    expected = None
    if calibration is not None:
        args.bias, expected = calibration
    elif args.max_vio is not None:
        args.bias, expected = select_bias(
            args.tokens * args.topk * ranks, args.topk, args.experts, args.max_vio,
            lambda bias: draw(bias)[2].tolist(),
        )
    route, local, total = draw(args.bias)
    counts = total.tolist()
    if expected is not None and counts != list(expected):
        raise ValueError('timed global counts differ from calibrated counts')
    args.realized_max_vio = max_vio(counts)
    if cache is not None:
        cache[cache_key] = dict(bias=args.bias, realized_max_vio=args.realized_max_vio,
                                route=route, local=local, total=total)
    return route, local, total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--ranks', type=int, required=True)
    ap.add_argument('--domain', type=int, required=True)
    ap.add_argument('--topk', type=int, required=True)
    ap.add_argument('--tokens', type=int, default=DEFAULT_TOKENS)
    ap.add_argument('--experts', type=int, default=DEFAULT_EXPERTS)
    ap.add_argument('--targets', nargs='+', type=float, default=TARGETS)
    args = ap.parse_args()
    if (min(args.ranks, args.domain, args.topk, args.tokens, args.experts) < 1
            or args.ranks % args.domain or args.experts % args.ranks or args.topk > args.experts):
        ap.error('invalid topology or routing dimensions')
    args.output.mkdir(parents=True, exist_ok=True)
    for target in args.targets:
        bias, counts = calibrate(args.tokens, args.topk, args.experts, args.ranks, target, 'cuda')
        achieved = max_vio(counts)
        path = args.output / (case_name(args.ranks, args.topk, target) + '.json')
        spec = dict(tokens=args.tokens, ranks=args.ranks, domain=args.domain, capacity=args.tokens * args.topk,
                    topk=args.topk, experts=args.experts, seed=SEED, counts=counts,
                    target_maxvio=target, maxvio=achieved, bias=bias)
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
            json.dump(spec, tmp, separators=(',', ':'))
            tmp.write('\n')
        Path(tmp.name).replace(path)
        print(f'{path.name}  target={target:g}  realized={achieved:.8f}  bias={bias:.12g}', flush=True)


if __name__ == '__main__':
    main()
