"""Validate IKET captures and export calibrated Perfetto traces per rank.

Automatically detects whether ``RUN_DIR`` is a dispatch/combine capture or a
prefetch capture from ``workload-pid*.json`` and exports calibrated Perfetto
traces retaining every CTA and warp.

Usage:
    python -m benchmarks.analyze_iket RUN_DIR [--output DIR] [--world N]
    python -m benchmarks.profile_iket analyze RUN_DIR [--output DIR] [--world N]
"""

import argparse
from collections import defaultdict
import concurrent.futures
import gzip
import json
from pathlib import Path
import subprocess
import sys

COMBINE_PROFILES = ("unweighted", "weighted")


def profiles_for(workload):
    return [profile for op in workload.get('operators', ['combine'])
            for profile in (('dispatch',) if op == 'dispatch' else COMBINE_PROFILES)]


def load(path):
    try:
        import orjson

        return orjson.loads(path.read_bytes())
    except ImportError:
        return json.loads(path.read_text())


class ExportFields(dict):
    """Discard decoded metadata that no export/validation operation consumes."""

    def __setitem__(self, key, value):
        if key not in {"internalEvents", "rangeColor", "rangeId", "rangeScope", "rangeType"}:
            super().__setitem__(key, value)


def load_decoded(path, stream=False):
    if not stream:
        return load(path)
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError('--stream-json requires the optional ijson package') from exc
    # The parser constructs one range at a time. Internal event lists are dropped
    # before the range is retained; timestamps, labels and locations stay intact.
    with path.open('rb') as handle:
        values = ijson.items(handle, '', map_type=ExportFields)
        data = next(values)
        assert next(values, None) is None, 'Multiple decoded JSON documents'
    return data


def graph_kernels(data):
    result = []
    for graph, launches in data["graphLaunches"].items():
        for launch in launches:
            name = launch["kernelName"]
            dispatch = any(data['stringTable'][r['rangeNameIdx']] == 'dispatch'
                           for r in launch.get('ranges', []))
            if "RdmaCombineKernel" in name or "reduce_kernel_" in name or dispatch:
                assert launch.get("ranges"), ("empty trace", graph, name)
                result.append((graph, launch))
    return sorted(result, key=lambda x: min(r["startTs"] for r in x[1]["ranges"]))


def read_rank(root, rank, world):
    folder = root / f"rank{rank:03d}"
    assert load(folder / "rank.json")["rank"] == rank
    assert load(folder / "exit.json")["exit_code"] == 0, ("profiler failed", rank)
    matches = []
    for path in (folder / "profile/iket").glob("pid_*/iket.decoded_results.json"):
        # Resolve PID using the calibration written by the actual workload.
        pid = int(path.parent.name.split("_")[1], 16)
        clock = folder / f"clock-rank{rank}-pid{pid}-before.json"
        if clock.exists():
            matches.append((path, clock))
    assert len(matches) == 1, (rank, "ambiguous/missing workload", matches)
    path, clock = matches[0]
    before = load(clock)
    after = load(clock.with_name(clock.name.replace("-before", "-after")))
    workload = load(folder / f'workload-pid{before["pid"]}.json')
    assert (
        workload["rank"] == rank
        and workload["world"] == world
        and workload["graph_correctness"]
    )
    assert before["world"] == after["world"] == world
    # Both calibration intervals must have a common offset. If not, drift or a
    # clock step requires a fresh capture; do not silently align kernel starts.
    lower = max(before["gpu_to_root_ns"][0], after["gpu_to_root_ns"][0])
    upper = min(before["gpu_to_root_ns"][1], after["gpu_to_root_ns"][1])
    assert lower <= upper, (rank, "clock bounds do not overlap", before, after)
    return path, dict(
        rank=rank,
        offset_ns=(lower + upper) // 2,
        uncertainty_ns=(upper - lower) / 2,
        gpu_sample_ns=before["gpu_sample_ns"],
        workload=workload,
    )


def _clock_summary(clock):
    """Keep alignment data separate from the input capture's workload manifest."""
    return {key: clock[key] for key in ('rank', 'gpu_sample_ns', 'offset_ns', 'uncertainty_ns')}


class Writer:
    def __init__(self, path):
        from iket.profiler.perfetto_trace_pb2 import Trace, TracePacket, TrackEvent

        self._Trace = Trace
        self._TracePacket = TracePacket
        self._TrackEvent = TrackEvent
        self.file = (
            gzip.open(path, "wb", compresslevel=1)
            if path.suffix == ".gz"
            else path.open("wb")
        )
        self.uuid = 0

    def packet(self, p):
        self.file.write(self._Trace(packet=[p]).SerializeToString())

    def track(self, name, parent=None, *, ordered_children=False, order=None):
        self.uuid += 1
        p = self._TracePacket()
        p.track_descriptor.uuid = self.uuid
        p.track_descriptor.name = name
        if parent is not None:
            p.track_descriptor.parent_uuid = parent
        if ordered_children:
            p.track_descriptor.child_ordering = p.track_descriptor.EXPLICIT
        if order is not None:
            p.track_descriptor.sibling_order_rank = order
        self.packet(p)
        return self.uuid

    def event(self, ts, uuid, name, begin, sequence):
        p = self._TracePacket(timestamp=ts, trusted_packet_sequence_id=sequence)
        p.track_event.track_uuid = uuid
        p.track_event.type = (
            self._TrackEvent.TYPE_SLICE_BEGIN if begin else self._TrackEvent.TYPE_SLICE_END
        )
        if begin:
            p.track_event.name = name
        self.packet(p)


def _warp_roles(profile, warps, merge_warps, layout, by_warp):
    """Resolve a CTA's warp order. Equal block sizes can encode different layouts."""
    def marked(label):
        return {w for w in range(warps) if any(n == label for _, _, n in by_warp[0, w])}

    if profile == 'dispatch':
        if layout is None:
            # Before layouts were recorded, phase markers distinguished the
            # interleaved load/scatter pairs from separate send/receive warps.
            weights = marked('phase.weights')
            if not weights:
                assert warps in (7, 8, 10, 12, 14), ('legacy dispatch warp count', warps)
                if warps in (7, 10):
                    return ['load', 'scatter'] + ['pack'] * 4 + ['send'] * (warps - 6)
                local = 4 if warps == 12 else 0
                return ['send'] * 4 + ['local'] * local + ['recv'] * (warps - 4 - local)
            pairs = 2 if 3 in marked('phase.scatter') else 1
            channels, meta = 4, len(weights)
        else:
            pairs, channels, meta = layout['pairs'], layout['channel_warps'], layout['meta_warps']
        assert pairs in (1, 2) and channels == 4 and meta in (2, 4), ('dispatch layout', pairs, channels, meta)
        roles = ['load', 'scatter'] * pairs + ['pack'] * channels + ['send'] * channels + ['weights'] * meta
    else:
        weighted = profile == 'weighted'
        if layout is None:
            # One 4-ACC lane + four metadata warps and two 2-ACC lanes +
            # two metadata warps both have 27 warps. The PUT warp disambiguates.
            senders = marked('put.wait_counter')
            assert len(senders) <= 1, ('multiple PUT warps', senders)
            meta = 2 if weighted else 0
            sender = next(iter(senders), warps - merge_warps - meta - 1)
            lanes = 2 if sender == 8 else 1
            acc = sender // lanes - 2
            meta = warps - merge_warps - sender - 1
        else:
            lanes, acc, meta = layout['lanes'], layout['acc_warps'], layout['meta_warps']
        assert (lanes, acc) in ((1, 2), (1, 4), (2, 2)), ('combine layout', lanes, acc)
        assert meta in ((2, 4, 6) if weighted else (0,)), ('combine metadata warps', profile, meta)
        payload = ['load'] + ['reduce'] * acc + ['store']
        roles = payload * lanes + ['put'] + ['weights'] * meta + ['merge'] * merge_warps
    assert len(roles) == warps, (profile, 'warp count mismatch', len(roles), warps)
    return roles


def _check_role(profile, role, labels, rank, cta, warp):
    """Check unconditional markers, including on channels without payload rows."""
    phases = {name for name in labels if name.startswith('phase.')}
    if profile == 'dispatch':
        expected = {'phase.local', 'phase.recv'} if role == 'load' else {'phase.' + role}
    elif role == 'merge':
        expected = set()
        assert 'merge.channels' in labels, (rank, profile, cta, warp, 'missing merge.channels')
    elif role == 'put':
        expected = {'phase.remote'}
        assert 'put.wait_counter' in labels, (rank, profile, cta, warp, 'missing put.wait_counter')
    else:
        expected = {'phase.remote', 'phase.local'}
    assert phases == expected, (rank, profile, cta, warp, role, 'phase mismatch', phases, expected)


def _analyze_prefetch(args, ranks, output):
    if args.communication_ctas is not None:
        assert all(
            clock['workload']['communication_ctas'] == args.communication_ctas
            for _, clock in ranks
        ), f'Launch budget mismatch: expected communication_ctas={args.communication_ctas}'
    origin = min(clock['gpu_sample_ns'] + clock['offset_ns'] for _, clock in ranks)
    records = []
    hashes = set()
    shapes = set()
    base = {'prefetch', 'prefetch.entry', 'prefetch.exit'}
    for path, clock in ranks:
        rank = clock['rank']
        workload = clock['workload']
        assert workload['projections'] == ['gate', 'up', 'down']
        if 'offline_plan' in workload:
            assert workload['offline_plan']['origin'] == 'offline_solver'
        else:
            assert workload.get('plan', {}).get('origin') == 'online_dispatch'
        assert workload['expert_bytes'] == sum(workload['projection_bytes'])
        hashes.add(json.dumps(workload['source_files_sha256'], sort_keys=True))
        ctas, warps, groups = (
            workload['communication_ctas'],
            workload['communication_warps'],
            workload['frame_groups'],
        )
        assert warps in (5, 6) and 1 <= groups <= ctas
        raw_issuer_ctas = workload.get('issuer_ctas')
        if raw_issuer_ctas is not None:
            assert isinstance(raw_issuer_ctas, list) and all(
                isinstance(c, int) and not isinstance(c, bool) and 0 <= c < ctas
                for c in raw_issuer_ctas
            )
            issuer_ctas = tuple(sorted(set(raw_issuer_ctas)))
            assert len(issuer_ctas) == len(raw_issuer_ctas) == groups
        else:
            assert ctas % groups == 0
            issuer_ctas = tuple(range(0, ctas, ctas // groups))
        issuer_cta_set = set(issuer_ctas)
        payload_warps = workload.get('payload_warps')
        if payload_warps is not None:
            assert warps == 6 and payload_warps in (1, 2), ('prefetch layout', warps, payload_warps)
        data = load_decoded(path, args.stream_json)
        launches = [
            launch
            for group in data['graphLaunches'].values()
            for launch in group
            if 'rdma_prefetch' in launch['kernelName'] or 'RdmaPrefetchKernel' in launch['kernelName']
            or any(data['stringTable'][r['rangeNameIdx']] == 'prefetch' for r in launch.get('ranges', []))
        ]
        if len(launches) != 1:
            raise ValueError(f'rank {rank}: expected one captured prefetch, got {len(launches)}')
        launch = launches[0]
        assert [launch['gridDim' + c] for c in 'XYZ'] == [ctas, 1, 1]
        assert [launch['blockDim' + c] for c in 'XYZ'] == [warps * 32, 1, 1]
        events = defaultdict(set)
        for region in launch['ranges']:
            name = data['stringTable'][region['rangeNameIdx']]
            assert region['endTs'] >= region['startTs']
            for index in set(region['warpLocIdxs']):
                loc = data['locationTable'][index]
                assert loc['ctaId'][1:] == [0, 0]
                events[(loc['ctaId'][0], loc['warpId'])].add((region['startTs'], region['endTs'], name))
        labels = {n for values in events.values() for _, _, n in values}
        # Older load/store pipelines have aggregate ranges. Fused payload
        # warps only instrument scatter, local and the two gathers on warp 0.
        fused = payload_warps is not None or (
            'prefetch.gather.home' in labels and labels.isdisjoint({'prefetch.load', 'prefetch.store', 'prefetch.gather'})
        )
        shapes.add((ctas, warps, groups, issuer_ctas, payload_warps, fused))
        detailed_entry = fused or 'prefetch.entry.reset' in labels
        legacy_alignment = not fused and 'prefetch.entry.alignment' in labels
        detailed_gather = fused or 'prefetch.gather.home' in labels
        detailed_send = fused or 'prefetch.send.first_ready' in labels
        split_rail = fused or 'prefetch.entry.rail' in labels
        assert set(events) == {(c, w) for c in range(ctas) for w in range(warps)}, (
            f'rank {rank}: incomplete CTA/warp coverage'
        )
        writer = Writer(output / f'rank{rank:03d}.pftrace.gz')
        root = writer.track(f'Prefetch rank {rank}, clock uncertainty {clock["uncertainty_ns"]:.0f} ns')
        cta_tracks = {c: writer.track(f'CTA {c:02d}', root) for c in range(ctas)}
        counts = {}
        expected_pages = workload.get('prefetch_pages')
        observed_pages = set()
        for (cta, warp), values in sorted(events.items()):
            expected = set(base)
            if detailed_entry:
                expected.update('prefetch.entry.' + p for p in ('reset', 'sync', 'bases'))
                if legacy_alignment:
                    expected.add('prefetch.entry.alignment')
            if warp == 0:
                expected.update(('prefetch.scatter', 'prefetch.local'))
                if not fused:
                    expected.update(('prefetch.load', 'prefetch.gather'))
                if detailed_gather:
                    expected.update(('prefetch.gather.home', 'prefetch.gather.foreign'))
            elif warp == 1:
                if not fused:
                    expected.add('prefetch.store')
            elif warp == 5:
                expected.add('prefetch.publish')
            elif cta in issuer_cta_set:
                expected.add({2: 'prefetch.send', 3: 'prefetch.drain', 4: 'prefetch.receive'}[warp])
                if split_rail and cta == 0 and warp == 3:
                    expected.add('prefetch.entry.rail')
                if warp == 2 and detailed_send:
                    expected.update(('prefetch.send.first_ready', 'prefetch.send.first_put'))
            actual = {n for _, _, n in values}
            assert actual == expected, (rank, cta, warp, 'missing phases', expected - actual, 'extra', actual - expected)
            track = writer.track(f'Warp {warp:02d}', cta_tracks[cta])
            lifetimes = sorted((s, e) for s, e, n in values if n == 'prefetch')
            assert len(lifetimes) >= 1, (rank, cta, warp, 'missing prefetch lifetime')
            if expected_pages is not None:
                assert len(lifetimes) == expected_pages, (
                    rank, cta, warp, f'expected {expected_pages} prefetch pages, got {len(lifetimes)}'
                )
            observed_pages.add(len(lifetimes))
            assert all(lifetimes[i][1] <= lifetimes[i + 1][0] for i in range(len(lifetimes) - 1)), (
                rank, cta, warp, 'overlapping prefetch pages'
            )
            pages = [[] for _ in lifetimes]
            for s, e, n in values:
                matched = [idx for idx, (lo, hi) in enumerate(lifetimes) if lo <= s <= e <= hi]
                assert len(matched) == 1, (rank, cta, warp, n, 'event outside unique prefetch page')
                pages[matched[0]].append((s, e, n))
            for page_idx, page_events in enumerate(pages):
                for name in expected:
                    page_intervals = [(s, e) for s, e, n in page_events if n == name]
                    assert len(page_intervals) == 1, (
                        rank, cta, warp, page_idx, name, 'expected one interval per prefetch page'
                    )
            for name in sorted(expected):
                intervals = sorted((s, e) for s, e, n in values if n == name)
                region_track = writer.track(name, track)
                for start, end in intervals:
                    writer.event(start + clock['offset_ns'] - origin, region_track, name, True, rank + 1)
                    writer.event(end + clock['offset_ns'] - origin, region_track, name, False, rank + 1)
                counts[f'cta{cta}.warp{warp}.{name}'] = sum(e - s for s, e in intervals)
        assert len(observed_pages) == 1, (rank, observed_pages, 'inconsistent prefetch page count across warps')
        writer.file.close()
        records.append(dict(rank=rank, clock=_clock_summary(clock), phase_ns=counts))
    assert len(hashes) == len(shapes) == 1, 'mixed sources or launch shapes'
    ctas, warps, groups, issuer_ctas, payload_warps, _ = next(iter(shapes))
    (output / 'coverage.json').write_text(
        json.dumps(
            dict(
                verified=True,
                world=args.world,
                ctas=ctas,
                warps=warps,
                payload_warps=payload_warps,
                frame_groups=groups,
                issuer_ctas=list(issuer_ctas),
                records=records,
            ),
            indent=2,
        ) + '\n'
    )
    print("Exported prefetch traces for", args.world, "ranks")


def _analyze_dispatch_combine(args, ranks, output):
    assert (
        len({c["workload"]["source_sha256"] for _, c in ranks}) == 1
    ), "Mixed kernel sources"
    assert len({json.dumps(c['workload'].get('source_hashes'), sort_keys=True)
                for _, c in ranks}) == 1, 'Mixed dispatch/combine sources'
    profiles = profiles_for(ranks[0][1]['workload'])
    assert all(profiles_for(c['workload']) == profiles for _, c in ranks), 'Operator mismatch'
    layouts = ranks[0][1]['workload'].get('warp_layouts')
    assert all(c['workload'].get('warp_layouts') == layouts for _, c in ranks), 'Mixed warp layouts'
    if layouts is not None:
        assert set(layouts) == set(profiles), ('Missing or unexpected warp layouts', layouts, profiles)
    dispatch_ctas = ranks[0][1]['workload'].get('dispatch_ctas')
    fused_merge_warps = ranks[0][1]['workload'].get('fused_merge_warps', 0)
    assert all(c['workload'].get('fused_merge_warps', 0) == fused_merge_warps for _, c in ranks)
    if 'unweighted' in profiles:
        assert fused_merge_warps > 0, 'Combine capture must use fused merge warps'
    assert all(c['workload'].get('dispatch_ctas') == dispatch_ctas for _, c in ranks)
    if args.communication_ctas is None:
        args.communication_ctas = ranks[0][1]['workload']['communication_ctas']
    assert all(
        c["workload"]["communication_ctas"] == args.communication_ctas
        for _, c in ranks
    ), "Launch budget mismatch"
    # Each export worker reads just one rank. Pass the common time origin
    # explicitly so per-rank calibration offsets survive the conversion.
    origin = args.origin_ns
    if origin is None:
        origin = min(c["gpu_sample_ns"] + c["offset_ns"] for _, c in ranks) - 1_000_000_000
    if args.rank is None:

        def process(rank):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.analyze_iket",
                    str(args.root),
                    "--world",
                    str(args.world),
                    "--communication-ctas",
                    str(args.communication_ctas),
                    "--output",
                    str(output),
                    "--rank",
                    str(rank),
                    "--origin-ns",
                    str(origin),
                    *(['--stream-json'] if args.stream_json else []),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            print("exported rank", rank, flush=True)
            return output

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(process, range(args.world)))
        print("profiles per rank", len(profiles), "ranks", args.world, flush=True)
        return
    output = output / f"rank{args.rank:03d}"
    output.mkdir(parents=True, exist_ok=True)
    outputs = [output / f"{profile}.pftrace.gz" for profile in profiles]
    temps = [path.with_name(path.stem + ".partial.gz") for path in outputs]
    writers = [Writer(path) for path in temps]
    roots = [
        writer.track(
            f"RDMA EP{args.world}: {profile}, rank {args.rank} / all CTAs / warps"
        )
        for writer, profile in zip(writers, profiles)
    ]
    records = [[] for _ in profiles]
    counts = [[] for _ in profiles]
    for path, clock in ranks:
        rank = clock["rank"]
        if args.rank is not None and rank != args.rank:
            continue
        data = load_decoded(path, args.stream_json)
        kernels = graph_kernels(data)
        assert len(kernels) == len(profiles), (
            rank,
            "expected profiles", profiles,
            len(kernels),
        )
        for index, (graph, launch) in enumerate(kernels):
            writer = writers[index]
            writer.uuid = (rank + 1) * 1_000_000
            rt = writer.track(
                f'Rank {rank:03d}, clock ±{clock["uncertainty_ns"]/1000:.1f}us',
                roots[index],
            )
            event_count = 0
            profile = profiles[index]
            dispatch = profile == 'dispatch'
            weighted = profile == 'weighted'
            assert dispatch == any(data['stringTable'][r['rangeNameIdx']] == 'dispatch'
                                   for r in launch['ranges']), (rank, profile, launch['kernelName'])
            ctas = dispatch_ctas if dispatch else args.communication_ctas
            warps = launch["blockDimX"] // 32
            assert [launch[f"gridDim{x}"] for x in "XYZ"] == [ctas, 1, 1]
            assert [launch[f"blockDim{x}"] for x in "XYZ"] == [warps * 32, 1, 1]
            by_warp = defaultdict(set)
            for r in launch["ranges"]:
                name = data["stringTable"][r["rangeNameIdx"]]
                assert r["endTs"] >= r["startTs"]
                for loc_index in set(r["warpLocIdxs"]):
                    loc = data["locationTable"][loc_index]
                    assert loc["ctaId"][1:] == [0, 0]
                    key = (loc["ctaId"][0], loc["warpId"])
                    by_warp[key].add((r["startTs"], r["endTs"], name))
            assert set(by_warp) == {
                (c, w) for c in range(ctas) for w in range(warps)
            }, (rank, index, "CTA/warp coverage")
            ctracks = {c: writer.track(f"CTA {c:03d}", rt, ordered_children=True)
                       for c in range(ctas)}
            layout = layouts[profile] if layouts is not None else None
            roles = _warp_roles(profile, warps, fused_merge_warps, layout, by_warp)
            for (cta, warp), ranges in sorted(by_warp.items()):
                role = roles[warp]
                wt = writer.track(
                    # Explicit order for Perfetto; padding also keeps name-based
                    # viewers in numeric order (00, 01, ..., 09, 10, ...).
                    f"Warp {warp:02d}: {role}", ctracks[cta],
                    order=warp,
                )
                whole = [
                    (s, e)
                    for s, e, n in ranges
                    if n == ('dispatch' if dispatch else 'combine')
                ]
                assert len(whole) == 1, (
                    rank,
                    index,
                    cta,
                    warp,
                    "missing entire lifetime",
                )
                start, end = whole[0]
                outside = [(n, s - start, e - end) for s, e, n in ranges
                           if not start <= s <= e <= end]
                assert not outside, (rank, profile, cta, warp, 'outside kernel region', outside[:5])
                # Export decoded intervals by label for PUSH_POP and START_END; preserve
                # original endpoints, including overlaps and zero durations.
                by_label = defaultdict(list)
                for start_ts, end_ts, name in ranges:
                    by_label[name].append((start_ts, end_ts))
                if layout is not None:
                    _check_role(profile, role, by_label, rank, cta, warp)
                for name, intervals in sorted(by_label.items()):
                    region_track = writer.track(name, wt)
                    last_end = None
                    for start_ts, end_ts in sorted(intervals):
                        assert last_end is None or start_ts >= last_end, (
                            rank,
                            index,
                            cta,
                            warp,
                            name,
                            "same-label overlap",
                        )
                        last_end = end_ts
                        writer.event(
                            start_ts + clock["offset_ns"] - origin,
                            region_track,
                            name,
                            True,
                            rank + 1,
                        )
                        writer.event(
                            end_ts + clock["offset_ns"] - origin,
                            region_track,
                            name,
                            False,
                            rank + 1,
                        )
                phases = [(s, e, n) for s, e, n in ranges if n.startswith("phase.")]
                sums = defaultdict(int)
                calls = defaultdict(int)
                bounds = {}
                boundary_crossings = []
                for s, e, n in ranges:
                    phase = (
                        next((pn for ps, pe, pn in phases if ps <= s and e <= pe), "")
                        if not n.startswith("phase.")
                        else ""
                    )
                    if (
                        not n.startswith("phase.")
                        and n not in ("combine", 'dispatch')
                        and any(
                            s < pe and ps < e and not (ps <= s and e <= pe)
                            for ps, pe, _ in phases
                        )
                    ):
                        boundary_crossings.append(dict(
                            region=n,
                            start_ns=s + clock["offset_ns"] - origin,
                            end_ns=e + clock["offset_ns"] - origin,
                        ))
                    key = phase + "/" + n if phase else n
                    sums[key] += e - s
                    calls[key] += 1
                    first, last = bounds.get(key, (s, e))
                    bounds[key] = (min(first, s), max(last, e))
                records[index].append(
                    dict(
                        rank=rank,
                        launch=index,
                        operator='dispatch' if dispatch else 'combine',
                        weighted=dispatch or weighted,
                        cta=cta,
                        warp=warp,
                        role=role,
                        start_ns=start + clock["offset_ns"] - origin,
                        end_ns=end + clock["offset_ns"] - origin,
                        totals_us={k: v / 1000 for k, v in sums.items()},
                        bounds_ns={k: [s + clock["offset_ns"] - origin,
                                       e + clock["offset_ns"] - origin]
                                   for k, (s, e) in bounds.items()},
                        spans_us={k: (e - s) / 1000 for k, (s, e) in bounds.items()},
                        calls=dict(calls),
                        boundary_crossings=boundary_crossings,
                    )
                )
                event_count += len(ranges)
            counts[index].append(dict(rank=rank, launches=1, ranges=event_count))
        print("exported", rank, flush=True)
        del data
    for index, (profile, writer, tmp, destination) in enumerate(
        zip(profiles, writers, temps, outputs)
    ):
        writer.file.close()
        tmp.replace(destination)
        summary = dict(
            trace=destination.name,
            profile=profile,
            world=args.world,
            rank=args.rank,
            communication_ctas=args.communication_ctas,
            dispatch_ctas=dispatch_ctas,
            origin_ns=origin,
            clocks=[_clock_summary(c) for _, c in ranks],
            coverage=counts[index],
            warps=records[index],
            notes=[
                "Every CTA/warp of this rank is required; incomplete captures fail.",
                "Times are instrumented; decoded regions use separate label tracks; endpoints are preserved.",
                "calls counts decoded intervals, which need not equal logical source calls. "
                "totals_us sums labelled intervals; spans_us and bounds_ns retain the first-to-last envelope. "
                "Envelope gaps may contain waits or other work and are not attributed automatically. "
                "Nested labels and concurrent warps must not be added to obtain kernel elapsed time.",
                "Boundary-crossing regions are retained and excluded from phase-specific attribution.",
                "Cross-rank ordering below the recorded clock uncertainty is unresolved.",
            ],
        )
        destination.with_name(destination.name + ".summary.json").write_text(
            json.dumps(summary) + "\n"
        )
        print(
            destination.name,
            "bytes",
            destination.stat().st_size,
            "rank",
            args.rank,
            flush=True,
        )


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--world", type=int, help="Override world size inferred from rank.json")
    p.add_argument("--communication-ctas", type=int, help="Override captured communication CTA count")
    p.add_argument(
        "--output", type=Path, help="Output directory (one .pftrace.gz per captured kernel per rank)"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--stream-json",
        action="store_true",
        help="Use optional ijson to reduce decoded-JSON memory; preserves export checks",
    )
    p.add_argument("--rank", type=int, help="Export only this rank")
    p.add_argument("--origin-ns", type=int, help=argparse.SUPPRESS)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    output = args.output or args.root / "perfetto"
    output.mkdir(parents=True, exist_ok=True)
    assert args.workers >= 1
    if args.world is None:
        metadata = load(args.root / f"rank{args.rank if args.rank is not None else 0:03d}" / "rank.json")
        args.world = int(metadata['world'])
    assert args.world > 0
    assert args.rank is None or 0 <= args.rank < args.world
    ranks = [
        read_rank(args.root, r, args.world)
        for r in (range(args.world) if args.rank is None else [args.rank])
    ]
    operators = ranks[0][1]['workload'].get('operators', ['combine'])
    if operators == ['prefetch']:
        if args.rank is not None:
            raise ValueError('--rank is not supported for prefetch captures; omit --rank to export all ranks')
        assert all(c['workload'].get('operators') == ['prefetch'] for _, c in ranks), 'Operator mismatch'
        _analyze_prefetch(args, ranks, output)
    else:
        _analyze_dispatch_combine(args, ranks, output)


if __name__ == "__main__":
    main()
