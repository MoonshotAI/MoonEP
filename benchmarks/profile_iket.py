"""Unified IKET warp-phase profiler for RDMA dispatch, combine, and prefetch.

Use two RDMA domains, with one worker per domain in this example:

    python -m benchmarks.profile_iket launch --local-size 2 --ranks-per-domain 1 --output results/traces
    python -m benchmarks.profile_iket analyze results/traces

Use ``rank`` under torchrun when NCCL is already configured. Choose
``--operators prefetch`` for a separate weight prefetch trace. Each rank
runs IKET tracking and instrumentation passes, which affect timings.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.bench_comm import add_launch_args, launch_case, launch_world, nccl_domain_env, validate_world
from benchmarks.utils.maxvio import (
    DEFAULT_EXPERTS, DEFAULT_INTERMEDIATE, DEFAULT_TOKENS, HIDDEN_SIZES, TOPKS, add_routing_args, generate_case,
)

PROCESS_STARTED = time.perf_counter()
WALL_TIMES = {}
TRANSPORT_DURATIONS = {}

VALID_OPERATORS = ('dispatch', 'combine', 'prefetch')


def mark(event, **fields):
    """Host stage timing; never adds a CUDA or distributed synchronization."""
    elapsed = time.perf_counter() - PROCESS_STARTED
    WALL_TIMES[event] = elapsed
    if 'duration_s' in fields:
        TRANSPORT_DURATIONS[event] = fields['duration_s']
    print(
        json.dumps(
            dict(
                event=event,
                elapsed_s=elapsed,
                time_ns=time.time_ns(),
                rank=int(os.environ.get('RANK', -1)),
                pid=os.getpid(),
                **fields,
            )
        ),
        flush=True,
    )


def operators_arg(value):
    operators = [op.strip() for op in value.split(',') if op.strip()]
    if (
        not operators
        or len(set(operators)) != len(operators)
        or any(op not in VALID_OPERATORS for op in operators)
    ):
        raise argparse.ArgumentTypeError(
            f'select distinct operators from {", ".join(VALID_OPERATORS)}'
        )
    if 'prefetch' in operators and len(operators) > 1:
        raise argparse.ArgumentTypeError(
            'prefetch must be profiled separately from dispatch/combine'
        )
    return ','.join(operators)


def calibrate(group, output_dir, tag):
    """Bound GPU->rank0 realtime with local samples and minimum-RTT Gloo probes.

    The intervals include scheduling/transport latency, assuming monotonic clock
    rate during this short capture. No equal-start assumption is imposed on ranks.
    """
    import cutlass.cute as cute
    from cutlass import Int64
    from cuda.bindings import driver as cuda
    import torch
    import torch.distributed as dist
    from moonep._launch import compile_kernel, fake_tensor

    @cute.kernel
    def _clock_kernel(output):
        output[0] = cute.arch.globaltimer()

    @cute.jit
    def _clock_launch(output, stream: cuda.CUstream):
        _clock_kernel(output).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)

    rank, world = dist.get_rank(group), dist.get_world_size(group)
    sample = torch.empty(1, device="cuda", dtype=torch.int64)
    fn = compile_kernel(_clock_launch, fake_tensor(Int64, (1,), assumed_align=8))
    fn(sample)
    torch.cuda.synchronize()
    local = []
    for _ in range(9):
        before = time.time_ns()
        fn(sample)
        torch.cuda.synchronize()
        after = time.time_ns()
        gpu = sample.item()
        local.append((before - gpu, after - gpu))
    local_host_sample_ns = after
    gpu_to_local = min(local, key=lambda x: x[1] - x[0])
    ping = torch.zeros(1, dtype=torch.int64)
    offsets = [(0, 0)] * world if rank == 0 else None
    for peer in range(1, world):
        bounds = []
        for _ in range(7):
            if rank == 0:
                before = time.time_ns()
                dist.send(ping, dst=peer, group=group)
                dist.recv(ping, src=peer, group=group)
                after = time.time_ns()
                bounds.append((before - ping.item(), after - ping.item()))
            elif rank == peer:
                dist.recv(ping, src=0, group=group)
                ping[0] = time.time_ns()
                dist.send(ping, dst=0, group=group)
        if rank == 0:
            offsets[peer] = min(bounds, key=lambda x: x[1] - x[0])
    values = [offsets]
    dist.broadcast_object_list(values, src=0, group=group)
    host_to_root = values[0][rank]
    bounds = [a + b for a, b in zip(gpu_to_local, host_to_root)]
    record = dict(
        rank=rank,
        world=world,
        pid=os.getpid(),
        tag=tag,
        gpu_sample_ns=gpu,
        host_sample_ns=local_host_sample_ns,
        gpu_to_local_ns=gpu_to_local,
        host_to_root_ns=host_to_root,
        gpu_to_root_ns=bounds,
        uncertainty_ns=(bounds[1] - bounds[0]) / 2,
    )
    target = Path(output_dir) / f"clock-rank{rank}-pid{os.getpid()}-{tag}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2) + "\n")
    dist.barrier(group=group)
    return record


def _checked(condition, label, group):
    import torch
    import torch.distributed as dist

    value = torch.tensor(int(condition), dtype=torch.int32)
    dist.all_reduce(value, op=dist.ReduceOp.MIN, group=group)
    assert value.item(), label


def _signature(source, hidden):
    import torch

    bit = torch.arange(hidden, device="cuda") % 21
    return (((source[:, None] >> bit) & 1) * 2 - 1).to(torch.bfloat16)


def _check_topology(args, transport, world):
    expected_lsa = args.nvlink_domain_size or args.ranks_per_domain
    if expected_lsa is not None:
        expected_domains = world // expected_lsa
        if (transport.lsa_size, transport.num_domains) != (expected_lsa, expected_domains):
            raise RuntimeError(
                f"Physical NCCL topology mismatch: expected LSA={expected_lsa}, "
                f"got LSA={transport.lsa_size}, num_domains={transport.num_domains}. "
                "Check GPU placement and NCCL_MNNVL_CLIQUE_ID."
            )


def _warp_layouts(ctx, operators, combine_num_contexts):
    """Describe the cached BF16 kernels using the same geometry as their launchers."""
    import torch
    from moonep.rdma_combine import RdmaCombineKernel
    from moonep.rdma_dispatch import RdmaDispatchKernel, _dispatch_geometry

    layouts = {}
    transport = ctx['rdma']
    capacity = torch.cuda.get_device_properties(ctx['device']).shared_memory_per_block_optin
    shape = (ctx['H'], ctx['S'], ctx['K'], ctx['NvS'], ctx['R'], transport.lsa_size)
    if 'dispatch' in operators:
        channels = ctx['rdma_dispatch'].channels
        stages, event_batch = _dispatch_geometry(
            ctx['H'], ctx['S'], ctx['K'], ctx['R'], transport.lsa_size, channels, capacity,
        )
        kernel = RdmaDispatchKernel(
            *shape, channels, transport.num_contexts, with_weights=True, build_plan=False, stages=stages,
            event_batch=event_batch,
        )
        layouts['dispatch'] = dict(
            pairs=kernel.pairs, channel_warps=kernel.WARPS, meta_warps=kernel.meta_warps,
        )
    if 'combine' in operators:
        op = ctx['rdma_combine']
        for profile, weighted in (('unweighted', False), ('weighted', True)):
            kernel = RdmaCombineKernel(
                *shape, op.channels, combine_num_contexts, transport._combine_signal_base,
                op.sms, weighted, op._stages_for(weighted), op.lsa_multimem, capacity - 1024,
            )
            layouts[profile] = dict(
                lanes=kernel.LANES, acc_warps=kernel.ACC_WARPS, meta_warps=kernel.META_WARPS,
            )
    return layouts


def _prepare_dispatch(ctx, control, *, with_weights, cached):
    """Keep peer JIT latency out of the instrumented receive polling loops."""
    import torch.distributed as dist

    dispatch = ctx['rdma_dispatch']
    dispatch.compiled_kernel(with_weights=with_weights, build_plan=True)
    if cached:
        dispatch.compiled_kernel(with_weights=with_weights, build_plan=False)
    dist.barrier(group=control)


def _run_dispatch_combine(args, phase):
    import torch
    import torch.distributed as dist
    from moonep import Buffer, ExpertSpec
    import moonep.rdma_combine as combine_module
    import moonep.rdma_dispatch as dispatch_module
    from benchmarks.utils.comm_resources import source_info

    mark('imports_ready')
    operators = args.operators.split(',')
    rank, world, local = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    args.transport = 'rdma'
    validate_world(args, world)
    torch.cuda.set_device(local)
    mark('device_selected')
    dist.init_process_group(args.backend, timeout=timedelta(seconds=args.timeout))
    control = dist.new_group(backend="gloo")
    mark('process_group_ready')
    sources = {
        op: Path(module.__file__)
        for op, module in (('dispatch', dispatch_module), ('combine', combine_module))
    }
    source_hashes = {op: hashlib.sha256(path.read_bytes()).hexdigest() for op, path in sources.items()}
    source = sources['combine' if 'combine' in operators else 'dispatch']
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    hashes = [None] * world
    dist.all_gather_object(hashes, source_hashes, group=control)
    assert all(value == source_hashes for value in hashes), "Kernel source differs between ranks"
    if args.source_sha256:
        assert sha == args.source_sha256, "Kernel source hash mismatch"
    mark('transport_start')
    buffer = Buffer(
        args.tokens,
        args.hidden,
        args.topk,
        args.experts,
        world,
        num_sms=args.sms,
        num_contexts=args.contexts,
        _rdma_timing=lambda event, duration: mark('transport_' + event, duration_s=duration),
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (args.intermediate, args.hidden)),
        grad=None,
        explicitly_destroy=True,
    )
    try:
        ctx = buffer._require_ctx()
        transport = ctx['rdma']
        assert transport is not None and transport.enabled, 'This workload requires at least two RDMA domains'
        _check_topology(args, transport, world)
        mark('buffer_ready')
        topk, counts, _ = generate_case(args, world, rank, group=control)
        source_tokens = rank * args.tokens + torch.arange(args.tokens, device="cuda")
        hidden = _signature(source_tokens, args.hidden)
        choices = torch.arange(args.topk, device="cuda")
        weights = ((source_tokens[:, None] + choices) % 31).float() / 32
        mark('routing_ready')
        _prepare_dispatch(ctx, control, with_weights=True, cached='dispatch' in operators)
        dispatch_reference, saved_weights, cu_seqlens, plan = buffer.dispatch(
            hidden, topk_experts_sk=topk, tokens_per_expert=counts, route_weights_sk=weights
        )
        mark('dispatched')
        dispatch_rows = int(cu_seqlens[-1].item())
        info = source_info(ctx, plan)
        valid = info >= 0
        origin = (info[valid] // ctx["NvS"]).long()
        offsets = (info[valid] % ctx["NvS"]).long()
        origin = origin * args.tokens + offsets // args.topk
        choice = offsets % args.topk
        expected = _signature(origin, args.hidden)
        _checked(torch.equal(dispatch_reference[valid], expected), "dispatch payload", control)
        dispatch_reference = dispatch_reference[:dispatch_rows] if 'dispatch' in operators else None
        _checked(
            torch.equal(saved_weights[valid], ((origin + choice) % 31).float() / 32),
            "dispatch weights",
            control,
        )
        if 'combine' in operators:
            expert_output = torch.zeros_like(ctx["hidden_buf_local"])
            expert_output[valid] = expected * (choice % 3 - 1).to(torch.bfloat16)[:, None]
            reference = hidden * (choices % 3 - 1).sum()
        mark('inputs_checked')

        def combine(weighted):
            return buffer.combine(
                plan=plan,
                hidden_nvsh=expert_output,
                route_weights_nvs=saved_weights if weighted else None,
            )

        def run_operators():
            outputs = {}
            for operator in operators:
                if operator == 'dispatch':
                    outputs['dispatch'] = buffer.dispatch(
                        hidden, route_weights_sk=weights, plan=plan
                    )[:2]
                else:
                    outputs['unweighted'] = combine(False)[:2]
                    outputs['weighted'] = combine(True)[:2]
            return outputs

        def validate(outputs, label):
            if 'dispatch' in outputs:
                _checked(
                    torch.equal(outputs['dispatch'][0][:dispatch_rows], dispatch_reference),
                    label + ' dispatch payload',
                    control,
                )
                _checked(
                    torch.equal(outputs['dispatch'][1][:dispatch_rows], saved_weights[:dispatch_rows]),
                    label + ' dispatch weights',
                    control,
                )
            if 'unweighted' in outputs:
                _checked(
                    torch.equal(outputs['unweighted'][0], reference),
                    label + ' unweighted combine',
                    control,
                )
                _checked(
                    torch.equal(outputs['weighted'][0], reference),
                    label + ' weighted combine',
                    control,
                )
                _checked(
                    torch.equal(outputs['weighted'][1], weights),
                    label + ' combine weights',
                    control,
                )

        validate(run_operators(), 'eager')
        mark('eager_checked')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = run_operators()
        mark('graph_captured')
        folder = Path(os.environ["MOONEP_IKET_CLOCK_DIR"])
        calibrate(control, folder, "before")
        mark('calibrated_before')
        graph.replay()
        torch.cuda.synchronize()
        validate(outputs, 'graph')
        mark('graph_checked')
        calibrate(control, folder, "after")
        mark('calibrated_after')
        manifest = dict(
            transport_resource_timings=transport.resource_timings,
            rank=rank,
            world=world,
            pid=os.getpid(),
            source_hashes=source_hashes,
            source_sha256=sha,
            operators=operators,
            dispatch_plan_mode='reuse',
            lsa_multimem_enabled=transport.lsa_multimem_enabled,
            communication_ctas=buffer.num_sms,
            dispatch_ctas=buffer.num_sms,
            num_contexts=buffer.num_contexts,
            combine_num_contexts=buffer.combine_num_contexts,
            allocated_gin_contexts=buffer.allocated_gin_contexts,
            fused_merge_warps=combine_module.FUSED_MERGE_WARPS,
            warp_layouts=_warp_layouts(ctx, operators, buffer.combine_num_contexts),
            config=dict(tokens=args.tokens, hidden=args.hidden, topk=args.topk, experts=args.experts,
                        intermediate=args.intermediate, max_vio=args.max_vio, bias=args.bias),
            graph_correctness=True,
        )
        (folder / f"workload-pid{os.getpid()}.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
    finally:
        buffer.destroy()
        mark('buffer_destroyed')
        dist.destroy_process_group()
        mark('process_group_destroyed')
    (folder / f'wall_times_pid{os.getpid()}.json').write_text(
        json.dumps(dict(phase=phase, pid=os.getpid(), rank=rank, events=WALL_TIMES), indent=2) + '\n'
    )
    (folder / f'transport_durations_pid{os.getpid()}.json').write_text(
        json.dumps(TRANSPORT_DURATIONS, indent=2) + '\n'
    )
    print(f"RDMA_PIPELINE_PASS rank={rank}", flush=True)


def _run_prefetch(args):
    import torch
    import torch.distributed as dist
    from moonep import Buffer, ExpertPool, ExpertSpec, rdma_prefetch
    from moonep.inter_rank_sync import launch_inter_rank_sync

    rank, world, local = (int(os.environ[k]) for k in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK'))
    args.transport = 'rdma'
    validate_world(args, world)
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    if not dist.is_initialized():
        dist.init_process_group(args.backend, timeout=timedelta(seconds=args.timeout))
    control = dist.new_group(backend='gloo')

    source_files = (Path(rdma_prefetch.__file__), Path(__file__))
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    gathered_hashes = [None] * world
    dist.all_gather_object(gathered_hashes, source_hashes, group=control)
    assert all(value == source_hashes for value in gathered_hashes), "Kernel source differs between ranks"
    if args.source_sha256:
        prefetch_sha = source_hashes[Path(rdma_prefetch.__file__).name]
        assert prefetch_sha == args.source_sha256, "Kernel source hash mismatch"

    buf = Buffer(
        args.tokens,
        args.hidden,
        args.topk,
        args.experts,
        world,
        num_sms=args.sms,
        weight=ExpertSpec.from_gate_shape(torch.bfloat16, (args.intermediate, args.hidden)),
        grad=None,
        explicitly_destroy=True,
        num_contexts=args.contexts,
    )
    try:
        ctx = buf._require_ctx()
        transport = ctx['rdma']
        assert transport is not None and transport.enabled
        _check_topology(args, transport, world)
        topk, local_counts, _ = generate_case(args, world, rank, group=control)
        hidden = torch.zeros((args.tokens, args.hidden), dtype=torch.bfloat16, device='cuda')
        _prepare_dispatch(ctx, control, with_weights=False, cached=False)
        _, _, _, plan = buf.dispatch(hidden, topk_experts_sk=topk, tokens_per_expert=local_counts)
        torch.cuda.synchronize()
        op = ctx['prefetch']
        prepared = op.bind(plan.rail, plan)
        epn = args.experts // world
        shapes = (
            (epn, args.intermediate, args.hidden),
            (epn, args.intermediate, args.hidden),
            (epn, args.hidden, args.intermediate),
        )
        local_w = tuple(torch.ones(s, dtype=torch.bfloat16, device='cuda') for s in shapes)
        pools = tuple(buf._expert_pool_view(ExpertPool(s, torch.bfloat16)) for s in shapes)
        proj_bytes = list(op.payload._row_bytes)
        if not op.paged:
            prefetch_pages = 1
        else:
            edges_total = int(prepared.tensors[4][op.frame_layout.E].item())
            prefetch_pages = max(1, (edges_total + op.frame_layout.staging_slots - 1) // op.frame_layout.staging_slots)
        # The fused payload path records its phase markers on warp 0 only.
        _, _, _, payload_warps, _, _ = rdma_prefetch._pipeline_layout(
            world, transport.lsa_size, op._sizes, op.frame_bytes, op._capacity, op.frame_layout.slots, op.blocks,
        )
        metadata = dict(
            rank=rank,
            world=world,
            weight_ctas=op.blocks,
            weight_threads=rdma_prefetch.RdmaPrefetchKernel.THREADS,
            payload_warps=payload_warps,
            frame_groups=op.groups,
            issuer_ctas=list(range(op.groups)),
            prefetch_pages=prefetch_pages,
            projections=['gate', 'up', 'down'],
            projection_bytes=proj_bytes,
            expert_bytes=sum(proj_bytes),
            plan=dict(origin='online_dispatch', lsa_size=transport.lsa_size, num_domains=transport.num_domains),
            source_files_sha256=source_hashes,
        )
        for _ in range(3):
            launch_inter_rank_sync(ctx)
            op._launch_validated(prepared, local_w, pools)
        torch.cuda.synchronize()
        folder = Path(os.environ['MOONEP_IKET_CLOCK_DIR'])
        calibrate(control, folder, 'before')
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        dist.barrier(group=control)
        with torch.cuda.graph(graph):
            launch_inter_rank_sync(ctx)
            op._launch_validated(prepared, local_w, pools)
        graph.instantiate()
        graph.replay()
        torch.cuda.synchronize()
        calibrate(control, folder, 'after')
        record = dict(
            **metadata,
            graph_correctness=True,
            operators=['prefetch'],
            communication_ctas=metadata['weight_ctas'],
            communication_warps=metadata['weight_threads'] // 32,
            pid=os.getpid(),
        )
        (folder / f'workload-pid{os.getpid()}.json').write_text(json.dumps(record, indent=2) + '\n')
        graph.reset()
    finally:
        buf.destroy()
        dist.destroy_process_group()


def _parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=('launch', 'rank', 'analyze'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument(
        '--operators',
        default='dispatch,combine',
        type=operators_arg,
        help='Comma-separated dispatch/combine, or prefetch',
    )
    ap.add_argument('--tokens', type=int, default=DEFAULT_TOKENS)
    ap.add_argument('--hidden', type=int, default=HIDDEN_SIZES[0])
    ap.add_argument('--intermediate', type=int, default=DEFAULT_INTERMEDIATE)
    ap.add_argument('--topk', type=int, default=TOPKS[-1])
    ap.add_argument('--experts', type=int, default=DEFAULT_EXPERTS)
    ap.add_argument('--sms', type=int, help='Communication SM budget (defaults to the Buffer budget)')
    ap.add_argument('--contexts', type=int, default=0, help='NCCL GIN context budget for RDMA (0 selects automatically)')
    ap.add_argument('--max-ts-cnt-per-warp', type=int,
                    help='Override the IKET tracker estimate for timestamp slots per warp')
    ap.add_argument('--backend', choices=('nccl',), default='nccl')
    ap.add_argument('--source-sha256')
    ap.add_argument('--ranks-per-domain', type=int, default=None)
    ap.add_argument('--nvlink-domain-size', type=int, default=None)
    add_routing_args(ap)
    add_launch_args(ap)
    return ap


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == 'analyze':
        from benchmarks.analyze_iket import main as analyze_main

        analyze_main(raw_argv[1:])
        return

    parser = _parser()
    args = parser.parse_args(raw_argv)
    if args.max_ts_cnt_per_warp is not None and args.max_ts_cnt_per_warp <= 0:
        parser.error('--max-ts-cnt-per-warp must be positive')
    if args.max_vios is not None:
        parser.error('--max-vios is not supported by profile_iket; use a single --max-vio or --bias')
    if args.mode == 'launch':
        args.transport = 'rdma'
        args.pm = False
        world = launch_world(args, parser)
        if args.dry_run:
            local_ranks = list(range(args.node_rank * args.local_size, (args.node_rank + 1) * args.local_size))
            envs = {str(r): nccl_domain_env(r, world, args.nvlink_domain_size, 'rdma')[0] for r in local_ranks}
            print(json.dumps(dict(operators=args.operators, world=world, nccl_environment_overrides=envs), indent=2))
            return
        # Rendezvous settings go to the workers via the environment.
        rank_args = ['rank']
        for key in ('output', 'operators', 'tokens', 'hidden', 'intermediate', 'topk', 'experts', 'sms',
                    'contexts', 'backend', 'source_sha256', 'ranks_per_domain', 'nvlink_domain_size',
                    'max_vio', 'bias', 'routing_dir', 'timeout', 'max_ts_cnt_per_warp'):
            value = getattr(args, key)
            if value is not None:
                rank_args.extend(['--' + key.replace('_', '-'), str(value)])
        launch_case(
            args,
            rank_args,
            world,
            rank_cmd_fn=lambda wargs: [sys.executable, '-u', '-m', 'benchmarks.profile_iket', *wargs],
        )
        return

    if 'SMODEL_INJECTION_CONFIG' not in os.environ:
        rank = int(os.environ['RANK'])
        folder = args.output / f'rank{rank:03d}'
        folder.mkdir(parents=True, exist_ok=False)
        port = int(os.environ['MASTER_PORT'])
        base_port = int(os.environ.get('MOONEP_IKET_BASE_PORT', port + 1))
        if not 1 <= base_port < 65535 or port in (base_port, base_port + 1):
            raise ValueError('IKET requires two rendezvous ports distinct from MASTER_PORT')
        command = [sys.executable, '-u', '-m', 'benchmarks.profile_iket', *raw_argv]
        (folder / 'rank.json').write_text(
            json.dumps(
                dict(
                    rank=rank,
                    world=int(os.environ['WORLD_SIZE']),
                    local_rank=int(os.environ['LOCAL_RANK']),
                )
            ) + '\n'
        )
        env = dict(os.environ, MOONEP_IKET_CLOCK_DIR=str(folder), MOONEP_IKET_BASE_PORT=str(base_port))
        tracker_args = ([] if args.max_ts_cnt_per_warp is None
                        else ['--max-ts-cnt-per-warp', str(args.max_ts_cnt_per_warp)])
        mark('profiler_started')
        code = subprocess.call(
            [
                sys.executable,
                '-m',
                'iket.cli.main',
                '--output-dir',
                str(folder / 'profile'),
                'profile',
                *tracker_args,
                '--postprocess',
                'none',
                '--keep',
                '--',
                *command,
            ],
            env=env,
        )
        mark('profiler_finished')
        (folder / 'exit.json').write_text(json.dumps(dict(exit_code=code)) + '\n')
        (folder / 'profiler_wall_times.json').write_text(json.dumps(WALL_TIMES, indent=2) + '\n')
        raise SystemExit(code)

    phase = Path(os.environ['SMODEL_INJECTION_CONFIG']).parent.name
    if phase not in ('tracker', 'iket'):
        raise ValueError(f'unrecognized IKET injection phase: {phase}')
    os.environ['TORCHELASTIC_USE_AGENT_STORE'] = 'False'
    os.environ['MASTER_PORT'] = str(int(os.environ['MOONEP_IKET_BASE_PORT']) + int(phase == 'iket'))

    if args.operators == 'prefetch':
        _run_prefetch(args)
    else:
        _run_dispatch_combine(args, phase)


if __name__ == '__main__':
    main()
