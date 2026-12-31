# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in torchrun script for A3 and A5 MTE public-API integration.

This is a correctness check, not a performance benchmark. Each dedup mode
requires a fresh process group. No implicit download,
package installation, firewall mutation or retry is performed.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from server_dedup_reference import routes, signature, inspect_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dedup-mode', choices=['rank', 'server'], required=True)
    parser.add_argument('--ip-port', required=True, help='Explicit SHMEM URL; distinct from MASTER_PORT')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import torch_npu
    from npu_patch import Buffer, ShmemRuntime, _C
    from npu_patch._device import local_device_index

    if not _C.MTE_SERVER_DEDUP:
        raise RuntimeError('This test requires a build with MTE server support')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(local_device_index(local_rank))
    dist.init_process_group('gloo', timeout=timedelta(minutes=5))
    rank, world = dist.get_rank(), dist.get_world_size()
    width = _C.SERVER_RANKS_PER_DOMAIN
    if world not in (width, 2 * width) or int(os.environ['LOCAL_WORLD_SIZE']) != width:
        raise RuntimeError('Requires one or two complete hosts')
    roster = [None]*world
    dist.all_gather_object(roster, {'rank': rank, 'local_rank': local_rank,
                                  'host': socket.gethostname(), 'device': torch.npu.current_device()})
    for base in range(0, world, width):
        rows = roster[base:base+width]
        if len({x['host'] for x in rows}) != 1 or sorted(x['local_rank'] for x in rows) != list(range(width)):
            raise RuntimeError('Server domains must be complete contiguous host-local groups')
    if len({x['host'] for x in roster}) != world//width:
        raise RuntimeError('Requested topology does not match the actual host roster')
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / f'rank_{rank:03d}.json'
    if result_path.exists():
        raise RuntimeError('Existing result retained; choose a fresh output directory')

    def check(errors):
        reports = [None]*world
        dist.all_gather_object(reports, errors[:20])
        if any(reports):
            raise RuntimeError('MTE integration correctness failed: ' + repr(reports))

    S, H, K, E, B = 32, 256, 16, world*2, 2
    buffer = Buffer(S, H, K, E, world, B=B, num_sms=32, group=dist.group.WORLD,
                    use_udma=False, dedup_mode=args.dedup_mode)
    torch.npu.synchronize()
    dist.barrier()
    ShmemRuntime.init_with_buffer(group=dist.group.WORLD, ip_port=args.ip_port, enable_udma=False)
    library_hashes = {}
    for name in ['libascend_moonep_kernels.so']:
        path = Path(_C.__file__).parent / 'lib' / name
        library_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    cases = []
    # Each call gets fresh expert outputs. Combine's prologue may write its
    # communication shard in place; the previous result is never reused as input.
    for hot in [False, True]:
        topk_all = [routes(r, S, K, E, hot) for r in range(world)]
        topk_cpu = torch.tensor(topk_all[rank], dtype=torch.int32)
        topk = topk_cpu.npu()
        tpe = torch.bincount(topk_cpu.to(torch.int64).flatten(), minlength=E).to(torch.int32).npu()
        weights_cpu = torch.arange(rank*S*K, (rank+1)*S*K, dtype=torch.float32).reshape(S, K)
        plan = None
        for with_weights in [False, True]:
            hidden_cpu = torch.tensor([signature(rank, t, 0, 0, H, int(with_weights)) for t in range(S)], dtype=torch.bfloat16)
            h, w, cu, plan = buffer.dispatch(hidden_cpu.npu(), weights_cpu.npu() if with_weights else None,
                                              topk_experts_sk=topk, tokens_per_expert=tpe, plan=plan)
            torch.npu.synchronize()
            if cu is not None:
                saved_cu = cu.cpu().tolist()
            row = {'dst': plan.dst.cpu().tolist(), 'cu': saved_cu,
                   'experts': plan.experts_to_copy[rank].cpu().tolist(),
                   'counts': plan.dup_counts.cpu().tolist(),
                   'groups': plan.dup_groups.cpu().tolist(), 'loffs': plan.dup_loffs.cpu().tolist()}
            all_plans = [None]*world
            dist.all_gather_object(all_plans, row)
            errors, owned = inspect_plan(all_plans, topk_all, rank=rank, S=S, K=K, E=E, B=B,
                                          rps=width if args.dedup_mode == 'server' else 1)
            actual_h, actual_w = h.cpu(), w.cpu() if w is not None else None
            expert_cpu = torch.zeros(S*K, H, dtype=torch.bfloat16)
            expert_w = torch.zeros(S*K, dtype=torch.float32) if with_weights else None
            for loff, (src, t, k, expert) in owned.items():
                expected_h = torch.tensor(signature(src, t, 0, 0, H, int(with_weights)), dtype=torch.bfloat16)
                if not torch.equal(actual_h[loff], expected_h):
                    errors.append('Dispatch hidden differs from independent source/token signature')
                value = float(src*S*K+t*K+k)
                if with_weights and float(actual_w[loff]) != value:
                    errors.append('Dispatch route weight mismatch')
                expert_cpu[loff] = torch.tensor(signature(src, t, expert, k, H, int(with_weights)), dtype=torch.bfloat16)
                if with_weights:
                    expert_w[loff] = value
            check(errors)
            out, out_w, _ = buffer.combine(plan=plan, hidden_nvsh=expert_cpu.npu(),
                                            route_weights_nvs=expert_w.npu() if with_weights else None)
            torch.npu.synchronize()
            expected_rows = []
            for t in range(S):
                expert_rows = [signature(rank, t, topk_all[rank][t][k], k, H, int(with_weights)) for k in range(K)]
                expected_rows.append([sum(column) for column in zip(*expert_rows)])
            expected = torch.tensor(expected_rows, dtype=torch.bfloat16)
            errors = []
            if not torch.equal(out.cpu(), expected):
                errors.append('Combine differs from independent per-expert K-sum')
            if with_weights and not torch.equal(out_w.cpu(), weights_cpu):
                errors.append('Combine route weight gather mismatch')
            check(errors)
            plan = plan.clone()  # Second dispatch uses an explicit cloned plan.
            cases.append({'hot': hot, 'with_weights': with_weights, 'passed': True})
    dist.barrier()
    domain = buffer.ranks_per_server
    ShmemRuntime.finalize()
    buffer.destroy()
    result = {'passed': True, 'mode': args.dedup_mode, 'rank': rank, 'world_size': world,
              'ranks_per_server': domain,
              'shape': {'S': S, 'H': H, 'K': K, 'E': E, 'B': B},
              'cases': cases, 'roster': roster, 'kernel_sha256': library_hashes,
              'performance_benchmark': False}
    with result_path.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    dist.barrier()
    product = 'A3' if _C.A3_SERVER_DEDUP else 'A5'
    print(f'{product}_SERVER_DEDUP_SMOKE_PASS rank={rank}/{world} mode={args.dedup_mode}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
