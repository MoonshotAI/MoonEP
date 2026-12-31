#!/usr/bin/env python3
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

"""Joint UDMA test: dispatch -> combine without an expert/GMM stage.

The dispatch result stays in Buffer's symmetric storage and is passed to
``Buffer.combine`` in zero-copy mode. The combine launcher selects UDMA through
``ASCEND_MOONEP_COMBINE_USE_UDMA``. Therefore this test covers the framework-level
dispatch and UDMA combine path as one operation chain. Dispatch routing is
generated on CPU. In server dedup mode the combine execution plan is a v6
structure (ring pages + workspace mirrors) and is built by the metadata-only
planning kernel via ``Buffer.prepare_combine_plan``; rank dedup uses the legacy
combine and does not consume an execution plan.

Golden result (there is no expert computation between the two operations):

* every token is dispatched K times, so combined hidden is ``K * hidden``;
* every route weight is gathered back to its original ``[S, K]`` position.

``--traffic-only`` emits the CPU golden payload by directed rank pair as CSV.
The estimate counts BF16 hidden rows and FP32 route weights, excluding protocol
metadata, padding, doorbells and synchronization traffic.

Examples:

  python test_npu/urma/test_dispatch_combine_udma_joint.py --R 8 --S 16 --K 4 --H 128
  python test_npu/urma/test_dispatch_combine_udma_joint.py --R 8 --S 64 --K 8 --H 128 --no-weights
  python test_npu/urma/test_dispatch_combine_udma_joint.py --prod-shape --max-checks 64
  python test_npu/urma/test_dispatch_combine_udma_joint.py --R 8 --dedup-mode server

Multi-node: run once on each host with the same --R/--master-addr/--master-port,
--nproc-per-node 8, and a distinct --node-rank. This script spawns local workers;
do not wrap it in torchrun. The control plane uses HCCL; payload uses SHMEM UDMA.
"""
from __future__ import annotations


import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import csv

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Reuse exactly the same data and communication-plan generation as the UDMA
# dispatch single-op test.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_moonep_dispatch_udma_with_plan as dispatch_test


PRECISION_THR = 1e-2
UDMA_QP_COUNT = 2
PROD_R = 8
PROD_S = 4096
PROD_H = 7168
PROD_K = 16
PROD_E = 896


def validate_joint_args(args) -> None:
    dispatch_test.validate_args(args)
    if args.K > 16:
        raise ValueError("UDMA combine requires K <= 16")
    if args.max_checks < 0:
        raise ValueError("max-checks must be nonnegative")
    if args.R > 1024 or args.R * args.S * args.K >= 2**30:
        raise ValueError("combine requires R<=1024 and R*S*K<2^30")
    if not (args.R == 1 or (args.R % 2 == 0 and
            (args.R <= 8 or (args.R < 128 and args.R % 8 == 0) or
             (args.R >= 128 and args.R % 16 == 0)))):
        raise ValueError("unsupported combine world size")


def print_cpu_golden_traffic(args) -> None:
    slots = dispatch_test.num_output_slots(args)
    raw_dst = dispatch_test.make_raw_destinations(args).to(torch.int64)
    dest = (raw_dst // slots).reshape(args.R, args.S, args.K)
    source = torch.arange(args.R).view(-1, 1, 1).expand_as(dest)
    server = args.dedup_mode == "server"
    domains = dest // 8 if server else dest
    primary_index = torch.empty_like(dest)
    for k in range(args.K):
        same_domain = domains[..., :k + 1] == domains[..., k:k + 1]
        primary_index[..., k] = same_domain.to(torch.int64).argmax(dim=-1)
    primary_dest = dest.gather(-1, primary_index)
    is_primary = primary_index == torch.arange(args.K)

    def pair_counts(sender, receiver):
        pairs = (sender * args.R + receiver).reshape(-1)
        counts = torch.bincount(pairs, minlength=args.R * args.R)
        counts = counts.reshape(args.R, args.R)
        counts.fill_diagonal_(0)
        return counts

    dispatch_hidden = pair_counts(source[is_primary], dest[is_primary])
    weight_values = pair_counts(source, dest)
    if args.no_weights:
        weight_values.zero_()
    dispatch_forward = torch.zeros_like(dispatch_hidden)
    combine_relay = torch.zeros_like(dispatch_hidden)
    combine_direct = is_primary
    if server:
        secondary = ~is_primary
        dispatch_forward = pair_counts(primary_dest[secondary], dest[secondary])
        # Same-server sources gather all routes directly. For a remote source,
        # siblings send their contributions to the primary for reduction.
        remote_group = source // 8 != dest // 8
        relay = secondary & remote_group
        combine_relay = pair_counts(dest[relay], primary_dest[relay])
        combine_direct = ~relay
    combine_hidden = pair_counts(dest[combine_direct], source[combine_direct])

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("dedup_mode", "stage", "sender_rank", "receiver_rank", "scope",
                     "hidden_rows", "relay_hidden_rows", "weight_values", "payload_bytes"))
    for stage, direct, relay, weights in (
        ("dispatch", dispatch_hidden, dispatch_forward, weight_values),
        ("combine", combine_hidden, combine_relay, weight_values.T),
    ):
        for sender, receiver in torch.nonzero(direct + relay + weights).tolist():
            hidden_rows = int(direct[sender, receiver])
            relay_rows = int(relay[sender, receiver])
            weight_count = int(weights[sender, receiver])
            scope = "same-server" if sender // 8 == receiver // 8 else "cross-server"
            payload = (hidden_rows + relay_rows) * args.H * 2 + weight_count * 4
            writer.writerow((args.dedup_mode, stage, sender, receiver, scope,
                             hidden_rows, relay_rows, weight_count, payload))


def check_precision(
    real: torch.Tensor,
    golden: torch.Tensor,
    threshold: float = PRECISION_THR,
) -> dict[str, int | float | bool]:
    actual = real.float().cpu()
    expected = golden.float().cpu()
    absolute_error = (actual - expected).abs()
    relative_error = absolute_error / (expected.abs() + 1e-8)
    failed = (absolute_error >= threshold) & (relative_error >= threshold)
    return {
        "ok": not bool(failed.any().item()),
        "max_ae": float(absolute_error.max().item()),
        "fail_both": int(failed.sum().item()),
    }


def select_token_indices(s: int, max_checks: int, seed: int) -> torch.Tensor:
    if max_checks <= 0 or max_checks >= s:
        return torch.arange(s)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 4242)
    return torch.randperm(s, generator=generator)[:max_checks].sort().values


def make_comm_plan(args, rank: int, device: torch.device):
    from npu_patch import MoonEPCommPlan

    dst, dup_groups, dup_loffs, dup_counts, _ = dispatch_test.make_plan(
        args, rank
    )
    E = dispatch_test.num_experts(args)
    B = dispatch_test.num_reserved_slots(args)
    NvS = dispatch_test.num_output_slots(args)
    return MoonEPCommPlan(
        dst=dst.to(device=device),
        experts_to_copy=torch.full(
            (args.R, B), -1, dtype=torch.int32, device=device
        ),
        zero_fill_ranges=torch.zeros(
            (E + B, 2), dtype=torch.int32, device=device
        ),
        remote_stats=torch.zeros(2, dtype=torch.int32, device=device),
        dup_groups=dup_groups.to(device=device),
        dup_loffs=dup_loffs.to(device=device),
        dup_counts=dup_counts.to(device=device),
        N=NvS,
        R=args.R,
        E=E,
        B=B,
        NvS=NvS,
        K=args.K,
    )


def run_rank(local_rank: int, args) -> None:
    validate_joint_args(args)
    rank = dispatch_test.global_rank_for_local(local_rank, args)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(args.R)
    os.environ["ASCEND_MOONEP_COMBINE_USE_UDMA"] = "1"

    import torch_npu
    from kernel_test_utils import init_shmem
    from npu_patch._device import local_device_index
    from npu_patch import Buffer, ShmemRuntime
    # The dedicated ``npu_patch.dispatch_udma`` module was removed; the
    # UDMA dispatch path is now driven by ``ASCEND_MOONEP_DISPATCH_USE_UDMA``
    # (set by Buffer construction on UDMA-capable hardware) through the shared
    # ``npu_patch.dispatch`` launcher, which is what the sibling
    # ``test_moonep_dispatch_udma_with_plan`` already uses.
    from npu_patch.dispatch import (
        launch_dispatch,
        materialize_dispatch_outputs,
    )

    # Must come *after* the import above: a function-local ``import`` makes the
    # name local to this whole scope, so any earlier call would raise
    # UnboundLocalError.
    device_id = local_device_index(local_rank)
    torch.npu.set_device(device_id)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="hccl",
            init_method=f"tcp://{args.master_addr}:{args.master_port}",
            rank=rank,
            world_size=args.R,
            device_id=torch.device(f"npu:{device_id}"),
        )

    buffer = None
    hidden_nvsh = None
    route_weights_nvs = None
    hidden_sk = None
    route_weights_sk = None
    plan = None
    ctx = None
    failed = False
    try:
        E = dispatch_test.num_experts(args)
        B = dispatch_test.num_reserved_slots(args)
        buffer = Buffer(
            args.S,
            args.H,
            args.K,
            E,
            args.R,
            B=B,
            explicitly_destroy=True,
            dispatch_use_udma=True,
            combine_use_udma=True,
            dedup_mode=args.dedup_mode,
        )
        ctx = buffer._require_ctx()
        if not (ctx.get("_dispatch_use_udma", False)
                and ctx.get("_combine_use_udma", False)):
            raise RuntimeError("Joint test requires both UDMA dispatch and UDMA combine")
        if not ShmemRuntime.is_initialized():
            init_shmem(args=args, 
                group=None,
                enable_udma=True,
                qp_count=UDMA_QP_COUNT,
            )

        buffer._ensure_shmem_views()
        ctx = buffer._require_ctx()
        ctx["active_qp_count"] = UDMA_QP_COUNT

        # Bounded binary fractions keep every K<=16 partial sum exact in BF16;
        # the K*hidden oracle therefore does not depend on reduction grouping.
        token = torch.arange(args.S, dtype=torch.int64)[:, None]
        dimension = torch.arange(args.H, dtype=torch.int64)[None, :]
        hidden_cpu = ((rank * 5 + token * 3 + dimension) % 8).float().div(16).to(torch.bfloat16)
        hidden = hidden_cpu.to(device=f"npu:{device_id}")
        route_weights = (
            dispatch_test.make_weights(rank, args).to(
                device=f"npu:{device_id}"
            )
            if not args.no_weights
            else None
        )
        plan = make_comm_plan(args, rank, hidden.device)
        if args.dedup_mode == "server":
            buffer.prepare_combine_plan(plan)
        print(f'[rank {rank}] golden dispatch plan ready; '
              f'combine_plan={"kernel" if args.dedup_mode == "server" else "none"} '
              f'dedup={args.dedup_mode}', flush=True)

        ShmemRuntime.barrier()
        launch_dispatch(ctx, hidden, route_weights, plan)
        torch.npu.synchronize()
        ShmemRuntime.barrier()

        # The combine input must be the exact symmetric shard populated by
        # dispatch.  Pointer checks make accidental copy-path coverage fail.
        hidden_nvsh, route_weights_nvs = materialize_dispatch_outputs(
            ctx,
            with_weights=route_weights is not None,
            zero_copy=True,
        )
        if hidden_nvsh.data_ptr() != ctx["hidden_buf_local"].data_ptr():
            raise AssertionError("UDMA dispatch hidden output is not zero-copy")
        if route_weights_nvs is not None and (
            route_weights_nvs.data_ptr()
            != ctx["weights_buf_local"].data_ptr()
        ):
            raise AssertionError("UDMA dispatch weight output is not zero-copy")

        # On the dispatch side, materialize_dispatch_outputs (which does not support this switch)
        # produces the aliased tensors; the combine side declares router_weights_zero_copy explicitly to skip the self-copy.
        hidden_sk, route_weights_sk, done = buffer.combine(
            plan=plan,
            hidden_nvsh=hidden_nvsh,
            route_weights_nvs=route_weights_nvs,
            async_finish=False,
            inter_rank_sync=True,
            zero_copy=True,
            router_weights_zero_copy=True,
        )
        if done is not None:
            raise AssertionError("synchronous UDMA combine must return done=None")
        torch.npu.synchronize()
        ShmemRuntime.barrier()

        check_idx = select_token_indices(args.S, args.max_checks, args.seed)
        golden_hidden = (hidden_cpu.float() * float(args.K)).to(torch.bfloat16)
        hidden_stats = check_precision(
            hidden_sk.cpu()[check_idx], golden_hidden[check_idx]
        )
        print(
            f"[rank {rank}] UDMA joint hidden: ok={hidden_stats['ok']} "
            f"max_ae={hidden_stats['max_ae']:.5f} "
            f"fail_both={hidden_stats['fail_both']} "
            f"checked={check_idx.numel()}/{args.S}",
            flush=True,
        )
        failed = not bool(hidden_stats["ok"])

        if route_weights is None:
            if route_weights_sk is not None:
                raise AssertionError(
                    "UDMA combine returned weights when input weights are absent"
                )
        else:
            if route_weights_sk is None:
                raise AssertionError("UDMA combine did not return route weights")
            weight_stats = check_precision(
                route_weights_sk.cpu()[check_idx], route_weights.cpu()[check_idx]
            )
            print(
                f"[rank {rank}] UDMA joint weights: ok={weight_stats['ok']} "
                f"max_ae={weight_stats['max_ae']:.5f} "
                f"fail_both={weight_stats['fail_both']} "
                f"checked={check_idx.numel()}/{args.S}",
                flush=True,
            )
            failed = failed or not bool(weight_stats["ok"])

        print(
            f"[rank {rank}] UDMA dispatch+combine "
            f"{'PASS' if not failed else 'FAIL'}",
            flush=True,
        )
    finally:
        # Release all aliases before Buffer tears down its symmetric VMM.
        hidden_nvsh = None
        route_weights_nvs = None
        hidden_sk = None
        route_weights_sk = None
        plan = None
        ctx = None
        # Finalize before destroying: the R4 contract requires ShmemRuntime.finalize() to run
        # before Buffer.destroy() (tear down the symmetric mapping first, then release Buffer's VMM
        # physical memory; freeing the memory before finalize would be a use-after-free). This
        # matches the release order of test_moonep_dispatch_udma_with_plan and of
        # finalize_shmem_and_release in kernel_test_utils.
        try:
            if ShmemRuntime.is_initialized():
                ShmemRuntime.finalize()
        finally:
            if buffer is not None:
                buffer.destroy()
            if dist.is_initialized():
                dist.destroy_process_group()

    if failed:
        raise RuntimeError(
            f"rank {rank} UDMA dispatch+combine joint precision failed"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="UDMA dispatch -> UDMA combine joint test (no GMM)"
    )
    parser.add_argument("--R", type=int, default=8)
    parser.add_argument("--S", type=int, default=16)
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--H", type=int, default=128)
    parser.add_argument("--E", type=int, default=None)
    parser.add_argument("--seed", type=int, default=dispatch_test.SEED)
    parser.add_argument("--first-device", type=int, default=0, help="Deprecated and ignored: the per-rank device index is resolved from ASCEND_RT_VISIBLE_DEVICES via npu_patch._device.")
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29521)
    parser.add_argument("--nproc-per-node", type=int, default=None)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument(
        "--plan-mode",
        choices=("random", "cyclic"),
        default="random",
    )
    parser.add_argument(
        "--max-checks",
        type=int,
        default=None,
        help="token rows to check; 0 means all (prod-shape default: 64)",
    )
    parser.add_argument("--no-weights", action="store_true")
    parser.add_argument("--traffic-only", action="store_true",
                        help="Print the CPU golden inter-rank payload as CSV and exit.")
    parser.add_argument('--dedup-mode', choices=('rank', 'server'), default='rank')
    parser.add_argument(
        "--prod-shape",
        action="store_true",
        help="use R=8, S=4096, K=16, H=7168, E=896",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    # Compatibility fields consumed by dispatch_test.validate_args.
    args.mode = "kernel"
    args.plan_source = 'golden'
    args.bootstrap = "ipport" if args.nproc_per_node and args.R > args.nproc_per_node else "uid"
    args.shmem_ip_port = ""
    args.profile = False
    args.profile_iters = 1
    args.profile_warmup = 0
    args.active_qp_count = UDMA_QP_COUNT

    if args.prod_shape:
        args.R = PROD_R
        args.S = PROD_S
        args.H = PROD_H
        args.K = PROD_K
        args.E = PROD_E
        if args.max_checks is None:
            args.max_checks = 64
    if args.max_checks is None:
        args.max_checks = 0

    validate_joint_args(args)
    if args.traffic_only:
        print_cpu_golden_traffic(args)
        return 0
    local_count = dispatch_test.local_process_count(args)
    print(
        f"UDMA dispatch+combine joint: R={args.R} S={args.S} H={args.H} "
        f"K={args.K} E={dispatch_test.num_experts(args)} "
        f"weights={not args.no_weights} plan_mode={args.plan_mode} dedup_mode={args.dedup_mode} "
        f"combine_plan={'kernel' if args.dedup_mode == 'server' else 'none'} "
        f"qp_count={UDMA_QP_COUNT} max_checks={args.max_checks or 'all'}",
        flush=True,
    )

    if local_count == 1:
        run_rank(0, args)
    else:
        mp.spawn(run_rank, args=(args,), nprocs=local_count, join=True)

    print("ALL RANKS PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
