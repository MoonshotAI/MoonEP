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

# Adapted from MindSpeed tests_extend/system_tests/moonep/test_grad_reduce_udma.py
# SPDX-License-Identifier: Apache-2.0
"""Grad reduce udma correctness test for ascend-moonep.

Run with:
    torchrun --nproc_per_node=8 -m pytest -s test_npu/urma/test_grad_reduce_udma.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernel_test_utils import init_shmem
import os

import pytest
import torch
import torch.distributed as dist

import torch_npu

from npu_patch._device import local_device_index
from npu_patch import ShmemRuntime
from npu_patch.buffer_c import (
    create_vmm_physical,
    reset_symmetric_descriptors,
    sym_tensor,
)
from npu_patch.launchers import launch_grad_reduce

# --- Original implementation (option A: the shmem Python package) ---
# import importlib
# _SHMEM = importlib.import_module("shmem")
# _SHMEM.aclshmemx_init_status()


def _launch_grad_reduce(
    expert_grads, reduce_buffers, plan, epn, H, Hp, R, B, rank, blocks,
):
    del epn, H, Hp, R, B
    launch_grad_reduce(
        expert_grads,
        reduce_buffers,
        plan,
        rank=rank,
        num_sms=blocks,
        meta_buf=None,
        meta_stride=0,
        barrier_off=0,
        grid_sync_bar=None,
    )


# ---------------------------------------------------------------------------
# plan builders
# ---------------------------------------------------------------------------

def _plan_ring(R, B, epn, dev, seed=0):
    plan = torch.full((R, B), -1, dtype=torch.int32)
    for src_rank in range(R):
        dst_rank = (src_rank + 1) % R
        plan[src_rank, 0] = dst_rank * epn + (src_rank % epn)
        if B > 1:
            dst_rank = (src_rank + 2) % R
            plan[src_rank, 1] = dst_rank * epn + ((src_rank + 1) % epn)
        if B > 2:
            dst_rank = (src_rank + R - 1) % R
            plan[src_rank, 2] = dst_rank * epn + ((src_rank + 2) % epn)
        if B > 3:
            dst_rank = (src_rank + 1) % R
            plan[src_rank, 3] = (
                dst_rank * epn + (epn - 1 - (src_rank % epn)))
    return plan.to(dev)


def _plan_empty(R, B, epn, dev, seed=0):
    return torch.full((R, B), -1, dtype=torch.int32).to(dev)


def _plan_ordered(R, B, epn, dev, seed=0):
    # More than one batch even with two ranks. Include a hole between
    # contributions and a separate remote target on every PE.
    plan = torch.zeros((R, B), dtype=torch.int32)
    plan[:, 3] = -1
    plan[:, -1] = (torch.arange(R, dtype=torch.int32) + 1) % R * epn + 1
    return plan.to(dev)


def _plan_fan_in(R, B, epn, dev, seed=0):
    assert 2 * R <= B, f"fan_in plan needs B >= 2R, got B={B}, R={R}"
    plan = torch.full((R, B), -1, dtype=torch.int32)
    for dst in range(R):
        expert = dst * epn + (dst % epn)
        for src in range(R):
            plan[src, 2 * dst] = expert
            plan[src, 2 * dst + 1] = expert
    return plan.to(dev)


def _plan_balanced_fan_in(R, B, epn, dev, seed=0):
    """Give one expert on every destination one contribution per source."""
    assert B >= R, f"balanced_fan_in needs B >= R, got B={B}, R={R}"
    plan = torch.full((R, B), -1, dtype=torch.int32)
    for src in range(R):
        for dst in range(R):
            plan[src, dst] = dst * epn
    return plan.to(dev)


def _plan_single_expert_fan_in(R, B, epn, dev, seed=0):
    """Every source rank contributes only its slot 0, all to rank 0's expert 0.

    Reproduces the reported multi-remote-source failure: with num_sms=32 the
    owner rank issues one UDMA GET per remote source from a different AIV, so
    several AIVs drive the shared UDMA queues concurrently.
    """
    plan = torch.full((R, B), -1, dtype=torch.int32)
    for src in range(1, R):
        plan[src, 0] = 0
    return plan.to(dev)


def _plan_asymmetric(R, B, epn, dev, seed=0):
    plan = torch.full((R, B), -1, dtype=torch.int32)
    for src in range(R):
        if src == 1:
            continue
        dst = src + 1 if src + 1 < R else 1
        plan[src, 0] = dst * epn + (src % epn)
        if B > 1:
            plan[src, 1] = dst * epn + ((src + 1) % epn)
    return plan.to(dev)


def _plan_random(R, B, epn, dev, seed=0):
    generator = torch.Generator()
    generator.manual_seed(seed)
    live = torch.rand((R, B), generator=generator) < 0.6
    ids = torch.randint(
        0, R * epn, (R, B), generator=generator, dtype=torch.int32)
    return torch.where(live, ids, torch.full_like(ids, -1)).to(dev)


PLAN_BUILDERS = {
    "ordered": _plan_ordered,
    "ring": _plan_ring,
    "empty": _plan_empty,
    "fan_in": _plan_fan_in,
    "balanced_fan_in": _plan_balanced_fan_in,
    "single_expert_fan_in": _plan_single_expert_fan_in,
    "asymmetric": _plan_asymmetric,
    "random": _plan_random,
}


# ---------------------------------------------------------------------------
# data generators
# ---------------------------------------------------------------------------

def _grad_values(epn, H, Hp, dev):
    """Pristine home grad values for this rank's ``epn`` local experts."""
    expert = torch.arange(epn, dtype=torch.float32, device=dev).view(epn, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, Hp)
    return expert * 17.0 + row * 0.125 + col * 0.0078125


def _slot_values(rank, B, H, Hp, dev):
    slot = torch.arange(B, dtype=torch.float32, device=dev).view(B, 1, 1)
    row = torch.arange(H, dtype=torch.float32, device=dev).view(1, H, 1)
    col = torch.arange(Hp, dtype=torch.float32, device=dev).view(1, 1, Hp)
    return (rank + 1) * 101.0 + slot * 11.0 + row * 0.03125 + col * 0.00390625


def _randn(shape, seed, dev):
    generator = torch.Generator(device=dev)
    generator.manual_seed(seed)
    return torch.randn(
        shape, generator=generator, device=dev, dtype=torch.float32)


def _make_data_fns(mode, rank, epn, B, H, Hp, dev, seed):
    """Return (grads_fn, slot_fn). Grads cover the local ``epn`` home experts."""
    if mode == "cancellation":
        # The +1s between +2**25 and -2**25 are lost in FP32. The final
        # spatially varying small add identifies which source was last.
        tag = _grad_values(1, H, Hp, dev)[0]

        def slots(src):
            values = torch.ones((B, H, Hp), dtype=torch.float32, device=dev)
            values[0].fill_(2**25)
            values[3].fill_(-1234.5)
            values[-3].fill_(-(2**25))
            values[-2].copy_(tag + src + 1)
            values[-1].fill_(src + 0.25)
            return values

        return lambda: _grad_values(epn, H, Hp, dev) + 0.5, slots
    if mode == "affine":
        return (
            lambda: _grad_values(epn, H, Hp, dev),
            lambda src: _slot_values(src, B, H, Hp, dev),
        )
    assert mode == "randn", mode
    return (
        lambda: _randn((epn, H, Hp), 200_000 + 1_000 * seed + rank, dev),
        lambda src: _randn(
            (B, H, Hp), 100_000 + 1_000 * seed + src, dev),
    )


# ---------------------------------------------------------------------------
# verification
# ---------------------------------------------------------------------------

def _expected_for_rank(rank, R, epn, B, plan_cpu, grads_fn, slot_fn):
    """Expected grads for this rank's ``epn`` local home experts.

    Start from the pristine home grads and accumulate every contribution in the
    plan (all ranks' rows) that targets one of this rank's experts.
    """
    expected = grads_fn()  # [epn, H, Hp]
    for src in range(R):
        if not bool((plan_cpu[src] >= 0).any()):
            continue
        slot_vals = slot_fn(src)
        for b in range(B):
            global_expert = int(plan_cpu[src, b])
            if global_expert >= 0:
                local_expert = global_expert - rank * epn
                if 0 <= local_expert < epn:
                    expected[local_expert].add_(slot_vals[b])
    return expected.clone()


def _check_ordered(rank, R, plan, grads_fn, slot_fn, home, slots, submit):
    """Replay identical inputs against sequential FP32 adds in rb=src*B+b order."""
    plan_cpu = plan.cpu()
    initial, inputs = grads_fn(), slot_fn(rank)
    expected = _expected_for_rank(rank, R, len(home), len(slots), plan_cpu, grads_fn, slot_fn)
    cleared = inputs.clone()
    for b in (plan_cpu[rank] >= 0).nonzero().flatten().tolist():
        cleared[b].zero_()

    for iteration in range(10):
        home.copy_(initial)
        slots.copy_(inputs)
        torch.npu.synchronize()
        dist.barrier()
        submit()
        torch.npu.synchronize()
        home_ok = torch.equal(home.view(torch.int32), expected.view(torch.int32))
        slots_ok = torch.equal(slots.view(torch.int32), cleared.view(torch.int32))
        ok = torch.tensor([int(home_ok and slots_ok)], dtype=torch.int32, device=home.device)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        assert ok.item() == 1, f"ordered URMA iteration={iteration} rank={rank} home={home_ok} slots={slots_ok}"


def _verify_reduce(rank, R, epn, B, plan_cpu, grads_fn, slot_fn,
                   expert_grads, reduce_buffers, label, group=None):
    """Verify the reduce_grad result: home grads accumulate correctly, consumed slots are cleared, unconsumed slots are unchanged.

    allclose (rtol=0, atol=1e-5) is used to avoid the bit-level fragility of
    torch.equal under randn (see memory: grad-reduce test verification gaps); every rank
    decides ok locally first, then asserts collectively via ``dist.all_reduce(MIN)``, so a single rank's failure does not hang the others.
    """
    ok = True
    expected = _expected_for_rank(rank, R, epn, B, plan_cpu, grads_fn, slot_fn)

    # Verify expert_grads
    if not torch.allclose(expert_grads, expected, rtol=0.0, atol=1e-5):
        ok = False
        diff = (expert_grads - expected).abs().max().item()
        print(f"[rank {rank}] {label} grad max_abs_diff={diff}")

    # Verify reduce_buffers
    original = slot_fn(rank)
    for b in range(B):
        expert = int(plan_cpu[rank, b])
        if expert >= 0:
            # A consumed slot must be cleared to zero
            if not torch.all(reduce_buffers[b] == 0):
                ok = False
                print(f"[rank {rank}] {label} slot {b} not cleared")
        else:
            # An unconsumed slot must stay unchanged
            if not torch.allclose(reduce_buffers[b], original[b], rtol=0.0, atol=1e-5):
                ok = False
                print(f"[rank {rank}] {label} slot {b} changed")

    # Collective assertion
    ok_t = torch.tensor([int(ok)], dtype=torch.int32, device=expert_grads.device)
    if group is not None:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN, group=group)
    else:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    assert int(ok_t.item()) == 1, label

# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------

CASES = [
    # 17 hot slots per source, one ring target and one untouched expert.
    # A full batch spans both banks plus a tail even at the 128 MiB cap.
    *({"name": f"ordered_multiwindow_{workers}sms", "epn": 3, "H": 1025, "Hp": 1024,
       "base_B": 19, "num_sms": workers, "plan": "ordered", "data": "cancellation"}
      for workers in (8, 33, 64)),
    {"name": "prod_4096x16_896", "epn": 112, "H": 7168,
     "Hp": 3072, "base_B": 112, "num_sms": 32},
    {"name": "single_tile", "epn": 4, "H": 128, "Hp": 128,
     "base_B": 4, "num_sms": 8},
    {"name": "multi_tile", "epn": 4, "H": 256, "Hp": 128,
     "base_B": 5, "num_sms": 16},
    {"name": "i64_offset_7168x3072", "epn": 32, "H": 7168,
     "Hp": 3072, "base_B": 4, "num_sms": 32},
    {"name": "fan_in_gt_stages", "epn": 4, "H": 256, "Hp": 128,
     "base_B": 16, "num_sms": 8, "plan": "fan_in"},
    # Regression for the 507035/errcode-286 UDMA trap: 32 workers, every
    # remote source converged on rank 0's expert 0. Before the fix the final
    # aclshmem_quiet() made all 32 AIVs drain the shared UDMA queues
    # concurrently. Shape mirrors the EP4/B8/H=512/Hp=512 repro.
    {"name": "single_expert_fan_in_32sms", "epn": 8, "H": 512, "Hp": 512,
     "base_B": 8, "num_sms": 32, "plan": "single_expert_fan_in"},
    {"name": "balanced_fan_in", "epn": 4, "H": 256, "Hp": 128,
     "base_B": 8, "num_sms": 8, "plan": "balanced_fan_in"},
    {"name": "empty_plan", "epn": 4, "H": 128, "Hp": 128,
     "base_B": 4, "num_sms": 8, "plan": "empty"},
    {"name": "asymmetric", "epn": 4, "H": 256, "Hp": 128,
     "base_B": 4, "num_sms": 16, "plan": "asymmetric"},
    {"name": "epn1_num_sms1", "epn": 1, "H": 128, "Hp": 128,
     "base_B": 4, "num_sms": 1},
    # Large R*B validates direct GM plan scanning and cacheline-safe clear.
    {"name": "large_plan_direct_scan", "epn": 1, "H": 8, "Hp": 8,
     "base_B": 8192, "num_sms": 16},
    {"name": "ring_randn", "epn": 4, "H": 256, "Hp": 128,
     "base_B": 5, "num_sms": 16, "data": "randn", "seed": 7},
    {"name": "random_plan_s1", "epn": 8, "H": 256, "Hp": 128,
     "base_B": 16, "num_sms": 16, "plan": "random",
     "data": "randn", "seed": 1},
    {"name": "random_plan_s2", "epn": 8, "H": 256, "Hp": 128,
     "base_B": 16, "num_sms": 16, "plan": "random",
     "data": "randn", "seed": 2},
    {"name": "random_plan_s3", "epn": 8, "H": 256, "Hp": 128,
     "base_B": 16, "num_sms": 16, "plan": "random",
     "data": "randn", "seed": 3},
]


@pytest.fixture(scope="module")
def dist_env():
    if "RANK" not in os.environ:
        pytest.skip("test_grad_reduce requires torchrun with at least 2 NPUs")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_device_index(local_rank))
    owns_process_group = not dist.is_initialized()
    if owns_process_group:
        dist.init_process_group(
            backend="hccl", device_id=torch.device(f"npu:{local_device_index(local_rank)}"))
    rank = dist.get_rank()
    R = dist.get_world_size()
    if R < 2:
        if owns_process_group:
            dist.destroy_process_group()
        pytest.skip("test_grad_reduce requires at least 2 NPUs")

    yield rank, local_rank, R

    dist.barrier()
    # Do not destroy the process group: lets several pytest files run sequentially in one torchrun.


def run_case(rank, local_rank, R, case):
    dev = f"npu:{local_device_index(local_rank)}"
    epn = case["epn"]
    E = R * epn
    H = case["H"]
    Hp = case["Hp"]
    # Buffer uses exact-size per-PE symmetric chunks.  Individual allocations
    # do not need 2 MiB padding; only the total SHMEM heap is aligned.
    B = case["base_B"]
    blocks = case["num_sms"]
    seed = case.get("seed", 0)

    os.environ["ASCEND_MOONEP_USE_UDMA"] = "1"
    os.environ["ASCEND_MOONEP_GRAD_REDUCE_USE_UDMA"] = "1"

    plan = PLAN_BUILDERS[case.get("plan", "ring")](
        R, B, epn, dev, seed)

    grads_fn, slot_fn = _make_data_fns(
        case.get("data", "affine"), rank, epn, B, H, Hp, dev, seed)

    expert_grads_src = None
    reduce_buffers_src = None
    try:
        # buffer-backed only: register the VMM chunk allocation -> init_with_buffer -> sym_tensor translation.
        # Operator requirements (GradReduce kernel):
        #   - expert_grads is a shmem tensor [epn, H, Hp] holding the **local** epn rows of home grads
        #     (not the full E=R*epn); the kernel derives the global expert id from local_begin=rank*epn;
        #   - reduce_buffers is this rank's **local** B-slot chunk [B, H, Hp] (same as the
        #     slot_chunks in test_buffer_grad_reduce.py, read across ranks via aclshmem RMA, so it
        #     must be a symmetric base address, not an unregistered ordinary local tensor).
        # Keep allocation/init inside try: if init fails (e.g. the shmem 40 GiB heap limit, -2) the
        # finally block still runs finalize/destroy/reset, so registered descriptors never leak into
        # the next case (this once caused cascading failures in test_grad_reduce_repeated_launch).
        expert_grads_src, _, _ = create_vmm_physical(
            (epn, H, Hp), torch.float32, local_device_index(local_rank))
        reduce_buffers_src, _, _ = create_vmm_physical(
            (B, H, Hp), torch.float32, local_device_index(local_rank))
        if not ShmemRuntime.is_initialized():
            init_shmem(group=None, enable_udma=True, qp_count=2)
        expert_grads = sym_tensor(expert_grads_src)
        reduce_buffers = sym_tensor(reduce_buffers_src)

        def submit():
            _launch_grad_reduce(expert_grads, reduce_buffers, plan, epn, H, Hp, R, B, rank, blocks)

        if case.get("plan") == "ordered":
            _check_ordered(rank, R, plan, grads_fn, slot_fn, expert_grads, reduce_buffers, submit)
            return

        reduce_buffers.zero_()
        expert_grads.copy_(grads_fn())
        reduce_buffers.copy_(slot_fn(rank))
        torch.npu.synchronize()
        dist.barrier()

        submit()
        torch.npu.synchronize()
        dist.barrier()

        _verify_reduce(rank, R, epn, B, plan, grads_fn, slot_fn,
                       expert_grads, reduce_buffers,
                       f"{case['name']} grad_reduce failed")

        if rank == 0:
            print(
                f"  [PASS] {case['name']}: R={R}, E={E}, B={B}, "
                f"H={H}, Hp={Hp}, num_sms={blocks}"
            )

        dist.barrier()
    finally:
        # Re-init per case: finalize first, then undo the VMM operations, finally clear the registry.
        if ShmemRuntime.is_initialized():
            ShmemRuntime.finalize()
        for t in (expert_grads_src, reduce_buffers_src):
            if t is not None:
                alloc = getattr(t, '_vmm_allocation', None)
                if alloc is not None:
                    alloc.destroy()
        reset_symmetric_descriptors()


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_grad_reduce(dist_env, case):
    rank, local_rank, R = dist_env
    if rank == 0:
        print(f"[test_grad_reduce] case={case['name']} with R={R}")
    run_case(rank, local_rank, R, case)


def test_grad_reduce_repeated_launch(dist_env):
    rank, local_rank, R = dist_env
    dev = f"npu:{local_device_index(local_rank)}"
    epn, H, Hp, base_B, num_sms = 4, 256, 128, 5, 16
    B = base_B

    os.environ["ASCEND_MOONEP_USE_UDMA"] = "1"
    os.environ["ASCEND_MOONEP_GRAD_REDUCE_USE_UDMA"] = "1"

    expert_grads_src = None
    reduce_buffers_src = None
    try:
        # buffer-backed only: register the VMM chunk allocation -> init_with_buffer -> sym_tensor translation.
        # The operator wants the local epn home grads ([epn,H,Hp]) plus the local B slots ([B,H,Hp]).
        expert_grads_src, _, _ = create_vmm_physical(
            (epn, H, Hp), torch.float32, local_device_index(local_rank))
        reduce_buffers_src, _, _ = create_vmm_physical(
            (B, H, Hp), torch.float32, local_device_index(local_rank))
        if not ShmemRuntime.is_initialized():
            init_shmem(group=None, enable_udma=True, qp_count=2)
        expert_grads = sym_tensor(expert_grads_src)
        reduce_buffers = sym_tensor(reduce_buffers_src)

        rounds = [("random", 11), ("empty", 0), ("random", 12)]
        for iteration, (plan_name, plan_seed) in enumerate(rounds):
            plan = PLAN_BUILDERS[plan_name](
                R, B, epn, dev, plan_seed)
            grads_fn, slot_fn = _make_data_fns(
                "randn", rank, epn, B, H, Hp, dev, seed=50 + iteration)

            expert_grads.copy_(grads_fn())
            reduce_buffers.zero_()
            reduce_buffers.copy_(slot_fn(rank))
            torch.npu.synchronize()
            dist.barrier()

            _launch_grad_reduce(
                expert_grads, reduce_buffers, plan,
                epn, H, Hp, R, B, rank, num_sms,
            )
            torch.npu.synchronize()
            dist.barrier()

            _verify_reduce(
                rank, R, epn, B, plan, grads_fn, slot_fn,
                expert_grads, reduce_buffers,
                f"repeated_launch round {iteration} ({plan_name}) failed",
            )

        if rank == 0:
            print(f"  [PASS] repeated_launch: R={R}, rounds={len(rounds)}")
        dist.barrier()
    finally:
        # Finalize first, then undo the VMM operations, finally clear the registry.
        if ShmemRuntime.is_initialized():
            ShmemRuntime.finalize()
        for t in (expert_grads_src, reduce_buffers_src):
            if t is not None:
                alloc = getattr(t, '_vmm_allocation', None)
                if alloc is not None:
                    alloc.destroy()
        reset_symmetric_descriptors()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
