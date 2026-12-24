# SPDX-License-Identifier: Apache-2.0
"""Canonical pointer-target correctness through the launcher and Buffer API.

Same structure as ``test_buffer_grad_reduce.py`` (buffer-backed VMM chunks,
per-case SHMEM init, direct ``npu_patch.launchers`` call, same ``CASES`` /
``PLAN_BUILDERS`` / data generators / reference verification): the only
difference is the input — this variant hands the op a frozen INT64 ``[epn]``
table of ordinary FP32 ``[H, H']`` target addresses instead of an
``[epn, H, H']`` home-grad chunk, which is exactly what
``launch_grad_reduce_targets`` takes.

Run in fresh workers (EP2 or EP8; URMA requires Ascend950 + matching libraries):
    torchrun --nproc-per-node=2 -m pytest -s -x \
        test_npu/buffer_test/test_buffer_grad_reduce_targets.py -k mte
Replace -k mte with -k urma to select URMA, or omit it to run both transports.
"""
import pytest
import torch
import torch.distributed as dist
import torch_npu

from kernel_test_utils import finalize_shmem_and_release, init_shmem
from npu_patch import Buffer, ShmemRuntime
from npu_patch._device import local_device_index
from npu_patch.buffer_c import (
    create_vmm_physical,
    reset_symmetric_descriptors,
    sym_tensor,
)
from npu_patch.launchers import launch_grad_reduce_targets
from npu_patch.planning import allocate_planning_outputs
# Reuse the dense variant verbatim: same cases, same plans, same data
# generators and the same reference verification.
from test_buffer_grad_reduce import (
    CASES,
    PLAN_BUILDERS,
    _configure_udma_env,
    _make_data_fns,
    _verify,
)


import os

# Documented canonical UDMA scratch contract: 512*1024*max(2*min(blocks,64),R*B)
# FP32 elements per rank. It is already scratch, so the plan-size stress case
# (R*B = 16384..65536) would need 32..128 GiB and cannot be honoured on a 64 GiB
# die next to the case's own tensors; that case stays MTE-covered.
_UDMA_SCRATCH_LIMIT_BYTES = 16 * 1024 ** 3


def _udma_scratch_elements(blocks, R, B):
    """Setup-owned local FP32 scratch the canonical UDMA entry validates."""
    return 512 * 1024 * max(2 * min(blocks, 64), R * B)


@pytest.fixture(scope="module")
def dist_env():
    if "RANK" not in os.environ:
        pytest.skip("test_buffer_grad_reduce_targets requires torchrun with at least 2 NPUs")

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
        pytest.skip("test_buffer_grad_reduce_targets requires at least 2 NPUs")

    yield rank, local_rank, R

    if ShmemRuntime.is_initialized():
        ShmemRuntime.finalize()


def _launch_grad_reduce_targets(
    target_ptrs, reduce_buffers, plan, epn, H, Hp, R, B, rank, blocks,
    udma_workspace,
):
    """Direct canonical-pointer launcher (no Buffer wrapper).

    The dense test calls ``launch_grad_reduce`` the same way; this variant only
    swaps the home-grad chunk for the pointer table.
    """
    launch_grad_reduce_targets(
        target_ptrs, reduce_buffers, plan,
        rank=rank, num_sms=blocks, udma_workspace=udma_workspace,
    )


def run_case(rank, local_rank, R, case, use_udma):
    dev = f"npu:{local_device_index(local_rank)}"
    epn = case["epn"]
    E = R * epn
    H = case["H"]
    Hp = case["Hp"]
    # Buffer uses exact-size per-PE symmetric chunks; the slot bank is an
    # independent input (``base_B``), exactly as in the dense variant.
    B = case["base_B"]
    blocks = case["num_sms"]
    seed = case.get("seed", 0)

    scratch_elements = _udma_scratch_elements(blocks, R, B)
    if use_udma and scratch_elements * 4 > _UDMA_SCRATCH_LIMIT_BYTES:
        pytest.skip(
            f"{case['name']}: canonical UDMA scratch would need "
            f"{scratch_elements * 4 >> 30} GiB per rank "
            f"(contract 512*1024*max(2*min(blocks,64),R*B))")

    plan = PLAN_BUILDERS[case.get("plan", "ring")](R, B, epn, dev, seed)
    grads_fn, slot_fn = _make_data_fns(
        case.get("data", "affine"), rank, epn, B, H, Hp, dev, seed)

    target_table = None
    reduce_buffers_src = None
    udma_workspace = None
    try:
        # Canonical targets are ordinary FP32 memory: one contiguous
        # ``[epn, H, H']`` table sliced per expert, so the pointer table is
        # simply its rows and the reference verification can compare the table.
        target_table = torch.empty(
            (epn, H, Hp), dtype=torch.float32, device=dev)
        target_ptrs = torch.tensor(
            [target_table.data_ptr() + i * H * Hp * 4 for i in range(epn)],
            dtype=torch.int64, device=dev)
        # Only the B-slot source bank is symmetric.
        reduce_buffers_src, _, _ = create_vmm_physical(
            (B, H, Hp), torch.float32, local_device_index(local_rank))

        _configure_udma_env(use_udma)
        if not ShmemRuntime.is_initialized():
            if use_udma:
                init_shmem(group=None, enable_udma=True, qp_count=2)
            else:
                init_shmem(group=None)
        reduce_buffers = sym_tensor(reduce_buffers_src)
        if use_udma:
            udma_workspace = torch.empty(
                scratch_elements, dtype=torch.float32, device=dev)

        reduce_buffers.zero_()
        target_table.copy_(grads_fn())
        reduce_buffers.copy_(slot_fn(rank))
        torch.npu.synchronize()
        dist.barrier()

        _launch_grad_reduce_targets(
            target_ptrs, reduce_buffers, plan, epn, H, Hp, R, B, rank, blocks,
            udma_workspace,
        )
        torch.npu.synchronize()
        dist.barrier()

        _verify(rank, R, epn, B, plan, grads_fn, slot_fn,
                target_table, reduce_buffers,
                f"{case['name']} grad_reduce_targets failed")

        if rank == 0:
            print(f"[PASS] {case['name']} epn={epn} B={B} H={H} Hp={Hp} "
                  f"blocks={blocks} udma={use_udma}", flush=True)
    finally:
        # Re-init per case: finalize (tear down symmetric mappings) first, then
        # reverse the VMM allocation, then clear the descriptor registry.
        dist.barrier()
        if ShmemRuntime.is_initialized():
            ShmemRuntime.finalize()
        alloc = getattr(reduce_buffers_src, "_vmm_allocation", None)
        if alloc is not None:
            alloc.destroy()
        reset_symmetric_descriptors()


@pytest.mark.parametrize("use_udma", [True, False], ids=["urma", "mte"])
@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_buffer_grad_reduce_targets(dist_env, case, use_udma):
    rank, local_rank, R = dist_env
    if R not in (2, 8):
        pytest.skip("canonical pointer GradReduce recipe requires EP2 or EP8")
    run_case(rank, local_rank, R, case, use_udma)


@pytest.mark.parametrize("use_udma", [True, False], ids=["urma", "mte"])
@pytest.mark.parametrize("shape", [(128, 128), (256, 128)], ids=["128x128", "256x128"])
def test_buffer_dynamic_grad_reduce_reuses_device_table(dist_env, use_udma, shape):
    rank, local_rank, world = dist_env
    if world not in (2, 8):
        pytest.skip("canonical pointer GradReduce recipe requires EP2 or EP8")

    _configure_udma_env(use_udma)
    device = torch.device(f"npu:{local_device_index(local_rank)}")
    local_experts = 3
    buffer = Buffer(S=16, H=shape[0], K=1, E=world * local_experts, B=local_experts,
                    num_ep_ranks=world, num_sms=8, group=dist.group.WORLD,
                    explicitly_destroy=True, grad_reduce_use_udma=use_udma)
    slots = None
    try:
        slots, _, _ = create_vmm_physical((local_experts, *shape), torch.float32, device.index)
        init_shmem(group=dist.group.WORLD, enable_udma=use_udma, qp_count=2 if use_udma else 0)
        binding = buffer.prepare_grad_reduce_binding(slots)
        table_addr = binding.expert_ptrs.data_ptr()

        plan, _ = allocate_planning_outputs(buffer._require_ctx())
        expert_ids = [[((src + 1) % world) * local_experts,
                       ((src - 1) % world) * local_experts + 1, -1] for src in range(world)]
        plan.experts_to_copy.copy_(torch.tensor(expert_ids, dtype=torch.int32, device=device))

        def make_targets(initial):
            return tuple(torch.full(shape, initial + i, dtype=torch.float32, device=device)
                         for i in range(local_experts))

        def publish_slots():
            slots[0].fill_(rank + 1)
            slots[1].fill_(rank + 10)
            slots[2].fill_(1024)
            torch.npu.synchronize()
            dist.barrier()

        def check_targets(targets, initial, reductions):
            contributions = ((rank - 1) % world + 1, (rank + 1) % world + 10, 0)
            for i, (target, contribution) in enumerate(zip(targets, contributions)):
                expected = torch.full_like(target, initial + i + reductions * contribution)
                torch.testing.assert_close(target, expected, rtol=0, atol=0)

        def check_slots():
            torch.testing.assert_close(slots[:2], torch.zeros_like(slots[:2]), rtol=0, atol=0)
            torch.testing.assert_close(slots[2], torch.full_like(slots[2], 1024), rtol=0, atol=0)

        first = make_targets(100)
        second = make_targets(200)
        with pytest.raises(TypeError, match="requires grad_targets"):
            buffer.reduce_grad_to_ptrs(plan, binding)
        with pytest.raises(ValueError, match="exactly 3"):
            buffer.reduce_grad_to_ptrs(plan, binding, grad_targets=first[:2])
        with pytest.raises(ValueError, match="destinations must not overlap"):
            buffer.reduce_grad_to_ptrs(plan, binding, grad_targets=(first[0], first[0], first[2]))
        with pytest.raises(ValueError, match="must not alias"):
            buffer.reduce_grad_to_ptrs(plan, binding, grad_targets=slots.unbind(0))

        publish_slots()
        done = buffer.reduce_grad_to_ptrs(plan, binding, async_finish=True, grad_targets=first)
        torch_npu.npu.current_stream().wait_event(done)
        check_targets(first, 100, 1)
        check_slots()

        publish_slots()
        assert buffer.reduce_grad_to_ptrs(plan, binding, grad_targets=first) is None
        check_targets(first, 100, 2)
        check_slots()

        publish_slots()
        done = buffer.reduce_grad_to_ptrs(plan, binding, async_finish=True, grad_targets=second)
        torch_npu.npu.current_stream().wait_event(done)
        check_targets(first, 100, 2)
        check_targets(second, 200, 1)
        check_slots()
        assert binding.expert_ptrs.data_ptr() == table_addr

        static_targets = make_targets(300)
        static_binding = buffer.prepare_expert_binding(static_targets, slots)
        with pytest.raises(TypeError, match="grad_targets requires a GradReduceBinding"):
            buffer.reduce_grad_to_ptrs(plan, static_binding, grad_targets=static_targets)
        publish_slots()
        assert buffer.reduce_grad_to_ptrs(plan, static_binding, False) is None
        check_targets(static_targets, 300, 1)
        check_slots()
    finally:
        torch.npu.synchronize()
        finalize_shmem_and_release(source_tensors=(slots,), buffers=(buffer,))
