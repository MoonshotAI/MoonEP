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

# SPDX-License-Identifier: Apache-2.0
"""Fixed-inbox server dispatch across aggregation rounds on EP8 Ascend950.

    torchrun --standalone --nproc-per-node=8 -m pytest -s -x test_npu/urma/test_dispatch_weight_agg_overflow.py
"""

import os

import pytest
import torch
import torch.distributed as dist

from kernel_test_utils import finalize_shmem_and_release, init_shmem
from npu_patch import Buffer, ShmemRuntime
from npu_patch.api import _is_ascend950


_WORLD, _S = 8, 16_384
# 32 B region header + 32 B segment header + 8 B per (weight, slot).
_CAPACITY = (256 * 1024 - 32 - 32) // 8


def _routing(rank, k, hot_count, device):
    if hot_count is None:
        # Each token uses K distinct experts on the same peer. Cycle through
        # peers so every source-to-peer pair gets 32,768 routes with K=16.
        peer = (rank + torch.arange(_S, dtype=torch.int32)) % _WORLD
        experts = peer[:, None] * k + torch.arange(k, dtype=torch.int32)
    else:
        # Only ranks 0 and 1 send hot_count to one another. Every rank still
        # receives S*K routes, so the planner need not move experts.
        nvs = _S * k
        remote = hot_count if rank < 2 else nvs // 2
        experts = torch.arange(nvs, dtype=torch.int32) % k
        experts[:remote] += (rank ^ 1) * k
        experts[remote:] += rank * k
        experts = experts.view(_S, k)
    counts = torch.bincount(experts.flatten().long(), minlength=_WORLD * k).int()
    return experts.to(device), counts.to(device)


def _peer_counts(k, hot_count):
    nvs = _S * k
    if hot_count is None:
        return torch.full((_WORLD, _WORLD), nvs // _WORLD, dtype=torch.int64)
    expected = torch.zeros((_WORLD, _WORLD), dtype=torch.int64)
    for src in range(_WORLD):
        remote = hot_count if src < 2 else nvs // 2
        expected[src, src ^ 1] = remote
        expected[src, src] = nvs - remote
    return expected


def _hidden(token_ids, generation, h):
    # Two base-128 digits identify the token exactly in BF16. Vary the
    # generation too, so stale outputs cannot pass after Buffer reuse.
    src, token = token_ids // _S, token_ids % _S
    signature = torch.stack((src + _WORLD * generation, token % 128,
                             token // 128, torch.full_like(token, generation)), dim=1)
    return signature.repeat(1, h // 4).bfloat16()


def _weights(route_ids, generation, nvs):
    return (route_ids + 1 + generation * _WORLD * nvs).float()


def _check_everywhere(problem, device):
    # Fail together before any worker enters the next collective dispatch.
    local = torch.tensor([int(problem is not None)], dtype=torch.int32, device=device)
    flags = [torch.empty_like(local) for _ in range(_WORLD)]
    dist.all_gather(flags, local)
    failed_ranks = torch.cat(flags).cpu().nonzero().flatten().tolist()
    assert not failed_ranks, f"failed ranks={failed_ranks}; local result: {problem}"


def _route_ids_by_slot(plan, rank, k, hot_count, device):
    nvs = _S * k
    gathered = [torch.empty_like(plan.dst) for _ in range(_WORLD)]
    dist.all_gather(gathered, plan.dst)
    encoded = torch.stack(gathered).cpu().long()
    # Negative dst encodes a duplicate hidden route, not a dropped weight.
    raw = torch.where(encoded >= 0, encoded, -encoded - 1)
    dest, slot = raw // nvs, raw % nvs
    assert int(dest.max()) < _WORLD, "planning encoded an out-of-range destination rank"
    actual = torch.stack([torch.bincount(row, minlength=_WORLD) for row in dest])
    torch.testing.assert_close(actual, _peer_counts(k, hot_count), rtol=0, atol=0)

    mask = dest == rank
    slots = slot[mask]
    order = slots.argsort()
    problem = None if torch.equal(slots[order], torch.arange(nvs)) else (
        "planned destination slots do not cover the entire shard exactly once")
    _check_everywhere(problem, device)
    return torch.arange(_WORLD * nvs).view(_WORLD, nvs)[mask][order]


def _check_native_rank_limit(rank, device):
    dispatch = torch.classes.AscendMoonEP.Dispatch()
    tensor = torch.empty(0, device=device)
    args = (tensor, None, tensor, tensor, tensor, tensor, tensor, None, tensor)
    problem = None
    for launch, inputs in (
        (dispatch.compute, (*args, 1, 8, 1, 1024, rank, True, 32, True)),
        (dispatch.compute_profile, (*args, tensor, 1, 8, 1, 1024, rank, True, True)),
    ):
        try:
            launch(*inputs)
        except RuntimeError as exc:
            if "up to 512; got R=1024" not in str(exc):
                problem = repr(exc)
        else:
            problem = "native dispatch accepted 1024 ranks"
    _check_everywhere(problem, device)


@pytest.mark.parametrize("k,h", [pytest.param(2, 128, id="boundary-and-reuse"),
                                 pytest.param(16, 32, id="ep8-16k-top16")])
def test_server_dispatch_weight_agg(dist_env, monkeypatch, k, h):
    rank, world = dist_env
    if world != _WORLD or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != _WORLD:
        pytest.skip("server weight aggregation requires one eight-rank server")
    device = torch.device("npu", torch.npu.current_device())
    if not _is_ascend950(device.index, torch.npu.get_device_properties(device.index)):
        pytest.skip("server weight aggregation requires Ascend950 UDMA")
    if ShmemRuntime.is_initialized():
        pytest.fail("run this test in fresh workers without an active SHMEM heap")

    monkeypatch.setenv("ASCEND_MOONEP_DISPATCH_USE_UDMA", "1")
    buffer = Buffer(S=_S, H=h, K=k, E=_WORLD * k, B=k, num_ep_ranks=world,
                    group=dist.group.WORLD, explicitly_destroy=True,
                    use_udma=True, dedup_mode="server")
    try:
        init_shmem(group=dist.group.WORLD, enable_udma=True, qp_count=2)
        if k == 2:
            _check_native_rank_limit(rank, device)
            # Exact fill -> overflow in the old kernel -> cached repeat with
            # new data -> exact fill again, all with the same physical inboxes.
            steps = [(_CAPACITY, False), (_CAPACITY + 1, True),
                     (_CAPACITY + 1, True), (_CAPACITY, False)]
        else:
            steps = [(None, True)]

        plans = {}
        nvs = _S * k
        token_ids = rank * _S + torch.arange(_S)
        source_routes = rank * nvs + torch.arange(nvs)
        for generation, (hot_count, zero_copy) in enumerate(steps):
            hidden = _hidden(token_ids, generation, h).to(device)
            weights = _weights(source_routes, generation, nvs).view(_S, k).to(device)
            cached = plans.get(hot_count)
            if cached is None:
                topk, counts = _routing(rank, k, hot_count, device)
                kwargs = dict(topk_experts_sk=topk, tokens_per_expert=counts)
            else:
                kwargs = dict(plan=cached[0])
            h_out, w_out, cu, plan, done = buffer.dispatch(
                hidden, weights, async_finish=True,
                router_weights_zero_copy=zero_copy, **kwargs)
            done.synchronize()

            if cached is None:
                route_ids = _route_ids_by_slot(plan, rank, k, hot_count, device)
                plans[hot_count] = plan, route_ids
            else:
                route_ids = cached[1]

            try:
                if cached is None:
                    assert cu is not None, "fresh dispatch omitted planning output"
                else:
                    assert cu is None and plan is cached[0], "cached dispatch ran planning"
                assert w_out is not None, "weighted dispatch omitted router weights"
                weight_shard = buffer._require_ctx()["weights_buf_local"]
                assert (w_out.data_ptr() == weight_shard.data_ptr()) == zero_copy
                torch.testing.assert_close(h_out.cpu(), _hidden(route_ids // k, generation, h),
                                           rtol=0, atol=0)
                torch.testing.assert_close(w_out.cpu(), _weights(route_ids, generation, nvs),
                                           rtol=0, atol=0)
            except AssertionError as exc:
                problem = f"S={_S} K={k}, generation={generation}: {exc}"
            else:
                problem = None
            _check_everywhere(problem, device)
    finally:
        torch.npu.synchronize()
        finalize_shmem_and_release(buffers=(buffer,))
