// Copyright 2026 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"

#include "ascend_moonep/kernels/launch.h"
#include "ascend_moonep/kernels/types.h"

using namespace AscendC;

namespace moonEP {
namespace gradReduce {

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// Bound per-AIV metadata, not the EP size or total number of contributions.
constexpr int32_t kMaxContributionsPerBatch = 32;
constexpr int64_t kMaxGetElements = 4 * 1024 * 1024;
constexpr int64_t kUdmaTileElements = 8192;
constexpr int64_t kLineElements = 512 / sizeof(float);
constexpr int32_t kGradWqeBytes = 256;
static_assert(3 * kUdmaTileElements * sizeof(float) + kGradWqeBytes <= 188 * 1024,
              "Grad Reduce UB overlaps the SHMEM reserved region");
// Even one worker with a sliced workspace must fit a nonempty aligned slab.
static_assert(ascend_moonep::kGradReduceElementsPerAiv / 2 >=
              (kMaxContributionsPerBatch + 1) * kLineElements);

struct Contribution {
    int32_t peer;
    int32_t slot;
    int32_t expert;
    int32_t next;
    bool first;
    int32_t owner0;
    int32_t owner1;
};

// Direct queues can alias across peers and even QP indices. Bind both post
// and CQ retirement to the same physical state for the entire kernel.
__aicore__ inline int32_t QueueOwner(uint64_t state, int32_t blocks)
{
    state ^= state >> 17;
    state ^= state >> 9;
    return static_cast<int32_t>((state ^ (state >> 5)) % blocks);
}

__aicore__ inline void SetOwners(Contribution& row, int32_t blocks)
{
    row.owner0 = 0;
    row.owner1 = -1;
    if constexpr (!ACLSHMEM_RELAY_SUPPORTED) {
        auto* udma = aclshmemi_udma_qp_info_fetch();
        const auto* table = reinterpret_cast<__gm__ const aclshmemi_udma_wq_ctx_t*>(
            aclshmemi_udma_active_table(udma)->sq_ptr);
        const uint64_t base = static_cast<uint64_t>(row.peer) * udma->qp_num;
        const uint64_t state = table[base].state_addr;
        row.owner0 = QueueOwner(state, blocks);
        if (udma->qp_num >= 2) {
            const uint64_t second = table[base + 1].state_addr;
            if (second != 0 && second != state) row.owner1 = QueueOwner(second, blocks);
        }
    }
}

// Build stable linked lists in increasing (source rank, slot) order. A batch
// may end anywhere, including within an expert or a single peer's slots.
__aicore__ inline int32_t NextBatch(Contribution* rows, __gm__ const int32_t* plan,
    int64_t& cursor, int64_t end, int32_t slots, int32_t rank, int32_t epn, int32_t blocks)
{
    int32_t count = 0;
    while (cursor < end && count < kMaxContributionsPerBatch) {
        const int64_t rb = cursor++;
        const int32_t global = plan[rb];
        if (global < 0 || global / epn != rank) continue;
        auto& row = rows[count];
        row.peer = static_cast<int32_t>(rb / slots);
        row.slot = static_cast<int32_t>(rb % slots);
        row.expert = global % epn;
        row.first = true;
        row.next = -1;
        for (int32_t j = count - 1; j >= 0; --j) {
            if (rows[j].expert == row.expert) {
                rows[j].next = count;
                row.first = false;
                break;
            }
        }
        if (row.peer != rank) SetOwners(row, blocks);
        ++count;
    }
    return count;
}

template <bool Drain>
__aicore__ inline void TransferBatch(const Contribution* rows, int32_t count,
    __gm__ float* bank, __gm__ float* reduce, __ubuf__ uint8_t* wqe,
    int64_t matrix, int64_t offset, int64_t stride, int64_t size, int32_t rank, int32_t core)
{
    // Only split aligned transfers. The final partial slab always has the
    // same ownership on submit and drain, including a short QP0-only tail.
    const int64_t split = size >= 128 * 1024 && matrix % kLineElements == 0 &&
        (reinterpret_cast<uintptr_t>(reduce) | reinterpret_cast<uintptr_t>(bank)) % 512 == 0
        ? (size * 3 / 4 / kLineElements) * kLineElements : size;
    for (int32_t i = 0; i < count; ++i) {
        const auto& row = rows[i];
        if (row.peer == rank) continue;
        if constexpr (Drain) {
            // All slots of this peer have already been submitted.
            if (i > 0 && rows[i - 1].peer == row.peer) continue;
        }
        const int64_t mid = row.owner1 < 0 ? size : split;
        auto* dst = bank + i * stride;
        auto* src = reduce + row.slot * matrix + offset;
        if (row.owner0 == core) {
            if constexpr (Drain) {
                aclshmemx_udma_quiet(row.peer);
            } else {
                aclshmemx_udma_get_nbi(reinterpret_cast<__gm__ uint8_t*>(dst),
                    reinterpret_cast<__gm__ uint8_t*>(src), wqe,
                    static_cast<uint32_t>(mid * sizeof(float)), row.peer, EVENT_ID0);
            }
        }
        if constexpr (!ACLSHMEM_RELAY_SUPPORTED) {
            if (mid != size && row.owner1 == core) {
                if constexpr (Drain) {
                    aclshmemx_udma_qp_quiet(row.peer, 1);
                } else {
                    aclshmemx_udma_qp_get_nbi(reinterpret_cast<__gm__ uint8_t*>(dst + mid),
                        reinterpret_cast<__gm__ uint8_t*>(src + mid), wqe,
                        static_cast<uint32_t>((size - mid) * sizeof(float)), row.peer, 1, EVENT_ID0);
                }
            }
        }
    }
}

// Partition by absolute GM tile, not by slot, so adjacent short rows cannot
// give two writers ownership of the same destination conflict window.
__aicore__ inline int64_t FirstTile(__gm__ float* ptr, int32_t core, int32_t blocks)
{
    const int64_t index = reinterpret_cast<uintptr_t>(ptr) / sizeof(float);
    const int64_t skip = (core + blocks - (index / kUdmaTileElements) % blocks) % blocks;
    return skip * kUdmaTileElements - index % kUdmaTileElements;
}

__aicore__ inline void ReduceBatch(const Contribution* rows, int32_t count,
    __gm__ float* bank, __gm__ float* reduce, __gm__ float* grads,
    __gm__ uint64_t* targets, bool pointer_targets, int64_t matrix, int64_t offset,
    int64_t stride, int64_t size, int32_t rank, int32_t core, int32_t blocks,
    LocalTensor<float> acc, LocalTensor<float> inputs)
{
    for (int32_t head = 0; head < count; ++head) {
        if (!rows[head].first) continue;
        const int32_t expert = rows[head].expert;
        auto* home = pointer_targets ? reinterpret_cast<__gm__ float*>(targets[expert])
                                    : grads + expert * matrix;
        auto* out = home + offset;
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(out);
        for (int64_t t = FirstTile(out, core, blocks); t < size; t += blocks * kUdmaTileElements) {
            const int64_t begin = t < 0 ? 0 : t;
            const int32_t len = static_cast<int32_t>(min(t + kUdmaTileElements, size) - begin);
            DataCopyExtParams copy{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(acc, dst[begin], copy, pad);
            int32_t ordinal = 0;
            for (int32_t j = head; j >= 0; j = rows[j].next) {
                const int32_t parity = ordinal & 1;
                const auto& row = rows[j];
                auto* source = row.peer == rank ? reduce + row.slot * matrix + offset : bank + j * stride;
                GlobalTensor<float> src;
                src.SetGlobalBuffer(source);
                auto in = inputs[parity * kUdmaTileElements];
                if (ordinal >= 2) WaitFlag<HardEvent::V_MTE2>(parity);
                DataCopyPad(in, src[begin], copy, pad);
                SetFlag<HardEvent::MTE2_V>(parity);
                WaitFlag<HardEvent::MTE2_V>(parity);
                Add(acc, acc, in, len);
                PipeBarrier<PIPE_V>();
                const int32_t next = row.next;
                if (next >= 0 && rows[next].next >= 0) SetFlag<HardEvent::V_MTE2>(parity);
                ++ordinal;
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(dst[begin], acc, copy);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

__aicore__ inline void ClearSlots(__gm__ float* reduce, __gm__ const int32_t* plan,
    int64_t matrix, int32_t slots, int32_t rank, int32_t core, int32_t blocks,
    LocalTensor<float> zero)
{
    Duplicate(zero, 0.0f, static_cast<int32_t>(kUdmaTileElements));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (int32_t slot = 0; slot < slots; ++slot) {
        if (plan[static_cast<int64_t>(rank) * slots + slot] < 0) continue;
        auto* row = reduce + slot * matrix;
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(row);
        for (int64_t t = FirstTile(row, core, blocks); t < matrix; t += blocks * kUdmaTileElements) {
            const int64_t begin = t < 0 ? 0 : t;
            const uint32_t bytes = static_cast<uint32_t>((min(t + kUdmaTileElements, matrix) - begin) * sizeof(float));
            DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPad(dst[begin], zero, copy);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void SyncGradBanks()
{
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
    aclshmemi_sync_core<true>();
}
#endif

}  // namespace gradReduce
}  // namespace moonEP

using namespace moonEP::gradReduce;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void MoonEPShmemGradReduceUdmaFused(
    uint64_t ffts_addr,
    GM_ADDR expert_grads_addr,
    GM_ADDR reduce_buffers_addr,
    GM_ADDR workspace_addr,
    GM_ADDR experts_to_copy_addr,
    int32_t epn,
    int32_t hidden,
    int32_t projection,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    bool pointer_targets,
    int64_t bank_elements)
{
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    util_set_ffts_config(ffts_addr);

    const int32_t core_idx = GetBlockIdx();
    const int32_t core_num = GetBlockNum();
    const int64_t matrix = static_cast<int64_t>(hidden) * projection;

    auto* grads = reinterpret_cast<__gm__ float*>(expert_grads_addr);
    auto* target_ptrs = reinterpret_cast<__gm__ uint64_t*>(expert_grads_addr);
    auto* reduce = reinterpret_cast<__gm__ float*>(reduce_buffers_addr);
    auto* plan = reinterpret_cast<__gm__ int32_t*>(experts_to_copy_addr);
    // A contiguous caller-owned workspace can itself be a sliced tensor.
    // Align each bank's payload internally without growing the required size.
    const int64_t padding = ((512 - reinterpret_cast<uintptr_t>(workspace_addr) % 512) % 512) / sizeof(float);
    auto* workspace = reinterpret_cast<__gm__ float*>(workspace_addr) + padding;

    TPipe pipe;
    TBuf<TPosition::VECOUT> wqe_buf, acc_buf;
    TBuf<TPosition::VECIN> input_buf;
    pipe.InitBuffer(acc_buf, kUdmaTileElements * sizeof(float));
    pipe.InitBuffer(input_buf, 2 * kUdmaTileElements * sizeof(float));
    pipe.InitBuffer(wqe_buf, kGradWqeBytes);
    auto acc = acc_buf.Get<float>();
    auto inputs = input_buf.Get<float>();
    auto wqe_local = wqe_buf.Get<uint8_t>();
    auto* wqe_scratch = reinterpret_cast<__ubuf__ uint8_t*>(wqe_local.GetPhyAddr());
    Duplicate(wqe_local, static_cast<uint8_t>(0), kGradWqeBytes);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);

    // All AIVs derive identical batches from this rank's immutable plan.
    // A bank is indexed by contribution, never by global rank * slot.
    Contribution rows[kMaxContributionsPerBatch];
    int64_t cursor = 0;
    const int64_t end = static_cast<int64_t>(ranks) * slots;
    while (cursor < end) {
        const int32_t count = NextBatch(rows, plan, cursor, end, slots, rank, epn, core_num);
        if (count == 0) break;
        const int64_t lines = (bank_elements - padding) / count / kLineElements;
        const int64_t stride = min(kMaxGetElements, lines * kLineElements);
        int32_t ping = 0;
        for (int64_t offset = 0; offset < matrix; offset += stride) {
            const int64_t size = min(stride, matrix - offset);
            auto* bank = workspace + ping * bank_elements;
            TransferBatch<false>(rows, count, bank, reduce, wqe_scratch, matrix, offset,
                stride, size, rank, core_idx);
            // The other bank is complete. Overlap its local FP32 reduction
            // with the current GETs; do not wait on any other owner's CQ.
            if (offset != 0) {
                ReduceBatch(rows, count, workspace + (1 - ping) * bank_elements, reduce,
                    grads, target_ptrs, pointer_targets, matrix, offset - stride,
                    stride, stride, rank, core_idx, core_num, acc, inputs);
            }
            TransferBatch<true>(rows, count, bank, reduce, wqe_scratch, matrix, offset,
                stride, size, rank, core_idx);
            SyncGradBanks();  // Publish current bank and release previous.
            ping = 1 - ping;
        }
        const int64_t last = (matrix - 1) / stride * stride;
        ReduceBatch(rows, count, workspace + (1 - ping) * bank_elements, reduce,
            grads, target_ptrs, pointer_targets, matrix, last, stride, matrix - last,
            rank, core_idx, core_num, acc, inputs);
        // Finish all readers before a new batch changes the bank stride.
        SyncGradBanks();
    }

    // Each owner has drained its GETs. A global quiet would race other queues.
    aclshmemx_mte_quiet();
    // No rank can clear slots before every reader has finished.
    aclshmemx_barrier_all_vec();
    ClearSlots(reduce, plan, matrix, slots, rank, core_idx, core_num, acc);
#endif
}

static int LaunchGradReduceUdma(
    void* stream,
    void* expert_grads,
    void* reduce_buffers,
    void* workspace,
    const int32_t* experts_to_copy,
    int32_t epn,
    int32_t hidden,
    int32_t projection,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    int32_t blocks,
    bool pointer_targets)
{
    if (stream == nullptr || expert_grads == nullptr ||
        reduce_buffers == nullptr || experts_to_copy == nullptr ||
        workspace == nullptr || epn <= 0 || hidden <= 0 ||
        projection <= 0 || ranks <= 0 || slots < 0 || rank < 0 ||
        rank >= ranks || blocks < 1 || blocks > ascend_moonep::kGradReduceMaxAivs) {
        return ACL_ERROR_INVALID_PARAM;
    }

    if (pointer_targets) {
        // Preserve an existing error instead of erasing the first failure.
        const auto status = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
        if (status != ACL_SUCCESS) {
            return status;
        }
    } else {
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    }
    const int32_t shmem_ranks = aclshmem_n_pes();
    if (shmem_ranks <= 0 || ranks != shmem_ranks) {
        return ACL_ERROR_INVALID_PARAM;
    }

    // Keep the public C ABI unchanged; split the capped FP32 workspace evenly.
    const int64_t requested = blocks * ascend_moonep::kGradReduceElementsPerAiv;
    const int64_t capacity = ascend_moonep::kGradReduceMaxElements;
    const int64_t bank_elements = (requested < capacity ? requested : capacity) / 2;
    MoonEPShmemGradReduceUdmaFused<<<blocks, nullptr, stream>>>(
        shmemx_get_ffts_config(),
        reinterpret_cast<uint8_t*>(expert_grads),
        reinterpret_cast<uint8_t*>(reduce_buffers),
        reinterpret_cast<uint8_t*>(workspace),
        reinterpret_cast<uint8_t*>(const_cast<int32_t*>(experts_to_copy)),
        epn, hidden, projection, ranks, slots, rank, pointer_targets, bank_elements);

    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" ASCEND_MOONEP_EXPORT int moonep_shmem_grad_reduce_udma(
    void* stream, void* expert_grads, void* reduce_buffers, void* workspace,
    const int32_t* experts_to_copy, int32_t epn, int32_t hidden,
    int32_t projection, int32_t ranks, int32_t slots, int32_t rank,
    int32_t blocks)
{
    return LaunchGradReduceUdma(stream, expert_grads, reduce_buffers, workspace,
        experts_to_copy, epn, hidden, projection, ranks, slots, rank, blocks, false);
}

extern "C" ASCEND_MOONEP_EXPORT int moonep_shmem_grad_reduce_targets_udma(
    void* stream, void* target_ptrs, void* reduce_buffers, void* workspace,
    const int32_t* experts_to_copy, int32_t epn, int32_t hidden,
    int32_t projection, int32_t ranks, int32_t slots, int32_t rank,
    int32_t blocks)
{
    return LaunchGradReduceUdma(stream, target_ptrs, reduce_buffers, workspace,
        experts_to_copy, epn, hidden, projection, ranks, slots, rank, blocks, true);
}
