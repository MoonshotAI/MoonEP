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

#include <cstdint>

#include "kernel_operator.h"
#include "shmem.h"

#include "ascend_moonep/kernels/launch.h"
#include "opdev/bfloat16.h"

using namespace AscendC;

// The build macro is available in both Bisheng passes, unlike __NPU_ARCH__.
#if defined(ASCEND_MOONEP_UDMA) && ASCEND_MOONEP_UDMA == 1

// SHMEM's queue types exist only in the device pass. The kernel symbol below
// must still be visible to the host pass for generation of the launch stub.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
namespace {

constexpr int64_t kUdmaPrefetchUbScratchOffset = 64;
constexpr int32_t kUdmaUbAlignBytes = 32;
constexpr int64_t kUdmaMaxTransferBytes = 256LL * 1024 * 1024;
constexpr uint32_t kUdmaLocalCopyMaxBytes = 65504;
constexpr uint32_t kUdmaWqeElements = 256;
constexpr int64_t kAlignElements = kUdmaUbAlignBytes / sizeof(bfloat16_t);
constexpr int64_t kWindowElements = 64LL * 1024 * 1024 / sizeof(bfloat16_t);
constexpr uint32_t kMaxOutstanding = 8;
static_assert(kUdmaPrefetchUbScratchOffset + kUdmaWqeElements * sizeof(bfloat16_t) +
              kUdmaLocalCopyMaxBytes + kUdmaUbAlignBytes <= 188 * 1024,
              "Prefetch UB overlaps the SHMEM reserved region");

__aicore__ inline int32_t UdmaAivWorkerIndex()
{
    const int32_t sub_blocks = static_cast<int32_t>(GetSubBlockNum());
    return sub_blocks > 0 ?
        static_cast<int32_t>(GetBlockIdx()) / sub_blocks : 0;
}

__aicore__ inline void UdmaCopyLocalExpertChunk(
    __gm__ bfloat16_t* destination,
    __gm__ bfloat16_t* source,
    uint32_t elements,
    __ubuf__ bfloat16_t* ub)
{
    GlobalTensor<bfloat16_t> local_src;
    GlobalTensor<bfloat16_t> local_dst;
    local_src.SetGlobalBuffer(source, elements);
    local_dst.SetGlobalBuffer(destination, elements);

    LocalTensor<bfloat16_t> local_ub;
    local_ub.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
    local_ub.address_.bufferAddr = reinterpret_cast<uint64_t>(ub);

    for (uint32_t copied = 0; copied < elements;) {
        uint32_t copy_elems = elements - copied;
        const uint32_t max_elems = kUdmaLocalCopyMaxBytes / sizeof(bfloat16_t);
        if (copy_elems > max_elems) {
            copy_elems = max_elems;
        }
        const DataCopyExtParams copy_params{
            1, static_cast<uint32_t>(copy_elems * sizeof(bfloat16_t)), 0, 0, 0};
        const DataCopyPadExtParams<bfloat16_t> pad_params{false, 0, 0, 0};
        DataCopyPad(local_ub, local_src[copied], copy_params, pad_params);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        DataCopyPad(local_dst[copied], local_ub, copy_params);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        copied += copy_elems;
    }
}

__aicore__ inline bool HasIndependentQueues(__gm__ const aclshmemi_udma_wq_ctx_t* table,
    int32_t rank, int32_t ranks, int32_t peer, uint32_t num_qps)
{
    const uint64_t base = static_cast<uint64_t>(peer) * num_qps;
    const uint64_t first = table[base].state_addr;
    const uint64_t second = table[base + 1].state_addr;
    if (first == 0 || second == 0 || first == second) return false;
    for (int32_t other = 0; other < ranks; ++other) {
        if (other == rank || other == peer) continue;
        for (uint32_t q = 0; q < 2; ++q) {
            const uint64_t state = table[static_cast<uint64_t>(other) * num_qps + q].state_addr;
            if (state == first || state == second) return false;
        }
    }
    return true;
}

// A window never crosses a (peer, QP) boundary. Only the producer drains it.
struct GetWindow {
    uint32_t wqes = 0;
    int64_t elements = 0;
};

__aicore__ inline void PrefetchRange(__gm__ bfloat16_t* dst, __gm__ bfloat16_t* src,
    int64_t length, int32_t rank, int32_t peer, uint32_t qp,
    __ubuf__ bfloat16_t* scratch, __ubuf__ bfloat16_t* ub, GetWindow* window)
{
    constexpr int64_t max_elements = kUdmaMaxTransferBytes / sizeof(bfloat16_t);
    const int64_t limit = window ? kWindowElements : max_elements;
    for (int64_t off = 0; off < length;) {
        const int64_t left = length - off;
        const uint32_t count = static_cast<uint32_t>(left < limit ? left : limit);
        if (peer == rank) {
            UdmaCopyLocalExpertChunk(dst + off, src + off, count, ub);
        } else if (!window) {
            // Default API is also valid in relay builds, unlike explicit QP calls.
            aclshmemx_udma_get_nbi(dst + off, src + off, scratch, count, peer, EVENT_ID0);
            aclshmemx_udma_quiet(peer);
        } else {
            if (window->wqes && (window->wqes == kMaxOutstanding || window->elements + count > limit)) {
                aclshmemx_udma_qp_quiet(peer, qp);
                window->wqes = 0;
                window->elements = 0;
            }
            aclshmemx_udma_qp_get_nbi(dst + off, src + off, scratch, count, peer, qp, EVENT_ID0);
            ++window->wqes;
            window->elements += count;
        }
        off += count;
    }
}

__aicore__ inline void PrefetchUdma(GM_ADDR sources, GM_ADDR slots, GM_ADDR requests,
    int64_t experts, int64_t elements, int64_t num_slots)
{
    const int32_t rank = aclshmem_my_pe();
    const int32_t ranks = aclshmem_n_pes();
    const uint32_t groups = static_cast<uint32_t>(GetBlockNum()) / 2;
    const int64_t epn = (experts + ranks - 1) / ranks;
    const uint32_t worker = static_cast<uint32_t>(UdmaAivWorkerIndex());
    const uint32_t group = worker / 2;
    const uint32_t qp = worker % 2;
    // The WORLD sync has already run. An unpaired trailing AIV has no data work.
    if (worker != 0 && (group >= groups || group >= static_cast<uint32_t>(ranks))) {
        return;
    }
    __gm__ const aclshmemi_udma_wq_ctx_t* qp_table = nullptr;
    uint32_t num_qps = 0;
    const bool aligned = elements % kAlignElements == 0 &&
        (reinterpret_cast<uintptr_t>(sources) | reinterpret_cast<uintptr_t>(slots)) % kUdmaUbAlignBytes == 0;
    if (!ACLSHMEM_RELAY_SUPPORTED && ranks > 1 && groups > 0 && aligned) {
        auto* udma = aclshmemi_udma_qp_info_fetch();
        num_qps = udma->qp_num;
        if (num_qps >= 2) {
            qp_table = reinterpret_cast<__gm__ const aclshmemi_udma_wq_ctx_t*>(
                aclshmemi_udma_active_table(udma)->sq_ptr);
        }
    }
    if (!qp_table && worker != 0) {
        return;
    }
    auto* source = reinterpret_cast<__gm__ bfloat16_t*>(sources);
    auto* destination = reinterpret_cast<__gm__ bfloat16_t*>(slots);
    const auto* plan = reinterpret_cast<__gm__ const int32_t*>(requests);
    TPipe pipe;
    TBuf<TPosition::VECOUT> reserve, wqe_buf, copy_buf;
    pipe.InitBuffer(reserve, kUdmaPrefetchUbScratchOffset);
    pipe.InitBuffer(wqe_buf, kUdmaWqeElements * sizeof(bfloat16_t));
    pipe.InitBuffer(copy_buf, kUdmaLocalCopyMaxBytes + kUdmaUbAlignBytes);
    auto wqe = wqe_buf.Get<bfloat16_t>();
    auto copy = copy_buf.Get<bfloat16_t>();
    auto* scratch = reinterpret_cast<__ubuf__ bfloat16_t*>(wqe.GetPhyAddr());
    auto* ub = reinterpret_cast<__ubuf__ bfloat16_t*>(copy.GetPhyAddr());
    Duplicate(wqe, static_cast<bfloat16_t>(0), kUdmaWqeElements);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);

    // Give QP1 a whole number of aligned units, never an unaligned tail.
    const int64_t mid = elements - elements / (4 * kAlignElements) * kAlignElements;
    // A worker owns each (peer, QP); reuse worker pairs in waves for larger EP sizes.
    for (uint32_t p = group; qp_table && p < static_cast<uint32_t>(ranks); p += groups) {
        const int32_t peer = static_cast<int32_t>((static_cast<uint32_t>(rank) + 1 + p) % ranks);
        const bool local = peer == rank;
        if (local && qp != 0) continue;
        const int64_t begin = qp == 0 ? 0 : mid;
        const int64_t end = local || qp != 0 ? elements : mid;
        if (begin == end) continue;
        bool queue_checked = local;
        GetWindow pending{};
        for (int64_t slot = 0; slot < num_slots; ++slot) {
            const int32_t expert = plan[slot];
            if (expert < 0 || expert >= experts || expert / epn != peer) continue;
            if (!queue_checked) {
                // Check both QPs before either worker can write this peer.
                if (!HasIndependentQueues(qp_table, rank, ranks, peer, num_qps)) break;
                queue_checked = true;
            }
            PrefetchRange(destination + slot * elements + begin, source + (expert % epn) * elements + begin,
                          end - begin, rank, peer, qp, scratch, ub, &pending);
        }
        if (pending.wqes) aclshmemx_udma_qp_quiet(peer, qp);
    }
    // Worker zero handles the whole plan when striping is unavailable. Otherwise
    // it owns just the rejected peers, including all aliases of a shared QP.
    if (worker == 0) {
        int32_t last_peer = -1;
        bool independent = false;
        for (int64_t slot = 0; slot < num_slots; ++slot) {
            const int32_t expert = plan[slot];
            if (expert < 0 || expert >= experts) continue;
            const int32_t peer = static_cast<int32_t>(expert / epn);
            if (qp_table) {
                if (peer == rank) continue;
                if (peer != last_peer) {
                    last_peer = peer;
                    independent = HasIndependentQueues(qp_table, rank, ranks, peer, num_qps);
                }
                if (independent) continue;
                if (!qp_table[static_cast<uint64_t>(peer) * num_qps].state_addr) {
                    AscendC::printf("URMA GET queue unavailable: peer=%d qp=0\n", peer);
                    trap();
                    return;
                }
            }
            GetWindow pending{};
            PrefetchRange(destination + slot * elements, source + (expert % epn) * elements,
                          elements, rank, peer, 0, scratch, ub, qp_table ? &pending : nullptr);
            if (pending.wqes) aclshmemx_udma_qp_quiet(peer, 0);
        }
    }
    // A global quiet could poll another owner's CQ. Preserve it only when
    // worker zero was the sole producer, including the relay path.
    if (qp_table) {
        aclshmemx_mte_quiet();
    } else {
        aclshmem_quiet();
    }
}
}  // namespace
#endif

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void prefetch_weight_kernel_udma(
    GM_ADDR sources, GM_ADDR slots, GM_ADDR requests, int64_t experts,
    int64_t hidden, int64_t hidden_prime, int64_t num_slots)
{
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    if ASCEND_IS_AIC { return; }
    aclshmemx_sync_vec_all();
    PrefetchUdma(sources, slots, requests, experts, hidden * hidden_prime, num_slots);
#endif
}
#endif

extern "C" ASCEND_MOONEP_EXPORT void prefetch_weight_kernel_udma_do(
    void* stream,
    uint8_t* remote_expert,
    uint8_t* prefetch_buffers,
    uint8_t* experts_to_copy,
    int64_t num_experts,
    int64_t hidden,
    int64_t hidden_prime,
    int64_t num_slots,
    int64_t block_dim)
{
#if defined(ASCEND_MOONEP_UDMA) && ASCEND_MOONEP_UDMA == 1
    prefetch_weight_kernel_udma<<<block_dim, nullptr, stream>>>(
        remote_expert,
        prefetch_buffers,
        experts_to_copy,
        num_experts,
        hidden,
        hidden_prime,
        num_slots);
#else
    // Retain the original fallback when built without UDMA.
    prefetch_weight_kernel_do(
        stream,
        remote_expert,
        prefetch_buffers,
        experts_to_copy,
        num_experts,
        hidden,
        hidden_prime,
        num_slots,
        block_dim);
#endif
}
