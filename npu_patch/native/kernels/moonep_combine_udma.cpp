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

// Plan-driven rank-deduplicated combine for A5/Ascend950.
// Preserve the rank plan and route encoding; inputs use the existing symmetric
// SHMEM allocations and outputs remain token-major.
//
// Rank combine always uses four same-stream split kernels.
// Prologue and reduce respect the local stream limit. Gather and exit use
// the same rank-wide collective budget, independent of local stream limits.
//   Prologue: reduce duplicate groups in FP32 and round the primary in place.
//   Gather: the first WORLD barrier publishes all rows. Each peer has
//       one reader per rank, which drains its own GETs before moving on.
//       The dual-QP vector path splits actual selected rows in a 3:1
//       ratio and batches GETs into route-major local staging.
//       Optional weights use bulk peer MTE GET followed by local assembly,
//       with the scalar assembler retained for overlapping raw views.
//   Reduce: consume local/same-server and staged primary rows in FP32, then
//       round once at output.
//   Terminal barrier: preserve the lifetime of symmetric rows across ranks.

#include "kernel_operator.h"
#include "ascend_moonep/kernels/rank_urma_schedule.h"
#include "ascend_moonep/kernels/types.h"
#include "shmem.h"

// Weight transport stays on the original per-peer bulk MTE GET path. Only
// local assembly uses SIMT; no peer GM is translated by the VF.
#if defined(USE_SIMT)
#define MOONEP_COMBINE_SIMT_STAGED_ASSEMBLE 1
#else
#define MOONEP_COMBINE_SIMT_STAGED_ASSEMBLE 0
#endif
#if MOONEP_COMBINE_SIMT_STAGED_ASSEMBLE
#include "simt_api/common_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_functions.h"
#endif

using namespace AscendC;

using bf16_t = bfloat16_t;

static constexpr uint32_t kCombineUdmaQpNum =
    ascend_moonep::kMoonEPUdmaCombineQpCount;
static_assert(kCombineUdmaQpNum == 2,
              "MoonEP weighted UDMA GET assignment requires exactly two QPs");
static constexpr uint32_t kCombineUbHiddenRowBytes = 128 * 1024;
static constexpr uint32_t kCombineUbBlockBytes = 32U;
static constexpr uint32_t kCombineConflictBytes = 512U;
static constexpr uint32_t kCombineAccBytesPerElement =
    sizeof(bf16_t) + 2 * sizeof(float);
static constexpr uint32_t kCombineMaxAccTileElements = 4096U;
static constexpr uint32_t kCombineAccTileBytes =
    kCombineMaxAccTileElements * kCombineAccBytesPerElement;
static constexpr uint32_t kCombineMaxDataCopyPadBytes = 65504;
static constexpr uint32_t kCombineWeightStageBytes = 32;
static constexpr uint32_t kCombineWeightStagingBytes = 2 * kCombineWeightStageBytes;
// Each peer owner bounds its outstanding requests independently on each QP.
static constexpr uint32_t kCombineUdmaWqeBatchSize =
    ascend_moonep::udma::kRankUrmaWqeBatchSize;
static constexpr uint32_t kCombineUdmaWqeBytes = 64;
static constexpr uint32_t kCombineUdmaStagingBytes =
    kCombineUdmaWqeBatchSize * kCombineUdmaWqeBytes;
// Match the published Dispatch/PUT vector selection granularity. The selection
// buffers are phase-local and may exceed the hidden-row accumulator, so place
// the persistent weight/WQE staging after the larger scratch requirement.
static constexpr uint32_t kCombineSlotChunkCount = 8192;
static constexpr uint32_t kCombineVectorSlotSelectCountAlign = 64;
static constexpr uint32_t kCombineSlotTensorBytes =
    kCombineSlotChunkCount * sizeof(int32_t);
static constexpr uint32_t kCombineSlotMaskBytes =
    ((kCombineSlotChunkCount / 8U + 31U) / 32U) * 32U;
static constexpr uint32_t kCombineSlotSelectBytes =
    4U * kCombineSlotTensorBytes + kCombineSlotMaskBytes;
static constexpr uint32_t kCombineWeightOutputStageBytes =
    kCombineSlotChunkCount * sizeof(float);
// Prologue / reduce full-row DB (UBMem style): 2 load + 2 store + fp32 acc/tmp.
static constexpr uint32_t kCombinePrologueGroupFields = 3;
static constexpr uint32_t kCombinePrologueEntryWindow = 1024;
static constexpr uint32_t kCombinePrologueMaxSrcs = 16;
static constexpr uint32_t kCombinePrologueDbBytesPerElement =
    4U * sizeof(bf16_t) + 2U * sizeof(float);
static constexpr uint32_t kCombineProloguePlanBytes =
    kCombinePrologueEntryWindow * kCombinePrologueGroupFields *
    sizeof(int32_t);
static constexpr uint32_t kCombineProloguePlanOffset = kCombineUbHiddenRowBytes;
static constexpr uint32_t kCombinePrologueScratchBytes =
    kCombineProloguePlanOffset + kCombineProloguePlanBytes;
static constexpr uint32_t kCombinePhaseScratchBytes =
    kCombineSlotSelectBytes > kCombinePrologueScratchBytes ? kCombineSlotSelectBytes : kCombinePrologueScratchBytes;
static constexpr uint32_t kCombineWeightStagingOffset =
    kCombinePhaseScratchBytes;
static constexpr uint32_t kCombineUdmaStagingOffset =
    kCombineWeightStagingOffset + kCombineWeightStagingBytes;
static constexpr uint32_t kCombineUbBytes = kCombineUdmaStagingOffset + kCombineUdmaStagingBytes;
// Match the pinned SHMEM collective UB boundary used by the prefetch kernels.
static_assert(kCombineUbBytes <= 188U * 1024U,
              "Rank URMA combine scratch must stay below SHMEM's reserved UB");
// Gather's vector selectors leave this hole in phase-local scratch. Prologue
// and reduce reuse the same scratch in different phases; QP0 keeps its bank.
static constexpr uint32_t kCombineQp1UdmaStagingOffset = kCombineSlotSelectBytes;
static_assert(kCombineQp1UdmaStagingOffset % kCombineUdmaWqeBytes == 0U &&
                  kCombineUdmaStagingOffset % kCombineUdmaWqeBytes == 0U,
              "Both UDMA banks must start on a WQE boundary");
static_assert(kCombineQp1UdmaStagingOffset + kCombineUdmaStagingBytes <= kCombinePhaseScratchBytes,
              "QP1 WQE bank must fit the gather scratch hole and not overlap QP0");
static_assert(kCombineAccTileBytes <= kCombineUbHiddenRowBytes,
              "MoonEP accumulation tile must fit the hidden UB region");
static_assert(2U * kCombineWeightOutputStageBytes + kCombineSlotTensorBytes <=
                  kCombinePhaseScratchBytes,
              "MoonEP direct weight gather buffers must fit phase scratch");
static_assert(kCombineUdmaStagingBytes >= ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE,
              "MoonEP aggregate WQE staging must satisfy SHMEM's minimum size");

__forceinline__ __aicore__ void CombineSplitRange(
    uint32_t total,
    uint32_t parts,
    uint32_t part_idx,
    uint32_t& start,
    uint32_t& end) {
    if (total == 0 || parts == 0 || part_idx >= parts) {
        start = 0;
        end = 0;
        return;
    }
    uint32_t base = total / parts;
    uint32_t rem = total - base * parts;
    start = part_idx * base + ((part_idx < rem) ? part_idx : rem);
    end = start + base + ((part_idx < rem) ? 1U : 0U);
}

// Keep whole rows. Only split at a row start that is physically aligned to
// the GM conflict window. The first/last pack may be partial. If the address
// and stride have no common boundary, there is exactly one writing owner.
__forceinline__ __aicore__ void CombineSplitRowPacks(
    uintptr_t addr, uint32_t row_bytes, uint32_t rows,
    uint32_t workers, uint32_t worker, uint32_t& start, uint32_t& end) {
    const uint32_t mask = kCombineConflictBytes - 1U;
    const uint32_t stride = row_bytes & mask;
    const uint32_t divisor = stride == 0U ? kCombineConflictBytes : stride & (0U - stride);
    const uint32_t period = kCombineConflictBytes / divisor;
    const uint32_t leading = static_cast<uint32_t>(addr & mask);
    uint32_t first = period;
    if (leading != 0U) {
        if ((leading & (divisor - 1U)) != 0U) {
            start = 0;
            end = worker == 0U ? rows : 0U;
            return;
        }
        first = 1U;
        while (((leading + first * stride) & mask) != 0U) ++first;
    }
    const uint32_t packs = rows == 0U ? 0U : rows <= first ? 1U :
        2U + (rows - first - 1U) / period;
    uint32_t begin_pack = 0;
    uint32_t end_pack = 0;
    CombineSplitRange(packs, workers, worker, begin_pack, end_pack);
    const uint64_t lo = begin_pack == 0U ? 0U : first + static_cast<uint64_t>(begin_pack - 1U) * period;
    const uint64_t hi = end_pack == 0U ? 0U : first + static_cast<uint64_t>(end_pack - 1U) * period;
    start = lo < rows ? static_cast<uint32_t>(lo) : rows;
    end = hi < rows ? static_cast<uint32_t>(hi) : rows;
}

template <typename T>
__forceinline__ __aicore__ LocalTensor<T> CombineMakeUbTensor(
    LocalTensor<uint8_t> ub_base,
    uint32_t byte_offset,
    uint32_t elements) {
    LocalTensor<T> tensor = ub_base[byte_offset].template ReinterpretCast<T>();
    tensor.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
    tensor.address_.dataLen = elements * sizeof(T);
    return tensor;
}

__forceinline__ __aicore__ uint32_t CombineHiddenUbRowBytes(uint32_t H) {
    // DataCopyPad rounds its UB footprint to a block. H%8 need not occupy
    // whole UB blocks for BF16.
    return (H * sizeof(bf16_t) + kCombineUbBlockBytes - 1U) &
        ~(kCombineUbBlockBytes - 1U);
}

template <typename T>
__forceinline__ __aicore__ __ubuf__ T* CombineUbPtr(LocalTensor<T> ub) {
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(ub.address_.bufferAddr));
}

template <typename T>
__forceinline__ __aicore__ void CombineCopyGmToUb(
    LocalTensor<T> ub,
    const __gm__ T* gm,
    uint32_t elements) {
    uint32_t total_bytes = elements * sizeof(T);
    if (total_bytes != 0 &&
        total_bytes <= kCombineMaxDataCopyPadBytes &&
        total_bytes % kCombineUbBlockBytes == 0U &&
        reinterpret_cast<uintptr_t>(gm) % kCombineUbBlockBytes == 0U) {
        GlobalTensor<T> srcGM;
        srcGM.SetGlobalBuffer(const_cast<__gm__ T*>(gm), elements);
        DataCopy(ub, srcGM, elements);
        return;
    }

    uint32_t copied = 0;
    while (copied < elements) {
        uint32_t chunk_elements = elements - copied;
        uint32_t max_chunk_elements = kCombineMaxDataCopyPadBytes / sizeof(T);
        if (chunk_elements > max_chunk_elements) {
            chunk_elements = max_chunk_elements;
        }
        uint32_t chunk_bytes = chunk_elements * sizeof(T);
        GlobalTensor<T> srcGM;
        srcGM.SetGlobalBuffer(const_cast<__gm__ T*>(gm) + copied, chunk_elements);
        DataCopyParams cp {1, static_cast<uint16_t>(chunk_bytes), 0, 0};
        DataCopyPad(ub[copied], srcGM, cp, DataCopyPadParams{});
        copied += chunk_elements;
    }
}

__forceinline__ __aicore__ void CombineLocalAivBarrier() {
    // SHMEM's internal core barrier selects hardware SyncAll for MIX builds
    // and its soft AIV barrier otherwise.  Unlike barrier_all_vec this never
    // waits for a peer rank.
    aclshmemi_sync_core<true>();
}

__forceinline__ __aicore__ void CombineCopyGmToUbForScalar(
    LocalTensor<int32_t> ub,
    const __gm__ int32_t* gm,
    uint32_t elements) {
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    uint32_t copied = 0;
    while (copied < elements) {
        uint32_t chunk_elements = elements - copied;
        uint32_t max_chunk_elements =
            kCombineMaxDataCopyPadBytes / sizeof(int32_t);
        if (chunk_elements > max_chunk_elements) {
            chunk_elements = max_chunk_elements;
        }
        uint32_t chunk_bytes = chunk_elements * sizeof(int32_t);
        GlobalTensor<int32_t> srcGM;
        srcGM.SetGlobalBuffer(
            const_cast<__gm__ int32_t*>(gm) + copied,
            chunk_elements);
        DataCopyParams cp {1, static_cast<uint16_t>(chunk_bytes), 0, 0};
        DataCopyPad(ub[copied], srcGM, cp, DataCopyPadParams{});
        copied += chunk_elements;
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

// Like CombineCopyGmToUbForScalar, but MTE2_S waits on `event_id` so a
// preceding large MTE2 (e.g. hidden row on ID0) can keep MTE2_V ownership.
__forceinline__ __aicore__ void CombineCopyGmToUbForScalarOnEvent(
    LocalTensor<int32_t> ub,
    const __gm__ int32_t* gm,
    uint32_t elements,
    TEventID event_id) {
    uint32_t copied = 0;
    while (copied < elements) {
        uint32_t chunk_elements = elements - copied;
        uint32_t max_chunk_elements =
            kCombineMaxDataCopyPadBytes / sizeof(int32_t);
        if (chunk_elements > max_chunk_elements) {
            chunk_elements = max_chunk_elements;
        }
        uint32_t chunk_bytes = chunk_elements * sizeof(int32_t);
        GlobalTensor<int32_t> srcGM;
        srcGM.SetGlobalBuffer(
            const_cast<__gm__ int32_t*>(gm) + copied,
            chunk_elements);
        DataCopyParams cp {1, static_cast<uint16_t>(chunk_bytes), 0, 0};
        DataCopyPad(ub[copied], srcGM, cp, DataCopyPadParams{});
        copied += chunk_elements;
    }
    SetFlag<HardEvent::MTE2_S>(event_id);
    WaitFlag<HardEvent::MTE2_S>(event_id);
}

template <typename T>
__forceinline__ __aicore__ void CombineIssueUbToGm(
    __gm__ T* gm,
    LocalTensor<T> ub,
    uint32_t elements) {
    uint32_t total_bytes = elements * sizeof(T);
    if (total_bytes != 0 &&
        total_bytes <= kCombineMaxDataCopyPadBytes &&
        total_bytes % kCombineUbBlockBytes == 0U &&
        reinterpret_cast<uintptr_t>(gm) % kCombineUbBlockBytes == 0U) {
        GlobalTensor<T> dstGM;
        dstGM.SetGlobalBuffer(gm, elements);
        DataCopy(dstGM, ub, elements);
        return;
    }

    uint32_t copied = 0;
    while (copied < elements) {
        uint32_t chunk_elements = elements - copied;
        uint32_t max_chunk_elements = kCombineMaxDataCopyPadBytes / sizeof(T);
        if (chunk_elements > max_chunk_elements) {
            chunk_elements = max_chunk_elements;
        }
        uint32_t chunk_bytes = chunk_elements * sizeof(T);
        GlobalTensor<T> dstGM;
        dstGM.SetGlobalBuffer(gm + copied, chunk_elements);
        DataCopyParams cp {1, static_cast<uint16_t>(chunk_bytes), 0, 0};
        DataCopyPad(dstGM, ub[copied], cp);
        copied += chunk_elements;
    }
}

__forceinline__ __aicore__ void CombineAccumulateBf16Row(
    LocalTensor<float> acc,
    LocalTensor<float> tmp,
    LocalTensor<bf16_t> row,
    uint32_t elements,
    bool first) {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    if (first) {
        Cast(acc, row, RoundMode::CAST_NONE, static_cast<int32_t>(elements));
    } else {
        PipeBarrier<PIPE_V>(); // The preceding Add may still consume tmp.
        Cast(tmp, row, RoundMode::CAST_NONE, static_cast<int32_t>(elements));
        PipeBarrier<PIPE_V>();
        Add(acc, acc, tmp, static_cast<int32_t>(elements));
    }

    // The next CombineCopyGmToUb reuses row through MTE2. Do not let MTE2
    // overwrite it until Vector has finished consuming the current contents.
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

__forceinline__ __aicore__ void CombineStoreAccAsBf16(
    __gm__ bf16_t* dst,
    LocalTensor<float> acc,
    LocalTensor<bf16_t> out_row,
    uint32_t elements) {
    PipeBarrier<PIPE_V>();
    Cast(out_row, acc, RoundMode::CAST_RINT, static_cast<int32_t>(elements));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CombineIssueUbToGm(dst, out_row, elements);
    // The next tile may immediately use this UB bank from either MTE2 or
    // Vector (including an all-empty token, which has no load at all).
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
}

__forceinline__ __aicore__ uint32_t CombineAccTileElements(uint32_t H) {
    return H < kCombineMaxAccTileElements ? H : kCombineMaxAccTileElements;
}

struct CombineBf16AccTile {
    LocalTensor<bf16_t> row;
    LocalTensor<float> acc;
    LocalTensor<float> tmp;
};

__forceinline__ __aicore__ CombineBf16AccTile CombineMakeBf16AccTile(
    LocalTensor<uint8_t> ub_base, uint32_t elements) {
    const uint32_t row_bytes = CombineHiddenUbRowBytes(elements);
    return {CombineMakeUbTensor<bf16_t>(ub_base, 0U, elements),
            CombineMakeUbTensor<float>(ub_base, row_bytes, elements),
            CombineMakeUbTensor<float>(ub_base, row_bytes + elements * sizeof(float), elements)};
}

// ============================================================
// Phase 1: Prologue — reduce duplicates into primary (inverse of epilogue)
// ============================================================
// UBMem-style full-row load ping-pong (ID0/ID1) + dual store credits (ID2/ID3).
// GET plans stay 3-field (primary, dup_start, dup_n). Contiguous AIV SplitRange
// replaces the old strided gid walk so windowed group meta loads stay coherent.
// Drain store credits before the cross-rank barrier / gather.

template <typename HiddenT>
__forceinline__ __aicore__ void PlanPrologueIssueHiddenLoad(
    LocalTensor<HiddenT> row,
    __gm__ HiddenT* local_hidden,
    uint32_t loff,
    uint32_t H,
    TEventID event_id) {
    CombineCopyGmToUb(
        row, local_hidden + static_cast<uint64_t>(loff) * H, H);
    SetFlag<HardEvent::MTE2_V>(event_id);
}

template <typename HiddenT>
__aicore__ void PlanPrologueReduceGroup(
    LocalTensor<uint8_t> ub_base,
    LocalTensor<int32_t> metaLocal,
    LocalTensor<int32_t> dupCacheLocal,
    uint32_t cache_begin,
    uint32_t cache_count,
    __gm__ HiddenT* local_hidden,
    const __gm__ int32_t* dup_loffs,
    int32_t primary_loff,
    int32_t dup_start,
    int32_t dup_n,
    uint32_t H,
    uint32_t NvS,
    uint32_t kMetaStageElements,
    uint32_t& store_stage) {
    if (H == 0U ||
        H * kCombinePrologueDbBytesPerElement > kCombineUbHiddenRowBytes) {
        return;
    }

    const uint32_t row_bytes = CombineHiddenUbRowBytes(H);
    LocalTensor<HiddenT> row0 =
        CombineMakeUbTensor<HiddenT>(ub_base, 0, H);
    LocalTensor<HiddenT> row1 =
        CombineMakeUbTensor<HiddenT>(ub_base, row_bytes, H);
    LocalTensor<HiddenT> store0 =
        CombineMakeUbTensor<HiddenT>(ub_base, 2U * row_bytes, H);
    LocalTensor<HiddenT> store1 =
        CombineMakeUbTensor<HiddenT>(ub_base, 3U * row_bytes, H);
    LocalTensor<float> acc =
        CombineMakeUbTensor<float>(ub_base, 4U * row_bytes, H);
    LocalTensor<float> tmp = CombineMakeUbTensor<float>(
        ub_base, 4U * row_bytes + H * sizeof(float), H);

    uint32_t src_loff[kCombinePrologueMaxSrcs];
    uint32_t n_src = 0;
    src_loff[n_src++] = static_cast<uint32_t>(primary_loff);

    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    PlanPrologueIssueHiddenLoad<HiddenT>(
        row0, local_hidden, src_loff[0], H, EVENT_ID0);

    // Normal planning emits consecutive duplicate spans. Reuse the window
    // cache instead of a small GM transaction for each group; fall back for
    // a span outside the cache (including nonstandard manually supplied plans).
    const uint32_t dup_begin = static_cast<uint32_t>(dup_start);
    const bool cached = dup_begin >= cache_begin &&
        dup_begin - cache_begin <= cache_count &&
        static_cast<uint32_t>(dup_n) <= cache_count - (dup_begin - cache_begin);
    for (int32_t j = 0; j < dup_n && n_src < kCombinePrologueMaxSrcs;) {
        uint32_t loff_count = static_cast<uint32_t>(dup_n - j);
        if (loff_count > kMetaStageElements) {
            loff_count = kMetaStageElements;
        }
        if (n_src + loff_count > kCombinePrologueMaxSrcs) {
            loff_count = kCombinePrologueMaxSrcs - n_src;
        }
        if (!cached) {
            CombineCopyGmToUbForScalarOnEvent(
                metaLocal, dup_loffs + dup_start + j, loff_count, EVENT_ID1);
        }
        for (uint32_t loff_i = 0; loff_i < loff_count; ++loff_i) {
            int32_t dst_i = cached ? dupCacheLocal.GetValue(
                dup_begin - cache_begin + j + loff_i) : metaLocal.GetValue(loff_i);
            if (dst_i < 0) {
                continue;
            }
            uint32_t dst_loff = static_cast<uint32_t>(dst_i);
            if (dst_loff >= NvS) {
                continue;
            }
            src_loff[n_src++] = dst_loff;
            if (n_src >= kCombinePrologueMaxSrcs) {
                break;
            }
        }
        j += static_cast<int32_t>(loff_count);
    }

    SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);

    bool ping_pending = false;
    bool pong_pending = false;
    int32_t cur = 0;
    for (uint32_t i = 0; i < n_src; ++i) {
        TEventID cur_ev = cur == 0 ? EVENT_ID0 : EVENT_ID1;
        LocalTensor<HiddenT> cur_row = cur == 0 ? row0 : row1;
        WaitFlag<HardEvent::MTE2_V>(cur_ev);

        uint32_t next_i = i + 1U;
        if (next_i < n_src) {
            int32_t next_buf = 1 - cur;
            TEventID next_ev = next_buf == 0 ? EVENT_ID0 : EVENT_ID1;
            LocalTensor<HiddenT> next_row = next_buf == 0 ? row0 : row1;
            if (next_buf == 0 && ping_pending) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                ping_pending = false;
            } else if (next_buf == 1 && pong_pending) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                pong_pending = false;
            }
            PlanPrologueIssueHiddenLoad<HiddenT>(
                next_row, local_hidden, src_loff[next_i], H, next_ev);
        }

        if (i == 0U) {
            Cast(acc, cur_row, RoundMode::CAST_NONE, static_cast<int32_t>(H));
        } else {
            Cast(tmp, cur_row, RoundMode::CAST_NONE, static_cast<int32_t>(H));
            PipeBarrier<PIPE_V>();
            Add(acc, acc, tmp, static_cast<int32_t>(H));
        }
        SetFlag<HardEvent::V_MTE2>(cur_ev);
        if (cur == 0) {
            ping_pending = true;
        } else {
            pong_pending = true;
        }
        cur = 1 - cur;
    }

    if (ping_pending) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    if (pong_pending) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }

    TEventID store_ev = store_stage == 0U ? EVENT_ID2 : EVENT_ID3;
    LocalTensor<HiddenT> store_row = store_stage == 0U ? store0 : store1;
    WaitFlag<HardEvent::MTE3_V>(store_ev);
    Cast(store_row, acc, RoundMode::CAST_RINT, static_cast<int32_t>(H));
    SetFlag<HardEvent::V_MTE3>(store_ev);
    WaitFlag<HardEvent::V_MTE3>(store_ev);
    CombineIssueUbToGm(
        local_hidden + static_cast<uint64_t>(primary_loff) * H,
        store_row,
        H);
    SetFlag<HardEvent::MTE3_V>(store_ev);
    store_stage ^= 1U;
}

// The aligned DB above deliberately bounds its lookahead. For other groups,
// stream every duplicate in original order for each hidden tile, retaining
// the same FP32 accumulator until the single, required BF16 intermediate RNE.
__aicore__ void PlanPrologueReduceGroupTiled(
    LocalTensor<uint8_t> ub_base, LocalTensor<int32_t> metaLocal,
    LocalTensor<int32_t> dupCacheLocal, uint32_t cache_begin, uint32_t cache_count,
    __gm__ bf16_t* local_hidden, const __gm__ int32_t* dup_loffs,
    uint32_t primary, uint32_t dup_start, uint32_t dup_n, uint32_t H, uint32_t NvS,
    uint32_t meta_capacity) {
    const uint32_t tile_cap = CombineAccTileElements(H);
    const auto tile = CombineMakeBf16AccTile(ub_base, tile_cap);
    const bool cached = dup_start >= cache_begin && dup_start - cache_begin < cache_count &&
        dup_n <= cache_count - (dup_start - cache_begin);
    __gm__ bf16_t* primary_row = local_hidden + static_cast<uint64_t>(primary) * H;
    for (uint32_t h = 0U; h < H; h += tile_cap) {
        const uint32_t elems = H - h < tile_cap ? H - h : tile_cap;
        CombineCopyGmToUb(tile.row, primary_row + h, elems);
        CombineAccumulateBf16Row(tile.acc, tile.tmp, tile.row, elems, true);
        for (uint32_t j = 0U; j < dup_n;) {
            const uint32_t count = dup_n - j < meta_capacity ? dup_n - j : meta_capacity;
            if (!cached) {
                CombineCopyGmToUbForScalar(metaLocal, dup_loffs + dup_start + j, count);
            }
            for (uint32_t i = 0U; i < count; ++i) {
                const int32_t d = cached ? dupCacheLocal.GetValue(dup_start - cache_begin + j + i)
                                         : metaLocal.GetValue(i);
                if (d < 0 || static_cast<uint32_t>(d) >= NvS) continue;
                CombineCopyGmToUb(tile.row, local_hidden + static_cast<uint64_t>(d) * H + h, elems);
                CombineAccumulateBf16Row(tile.acc, tile.tmp, tile.row, elems, false);
            }
            j += count;
        }
        CombineStoreAccAsBf16(primary_row + h, tile.acc, tile.row, elems);
    }
}

static constexpr uint32_t kCombinePrologueMaxPairBatch = 8U;
static constexpr uint32_t kCombineProloguePairBytesPerElement =
    2U * sizeof(bf16_t) + 2U * sizeof(float);

struct CombineProloguePairBatch {
    uint32_t primary[kCombinePrologueMaxPairBatch];
    uint32_t dup[kCombinePrologueMaxPairBatch];
    uint32_t count;
};

// Look ahead only within the current staged metadata window. A batch is safe
// to preload only if no row can observe an earlier group's in-place write.
// Production planning groups are disjoint. For manually supplied overlaps,
// keep the dependent groups out of the same batch rather than preloading them.
__aicore__ inline void CollectProloguePairs(
    LocalTensor<int32_t> group_meta,
    LocalTensor<int32_t> dup_cache,
    uint32_t cache_begin,
    uint32_t cache_count,
    uint32_t first,
    uint32_t end,
    uint32_t batch_limit,
    uint32_t NvS,
    CombineProloguePairBatch& batch) {
    batch.count = 0;
    while (first < end && batch.count < batch_limit) {
        const uint32_t base = first * kCombinePrologueGroupFields;
        if (group_meta.GetValue(base + 2U) != 1) {
            break;
        }
        const int32_t p = group_meta.GetValue(base);
        const int32_t start = group_meta.GetValue(base + 1U);
        if (p < 0 || static_cast<uint32_t>(p) >= NvS || start < 0 ||
            static_cast<uint32_t>(start) < cache_begin ||
            static_cast<uint32_t>(start) - cache_begin >= cache_count) {
            break;
        }
        const int32_t d = dup_cache.GetValue(static_cast<uint32_t>(start) - cache_begin);
        if (d < 0 || static_cast<uint32_t>(d) >= NvS || d == p) {
            break;
        }
        const uint32_t primary = static_cast<uint32_t>(p);
        const uint32_t dup = static_cast<uint32_t>(d);
        bool overlaps = false;
        for (uint32_t i = 0; i < batch.count; ++i) {
            if (batch.primary[i] == primary || batch.primary[i] == dup ||
                batch.dup[i] == primary || batch.dup[i] == dup) {
                overlaps = true;
                break;
            }
        }
        if (overlaps) {
            break;
        }
        batch.primary[batch.count] = primary;
        batch.dup[batch.count] = dup;
        ++batch.count;
        ++first;
    }
}

template <typename HiddenT>
__aicore__ void PlanPrologueReducePairs(
    LocalTensor<uint8_t> ub_base,
    __gm__ HiddenT* local_hidden,
    const CombineProloguePairBatch& batch,
    uint32_t H) {
    static_assert(sizeof(HiddenT) == sizeof(bf16_t), "pair UB layout assumes BF16 rows");
    const uint32_t elems = batch.count * H;
    const uint32_t row_region = elems * sizeof(HiddenT);
    LocalTensor<HiddenT> primary = CombineMakeUbTensor<HiddenT>(ub_base, 0, elems);
    LocalTensor<HiddenT> dup = CombineMakeUbTensor<HiddenT>(ub_base, row_region, elems);
    LocalTensor<float> acc = CombineMakeUbTensor<float>(ub_base, 2U * row_region, elems);
    LocalTensor<float> tmp = CombineMakeUbTensor<float>(
        ub_base, 2U * row_region + elems * sizeof(float), elems);

    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    for (uint32_t i = 0; i < batch.count; ++i) {
        const uint32_t off = i * H;
        CombineCopyGmToUb(primary[off],
            local_hidden + static_cast<uint64_t>(batch.primary[i]) * H, H);
        CombineCopyGmToUb(dup[off],
            local_hidden + static_cast<uint64_t>(batch.dup[i]) * H, H);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(acc, primary, RoundMode::CAST_NONE, static_cast<int32_t>(elems));
    Cast(tmp, dup, RoundMode::CAST_NONE, static_cast<int32_t>(elems));
    PipeBarrier<PIPE_V>();
    Add(acc, acc, tmp, static_cast<int32_t>(elems));
    // The primary input vector is dead; reuse it for the single RNE output.
    PipeBarrier<PIPE_V>();
    Cast(primary, acc, RoundMode::CAST_RINT, static_cast<int32_t>(elems));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (uint32_t i = 0; i < batch.count; ++i) {
        CombineIssueUbToGm(local_hidden + static_cast<uint64_t>(batch.primary[i]) * H,
                           primary[i * H], H);
    }
    // Both successors (another batch and scalar fallback) load first. Ordering
    // MTE3->MTE2 preserves aliased UB and dependent GM reads at the boundary;
    // the successor's own MTE2->V makes that completion transitive to vector.
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

__forceinline__ __aicore__ void DrainScalarPrologueForBatch(uint32_t& store_stage, bool& store_db_live) {
    if (store_db_live) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
        // The scalar credits protect the vector writer; the next batch also
        // aliases scalar store rows via MTE2 and needs its own cross-pipe edge.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        store_db_live = false;
        store_stage = 0U;
    }
}

__aicore__ void PlanProloguePhase(
    LocalTensor<uint8_t> ub_base,
    __gm__ bf16_t* local_hidden,
    const __gm__ int32_t* dup_groups,
    const __gm__ int32_t* dup_loffs,
    const __gm__ int32_t* dup_counts,
    uint32_t H,
    uint32_t NvS,
    uint32_t core_idx,
    uint32_t core_num) {

    constexpr uint32_t kMetaStageElements =
        kCombineWeightStagingBytes / sizeof(int32_t);
    LocalTensor<int32_t> metaLocal = CombineMakeUbTensor<int32_t>(
        ub_base, kCombinePhaseScratchBytes, kMetaStageElements);
    CombineCopyGmToUbForScalar(metaLocal, dup_counts, 2);

    int32_t n_groups_i = metaLocal.GetValue(0);
    int32_t n_dup_loffs_i = metaLocal.GetValue(1);
    if (n_groups_i <= 0) {
        return;
    }
    uint32_t n_groups = static_cast<uint32_t>(n_groups_i);
    uint32_t n_dup_loffs = static_cast<uint32_t>(n_dup_loffs_i);
    if (n_groups > NvS) {
        n_groups = NvS;
    }
    if (n_dup_loffs > NvS) {
        n_dup_loffs = NvS;
    }

    uint32_t group_beg = 0;
    uint32_t group_end = n_groups;
    uint32_t primary_beg = 0;
    uint32_t primary_end = NvS;
    const uintptr_t hidden_addr = reinterpret_cast<uintptr_t>(local_hidden);
    const bool aligned_rows = ((H * sizeof(bf16_t)) | hidden_addr) % kCombineConflictBytes == 0U;
    if (aligned_rows) {
        CombineSplitRange(n_groups, core_num, core_idx, group_beg, group_end);
    } else {
        // Groups are ordered by token/route, not primary loff. Each worker
        // filters the plan by its own pack of symmetric hidden rows.
        CombineSplitRowPacks(hidden_addr, H * sizeof(bf16_t), NvS,
                             core_num, core_idx, primary_beg, primary_end);
    }
    if (group_beg >= group_end || primary_beg >= primary_end) {
        return;
    }

    LocalTensor<int32_t> planChunkLocal = CombineMakeUbTensor<int32_t>(
        ub_base, kCombineProloguePlanOffset,
        kCombinePrologueEntryWindow * kCombinePrologueGroupFields);

    // Preserve the scalar DB floor, then move this window's duplicate cache
    // above the batch footprint only if the complete window still fits.
    const uint32_t tile_cap = CombineAccTileElements(H);
    const uint32_t scalar_bytes = aligned_rows ? 4U * CombineHiddenUbRowBytes(H) + 2U * H * sizeof(float)
        : CombineHiddenUbRowBytes(tile_cap) + 2U * tile_cap * sizeof(float);
    const uint32_t full_cache_capacity = scalar_bytes < kCombineProloguePlanOffset
        ? (kCombineProloguePlanOffset - scalar_bytes) / sizeof(int32_t) : 0U;
    const uint32_t pair_bytes = aligned_rows
        ? H * kCombineProloguePairBytesPerElement : 0U;

    uint32_t store_stage = 0;
    bool store_db_live = false;

    for (uint32_t window_start = group_beg;
         window_start < group_end;
         window_start += kCombinePrologueEntryWindow) {
        uint32_t window_count = group_end - window_start;
        if (window_count > kCombinePrologueEntryWindow) {
            window_count = kCombinePrologueEntryWindow;
        }
        const uint32_t flat_count =
            window_count * kCombinePrologueGroupFields;
        CombineCopyGmToUb(
            planChunkLocal,
            dup_groups +
                static_cast<uint64_t>(window_start) * kCombinePrologueGroupFields,
            flat_count);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);

        // Read the contiguous range covered by the window once. Only use a
        // cached entry after checking that the entire group span is resident.
        uint32_t cache_begin = 0;
        uint32_t cache_count = 0;
        const int32_t first_start = planChunkLocal.GetValue(1U);
        const uint32_t last_base = (window_count - 1U) * kCombinePrologueGroupFields;
        const int32_t last_start = planChunkLocal.GetValue(last_base + 1U);
        const int32_t last_n = planChunkLocal.GetValue(last_base + 2U);
        if (full_cache_capacity && first_start >= 0 && last_start >= first_start &&
            last_n > 0 && static_cast<uint32_t>(last_start) < n_dup_loffs) {
            cache_begin = static_cast<uint32_t>(first_start);
            const uint32_t end = static_cast<uint32_t>(last_start) +
                (static_cast<uint32_t>(last_n) < n_dup_loffs - static_cast<uint32_t>(last_start)
                    ? static_cast<uint32_t>(last_n) : n_dup_loffs - static_cast<uint32_t>(last_start));
            if (end >= cache_begin && end - cache_begin <= full_cache_capacity) {
                cache_count = end - cache_begin;
            }
        }
        uint32_t cache_offset = scalar_bytes;
        uint32_t pair_limit = 0;
        if (cache_count != 0U && pair_bytes != 0U && window_count >= 2U) {
            const uint32_t cache_bytes = (cache_count * sizeof(int32_t) + 31U) & ~31U;
            const uint32_t pair_capacity = (kCombineProloguePlanOffset - cache_bytes) / pair_bytes;
            pair_limit = pair_capacity < kCombinePrologueMaxPairBatch
                ? pair_capacity : kCombinePrologueMaxPairBatch;
            if (pair_limit > window_count) {
                pair_limit = window_count;
            }
            const uint32_t batch_bytes = pair_limit * pair_bytes;
            if (pair_limit >= 2U && batch_bytes > cache_offset) {
                cache_offset = batch_bytes; // H%16 makes this 32B-aligned.
            }
        }
        LocalTensor<int32_t> dupCacheLocal = CombineMakeUbTensor<int32_t>(
            ub_base, cache_count ? cache_offset : kCombinePhaseScratchBytes,
            cache_count ? (kCombineProloguePlanOffset - cache_offset) / sizeof(int32_t) : 8U);
        if (cache_count) {
            CombineCopyGmToUbForScalarOnEvent(dupCacheLocal,
                dup_loffs + cache_begin, cache_count, EVENT_ID1);
        }
        for (uint32_t li = 0; li < window_count; ++li) {
            const uint32_t base = li * kCombinePrologueGroupFields;
            int32_t primary_loff = planChunkLocal.GetValue(base);
            int32_t dup_start = planChunkLocal.GetValue(base + 1);
            int32_t dup_n = planChunkLocal.GetValue(base + 2);
            bool group_ok =
                primary_loff >= 0 &&
                static_cast<uint32_t>(primary_loff) >= primary_beg &&
                static_cast<uint32_t>(primary_loff) < primary_end &&
                dup_start >= 0 &&
                dup_n > 0;
            if (group_ok) {
                if (dup_start > static_cast<int32_t>(n_dup_loffs)) {
                    group_ok = false;
                } else {
                    int32_t available_dups =
                        static_cast<int32_t>(n_dup_loffs) - dup_start;
                    if (dup_n > available_dups) {
                        dup_n = available_dups;
                    }
                    if (dup_n <= 0) {
                        group_ok = false;
                    }
                }
            }

            if (group_ok) {
                if (!aligned_rows || static_cast<uint32_t>(dup_n) >= kCombinePrologueMaxSrcs) {
                    DrainScalarPrologueForBatch(store_stage, store_db_live);
                    PlanPrologueReduceGroupTiled(ub_base, metaLocal, dupCacheLocal,
                        cache_begin, cache_count, local_hidden, dup_loffs,
                        static_cast<uint32_t>(primary_loff), static_cast<uint32_t>(dup_start),
                        static_cast<uint32_t>(dup_n), H, NvS, kMetaStageElements);
                    continue;
                }
                if (dup_n == 1 && pair_limit >= 2U && window_count - li >= 2U) {
                    CombineProloguePairBatch batch;
                    CollectProloguePairs(planChunkLocal, dupCacheLocal, cache_begin, cache_count,
                                         li, window_count, pair_limit, NvS, batch);
                    if (batch.count >= 2U) {
                        DrainScalarPrologueForBatch(store_stage, store_db_live);
                        PlanPrologueReducePairs<bf16_t>(ub_base, local_hidden, batch, H);
                        li += batch.count - 1U;
                        continue;
                    }
                }
                if (!store_db_live) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    store_db_live = true;
                }
                PlanPrologueReduceGroup<bf16_t>(
                    ub_base, metaLocal, dupCacheLocal, cache_begin, cache_count,
                    local_hidden, dup_loffs,
                    primary_loff, dup_start, dup_n, H, NvS, kMetaStageElements,
                    store_stage);
            }
        }
    }

    if (store_db_live) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }

    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
}

// ============================================================
// Phase 2: basic UDMA Get gather into route-major local GM
// ============================================================

__forceinline__ __aicore__ uint32_t CombineDecodeRank(
    int32_t dst_val,
    uint32_t NvS) {
    uint32_t raw_dst = dst_val >= 0
        ? static_cast<uint32_t>(dst_val)
        : static_cast<uint32_t>(-static_cast<int64_t>(dst_val) - 1);
    return raw_dst / NvS;
}

__forceinline__ __aicore__ uint32_t CombineDecodeLoff(
    int32_t dst_val,
    uint32_t NvS) {
    uint32_t raw_dst = dst_val >= 0
        ? static_cast<uint32_t>(dst_val)
        : static_cast<uint32_t>(-static_cast<int64_t>(dst_val) - 1);
    return raw_dst % NvS;
}

__forceinline__ __aicore__ bool CombineCanUseVectorSlotSelect(
    uint32_t route_count,
    uint32_t& slot_shift) {
    if (route_count == 0 ||
        (route_count & (route_count - 1U)) != 0) {
        return false;
    }
    slot_shift = 0;
    for (uint32_t value = route_count; value > 1U; value >>= 1U) {
        ++slot_shift;
    }
    return slot_shift <= 31U;
}

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// GET does not use the RO/SO ordering domains. Fence every aggregate WQE;
// deferred WQEs stay CQE-free and the final submit WQE publishes the CQE.
inline constexpr aclshmemx_udma_op_config_t
    kCombineUdmaOpConfigDeferFence{
        0U, 0U, 1U, ACLSHMEMX_UDMA_ODR_NO};
inline constexpr aclshmemx_udma_op_config_t
    kCombineUdmaOpConfigSubmitFence{
        1U, 0U, 1U, ACLSHMEMX_UDMA_ODR_NO};

template <uint32_t Qp, const aclshmemx_udma_op_config_t& Config, typename HiddenT, typename Action>
__forceinline__ __aicore__ void CombineIssueStripedGetRow(
    __gm__ HiddenT* gathered_hidden,
    __gm__ HiddenT* published_hidden,
    __ubuf__ uint8_t* bank,
    uint32_t H, uint32_t peer, uint32_t route, uint32_t loff, Action action) {
    aclshmemx_udma_qp_get_nbi<HiddenT, PIPE_MTE3, Config>(
        gathered_hidden + static_cast<uint64_t>(route) * H,
        published_hidden + static_cast<uint64_t>(loff) * H,
        reinterpret_cast<__ubuf__ HiddenT*>(bank), H, static_cast<int32_t>(peer), Qp, EVENT_ID0, action);
}

template <uint32_t Qp, typename HiddenT>
__forceinline__ __aicore__ void CombineConsumeStripedGetSegment(
    __gm__ HiddenT* gathered_hidden,
    __gm__ HiddenT* published_hidden,
    __ubuf__ uint8_t* bank,
    uint32_t H, uint32_t peer, uint32_t chunk_start, uint32_t rank_base,
    LocalTensor<int32_t>& selected_routes, LocalTensor<int32_t>& dst_local,
    uint64_t begin, uint64_t end, uint32_t& pending) {
    // Submit the last row in every batch, including a short chunk tail. Only
    // the per-QP drain count and the 3:1 row quota span selector chunks.
    aclshmemx_submit_state_t state{};
    aclshmemx_defer_t defer_action(state);
    aclshmemx_submit_t submit_action(state);
    for (uint64_t selected = begin; selected < end;) {
        constexpr uint32_t capacity = kCombineUdmaWqeBatchSize;
        const uint64_t remaining = end - selected;
        const uint32_t take = remaining < capacity ? static_cast<uint32_t>(remaining) : capacity;
        const uint64_t batch_end = selected + take;
        // Full batches use a tight defer N-1/submit-last loop. The QP and
        // staging bank are invariant, with no per-row hold/submit checks.
        for (; selected + 1U < batch_end; ++selected) {
            const uint32_t route = static_cast<uint32_t>(selected_routes.GetValue(selected));
            const uint32_t loff = static_cast<uint32_t>(dst_local.GetValue(route - chunk_start)) - rank_base;
            CombineIssueStripedGetRow<Qp, kCombineUdmaOpConfigDeferFence>(gathered_hidden, published_hidden, bank,
                H, peer, route, loff, defer_action);
        }
        const uint32_t route = static_cast<uint32_t>(selected_routes.GetValue(selected));
        const uint32_t loff = static_cast<uint32_t>(dst_local.GetValue(route - chunk_start)) - rank_base;
        CombineIssueStripedGetRow<Qp, kCombineUdmaOpConfigSubmitFence>(gathered_hidden, published_hidden, bank,
            H, peer, route, loff, submit_action);
        ascend_moonep::udma::DrainRankUrmaWindow(peer, Qp, pending, take);
        ++selected;
    }
}
#endif

static constexpr uint32_t kCombineWeightWindowBytes = 512U;
static constexpr uint32_t kCombineWeightWindowElements = kCombineWeightWindowBytes / sizeof(uint32_t);

__forceinline__ __aicore__ __gm__ float* CombineGatherWeightSlab(
    GM_ADDR workspace, uint32_t H, uint32_t NvS, uint32_t owner) {
    const uint64_t hidden_bytes = static_cast<uint64_t>(NvS) * H * sizeof(bf16_t);
    return reinterpret_cast<__gm__ float*>(workspace + hidden_bytes) +
        static_cast<uint64_t>(owner) * NvS;
}

__forceinline__ __aicore__ void CombineSplitWeightWindows(
    uint64_t output_va, uint32_t NvS, uint32_t worker, uint32_t workers,
    uint32_t& start, uint32_t& end) {
    const uint32_t leading = static_cast<uint32_t>((output_va % kCombineWeightWindowBytes) /
                                                    sizeof(uint32_t));
    const uint32_t windows = static_cast<uint32_t>((static_cast<uint64_t>(NvS) + leading +
        kCombineWeightWindowElements - 1U) / kCombineWeightWindowElements);
    uint32_t begin_window = 0U;
    uint32_t end_window = 0U;
    CombineSplitRange(windows, workers, worker, begin_window, end_window);
    const uint64_t begin_slot = static_cast<uint64_t>(begin_window) * kCombineWeightWindowElements;
    const uint64_t end_slot = static_cast<uint64_t>(end_window) * kCombineWeightWindowElements;
    const uint64_t first = begin_slot > leading ? begin_slot - leading : 0U;
    const uint64_t last = end_slot > leading ? end_slot - leading : 0U;
    start = first < NvS ? static_cast<uint32_t>(first) : NvS;
    end = last < NvS ? static_cast<uint32_t>(last) : NvS;
}

#if MOONEP_COMBINE_SIMT_STAGED_ASSEMBLE
static constexpr uint32_t kCombineWeightThreads = kCombineWeightWindowElements;
static_assert(kCombineWeightThreads == 128U);

__simt_vf__ LAUNCH_BOUND(kCombineWeightThreads) inline void AssembleStagedWeightsSimtVf(
    __gm__ uint32_t* dst_bits,
    __gm__ uint32_t* self_input_bits,
    __gm__ uint32_t* gathered_bits,
    __gm__ uint32_t* result_bits,
    uint32_t NvS,
    uint32_t R,
    uint32_t rank,
    uint32_t leading_slots,
    uint32_t first_window,
    uint32_t end_window,
    uint32_t power_of_two,
    uint32_t slot_shift) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    for (uint32_t window = first_window; window < end_window; ++window) {
        const uint32_t slot = window * kCombineWeightThreads + lane;
        if (slot < leading_slots || slot - leading_slots >= NvS) {
            continue;
        }
        const uint32_t route = slot - leading_slots;
        const uint32_t encoded = asc_ldcg(dst_bits + route);
        // A duplicate (~raw) still needs the weight for its own (peer,loff).
        const uint32_t raw = encoded ^ (0U - (encoded >> 31U));
        const uint32_t peer = power_of_two ? (raw >> slot_shift) : (raw / NvS);
        uint32_t weight_bits = 0U;
        if (peer < R) {
            const uint32_t loff = raw - peer * NvS;
            // Both paths address local GM only. The self slab in gathered_bits
            // is reserved for the output and is never an input to the VF.
            if (peer == rank) {
                weight_bits = asc_ldcg(self_input_bits + loff);
            } else {
                weight_bits = asc_ldcg(gathered_bits + static_cast<uint64_t>(peer) * NvS + loff);
            }
        }
        asc_stwt(result_bits + route, weight_bits);
    }
    asc_threadfence();
}

__forceinline__ __aicore__ bool CombineWeightSimtRangesOverlap(
    uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) {
    if (a_bytes == 0U || b_bytes == 0U) {
        return false;
    }
    return a <= b ? b - a < a_bytes : a - b < b_bytes;
}

__forceinline__ __aicore__ bool CombineCanAssembleStagedWeightsSimt(
    const __gm__ int32_t* dst,
    const __gm__ float* published_weights,
    const __gm__ float* gathered_weights,
    const __gm__ float* output_sk,
    uint64_t hidden_va,
    uint64_t output_sh_va,
    uint64_t workspace_va,
    uint32_t H,
    uint32_t S,
    uint32_t R,
    uint32_t NvS) {
    if (NvS == 0U || dst == nullptr || published_weights == nullptr ||
        gathered_weights == nullptr || output_sk == nullptr) {
        return false;
    }
    constexpr uint64_t mask = sizeof(uint32_t) - 1U;
    const uint64_t out_va = reinterpret_cast<uint64_t>(output_sk);
    const uint64_t dst_va = reinterpret_cast<uint64_t>(dst);
    const uint64_t weights_va = reinterpret_cast<uint64_t>(published_weights);
    if (((out_va | dst_va | weights_va | reinterpret_cast<uint64_t>(gathered_weights)) & mask) != 0U) {
        return false;
    }
    const uint64_t weight_bytes = static_cast<uint64_t>(NvS) * sizeof(float);
    const uint64_t hidden_bytes = static_cast<uint64_t>(NvS) * H * sizeof(bf16_t);
    const uint64_t hidden_out_bytes = static_cast<uint64_t>(S) * H * sizeof(bf16_t);
    const uint64_t workspace_bytes = hidden_bytes + static_cast<uint64_t>(R) * weight_bytes;
    // Keep raw views on the unchanged scalar assembler unless the public
    // output is disjoint from all live inputs/outputs. Virtual ranges only;
    // remapping the same physical pages to another VA is not supported.
    return !CombineWeightSimtRangesOverlap(out_va, weight_bytes, weights_va, weight_bytes) &&
        !CombineWeightSimtRangesOverlap(out_va, weight_bytes, dst_va, static_cast<uint64_t>(NvS) * sizeof(int32_t)) &&
        !CombineWeightSimtRangesOverlap(out_va, weight_bytes, workspace_va, workspace_bytes) &&
        !CombineWeightSimtRangesOverlap(out_va, weight_bytes, hidden_va, hidden_bytes) &&
        !CombineWeightSimtRangesOverlap(out_va, weight_bytes, output_sh_va, hidden_out_bytes);
}

__aicore__ inline void CombineAssembleStagedWeightsSimt(
    const __gm__ int32_t* dst,
    __gm__ float* published_weights,
    __gm__ float* gathered_weights,
    __gm__ float* output_sk,
    uint32_t NvS,
    uint32_t R,
    uint32_t rank,
    uint32_t worker,
    uint32_t workers) {
    const uint32_t leading_slots = static_cast<uint32_t>(
        (reinterpret_cast<uint64_t>(output_sk) % kCombineWeightWindowBytes) / sizeof(uint32_t));
    const uint32_t windows = static_cast<uint32_t>((static_cast<uint64_t>(NvS) + leading_slots +
        kCombineWeightWindowElements - 1U) / kCombineWeightWindowElements);
    uint32_t first = 0U;
    uint32_t end = 0U;
    CombineSplitRange(windows, workers, worker, first, end);
    if (first == end) {
        return;
    }
    uint32_t slot_shift = 0U;
    const bool power_of_two = CombineCanUseVectorSlotSelect(NvS, slot_shift);
    AscendC::Simt::VF_CALL<AssembleStagedWeightsSimtVf>(
        AscendC::Simt::Dim3(kCombineWeightThreads, 1, 1),
        reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ int32_t*>(dst)),
        reinterpret_cast<__gm__ uint32_t*>(published_weights),
        reinterpret_cast<__gm__ uint32_t*>(gathered_weights),
        reinterpret_cast<__gm__ uint32_t*>(output_sk),
        NvS, R, rank, leading_slots, first, end, static_cast<uint32_t>(power_of_two), slot_shift);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    DataSyncBarrier<MemDsbT::DDR>();
}
#endif  // MOONEP_COMBINE_SIMT_STAGED_ASSEMBLE

__aicore__ void AssembleWeightsFromStagingPhase(
    LocalTensor<uint8_t> ub_base,
    __gm__ float* published_weights,
    const __gm__ float* gathered_weights,
    const __gm__ int32_t* dst,
    __gm__ float* output_sk,
    uint32_t R,
    uint32_t NvS,
    uint32_t rank,
    uint32_t worker_idx,
    uint32_t worker_num) {
    uint32_t route_start = 0;
    uint32_t route_end = 0;
    CombineSplitWeightWindows(reinterpret_cast<uint64_t>(output_sk), NvS,
                              worker_idx, worker_num, route_start, route_end);
    if (route_start >= route_end) {
        return;
    }

    LocalTensor<int32_t> dst_local = CombineMakeUbTensor<int32_t>(
        ub_base,
        2U * kCombineWeightOutputStageBytes,
        kCombineSlotChunkCount);

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    uint32_t output_stage_idx = 0;

    for (uint32_t chunk_start = route_start;
         chunk_start < route_end;
         chunk_start += kCombineSlotChunkCount) {
        uint32_t chunk_count = route_end - chunk_start;
        if (chunk_count > kCombineSlotChunkCount) {
            chunk_count = kCombineSlotChunkCount;
        }

        const TEventID store_ev =
            output_stage_idx == 0U ? EVENT_ID2 : EVENT_ID3;
        LocalTensor<float> output_local = CombineMakeUbTensor<float>(
            ub_base,
            output_stage_idx * kCombineWeightOutputStageBytes,
            kCombineSlotChunkCount);
        WaitFlag<HardEvent::MTE3_MTE2>(store_ev);
        CombineCopyGmToUbForScalarOnEvent(
            dst_local, dst + chunk_start, chunk_count, EVENT_ID0);

        for (uint32_t route_i = 0; route_i < chunk_count; ++route_i) {
            const int32_t dst_val = dst_local.GetValue(route_i);
            const uint32_t dest_rank = CombineDecodeRank(dst_val, NvS);
            const uint32_t loff = CombineDecodeLoff(dst_val, NvS);
            float weight = 0.0f;
            if (dest_rank >= R || loff >= NvS) {
                output_local.SetValue(route_i, weight);
                continue;
            }
            weight = dest_rank == rank
                ? published_weights[loff]
                : gathered_weights[
                      static_cast<uint64_t>(dest_rank) * NvS + loff];
            output_local.SetValue(route_i, weight);
        }

        SetFlag<HardEvent::S_MTE3>(store_ev);
        WaitFlag<HardEvent::S_MTE3>(store_ev);
        CombineIssueUbToGm(
            output_sk + chunk_start, output_local, chunk_count);
        SetFlag<HardEvent::MTE3_MTE2>(store_ev);
        output_stage_idx ^= 1U;
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
}

template <typename HiddenT>
__aicore__ inline __gm__ HiddenT* GetPeerMteHidden(
    __gm__ HiddenT* local, uint32_t rank, uint32_t peer)
{
    constexpr auto ranks_per_server = ascend_moonep::kMoonEPDispatchRanksPerServer;
    if (peer == rank) {
        return local;
    }
    if (rank / ranks_per_server != peer / ranks_per_server ||
        aclshmemi_get_state()->p2p_device_heap_base[peer] == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<__gm__ HiddenT*>(aclshmem_ptr(local, static_cast<int32_t>(peer)));
}

template <typename HiddenT>
__aicore__ void GatherToStagingPhase(
    LocalTensor<uint8_t> ub_base,
    __gm__ HiddenT* published_hidden,
    __gm__ float* published_weights,
    GM_ADDR workspace,
    const __gm__ int32_t* dst,
    __gm__ float* output_sk,
    const __gm__ HiddenT* output_sh,
    uint32_t S,
    uint32_t H,
    uint32_t R,
    uint32_t NvS,
    bool with_weights,
    uint32_t rank,
    uint32_t core_idx,
    uint32_t core_num) {

    __gm__ HiddenT* gathered_hidden = reinterpret_cast<__gm__ HiddenT*>(
        workspace);
    static_assert(sizeof(HiddenT) == sizeof(bf16_t), "rank combine weight workspace assumes BF16 hidden rows");
    __gm__ float* gathered_weights = CombineGatherWeightSlab(workspace, H, NvS, 0U);
    // Legacy MTE GET only fills dest_rank != rank slabs; the assembler reads
    // rank-local source values from published_weights. Leave the unused self
    // slab untouched: a raw caller may use it for live Phase 3 metadata.
    __ubuf__ uint8_t* wqe_staging = reinterpret_cast<__ubuf__ uint8_t*>(
        CombineUbPtr(CombineMakeUbTensor<uint8_t>(
            ub_base, kCombineUdmaStagingOffset, kCombineUdmaStagingBytes)));

    CombineLocalAivBarrier();

    uint32_t slot_shift = 0;
    const bool power_of_two = CombineCanUseVectorSlotSelect(NvS, slot_shift);
    LocalTensor<int32_t> dstLocal = CombineMakeUbTensor<int32_t>(
        ub_base, 0, kCombineSlotChunkCount);
    LocalTensor<int32_t> dstRankLocal = CombineMakeUbTensor<int32_t>(
        ub_base, kCombineSlotTensorBytes, kCombineSlotChunkCount);
    LocalTensor<int32_t> routeIndices = CombineMakeUbTensor<int32_t>(
        ub_base, 2U * kCombineSlotTensorBytes, kCombineSlotChunkCount);
    LocalTensor<int32_t> selectedRouteIndices = CombineMakeUbTensor<int32_t>(
        ub_base, 3U * kCombineSlotTensorBytes, kCombineSlotChunkCount);
    LocalTensor<uint8_t> compareMask = CombineMakeUbTensor<uint8_t>(
        ub_base, 4U * kCombineSlotTensorBytes, kCombineSlotMaskBytes);
    GlobalTensor<int32_t> dstGlobal;
    dstGlobal.SetGlobalBuffer(
        const_cast<__gm__ int32_t*>(dst), NvS);

    // Each owner handles both QPs of a single source. Source rows stay
    // immutable until all ranks have completed the final reduction.
    const uint32_t group_width = ascend_moonep::RankUrmaGroupWidth(R);
    const uint32_t group_count = R > 1U ? R / group_width : 0U;
    const uint32_t groups_per_wave = ascend_moonep::RankUrmaGroupsPerWave(R, core_num);
    const uint32_t readers = group_width * groups_per_wave;
    const bool reader_active = R > 1U && core_idx < readers;
    const uint32_t group_offset = reader_active ? core_idx / group_width : 0U;
    const uint32_t group_rank_index = core_idx % group_width;
    const uint32_t created_qps = reader_active
        ? aclshmemi_udma_qp_info_fetch()->qp_num : 0U;
    // Different peer owners / QPs may write adjacent route-major rows. The
    // legacy workspace is packed, so don't issue overlapping GM conflict
    // windows on different engines when the destination strides aren't safe.
    const bool isolated_hidden_rows = ((reinterpret_cast<uintptr_t>(gathered_hidden) |
        (H * sizeof(HiddenT))) % kCombineConflictBytes) == 0U;
    const bool isolated_weight_slabs = !with_weights ||
        ((reinterpret_cast<uintptr_t>(gathered_weights) |
            (static_cast<uint64_t>(NvS) * sizeof(float))) % kCombineConflictBytes) == 0U;
    const bool serialize_peer_writes = NvS != 0U && (!isolated_hidden_rows || !isolated_weight_slabs);
    const uint32_t active_qps = created_qps < kCombineUdmaQpNum || !isolated_hidden_rows
        ? 1U : kCombineUdmaQpNum;
    // The schedule only assigns complete groups. On packed views idle AIVs
    // still execute all local barriers, with the same turn count per wave.
    for (uint32_t group = group_offset; group < group_count && (reader_active || serialize_peer_writes);
         group += groups_per_wave) {
        const uint32_t dest_rank = ascend_moonep::RankUrmaGroupPeer(
            rank, R, group, group_rank_index, false);
        const uint32_t rank_base = dest_rank * NvS;
        if (serialize_peer_writes) CombineLocalAivBarrier();
        const uint32_t turns = serialize_peer_writes ? readers : 1U;
        for (uint32_t turn = 0U; turn < turns; ++turn) {
            if (reader_active && (!serialize_peer_writes || core_idx == turn)) {
                // The final reduction can read same-server hidden rows directly.
                const bool gather_hidden = dest_rank != rank &&
                    GetPeerMteHidden(published_hidden, rank, dest_rank) == nullptr;
                if (gather_hidden) {
                    // One owner for both QPs. Carry the actual-row quota across all
                    // selection chunks of this peer, including sparse/empty chunks.
                    const bool dual_qp = active_qps == kCombineUdmaQpNum;
                    uint32_t qp1_remainder = 0U;
                    uint32_t qp0_pending = 0U, qp1_pending = 0U;
                    __ubuf__ uint8_t* qp1_wqe_staging = CombineUbPtr(CombineMakeUbTensor<uint8_t>(
                        ub_base, kCombineQp1UdmaStagingOffset, kCombineUdmaStagingBytes));
                    // Both vector tests exclude the negative duplicate encodings.
                    for (uint32_t chunk_start = 0;
                         chunk_start < NvS;
                         chunk_start += kCombineSlotChunkCount) {
                        uint32_t chunk_count = NvS - chunk_start;
                        if (chunk_count > kCombineSlotChunkCount) {
                            chunk_count = kCombineSlotChunkCount;
                        }
                        const uint32_t padded_count =
                            ((chunk_count + kCombineVectorSlotSelectCountAlign - 1U) /
                             kCombineVectorSlotSelectCountAlign) *
                            kCombineVectorSlotSelectCountAlign;

                        SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
                        WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);
                        DataCopyExtParams dst_copy_params {
                            1,
                            static_cast<uint32_t>(chunk_count * sizeof(int32_t)),
                            0,
                            0,
                            0};
                        DataCopyPadExtParams<int32_t> dst_pad_params {
                            false, 0, 0, 0};
                        DataCopyPad(
                            dstLocal,
                            dstGlobal[chunk_start],
                            dst_copy_params,
                            dst_pad_params);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

                        CreateVecIndex(
                            routeIndices,
                            static_cast<int32_t>(chunk_start),
                            padded_count);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::S_V>(EVENT_ID1);
                        WaitFlag<HardEvent::S_V>(EVENT_ID1);
                        if (power_of_two) {
                            ShiftRight(dstRankLocal, dstLocal, static_cast<int32_t>(slot_shift), padded_count);
                            PipeBarrier<PIPE_V>();
                            Compares(compareMask, dstRankLocal, static_cast<int32_t>(dest_rank), CMPMODE::EQ, padded_count);
                        } else {
                            ascend_moonep::udma::CompareRankRange(compareMask, dstRankLocal, dstLocal,
                                static_cast<int32_t>(rank_base), static_cast<int32_t>(rank_base + NvS), padded_count);
                        }
                        PipeBarrier<PIPE_V>();
                        uint64_t selected_route_count = 0;
                        GatherMask(
                            selectedRouteIndices,
                            routeIndices,
                            compareMask.ReinterpretCast<uint32_t>(),
                            true,
                            chunk_count,
                            {1U, 1U, 0U, 0U},
                            selected_route_count);
                        SetFlag<HardEvent::V_S>(EVENT_ID1);
                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                        // Two contiguous segments avoid a per-row QP branch.
                        // A single active QP gets the entire selection.
                        const uint64_t quota = dual_qp ? selected_route_count + qp1_remainder : 0U;
                        const uint64_t split = selected_route_count - quota / 4U;
                        qp1_remainder = static_cast<uint32_t>(quota % 4U);
                        CombineConsumeStripedGetSegment<0U>(gathered_hidden, published_hidden,
                            wqe_staging, H, dest_rank, chunk_start, rank_base,
                            selectedRouteIndices, dstLocal, 0U, split, qp0_pending);
                        if (dual_qp) {
                            CombineConsumeStripedGetSegment<1U>(gathered_hidden, published_hidden,
                                qp1_wqe_staging, H, dest_rank, chunk_start, rank_base,
                                selectedRouteIndices, dstLocal, split, selected_route_count, qp1_pending);
                        }
                    }
                }

                // Only overlap UDMA and MTE on isolated destination windows. The
                // handoff of a packed peer's turn waits for both engines to finish.
                if (serialize_peer_writes && gather_hidden) {
                    for (uint32_t qp_idx = 0; qp_idx < active_qps; ++qp_idx) {
                        aclshmemx_udma_qp_quiet(static_cast<int32_t>(dest_rank), qp_idx);
                    }
                    DataSyncBarrier<MemDsbT::DDR>();
                }
                // Every non-self weighted peer still transfers its complete slab.
                if (dest_rank != rank && with_weights && NvS != 0U) {
                    // Selector and scalar descriptor reads for this peer are retired.
                    // Protect the S-to-MTE2 reuse explicitly; the weight quiet below
                    // retires every MTE store before the next peer reuses this UB.
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    aclshmemx_mte_get_nbi<float>(
                        gathered_weights + static_cast<uint64_t>(dest_rank) * NvS,
                        published_weights,
                        reinterpret_cast<__ubuf__ float*>(CombineUbPtr(dstLocal)),
                        kCombineSlotTensorBytes,
                        NvS,
                        static_cast<int32_t>(dest_rank),
                        EVENT_ID0);
                }
                if (gather_hidden && !serialize_peer_writes) {
                    for (uint32_t qp_idx = 0;
                         qp_idx < active_qps;
                         ++qp_idx) {
                        aclshmemx_udma_qp_quiet(
                            static_cast<int32_t>(dest_rank), qp_idx);
                    }
                }
                if (dest_rank != rank && with_weights && NvS != 0U) {
                    aclshmemx_mte_quiet();
                }
                if (serialize_peer_writes) DataSyncBarrier<MemDsbT::DDR>();
            }
            if (serialize_peer_writes) CombineLocalAivBarrier();
        }
    }

    // All peer GETs must be locally complete before any AIV reads the staged weights.
    CombineLocalAivBarrier();
    bool local_simt_assembly = false;
    if (with_weights) {
#if MOONEP_COMBINE_SIMT_STAGED_ASSEMBLE
        local_simt_assembly = CombineCanAssembleStagedWeightsSimt(
            dst, published_weights, gathered_weights, output_sk,
            reinterpret_cast<uint64_t>(published_hidden), reinterpret_cast<uint64_t>(output_sh),
            reinterpret_cast<uint64_t>(workspace), H, S, R, NvS);
        if (local_simt_assembly) {
            CombineAssembleStagedWeightsSimt(dst, published_weights, gathered_weights,
                output_sk, NvS, R, rank, core_idx, core_num);
        }
#endif
        if (!local_simt_assembly) {
            AssembleWeightsFromStagingPhase(ub_base, published_weights, gathered_weights,
                dst, output_sk, R, NvS, rank, core_idx, core_num);
        }
    }

    CombineLocalAivBarrier();
}

// ============================================================
// Phase 3: K-sum staged rows into token-major output
// ============================================================
// Token-parallel AIV split. Weight output assembly has already finished.
// Hidden: full-row load ping-pong (ID0/ID1) and dual store credits (ID2/ID3).
// Ported from get_opt: dst window MTE2'd into UB; load credits live across
// tokens; next-token decode+preload overlaps store Cast; Cast → V_MTE2 → Add
// with no Cast↔Add PipeBarrier so MTE2 overlaps accumulate.

template <typename HiddenT>
__forceinline__ __aicore__ void Phase3IssueHiddenLoad(
    LocalTensor<HiddenT> row,
    const __gm__ HiddenT* const* local_hidden,
    const __gm__ HiddenT* gathered_hidden,
    uint32_t dest_rank,
    uint32_t loff,
    uint32_t route_idx,
    uint32_t H,
    uint32_t rank,
    TEventID event_id) {
    constexpr uint32_t ranks_per_server = ascend_moonep::kMoonEPDispatchRanksPerServer;
    const __gm__ HiddenT* peer_hidden = dest_rank / ranks_per_server == rank / ranks_per_server
        ? local_hidden[dest_rank % ranks_per_server] : nullptr;
    const __gm__ HiddenT* source_row =
        peer_hidden != nullptr
            ? peer_hidden + static_cast<uint64_t>(loff) * H
            : gathered_hidden + static_cast<uint64_t>(route_idx) * H;
    CombineCopyGmToUb(row, source_row, H);
    SetFlag<HardEvent::MTE2_V>(event_id);
}

__forceinline__ __aicore__ uint32_t Phase3DecodeTokenSrcs(
    LocalTensor<int32_t> ub_dst,
    uint32_t local_base,
    uint32_t token_id,
    uint32_t K,
    uint32_t R,
    uint32_t NvS,
    uint32_t* src_rank,
    uint32_t* src_loff,
    uint32_t* src_route) {
    uint32_t n_src = 0;
    const uint32_t route_base = token_id * K;
    for (uint32_t topk_id = 0; topk_id < K; ++topk_id) {
        int32_t dst_val = ub_dst.GetValue(local_base + topk_id);
        if (dst_val < 0) {
            continue;
        }
        uint32_t dest_rank = CombineDecodeRank(dst_val, NvS);
        if (dest_rank >= R) {
            continue;
        }
        uint32_t loff = CombineDecodeLoff(dst_val, NvS);
        if (loff >= NvS) {
            continue;
        }
        src_rank[n_src] = dest_rank;
        src_loff[n_src] = loff;
        src_route[n_src] = route_base + topk_id;
        ++n_src;
    }
    return n_src;
}


// Batch independent output tokens. The rows from one source ordinal are
// contiguous in UB, although their GM addresses may differ. This amortizes
// MTE2/V handoffs and vector launches while preserving each token's original
// primary-route accumulation order and FP32 arithmetic.
static constexpr uint32_t kCombineReduceBatchLimit = 8U;
template <typename HiddenT>
__forceinline__ __aicore__ void Phase3IssueBatchLoads(
    LocalTensor<HiddenT> rows,
    const __gm__ HiddenT* const* sources,
    const uint32_t* lengths,
    uint32_t count, uint32_t ordinal, uint32_t H, TEventID event_id) {
    for (uint32_t j = 0; j < count; ++j) {
        if (ordinal < lengths[j]) {
            CombineCopyGmToUb(rows[j * H],
                sources[j * kCombinePrologueMaxSrcs + ordinal], H);
        }
    }
    SetFlag<HardEvent::MTE2_V>(event_id);
}

template <typename HiddenT>
__aicore__ void GatherAccumulateBatchedPhase(
    LocalTensor<uint8_t> ub_base, __gm__ HiddenT* published_hidden,
    GM_ADDR workspace, const __gm__ int32_t* dst, __gm__ HiddenT* output_sh,
    uint32_t tok_start, uint32_t tok_end, uint32_t H, uint32_t K,
    uint32_t R, uint32_t NvS, uint32_t rank, uint32_t batch_cap) {
    const uint32_t elements = batch_cap * H;
    const uint32_t row_bytes = elements * sizeof(HiddenT);
    LocalTensor<HiddenT> row0 = CombineMakeUbTensor<HiddenT>(ub_base, 0, elements);
    LocalTensor<HiddenT> row1 = CombineMakeUbTensor<HiddenT>(ub_base, row_bytes, elements);
    LocalTensor<HiddenT> store0 = CombineMakeUbTensor<HiddenT>(ub_base, 2U * row_bytes, elements);
    LocalTensor<HiddenT> store1 = CombineMakeUbTensor<HiddenT>(ub_base, 3U * row_bytes, elements);
    LocalTensor<float> acc = CombineMakeUbTensor<float>(ub_base, 4U * row_bytes, elements);
    LocalTensor<float> tmp = CombineMakeUbTensor<float>(ub_base, 4U * row_bytes + elements * sizeof(float), elements);
    constexpr uint32_t kDstUbCap = kCombineProloguePlanBytes / sizeof(int32_t);
    const uint32_t max_tok_window = kDstUbCap / K;
    LocalTensor<int32_t> ubDst = CombineMakeUbTensor<int32_t>(ub_base, kCombineProloguePlanOffset, kDstUbCap);
    const __gm__ HiddenT* gathered_hidden = reinterpret_cast<const __gm__ HiddenT*>(workspace);
    constexpr uint32_t ranks_per_server = ascend_moonep::kMoonEPDispatchRanksPerServer;
    const uint32_t first_local_rank = rank / ranks_per_server * ranks_per_server;
    const __gm__ HiddenT* local_hidden[ranks_per_server]{};
    for (uint32_t lane = 0; lane < ranks_per_server && first_local_rank + lane < R; ++lane) {
        local_hidden[lane] = GetPeerMteHidden(published_hidden, rank, first_local_rank + lane);
    }
    uint32_t shift = 0;
    const bool power2 = CombineCanUseVectorSlotSelect(NvS, shift);
    const __gm__ HiddenT* sources[kCombineReduceBatchLimit * kCombinePrologueMaxSrcs];
    uint32_t lengths[kCombineReduceBatchLimit];
    uint32_t store_stage = 0;
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    for (uint32_t win_start = tok_start; win_start < tok_end; win_start += max_tok_window) {
        uint32_t win_end = win_start + max_tok_window;
        if (win_end > tok_end) win_end = tok_end;
        CombineCopyGmToUbForScalar(ubDst, dst + static_cast<uint64_t>(win_start) * K,
                                   (win_end - win_start) * K);
        for (uint32_t token = win_start; token < win_end; token += batch_cap) {
            uint32_t count = win_end - token;
            if (count > batch_cap) count = batch_cap;
            uint32_t max_src = 0;
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t token_id = token + j;
                const uint32_t base = (token_id - win_start) * K;
                uint32_t n = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    const int32_t encoded = ubDst.GetValue(base + k);
                    if (encoded < 0) continue;
                    const uint32_t raw = static_cast<uint32_t>(encoded);
                    const uint32_t peer = power2 ? raw >> shift : raw / NvS;
                    if (peer >= R) continue;
                    const uint32_t loff = power2 ? raw & (NvS - 1U) : raw - peer * NvS;
                    if (loff >= NvS) continue;
                    const __gm__ HiddenT* peer_hidden = peer / ranks_per_server == rank / ranks_per_server
                        ? local_hidden[peer % ranks_per_server] : nullptr;
                    const uint32_t route_idx = token_id * K + k;
                    sources[j * kCombinePrologueMaxSrcs + n++] = peer_hidden
                        ? peer_hidden + static_cast<uint64_t>(loff) * H
                        : gathered_hidden + static_cast<uint64_t>(route_idx) * H;
                }
                lengths[j] = n;
                if (n > max_src) max_src = n;
            }
            if (max_src == 0U) {
                Duplicate(acc, 0.0f, static_cast<int32_t>(count * H));
            } else {
                bool ping_pending = false;
                bool pong_pending = false;
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                Phase3IssueBatchLoads(row0, sources, lengths, count, 0U, H, EVENT_ID0);
                for (uint32_t ordinal = 0; ordinal < max_src; ++ordinal) {
                    const bool ping = (ordinal & 1U) == 0U;
                    const TEventID ev = ping ? EVENT_ID0 : EVENT_ID1;
                    const TEventID next_ev = ping ? EVENT_ID1 : EVENT_ID0;
                    LocalTensor<HiddenT> row = ping ? row0 : row1;
                    WaitFlag<HardEvent::MTE2_V>(ev);
                    if (ordinal + 1U < max_src) {
                        if (ping && pong_pending) {
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                            pong_pending = false;
                        } else if (!ping && ping_pending) {
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            ping_pending = false;
                        }
                        Phase3IssueBatchLoads(ping ? row1 : row0, sources, lengths,
                                              count, ordinal + 1U, H, next_ev);
                    }
                    if (ordinal > 1U) {
                        // The prior Add may still be reading the same tmp slice.
                        // The next BF16 prefetch is already queued on MTE2.
                        PipeBarrier<PIPE_V>();
                    }
                    // Run-length vector chunks of active tokens. Missing
                    // sources are never read, cast or added (also preserves
                    // NaN/signed-zero behavior compared to zero padding).
                    for (uint32_t j = 0; j < count;) {
                        const bool active = ordinal < lengths[j];
                        uint32_t end = j + 1U;
                        while (end < count && (ordinal < lengths[end]) == active) ++end;
                        const uint32_t off = j * H;
                        const int32_t n = static_cast<int32_t>((end - j) * H);
                        if (ordinal == 0U) {
                            if (active) Cast(acc[off], row[off], RoundMode::CAST_NONE, n);
                            else Duplicate(acc[off], 0.0f, n);
                        } else if (active) {
                            Cast(tmp[off], row[off], RoundMode::CAST_NONE, n);
                            PipeBarrier<PIPE_V>();
                            Add(acc[off], acc[off], tmp[off], n);
                        }
                        j = end;
                    }
                    SetFlag<HardEvent::V_MTE2>(ev);
                    if (ping) ping_pending = true;
                    else pong_pending = true;
                }
                if (ping_pending) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                if (pong_pending) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();
            const TEventID store_ev = store_stage == 0U ? EVENT_ID2 : EVENT_ID3;
            LocalTensor<HiddenT> store = store_stage == 0U ? store0 : store1;
            WaitFlag<HardEvent::MTE3_V>(store_ev);
            Cast(store, acc, RoundMode::CAST_RINT, static_cast<int32_t>(count * H));
            SetFlag<HardEvent::V_MTE3>(store_ev);
            WaitFlag<HardEvent::V_MTE3>(store_ev);
            CombineIssueUbToGm(output_sh + static_cast<uint64_t>(token) * H, store, count * H);
            SetFlag<HardEvent::MTE3_V>(store_ev);
            store_stage ^= 1U;
        }
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
}

// General K/H path. Stream bounded route windows for one hidden tile; don't
// accumulate partial BF16 results across windows (or insert any +0 steps).
__aicore__ void GatherAccumulateTiledPhase(
    LocalTensor<uint8_t> ub_base, __gm__ bf16_t* published_hidden,
    GM_ADDR workspace, const __gm__ int32_t* dst, __gm__ bf16_t* output_sh,
    uint32_t tok_start, uint32_t tok_end, uint32_t H, uint32_t K,
    uint32_t R, uint32_t NvS, uint32_t rank) {
    constexpr uint32_t kDstTileElements = kCombineProloguePlanBytes / sizeof(int32_t);
    LocalTensor<int32_t> ubDst = CombineMakeUbTensor<int32_t>(
        ub_base, kCombineProloguePlanOffset, kDstTileElements);
    constexpr uint32_t ranks_per_server = ascend_moonep::kMoonEPDispatchRanksPerServer;
    const uint32_t first_local_rank = rank / ranks_per_server * ranks_per_server;
    const __gm__ bf16_t* local_hidden[ranks_per_server]{};
    for (uint32_t lane = 0; lane < ranks_per_server && first_local_rank + lane < R; ++lane) {
        local_hidden[lane] = GetPeerMteHidden(published_hidden, rank, first_local_rank + lane);
    }
    const __gm__ bf16_t* gathered_hidden = reinterpret_cast<const __gm__ bf16_t*>(workspace);
    const uint32_t tile_cap = CombineAccTileElements(H);
    const auto tile = CombineMakeBf16AccTile(ub_base, tile_cap);
    for (uint32_t token = tok_start; token < tok_end; ++token) {
        const uint64_t route_base = static_cast<uint64_t>(token) * K;
        for (uint32_t h = 0U; h < H; h += tile_cap) {
            const uint32_t elems = H - h < tile_cap ? H - h : tile_cap;
            bool first = true;
            for (uint32_t k = 0U; k < K;) {
                const uint32_t routes = K - k < kDstTileElements ? K - k : kDstTileElements;
                CombineCopyGmToUbForScalar(ubDst, dst + route_base + k, routes);
                for (uint32_t i = 0U; i < routes; ++i) {
                    const int32_t encoded = ubDst.GetValue(i);
                    if (encoded < 0) continue;
                    const uint32_t peer = CombineDecodeRank(encoded, NvS);
                    if (peer >= R) continue;
                    const uint32_t loff = CombineDecodeLoff(encoded, NvS);
                    const __gm__ bf16_t* peer_hidden = peer / ranks_per_server == rank / ranks_per_server
                        ? local_hidden[peer % ranks_per_server] : nullptr;
                    const __gm__ bf16_t* source_row = peer_hidden != nullptr
                        ? peer_hidden + static_cast<uint64_t>(loff) * H
                        : gathered_hidden + (route_base + k + i) * H;
                    CombineCopyGmToUb(tile.row, source_row + h, elems);
                    CombineAccumulateBf16Row(tile.acc, tile.tmp, tile.row, elems, first);
                    first = false;
                }
                k += routes;
            }
            if (first) Duplicate(tile.acc, 0.0f, static_cast<int32_t>(elems));
            CombineStoreAccAsBf16(output_sh + static_cast<uint64_t>(token) * H + h,
                                  tile.acc, tile.row, elems);
        }
    }
}

template <typename HiddenT>
__aicore__ void GatherAccumulatePhase(
    LocalTensor<uint8_t> ub_base,
    __gm__ HiddenT* published_hidden,
    GM_ADDR workspace,
    const __gm__ int32_t* dst,
    __gm__ HiddenT* output_sh,
    uint32_t S,
    uint32_t H,
    uint32_t K,
    uint32_t R,
    uint32_t NvS,
    uint32_t rank,
    uint32_t core_idx,
    uint32_t core_num) {
    if (H == 0U || K == 0U) return;
    const uintptr_t output_addr = reinterpret_cast<uintptr_t>(output_sh);
    uint32_t tok_start = 0;
    uint32_t tok_end = 0;
    CombineSplitRowPacks(output_addr, H * sizeof(HiddenT), S, core_num, core_idx, tok_start, tok_end);
    if (tok_start >= tok_end) {
        return;
    }

    const bool aligned_rows = ((H * sizeof(HiddenT)) | output_addr) % kCombineConflictBytes == 0U;
    if (!aligned_rows || K > kCombinePrologueMaxSrcs) {
        GatherAccumulateTiledPhase(ub_base, published_hidden, workspace, dst, output_sh,
            tok_start, tok_end, H, K, R, NvS, rank);
        return;
    }

    // Keep both aligned fast paths under their original UB/source limits.
    uint32_t batch_cap = kCombineUbHiddenRowBytes / (H * kCombinePrologueDbBytesPerElement);
    if (batch_cap > kCombineReduceBatchLimit) batch_cap = kCombineReduceBatchLimit;
    if (batch_cap >= 2U) {
        GatherAccumulateBatchedPhase(ub_base, published_hidden, workspace, dst,
            output_sh, tok_start, tok_end, H, K, R, NvS, rank, batch_cap);
        return;
    }

    const uint32_t row_bytes = CombineHiddenUbRowBytes(H);
    LocalTensor<HiddenT> row0 =
        CombineMakeUbTensor<HiddenT>(ub_base, 0, H);
    LocalTensor<HiddenT> row1 =
        CombineMakeUbTensor<HiddenT>(ub_base, row_bytes, H);
    LocalTensor<HiddenT> store0 =
        CombineMakeUbTensor<HiddenT>(ub_base, 2U * row_bytes, H);
    LocalTensor<HiddenT> store1 =
        CombineMakeUbTensor<HiddenT>(ub_base, 3U * row_bytes, H);
    LocalTensor<float> acc =
        CombineMakeUbTensor<float>(ub_base, 4U * row_bytes, H);
    LocalTensor<float> tmp = CombineMakeUbTensor<float>(
        ub_base, 4U * row_bytes + H * sizeof(float), H);

    constexpr uint32_t kDstUbCap =
        kCombineProloguePlanBytes / sizeof(int32_t);
    const uint32_t max_tok_window = kDstUbCap / K;
    if (max_tok_window == 0U) {
        return;
    }
    LocalTensor<int32_t> ubDst = CombineMakeUbTensor<int32_t>(
        ub_base, kCombineProloguePlanOffset, kDstUbCap);

    const __gm__ HiddenT* gathered_hidden = reinterpret_cast<const __gm__ HiddenT*>(
        workspace);
    constexpr uint32_t ranks_per_server = ascend_moonep::kMoonEPDispatchRanksPerServer;
    const uint32_t first_local_rank = rank / ranks_per_server * ranks_per_server;
    const __gm__ HiddenT* local_hidden[ranks_per_server]{};
    for (uint32_t lane = 0; lane < ranks_per_server && first_local_rank + lane < R; ++lane) {
        local_hidden[lane] = GetPeerMteHidden(published_hidden, rank, first_local_rank + lane);
    }

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    uint32_t store_stage = 0;
    bool ping_pending = false;
    bool pong_pending = false;
    bool preload_issued = false;

    uint32_t src_rank[kCombinePrologueMaxSrcs];
    uint32_t src_loff[kCombinePrologueMaxSrcs];
    uint32_t src_route[kCombinePrologueMaxSrcs];
    uint32_t n_src = 0;

    for (uint32_t win_start = tok_start; win_start < tok_end;
         win_start += max_tok_window) {
        uint32_t win_end = win_start + max_tok_window;
        if (win_end > tok_end) {
            win_end = tok_end;
        }
        if (ping_pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            ping_pending = false;
        }
        if (pong_pending) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            pong_pending = false;
        }
        preload_issued = false;

        const uint32_t win_elems = (win_end - win_start) * K;
        CombineCopyGmToUbForScalar(
            ubDst, dst + static_cast<uint64_t>(win_start) * K, win_elems);

        n_src = Phase3DecodeTokenSrcs(
            ubDst, 0, win_start, K, R, NvS,
            src_rank, src_loff, src_route);

        for (uint32_t token_id = win_start; token_id < win_end; ++token_id) {
            if (n_src == 0U) {
                Duplicate(acc, 0.0f, static_cast<int32_t>(H));
                PipeBarrier<PIPE_V>();
            } else {
                if (!preload_issued) {
                    if (ping_pending) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        ping_pending = false;
                    }
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    Phase3IssueHiddenLoad<HiddenT>(
                        row0, local_hidden, gathered_hidden,
                        src_rank[0], src_loff[0], src_route[0], H, rank,
                        EVENT_ID0);
                }
                preload_issued = false;

                int32_t cur = 0;
                for (uint32_t i = 0; i < n_src; ++i) {
                    TEventID cur_ev = cur == 0 ? EVENT_ID0 : EVENT_ID1;
                    LocalTensor<HiddenT> cur_row = cur == 0 ? row0 : row1;
                    WaitFlag<HardEvent::MTE2_V>(cur_ev);

                    uint32_t next_i = i + 1U;
                    if (next_i < n_src) {
                        int32_t next_buf = 1 - cur;
                        TEventID next_ev =
                            next_buf == 0 ? EVENT_ID0 : EVENT_ID1;
                        LocalTensor<HiddenT> next_row =
                            next_buf == 0 ? row0 : row1;
                        if (next_buf == 0 && ping_pending) {
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                            ping_pending = false;
                        } else if (next_buf == 1 && pong_pending) {
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                            pong_pending = false;
                        }
                        Phase3IssueHiddenLoad<HiddenT>(
                            next_row, local_hidden, gathered_hidden,
                            src_rank[next_i], src_loff[next_i],
                            src_route[next_i], H, rank, next_ev);
                    }

                    if (i == 0U) {
                        Cast(acc, cur_row, RoundMode::CAST_NONE,
                             static_cast<int32_t>(H));
                        SetFlag<HardEvent::V_MTE2>(cur_ev);
                        if (cur == 0) {
                            ping_pending = true;
                        } else {
                            pong_pending = true;
                        }
                    } else {
                        Cast(tmp, cur_row, RoundMode::CAST_NONE,
                             static_cast<int32_t>(H));
                        SetFlag<HardEvent::V_MTE2>(cur_ev);
                        if (cur == 0) {
                            ping_pending = true;
                        } else {
                            pong_pending = true;
                        }
                        Add(acc, acc, tmp, static_cast<int32_t>(H));
                    }
                    cur = 1 - cur;
                }
            }

            PipeBarrier<PIPE_V>();
            TEventID store_ev =
                store_stage == 0U ? EVENT_ID2 : EVENT_ID3;
            LocalTensor<HiddenT> store_row =
                store_stage == 0U ? store0 : store1;
            WaitFlag<HardEvent::MTE3_MTE2>(store_ev);
            Cast(store_row, acc, RoundMode::CAST_RINT, static_cast<int32_t>(H));
            SetFlag<HardEvent::V_MTE3>(store_ev);

            const uint32_t next_token = token_id + 1U;
            if (next_token < win_end) {
                n_src = Phase3DecodeTokenSrcs(
                    ubDst, (next_token - win_start) * K, next_token, K, R, NvS,
                    src_rank, src_loff, src_route);
                if (n_src > 0U) {
                    if (ping_pending) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                        ping_pending = false;
                    }
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    Phase3IssueHiddenLoad<HiddenT>(
                        row0, local_hidden, gathered_hidden,
                        src_rank[0], src_loff[0], src_route[0], H, rank,
                        EVENT_ID0);
                    preload_issued = true;
                }
            } else {
                n_src = 0;
            }

            WaitFlag<HardEvent::V_MTE3>(store_ev);
            CombineIssueUbToGm(
                output_sh + static_cast<uint64_t>(token_id) * H,
                store_row,
                H);
            SetFlag<HardEvent::MTE3_MTE2>(store_ev);
            store_stage ^= 1U;
        }
    }

    if (ping_pending) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    if (pong_pending) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
}


__forceinline__ __aicore__ LocalTensor<uint8_t> CombineSplitMakeUbBase() {
    LocalTensor<uint8_t> ub;
    ub.address_.logicPos = static_cast<uint8_t>(TPosition::VECIN);
    ub.address_.bufferAddr = 0;
    ub.address_.dataLen = kCombineUbBytes;
    return ub;
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void moonep_udma_combine_split_prologue(
    GM_ADDR hidden, GM_ADDR groups, GM_ADDR loffs, GM_ADDR counts,
    ascend_moonep::MoonEPUdmaCombineTilingData tiling) {
    // No SHMEM state or synchronizer is used. Each block completes its own
    // MTE3 credits, PIPE_ALL and DDR fence in PlanProloguePhase. Kernel completion
    // replaces the local AIV join before the next kernel publishes across ranks.
    PlanProloguePhase(
        CombineSplitMakeUbBase(), reinterpret_cast<__gm__ bf16_t*>(hidden),
        reinterpret_cast<const __gm__ int32_t*>(groups),
        reinterpret_cast<const __gm__ int32_t*>(loffs),
        reinterpret_cast<const __gm__ int32_t*>(counts),
        tiling.H, tiling.S * tiling.K, get_block_idx(), GetBlockNum());
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void moonep_udma_combine_split_gather(
    GM_ADDR hidden, GM_ADDR weights, GM_ADDR workspace,
    GM_ADDR dst, GM_ADDR output_sk, GM_ADDR output_sh,
    ascend_moonep::MoonEPUdmaCombineTilingData tiling, uint64_t ffts_addr) {
    util_set_ffts_config(ffts_addr);
    // Publish every rank's completed prologue before reading any peer.
    aclshmemx_barrier_all_vec();
    GatherToStagingPhase<bf16_t>(
        CombineSplitMakeUbBase(), reinterpret_cast<__gm__ bf16_t*>(hidden),
        reinterpret_cast<__gm__ float*>(weights),
        workspace, reinterpret_cast<const __gm__ int32_t*>(dst),
        reinterpret_cast<__gm__ float*>(output_sk), reinterpret_cast<const __gm__ bf16_t*>(output_sh),
        tiling.S, tiling.H, tiling.R, tiling.S * tiling.K, tiling.with_weights != 0U,
        tiling.rank, get_block_idx(), GetBlockNum());
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void moonep_udma_combine_split_reduce(
    GM_ADDR hidden, GM_ADDR workspace, GM_ADDR dst, GM_ADDR output_sh,
    ascend_moonep::MoonEPUdmaCombineTilingData tiling) {
    // GetPeerMteHidden reads the runtime's symmetric heap mapping only; this
    // phase does not call any SHMEM collective, quiet or core synchronizer.
    GatherAccumulatePhase<bf16_t>(
        CombineSplitMakeUbBase(), reinterpret_cast<__gm__ bf16_t*>(hidden),
        workspace, reinterpret_cast<const __gm__ int32_t*>(dst),
        reinterpret_cast<__gm__ bf16_t*>(output_sh),
        tiling.S, tiling.H, tiling.K, tiling.R, tiling.S * tiling.K,
        tiling.rank, get_block_idx(), GetBlockNum());
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void moonep_udma_combine_split_exit_barrier(uint64_t ffts_addr) {
    util_set_ffts_config(ffts_addr);
    // Protect published data until every rank finishes its same-server reads.
    aclshmemx_barrier_all_vec();
}

// ============================================================
// Host-side launcher (C-linkage)
// ============================================================

extern "C" __attribute__((visibility("default")))
void moonep_udma_combine_kernel_do(
    void* stream,
    uint8_t* hidden_nvsh,
    uint8_t* route_weights_nvs,
    uint8_t* dst,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* output_sh,
    uint8_t* output_sk,
    uint8_t* local_workspace,
    uint8_t* tiling_host)
{
    auto* td = reinterpret_cast<ascend_moonep::MoonEPUdmaCombineTilingData*>(tiling_host);
    // Same FFTS lookup as the SHMEM stream barrier launcher. A5 may return
    // zero; both collective kernels initialize it independently.
    const uint64_t ffts_addr = shmemx_get_ffts_config();
    const uint32_t local_aivs = ascend_moonep::RankUrmaLocalAivs(stream, td->block_dim);
    const uint32_t collective_aivs = ascend_moonep::RankUrmaCollectiveAivs(td->block_dim);
    moonep_udma_combine_split_prologue<<<local_aivs, nullptr, stream>>>(
        hidden_nvsh, dup_groups, dup_loffs, dup_counts, *td);
    moonep_udma_combine_split_gather<<<collective_aivs, nullptr, stream>>>(
        hidden_nvsh, route_weights_nvs, local_workspace,
        dst, output_sk, output_sh, *td, ffts_addr);
    moonep_udma_combine_split_reduce<<<local_aivs, nullptr, stream>>>(
        hidden_nvsh, local_workspace, dst, output_sh, *td);
    moonep_udma_combine_split_exit_barrier<<<collective_aivs, nullptr, stream>>>(ffts_addr);
}
