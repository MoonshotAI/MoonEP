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

#include "ascend_moonep/kernels/rank_urma_schedule.h"
#include "ascend_moonep/kernels/types.h"

// The Python extension only needs the three topology queries. The A5 kernel
// library compiles this source before Dispatch and Combine in one unity TU.
#if defined(USE_SIMT) && defined(ASCEND_MOONEP_UDMA)
#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
#define MOONEP_RANK_URMA_INLINE static __forceinline__ __host__ __aicore__
#else
#define MOONEP_RANK_URMA_INLINE static inline
#endif
#else
#define MOONEP_RANK_URMA_INLINE
#endif

namespace ascend_moonep {

MOONEP_RANK_URMA_INLINE bool UseRankUrmaStripe(uint32_t ranks) {
    return ranks >= kMoonEPDispatchRanksPerServer &&
        ranks % kMoonEPDispatchRanksPerServer == 0;
}

MOONEP_RANK_URMA_INLINE bool SupportsRankUrma(uint32_t ranks) {
    return ranks != 0 && (ranks <= kMoonEPDispatchRanksPerServer ||
        (ranks <= kRankUrmaMaxGroupWidth && ranks % 2 == 0) ||
        UseRankUrmaStripe(ranks));
}

MOONEP_RANK_URMA_INLINE uint32_t RankUrmaGroupWidth(uint32_t ranks) {
    if (ranks <= kRankUrmaMaxGroupWidth) {
        return ranks;
    }
    return ranks % kRankUrmaMaxGroupWidth == 0
        ? kRankUrmaMaxGroupWidth : kMoonEPDispatchRanksPerServer;
}

#if defined(USE_SIMT) && defined(ASCEND_MOONEP_UDMA)
// Collective width is a WORLD contract; never derive it from a local stream.
MOONEP_RANK_URMA_INLINE uint32_t RankUrmaCollectiveAivs(uint32_t requested) {
    return requested == 0U || requested > kMoonEPAivNum ? kMoonEPAivNum : requested;
}

// Only local work may expand beyond the collective width. An unknown stream
// quota cannot justify a wider launch. Zero denotes a legacy caller.
static inline uint32_t RankUrmaLocalAivs(void* stream, uint32_t requested) {
    const uint32_t budget = requested == 0U ? kMoonEPAivNum : requested;
    uint32_t limit = 0;
    if (aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &limit) != ACL_SUCCESS || !limit) {
        return RankUrmaCollectiveAivs(budget);
    }
    return limit < budget ? limit : budget;
}

// Keep the original signal lanes. Pair complete groups only, so no owner
// needs a phantom peer or a special tail synchronization protocol.
MOONEP_RANK_URMA_INLINE uint32_t RankUrmaGroupsPerWave(uint32_t ranks, uint32_t workers) {
    const uint32_t pair = 2U * RankUrmaGroupWidth(ranks);
    return pair != 0U && workers >= pair && ranks % pair == 0U ? 2U : 1U;
}

// A single group uses the global rank as its lane. Multiple groups take
// half their peers from each half of the world, with one owner per lane.
MOONEP_RANK_URMA_INLINE uint32_t RankUrmaGroupLane(uint32_t rank, uint32_t ranks) {
    const uint32_t width = RankUrmaGroupWidth(ranks);
    if (ranks == width) {
        return rank;
    }
    const uint32_t half_world = ranks / 2;
    const uint32_t half_width = width / 2;
    return rank / half_world * half_width + rank % half_width;
}

MOONEP_RANK_URMA_INLINE uint32_t RankUrmaGroupPeer(
    uint32_t rank, uint32_t ranks, uint32_t round, uint32_t peer_lane, bool incoming) {
    const uint32_t width = RankUrmaGroupWidth(ranks);
    if (ranks == width) {
        return peer_lane;
    }
    const uint32_t half_world = ranks / 2;
    const uint32_t half_width = width / 2;
    const uint32_t groups = ranks / width;
    const uint32_t group = rank % half_world / half_width;
    const uint32_t shift = incoming ? groups - round : round;
    const uint32_t peer_group = (group + shift) % groups;
    return peer_lane / half_width * half_world +
        peer_group * half_width + peer_lane % half_width;
}

namespace udma {

constexpr uint32_t kRankUrmaWqeBatchSize = 128;
constexpr uint32_t kRankUrmaDrainWqes = 4096;

// Drain after a signaled submit, never while WQEs are staged in UB.
static __aicore__ inline void DrainRankUrmaWindow(
    int32_t peer, uint32_t qp, uint32_t& pending, uint32_t posted, uint32_t limit = kRankUrmaDrainWqes) {
    pending += posted;
    if (pending >= limit) {
        aclshmemx_udma_qp_quiet(peer, qp);
        pending = 0;
    }
}

static __aicore__ inline void CompareRankRange(
    AscendC::LocalTensor<uint8_t> mask, AscendC::LocalTensor<int32_t> scratch,
    AscendC::LocalTensor<int32_t> destinations, int32_t lower, int32_t upper, uint32_t count) {
    auto upper_mask = scratch.ReinterpretCast<uint8_t>();
    AscendC::Compares(mask, destinations, lower, AscendC::CMPMODE::GE, count);
    AscendC::Compares(upper_mask, destinations, upper, AscendC::CMPMODE::LT, count);
    AscendC::PipeBarrier<PIPE_V>();
    auto mask_words = mask.ReinterpretCast<uint16_t>();
    AscendC::And(mask_words, mask_words, upper_mask.ReinterpretCast<uint16_t>(), count / 16);
}

}  // namespace udma
#endif

#undef MOONEP_RANK_URMA_INLINE

}  // namespace ascend_moonep
