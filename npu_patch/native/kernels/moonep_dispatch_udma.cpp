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

// Scatter hidden via MTE within a server and multi-QP UDMA between servers.
// Weights are scattered directly to the destination rank's
// weights_buf by SIMT threads. DispatchEpilogue expands duplicates in place on
// hidden_buf; QP signals use a dedicated sync_buffer.
//
// Each token AIV owns one lane of a logical group. Spare AIVs can issue
// a second group concurrently, without allocating additional signal slots.

#include "kernel_operator.h"
#include "ascend_moonep/kernels/rank_urma_schedule.h"
#include "ascend_moonep/kernels/types.h"
#include "ascend_moonep/kernels/launch.h"
#include "shmem.h"
#include "device/shmem_def.h"
#include "simt_api/device_sync_functions.h"

namespace DispatchMoonep {

// All ranks grant credit at the same depth. A lower local quota may reduce
// the number of issuers, but must never change the peer protocol.
struct RankDispatchSchedule {
    uint32_t credit_depth;
    uint32_t issue_groups;
    uint32_t issue_aivs;
    uint32_t expand_aivs;
};

constexpr uint32_t kDispatchSlowWindowBytes = 4U * 1024U * 1024U;
constexpr uint32_t kDispatchFastWindowBytes = 3U * kDispatchSlowWindowBytes;

static inline RankDispatchSchedule RankDispatchScheduleFor(
    uint32_t ranks, uint32_t collective, uint32_t local, uint64_t routes, uint32_t row_bytes, bool weighted)
{
    const uint32_t width = ascend_moonep::RankUrmaGroupWidth(ranks);
    const uint32_t depth = ascend_moonep::RankUrmaGroupsPerWave(ranks, collective);
    // Extra issuers overlap successive peer rounds even for narrow rows.
    // In a single wave prefer the fused weight pass for a small payload.
    constexpr uint64_t pair_bytes = kDispatchFastWindowBytes + kDispatchSlowWindowBytes;
    const bool overlap = ranks > depth * width || routes * row_bytes > ranks * pair_bytes;
    const bool parallel = depth > 1U && (!weighted || (overlap && local >= 3U * width));
    const uint32_t issue = parallel && weighted ? local : collective;
    const uint32_t expand = routes >= 8192U && local > collective ? local : collective;
    return {depth, parallel ? depth : 1U, issue, expand};
}

// At 128 ranks each 64-rank frame contains eight 8-rank nodes. Dispatch
// visits one 4x4 tile per group, four consecutive groups per target frame.
constexpr uint32_t kDispatchRanksPerFrame = 64;
constexpr uint32_t kDispatchTileSide = 4;
constexpr uint32_t kDispatchGroupsPerFrame = kDispatchRanksPerFrame / ascend_moonep::kRankUrmaMaxGroupWidth;
static_assert(kDispatchTileSide * kDispatchTileSide == ascend_moonep::kRankUrmaMaxGroupWidth);
static_assert(kDispatchTileSide * 2 == ascend_moonep::kMoonEPDispatchRanksPerServer);
static_assert(kDispatchGroupsPerFrame == 4);

__forceinline__ __aicore__ uint32_t RankUrmaDispatchLane(uint32_t rank, uint32_t ranks)
{
    if (ranks != 2 * kDispatchRanksPerFrame) {
        return ascend_moonep::RankUrmaGroupLane(rank, ranks);
    }
    constexpr uint32_t node_width = ascend_moonep::kMoonEPDispatchRanksPerServer;
    const uint32_t row = (rank % kDispatchRanksPerFrame) / node_width;
    const uint32_t column = rank % node_width;
    return row % kDispatchTileSide * kDispatchTileSide + column % kDispatchTileSide;
}

__forceinline__ __aicore__ uint32_t RankUrmaDispatchPeer(
    uint32_t rank, uint32_t ranks, uint32_t round, uint32_t peer_lane, bool incoming)
{
    if (ranks != 2 * kDispatchRanksPerFrame) {
        return ascend_moonep::RankUrmaGroupPeer(rank, ranks, round, peer_lane, incoming);
    }
    constexpr uint32_t node_width = ascend_moonep::kMoonEPDispatchRanksPerServer;
    const uint32_t frame = rank / kDispatchRanksPerFrame;
    const uint32_t row = (rank % kDispatchRanksPerFrame) / node_width;
    const uint32_t column = rank % node_width;
    const uint32_t side = column / kDispatchTileSide;
    const uint32_t subround = round % kDispatchGroupsPerFrame;
    const uint32_t peer_side = side ^ (subround % 2U);
    const uint32_t peer_row_block = (row / kDispatchTileSide) ^ (subround / 2U);
    // The frame XOR uses the original sender's side in both directions.
    const uint32_t peer_frame = frame ^ (incoming ? peer_side : side) ^ (round / kDispatchGroupsPerFrame);
    const uint32_t peer_row = peer_row_block * kDispatchTileSide + peer_lane / kDispatchTileSide;
    const uint32_t peer_column = peer_side * kDispatchTileSide + peer_lane % kDispatchTileSide;
    return peer_frame * kDispatchRanksPerFrame + peer_row * node_width + peer_column;
}

constexpr uint32_t kUdmaWqeBatchSize = ascend_moonep::udma::kRankUrmaWqeBatchSize;
constexpr uint32_t kUdmaWqeBytes = 64;
// Perf path uses QP0/1/2/4 by runtime count; transport QP3/QP5 stay idle, slot 5 is the peer credit.
constexpr uint32_t kMaxCreatedUdmaQpCount = ascend_moonep::kRankUrmaSignalSlots;
constexpr uint32_t kMaxActiveUdmaQpCount = 4;
constexpr uint32_t kActiveUdmaQpIndices[kMaxActiveUdmaQpCount] = {0, 1, 2, 4};
constexpr uint32_t kPeerCreditFlagSlot = 5;
static_assert(kActiveUdmaQpIndices[kMaxActiveUdmaQpCount - 1] < kMaxCreatedUdmaQpCount);
static_assert(kPeerCreditFlagSlot < kMaxCreatedUdmaQpCount);
static_assert(kPeerCreditFlagSlot > kActiveUdmaQpIndices[kMaxActiveUdmaQpCount - 1]);

// Data puts always use Relax Order: defer produces no cqe, submit/immediate does.
// CQEs from submit/immediate are reclaimed together at the current peer completion phase.
// Flag puts alone use Strong Order (see PublishPeerCompletionSignal).
// aclshmemx_udma_op_config_t is visible only in the device compile pass (shmem.h
// guards it with __CCE_AICORE__); these constants are used only inside __aicore__
// functions, so guard them identically to avoid host-pass instantiation failures.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kUdmaDataRoNoCqeConfig{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kUdmaDataRoCqeConfig{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kUdmaSyncSoCqeConfig{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

// UB allocation
constexpr uint32_t kUdmaWqeScratchBytes = kUdmaWqeBatchSize * kUdmaWqeBytes;
// One SIMT thread block maps to one 512B weight GM conflict window.
constexpr uint32_t kWeightGmConflictGroupBytes = 512;
constexpr uint32_t kWeightsPerGmConflictGroup = kWeightGmConflictGroupBytes / sizeof(float);
constexpr uint32_t kWeightSimtThreadCount = kWeightsPerGmConflictGroup;
// Epilogue metadata tile stays a fixed 16KiB, independent of Weight slot size.
constexpr uint32_t kMteUbBytes          = 16 * 1024;
constexpr uint32_t kLocalCopyTileBytes  = 16 * 1024;
constexpr uint32_t kLocalCopyBufferBytes = 24 * 1024;
constexpr uint32_t kLocalCopyWideBufferBytes = 30 * 1024;
constexpr uint32_t kMaxHiddenRowBytes = 128 * 1024;
constexpr uint32_t kSlotChunkCount = 8192;
constexpr uint32_t kSlotTensorBytes = kSlotChunkCount * sizeof(int32_t);
constexpr uint32_t kSlotCompareMaskBytes = ((kSlotChunkCount / 8 + 31) / 32) * 32;
constexpr uint32_t kSlotSelectUbBytes = 4 * kSlotTensorBytes + kSlotCompareMaskBytes;
constexpr uint32_t kDuplicateHiddenStageBytes = 65504;
constexpr uint32_t kDuplicateHiddenStagingBytes = 2 * kDuplicateHiddenStageBytes;
constexpr uint32_t kDuplicateGroupFields = 3;
constexpr uint32_t kDuplicateGroupStagingBytes = kMteUbBytes;
constexpr uint32_t kDuplicateLoffStagingBytes = kLocalCopyTileBytes;
constexpr uint32_t kDuplicateGroupsPerTile =
    kDuplicateGroupStagingBytes / (kDuplicateGroupFields * sizeof(int32_t));
constexpr uint32_t kAivUbCapacityBytes = 192 * 1024;
constexpr int64_t kPeerSyncFlagBytes = ascend_moonep::kRankUrmaSignalBytes;
constexpr int64_t kPeerSyncSlotBytes = kMaxCreatedUdmaQpCount * kPeerSyncFlagBytes;
constexpr int64_t kRankSyncSlotBytes = ascend_moonep::kRankUrmaSyncBytesPerRank;
static_assert(kPeerSyncFlagBytes >= sizeof(uint64_t));
static_assert(kPeerSyncFlagBytes % sizeof(uint64_t) == 0);
static_assert(kWeightGmConflictGroupBytes % sizeof(float) == 0);
static_assert(kWeightSimtThreadCount == 128);
static_assert(kDuplicateHiddenStagingBytes <= kSlotSelectUbBytes);
// SIMT VF also needs the framework-reserved 8KiB immediate data UB.
static_assert(kUdmaWqeScratchBytes + kMteUbBytes + kLocalCopyWideBufferBytes + kSlotSelectUbBytes <=
    kAivUbCapacityBytes - 8 * 1024);

// Alignment of the routes processed per chunk.
constexpr uint32_t kVectorSlotSelectCountAlign = 64;
// hidden is moved as raw BF16 bytes; row width and nominal byte count derive from DataType.
using DataType = uint16_t;

__aicore__ inline uint32_t LocalCopyBufferBytes(uint32_t row_bytes)
{
    // The wider banks are useful only when they fit more aligned rows per bank
    // or enable ping-pong. Neither the selector nor these banks scale with R.
    const uint32_t stride = (row_bytes + 31U) & ~31U;
    constexpr uint32_t normal_bank = kLocalCopyBufferBytes / 2U;
    constexpr uint32_t wide_bank = kLocalCopyWideBufferBytes / 2U;
    return wide_bank / stride > normal_bank / stride
        ? kLocalCopyWideBufferBytes : kLocalCopyBufferBytes;
}

// Dispatch PUT thresholds for the two QPs in the 3:1 chunk schedule. Drain
// after the signaled batch, so these byte thresholds can be exceeded by a batch.
__aicore__ inline uint32_t DispatchDrainLimit(uint32_t row_bytes, uint32_t window_bytes)
{
    const uint32_t rows = (window_bytes - 1U) / row_bytes + 1U;
    constexpr uint32_t cap = ascend_moonep::udma::kRankUrmaDrainWqes;
    return rows < cap ? rows : cap;
}
// The existing profile ABI times whole phases, with no hot-path cost normally.
template <bool Profile>
__forceinline__ __aicore__ uint64_t UdmaProfileStart() {
    if constexpr (Profile) {
        return AscendC::GetSystemCycle();
    }
    return 0;
}

// In 2-QP mode, three chunks go to QP0 and every fourth to QP1.
__aicore__ inline uint32_t GetChunkQpSlot(int64_t chunk_index, uint32_t active_qp_count)
{
    // 3:1 weighted split only in 2-QP mode; other modes keep the uniform round-robin.
    if (active_qp_count == 2) {
        return chunk_index % 4 == 3 ? 1U : 0U;
    }
    return static_cast<uint32_t>(chunk_index % active_qp_count);
}

// Each (active AIV, QP) completion flag owns a dedicated 512B cacheline.
__aicore__ inline __gm__ uint64_t *GetPeerCompletionFlag(
    int32_t src_rank, uint32_t peer_rank_index, uint32_t qp_idx, __gm__ uint8_t *sync_buffer)
{
    return reinterpret_cast<__gm__ uint64_t *>(
        sync_buffer +
        static_cast<int64_t>(src_rank) * kRankSyncSlotBytes +
        static_cast<int64_t>(peer_rank_index) * kPeerSyncSlotBytes +
        qp_idx * kPeerSyncFlagBytes);
}

// Each active AIV's peer credit owns a dedicated 512B cacheline (slot 5).
__aicore__ inline __gm__ uint64_t *GetPeerCreditFlag(
    int32_t src_rank, uint32_t peer_rank_index, __gm__ uint8_t *sync_buffer)
{
    return reinterpret_cast<__gm__ uint64_t *>(
        sync_buffer +
        static_cast<int64_t>(src_rank) * kRankSyncSlotBytes +
        static_cast<int64_t>(peer_rank_index) * kPeerSyncSlotBytes +
        kPeerCreditFlagSlot * kPeerSyncFlagBytes);
}

// The credit encodes both kernel round and group generation, so async peers never consume a stale value.
__aicore__ inline uint64_t GetPeerCreditToken(uint64_t magic, uint32_t group, uint32_t group_count)
{
    return magic * (static_cast<uint64_t>(group_count) + 1U) + group + 1U;
}

__aicore__ inline void CopyLocalBytes(GM_ADDR destination_gm, GM_ADDR source_gm, int64_t bytes,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &copy_buffer)
{
    AscendC::LocalTensor<uint8_t> local_tensor = copy_buffer.Get<uint8_t>();
    AscendC::GlobalTensor<uint8_t> source_tensor;
    AscendC::GlobalTensor<uint8_t> destination_tensor;
    source_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source_gm), bytes);
    destination_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(destination_gm), bytes);

    for (int64_t copied_bytes = 0; copied_bytes < bytes; copied_bytes += kLocalCopyTileBytes) {
        int64_t current_tile_bytes = bytes - copied_bytes;
        if (current_tile_bytes > static_cast<int64_t>(kLocalCopyTileBytes)) {
            current_tile_bytes = kLocalCopyTileBytes;
        }
        AscendC::DataCopyPadExtParams<uint8_t> pad_parameters {false, 0, 0, 0};
        AscendC::DataCopyExtParams copy_parameters {
            1, static_cast<uint32_t>(current_tile_bytes), 0, 0, 0};
        AscendC::DataCopyPad(local_tensor, source_tensor[copied_bytes], copy_parameters, pad_parameters);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(destination_tensor[copied_bytes], local_tensor, copy_parameters);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void DispatchSplitRange(int64_t total, int64_t part_count, int64_t part_index,
    int64_t &range_begin, int64_t &range_end)
{
    const int64_t base_count = total / part_count;
    const int64_t remainder = total - base_count * part_count;
    range_begin = part_index * base_count + (part_index < remainder ? part_index : remainder);
    range_end = range_begin + base_count + (part_index < remainder ? 1 : 0);
}

// Split the source routes in 512B groups. Remote offsets instead come from dst.
__aicore__ inline void DispatchSplitWeightRange(int64_t total, int64_t part_count, int64_t part_index,
    int64_t &range_begin, int64_t &range_end)
{
    const int64_t group_size = static_cast<int64_t>(kWeightsPerGmConflictGroup);
    const int64_t group_count = (total + group_size - 1) / group_size;
    int64_t group_begin = 0;
    int64_t group_end = 0;
    DispatchSplitRange(group_count, part_count, part_index, group_begin, group_end);
    range_begin = group_begin * group_size;
    range_end = group_end * group_size;
    if (range_begin > total) {
        range_begin = total;
    }
    if (range_end > total) {
        range_end = total;
    }
}

__aicore__ inline void CopyGmInt32ToUb(AscendC::LocalTensor<int32_t> destination_ub,
    __gm__ int32_t *source_gm, uint32_t element_count)
{
    AscendC::GlobalTensor<int32_t> source_tensor;
    source_tensor.SetGlobalBuffer(source_gm, element_count);
    AscendC::DataCopyParams copy_parameters {
        1, static_cast<uint16_t>(element_count * sizeof(int32_t)), 0, 0};
    AscendC::DataCopyPad(
        destination_ub, source_tensor, copy_parameters, AscendC::DataCopyPadParams {});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
}

__aicore__ inline void CopyGmBytesToUb(AscendC::LocalTensor<uint8_t> destination_ub,
    GM_ADDR source_gm, uint32_t bytes, AscendC::TEventID event_id)
{
    AscendC::GlobalTensor<uint8_t> source_tensor;
    source_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source_gm), bytes);
    AscendC::DataCopyPadExtParams<uint8_t> pad_parameters {false, 0, 0, 0};
    AscendC::DataCopyExtParams copy_parameters {1, bytes, 0, 0, 0};
    AscendC::DataCopyPad(destination_ub, source_tensor, copy_parameters, pad_parameters);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);
}

__aicore__ inline void IssueUbBytesToGm(GM_ADDR destination_gm,
    AscendC::LocalTensor<uint8_t> source_ub, uint32_t bytes)
{
    AscendC::GlobalTensor<uint8_t> destination_tensor;
    destination_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(destination_gm), bytes);
    AscendC::DataCopyExtParams copy_parameters {1, bytes, 0, 0, 0};
    AscendC::DataCopyPad(destination_tensor, source_ub, copy_parameters);
}

__aicore__ inline uint32_t ActiveQps(int32_t ranks)
{
    const uint32_t count = ranks == 1 ? 1U : aclshmemi_udma_qp_info_fetch()->qp_num;
    if (count == kMaxCreatedUdmaQpCount) return kMaxActiveUdmaQpCount;
    return count < kMaxActiveUdmaQpCount ? count : 0U;
}

// The self slots supply immutable SO payloads to all groups sharing a lane.
// Publish them before the existing input WORLD join, once per logical lane.
__aicore__ inline void PrepareTokenScatterPeerSignals(__gm__ uint8_t *sync_buffer, uint64_t magic,
    uint32_t width, uint32_t active_qps)
{
    const uint32_t lane = AscendC::GetBlockIdx();
    if (lane < width) {
        const int32_t rank = aclshmem_my_pe();
        for (uint32_t i = 0; i < active_qps; ++i) {
            auto* signal = GetPeerCompletionFlag(rank, lane, kActiveUdmaQpIndices[i], sync_buffer);
            *signal = magic;
            dcci_cacheline(reinterpret_cast<__gm__ uint8_t *>(signal));
        }
    }
    aclshmemx_barrier_all_vec();
}

// Each active AIV polls only the credit its current target peer published for this source rank.
__aicore__ inline void WaitPeerCredit(uint32_t group, int32_t dst_rank,
    int32_t current_rank, uint32_t current_rank_index, uint64_t magic,
    uint32_t group_count, __gm__ uint8_t *sync_buffer)
{
    // self consumes no remote UDMA receive resources, so no remote credit wait is needed.
    if (dst_rank == current_rank) {
        return;
    }
    const uint64_t credit_token = GetPeerCreditToken(magic, group, group_count);
    aclshmem_uint64_wait_until(
        GetPeerCreditFlag(dst_rank, current_rank_index, sync_buffer), ACLSHMEM_CMP_EQ, credit_token);
}

// The receiver polls only the dedicated completion cachelines of the current incoming peer.
__aicore__ inline void WaitPeerCompletionSignal(int32_t incoming_peer,
    uint32_t current_rank_index, uint64_t magic, uint32_t active_qp_count,
    __gm__ uint8_t *sync_buffer)
{
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        aclshmem_uint64_wait_until(
            GetPeerCompletionFlag(incoming_peer, current_rank_index, qp_idx, sync_buffer),
            ACLSHMEM_CMP_EQ, magic);
    }
}

// Use the same completion slots for local MTE and cross-server UDMA.
__aicore__ inline void PublishPeerCompletionSignal(int32_t dst_rank,
    int32_t current_rank, uint32_t group_rank_index, uint32_t active_qp_count, bool mte_peer,
    __gm__ uint8_t *sync_buffer, __ubuf__ uint8_t *udma_wqe_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer)
{
    if (dst_rank == current_rank) {
        return;
    }
    // Cross-server SO puts make the corresponding QP's RO data puts visible.
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        __gm__ uint64_t *signal_flag = GetPeerCompletionFlag(
            current_rank, group_rank_index, qp_idx, sync_buffer);

        if (mte_peer) {
            auto remote_flag = aclshmem_ptr(signal_flag, dst_rank);
            CopyLocalBytes(reinterpret_cast<GM_ADDR>(remote_flag),
                reinterpret_cast<GM_ADDR>(signal_flag), kPeerSyncFlagBytes, local_copy_buffer);
        } else {
            aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kUdmaSyncSoCqeConfig>(
                signal_flag, signal_flag, reinterpret_cast<__ubuf__ uint64_t *>(udma_wqe_buffer),
                1, dst_rank, qp_idx, EVENT_ID0);
        }
    }
}

// After seeing completion, this AIV grants credit to the next incoming peer via its own credit cacheline.
__aicore__ inline void PublishNextPeerCredit(uint32_t next_group,
    int32_t current_rank, int32_t world_size, uint32_t group_rank_index,
    uint64_t magic, uint32_t group_count, __gm__ uint8_t *sync_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer)
{
    const int32_t next_peer = RankUrmaDispatchPeer(
        current_rank, world_size, next_group, group_rank_index, true);
    // self's local copy uses no remote receive resources; no cross-rank credit publish is needed.
    if (next_peer == current_rank) {
        return;
    }

    constexpr uint32_t credit_word_count = kPeerSyncFlagBytes / sizeof(uint64_t);
    const uint64_t next_credit_token = GetPeerCreditToken(magic, next_group, group_count);
    // Reuse the local copy UB to build the credit cacheline, avoiding a dedicated buffer.
    AscendC::LocalTensor<uint64_t> credit_local = local_copy_buffer.Get<uint64_t>();
    // Send the full 512B cacheline to avoid read/write conflicts with neighboring peers' sync bits during remote polling.
    for (uint32_t i = 0; i < credit_word_count; ++i) {
        credit_local.SetValue(i, i == 0U ? next_credit_token : 0U);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    __gm__ uint64_t *local_credit = GetPeerCreditFlag(current_rank, group_rank_index, sync_buffer);
    __gm__ uint64_t *remote_credit = reinterpret_cast<__gm__ uint64_t *>(
        aclshmem_ptr(local_credit, next_peer));
    AscendC::GlobalTensor<uint64_t> remote_credit_tensor;
    remote_credit_tensor.SetGlobalBuffer(remote_credit, credit_word_count);
    AscendC::DataCopy(remote_credit_tensor, credit_local, credit_word_count);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

// Each active AIV completes its current peer and releases the next round.
__aicore__ inline void CompleteTokenScatterPeerWithSignal(uint32_t group, uint32_t depth, int32_t dst_rank,
    int32_t current_rank, int32_t world_size, uint32_t group_rank_index,
    uint32_t current_rank_index, uint64_t magic, uint32_t active_qp_count,
    bool mte_peer, __gm__ uint8_t *sync_buffer,
    __ubuf__ uint8_t *udma_wqe_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer)
{
    const uint32_t active_aiv_count = ascend_moonep::RankUrmaGroupWidth(world_size);
    const uint32_t group_count = static_cast<uint32_t>(world_size) / active_aiv_count;
    if (mte_peer && dst_rank != current_rank) {
        // The receiver may consume the hidden rows as soon as it sees the signal.
        aclshmemx_mte_quiet();
    }
    PublishPeerCompletionSignal(
        dst_rank, current_rank, group_rank_index, active_qp_count, mte_peer,
        sync_buffer, udma_wqe_buffer, local_copy_buffer);

    // Retire outgoing CQEs before waiting on the incoming peer. Completion
    // was already published, so the one-sided drain needs no peer AIV action.
    if (dst_rank != current_rank && !mte_peer) {
        for (uint32_t qp_i = 0; qp_i < active_qp_count; ++qp_i) {
            aclshmemx_udma_qp_quiet(dst_rank, kActiveUdmaQpIndices[qp_i]);
        }
    }

    // This AIV's index determines the incoming source peer; the current rank's in-group
    // index determines the completion slot the remote sender uses.
    const int32_t incoming_peer = RankUrmaDispatchPeer(
        current_rank, world_size, group, group_rank_index, true);
    WaitPeerCompletionSignal(
        incoming_peer, current_rank_index, magic, active_qp_count, sync_buffer);

    if (group + depth < group_count) {
        PublishNextPeerCredit(
            group + depth, current_rank, world_size, group_rank_index, magic, group_count,
            sync_buffer, local_copy_buffer);
    }
}

__aicore__ inline __gm__ uint8_t *GetPeerMteWindow(
    __gm__ uint8_t *local, uint32_t rank, uint32_t peer)
{
    constexpr auto ranks_per_server = ascend_moonep::kMoonEPDispatchRanksPerServer;
    if (peer == rank) {
        return local;
    }
    if (rank / ranks_per_server != peer / ranks_per_server ||
        aclshmemi_get_state()->p2p_device_heap_base[peer] == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<__gm__ uint8_t *>(aclshmem_ptr(local, static_cast<int32_t>(peer)));
}

// Caller supplies an MTE-accessible window and publishes completion after
// the MTE writes are visible to peers.
__aicore__ inline void CopySelectedHiddenMte(
    AscendC::LocalTensor<int32_t> selected_routes, AscendC::LocalTensor<int32_t> destinations,
    uint32_t selected_count, int64_t chunk_start, int32_t rank_base, int64_t topk, uint32_t row_bytes,
    __gm__ uint8_t *hidden, __gm__ uint8_t *receive_window,
    AscendC::LocalTensor<uint8_t> staging, uint32_t staging_bytes)
{
    if (selected_count == 0) {
        return;
    }
    const uint32_t stride = (row_bytes + 31U) & ~31U;
    const bool double_buffer = stride <= staging_bytes / 2U;
    const uint32_t bank_bytes = double_buffer ? staging_bytes / 2U : staging_bytes;
    const uint32_t rows_per_batch = bank_bytes / stride;
    AscendC::GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(hidden);
    dst.SetGlobalBuffer(receive_window);
    // UB rows need a 32B stride, but GM rows remain packed. UB->GM DataCopyPad
    // discards the padding and stores only row_bytes, including for H % 16 == 8.
    const AscendC::DataCopyExtParams copy{1, row_bytes, 0, 0, 0};
    const AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t bank = 0;
    for (uint32_t first = 0; first < selected_count; first += rows_per_batch) {
        const uint32_t remaining = selected_count - first;
        const uint32_t count = remaining < rows_per_batch ? remaining : rows_per_batch;
        const AscendC::TEventID event = bank == 0 ? EVENT_ID0 : EVENT_ID1;
        auto buffer = staging[bank * bank_bytes];
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        for (uint32_t row = 0; row < count; ++row) {
            const int64_t route = selected_routes.GetValue(first + row);
            AscendC::DataCopyPad(buffer[row * stride], src[(route / topk) * row_bytes], copy, pad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event);
        for (uint32_t row = 0; row < count; ++row) {
            const int64_t route = selected_routes.GetValue(first + row);
            const int64_t offset = destinations.GetValue(route - chunk_start) - rank_base;
            AscendC::DataCopyPad(dst[offset * row_bytes], buffer[row * stride], copy);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        bank ^= static_cast<uint32_t>(double_buffer);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

// Phase 1: vector-select the primary dst and scatter the hidden rows.
template <bool Profile>
__aicore__ inline uint64_t DispatchScatterToken(
    GM_ADDR hidden_gm,
    GM_ADDR dst_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR sync_buffer_gm,
    int64_t route_count, int64_t hidden_dim, int64_t num_topk, uint64_t magic,
    uint32_t active_qp_count, uint32_t copy_buffer_bytes, DispatchMoonep::RankDispatchSchedule schedule,
    uint64_t &wqe_submit_packets,
    __ubuf__ uint8_t *udma_wqe_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &slot_select_buffer)
{
    __gm__ uint8_t *hidden = reinterpret_cast<__gm__ uint8_t *>(hidden_gm);
    __gm__ int32_t *encoded_destinations = reinterpret_cast<__gm__ int32_t *>(dst_gm);
    const uint32_t hidden_row_bytes = static_cast<uint32_t>(hidden_dim * sizeof(DataType));
    __gm__ uint8_t *hidden_window = reinterpret_cast<__gm__ uint8_t *>(hidden_buf_gm);
    __gm__ uint8_t *sync_buffer = reinterpret_cast<__gm__ uint8_t *>(sync_buffer_gm);
    const int64_t aiv_index = AscendC::GetBlockIdx();
    const int32_t current_rank = aclshmem_my_pe();
    const int32_t world_size = aclshmem_n_pes();
    constexpr uint32_t default_limit = ascend_moonep::udma::kRankUrmaDrainWqes;
    const uint32_t group_width = ascend_moonep::RankUrmaGroupWidth(world_size);
    const uint32_t group_count = static_cast<uint32_t>(world_size) / group_width;
    // For a single wave the WQE cap suffices when it holds at most 32 MiB.
    // Pace larger rows and multi-wave exchanges by the per-QP byte budgets.
    const bool asymmetric_window = active_qp_count == 2U &&
        (group_count > schedule.credit_depth || hidden_row_bytes > (32U * 1024U * 1024U) / default_limit);
    const uint32_t qp0_limit = asymmetric_window
        ? DispatchDrainLimit(hidden_row_bytes, kDispatchFastWindowBytes) : default_limit;
    const uint32_t qp1_limit = asymmetric_window
        ? DispatchDrainLimit(hidden_row_bytes, kDispatchSlowWindowBytes) : default_limit;
    const uint32_t group_rank_index = static_cast<uint32_t>(aiv_index) % group_width;
    const uint32_t current_rank_index = RankUrmaDispatchLane(current_rank, world_size);
    uint64_t transferred_bytes = 0;

    // The host guarantees that all R * (S*K) encoded slots fit in int32.
    // Step 1: load dst into UB in chunks, keeping a separate index region for select results so raw dst is not overwritten.
    AscendC::LocalTensor<int32_t> dst_local =
        slot_select_buffer.GetWithOffset<int32_t>(kSlotChunkCount, 0);
    AscendC::LocalTensor<int32_t> dst_rank_tensor =
        slot_select_buffer.GetWithOffset<int32_t>(kSlotChunkCount, kSlotTensorBytes);
    AscendC::LocalTensor<int32_t> route_indices =
        slot_select_buffer.GetWithOffset<int32_t>(kSlotChunkCount, kSlotTensorBytes * 2);
    AscendC::LocalTensor<int32_t> selected_route_indices =
        slot_select_buffer.GetWithOffset<int32_t>(kSlotChunkCount, kSlotTensorBytes * 3);
    AscendC::LocalTensor<uint8_t> compare_mask =
        slot_select_buffer.GetWithOffset<uint8_t>(kSlotCompareMaskBytes, kSlotTensorBytes * 4);

    AscendC::GlobalTensor<int32_t> dst_global;
    dst_global.SetGlobalBuffer(encoded_destinations, route_count);
    const bool power_of_two = (route_count & (route_count - 1)) == 0;
    uint32_t slot_shift = 0;
    for (int64_t value = route_count; value > 1; value >>= 1) {
        ++slot_shift;
    }

    // Step 2: one immutable owner per peer. Only the first wave starts without credit.
    const uint32_t first = static_cast<uint32_t>(aiv_index) / group_width;
    for (uint32_t group = first; group < group_count; group += schedule.issue_groups) {
        const int32_t dst_rank = RankUrmaDispatchPeer(
            current_rank, world_size, group, group_rank_index, false);
        uint32_t pending[kMaxCreatedUdmaQpCount] = {};
        const int32_t rank_base = static_cast<int32_t>(dst_rank * route_count);
        const int32_t rank_end = static_cast<int32_t>(rank_base + route_count);

        auto mte_window = GetPeerMteWindow(hidden_window, current_rank, dst_rank);

        // Later peers consume only the current-generation credit the destination published for this source rank.
        if (group >= schedule.credit_depth) {
            WaitPeerCredit(
                group, dst_rank, current_rank, current_rank_index, magic, group_count, sync_buffer);
        }

        // This AIV finishes all chunks of the current peer before moving to its next peer.
        for (int64_t chunk_start = 0; chunk_start < route_count; chunk_start += kSlotChunkCount) {
            const int64_t chunk_index = chunk_start / static_cast<int64_t>(kSlotChunkCount);
            const uint32_t qp_slot = GetChunkQpSlot(chunk_index, active_qp_count);
            const uint32_t qp_idx = kActiveUdmaQpIndices[qp_slot];
            const uint32_t window_limit = qp_idx == 1U ? qp1_limit : qp0_limit;

            const int64_t remaining_count = route_count - chunk_start;
            const uint32_t chunk_count = static_cast<uint32_t>(
                remaining_count > static_cast<int64_t>(kSlotChunkCount) ? kSlotChunkCount : remaining_count);
            const uint32_t padded_count =
                ((chunk_count + kVectorSlotSelectCountAlign - 1) /
                kVectorSlotSelectCountAlign) * kVectorSlotSelectCountAlign;

            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::DataCopyExtParams dst_copy_parameters {
                1, static_cast<uint32_t>(chunk_count * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> dst_pad_parameters {false, 0, 0, 0};
            AscendC::DataCopyPad(
                dst_local, dst_global[chunk_start], dst_copy_parameters, dst_pad_parameters);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            AscendC::CreateVecIndex(
                route_indices, static_cast<int32_t>(chunk_start), padded_count);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

            if (power_of_two) {
                AscendC::ShiftRight(
                    dst_rank_tensor, dst_local, static_cast<int32_t>(slot_shift), padded_count);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Compares(compare_mask, dst_rank_tensor, dst_rank, AscendC::CMPMODE::EQ, padded_count);
            } else {
                ascend_moonep::udma::CompareRankRange(
                    compare_mask, dst_rank_tensor, dst_local, rank_base, rank_end, padded_count);
            }
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t selected_route_count = 0;
            // Gather just the valid input lanes, not the vector padding at the
            // end of S*K (in particular for non-power-of-two K such as 65 or 96).
            AscendC::GatherMask(selected_route_indices, route_indices,
                compare_mask.ReinterpretCast<uint32_t>(), true, chunk_count,
                {1U, 1U, 0U, 0U}, selected_route_count);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            // One fixed sender handles the full select list per peer, preserving the global QP traffic ratio and full WQE batches.
            const uint64_t local_selected_count = selected_route_count;
            // This core's byte count accumulates the primary routes it actually owns, covering both local copies and remote sends.
            transferred_bytes += local_selected_count * static_cast<uint64_t>(hidden_row_bytes);

            // Step 4: one QP for the whole chunk, or MTE for a local peer.
            // dst_rank is constant across the select list; branch once instead of per route.
            if (mte_window != nullptr && hidden_row_bytes <= kLocalCopyTileBytes) {
                CopySelectedHiddenMte(selected_route_indices, dst_local, local_selected_count, chunk_start,
                    rank_base, num_topk, hidden_row_bytes, hidden, mte_window, local_copy_buffer.Get<uint8_t>(),
                    copy_buffer_bytes);
            } else if (mte_window != nullptr) {
                // Tile hidden rows that are too large for batched MTE.
                for (uint64_t selected = 0; selected < local_selected_count; ++selected) {
                    const int64_t route_index = selected_route_indices.GetValue(selected);
                    const int64_t token_index = route_index / num_topk;
                    // Output position is always decoded from the current route's real dst.
                    const int64_t output_offset =
                        dst_local.GetValue(route_index - chunk_start) - rank_base;
                    __gm__ uint8_t *hidden_destination =
                        mte_window + output_offset * hidden_row_bytes;
                    // The hidden memory type depends on host allocation; the kernel always reads the real token row.
                    __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                    CopyLocalBytes(reinterpret_cast<GM_ADDR>(hidden_destination),
                        reinterpret_cast<GM_ADDR>(hidden_source), hidden_row_bytes, local_copy_buffer);
                }
            } else {
                aclshmemx_submit_state_t udma_submit_state{};
                aclshmemx_defer_t defer_action(udma_submit_state);
                aclshmemx_submit_t submit_action(udma_submit_state);

                // The first N-1 entries of each batch only fill WQEs; the last always submits, removing the per-WQE submit check.
                for (uint64_t batch_start = 0; batch_start < local_selected_count;) {
                    const uint64_t batch_end = local_selected_count - batch_start > kUdmaWqeBatchSize ?
                        batch_start + kUdmaWqeBatchSize : local_selected_count;

                    // Defer every entry of the current batch except the last.
                    for (uint64_t selected = batch_start; selected + 1 < batch_end; ++selected) {
                        const int64_t route_index = selected_route_indices.GetValue(selected);
                        const int64_t token_index = route_index / num_topk;
                        const int64_t output_offset =
                            dst_local.GetValue(route_index - chunk_start) - rank_base;
                        __gm__ uint8_t *hidden_destination =
                            hidden_window + output_offset * hidden_row_bytes;
                        // The hidden memory type depends on host allocation; the kernel always reads the real token row.
                        __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUdmaDataRoNoCqeConfig>(hidden_destination, hidden_source,
                            udma_wqe_buffer, static_cast<uint32_t>(hidden_row_bytes), dst_rank, qp_idx,
                            EVENT_ID0, defer_action);
                    }

                    // Once the last entry of the current batch is filled, submit the whole batch immediately.
                    const uint64_t selected = batch_end - 1;
                    const int64_t route_index = selected_route_indices.GetValue(selected);
                    const int64_t token_index = route_index / num_topk;
                    const int64_t output_offset =
                        dst_local.GetValue(route_index - chunk_start) - rank_base;
                    __gm__ uint8_t *hidden_destination =
                        hidden_window + output_offset * hidden_row_bytes;
                    // The hidden memory type depends on host allocation; the kernel always reads the real token row.
                    __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUdmaDataRoCqeConfig>(hidden_destination, hidden_source,
                        udma_wqe_buffer, static_cast<uint32_t>(hidden_row_bytes), dst_rank, qp_idx,
                        EVENT_ID0, submit_action);
                    ascend_moonep::udma::DrainRankUrmaWindow(
                        dst_rank, qp_idx, pending[qp_idx], batch_end - batch_start, window_limit);
                    batch_start = batch_end;
                }
            }
            if constexpr (Profile) {
                if (mte_window == nullptr) {
                    wqe_submit_packets += local_selected_count;
                }
            }
        }

        // Step 5: publish completion with the peer's transport, then release credit.
        CompleteTokenScatterPeerWithSignal(group, schedule.credit_depth, dst_rank,
            current_rank, world_size, group_rank_index, current_rank_index,
            magic, active_qp_count, mte_window != nullptr, sync_buffer,
            udma_wqe_buffer, local_copy_buffer);
    }
    return transferred_bytes;
}

// Each SIMT thread owns one weight in the conflict window and writes it directly to the destination rank's final output.
__simt_vf__ __launch_bounds__(kWeightSimtThreadCount) inline void
DispatchScatterWeightsSimtVf(__gm__ float *weights, __gm__ int32_t *encoded_destinations,
    __gm__ float *weight_window, uint32_t route_begin, uint32_t local_route_count,
    uint32_t route_count, uint32_t route_count_is_power_of_two, uint32_t route_shift,
    uint32_t first_group)
{
    const uint32_t thread_index = static_cast<uint32_t>(threadIdx.x);
    const uint32_t local_group_count =
        (local_route_count + kWeightsPerGmConflictGroup - 1U) / kWeightsPerGmConflictGroup;
    // Threads round-robin over 512B groups, staggering how ranks/AIVs hit destination GM conflict windows.
    for (uint32_t group_order = 0; group_order < local_group_count; ++group_order) {
        uint32_t group_index = first_group + group_order;
        // Wrap back to the first group once the index passes the local range.
        if (group_index >= local_group_count) {
            group_index -= local_group_count;
        }
        const uint32_t local_route_index = group_index * kWeightsPerGmConflictGroup + thread_index;
        // When the tail has fewer than 128 routes, idle threads touch neither input nor output.
        if (local_route_index >= local_route_count) {
            continue;
        }

        const uint32_t route_index = route_begin + local_route_index;
        const uint32_t encoded_bits = static_cast<uint32_t>(encoded_destinations[route_index]);
        const uint32_t sign_mask = 0U - (encoded_bits >> 31U);
        const uint32_t flat_destination = encoded_bits ^ sign_mask;
        uint32_t destination_rank = 0;
        uint32_t destination_local_offset = 0;
        // Power-of-two route_count decodes with shifts; other sizes keep division semantics.
        if (route_count_is_power_of_two != 0U) {
            destination_rank = flat_destination >> route_shift;
            destination_local_offset = flat_destination & (route_count - 1U);
        } else {
            destination_rank = flat_destination / route_count;
            destination_local_offset = flat_destination - destination_rank * route_count;
        }

        // dst is globally unique, so no atomic is needed; self rank also goes through the same SIMT aclshmem_float_p path.
        ::simt::aclshmem_float_p(weight_window + destination_local_offset, weights[route_index],
            static_cast<int32_t>(destination_rank));
    }
    // Every thread completes its remote store fence before the VF returns.
    asc_threadfence();
}

// Each AIV launches the VF once; 128 threads cover this core's full route range with group stride.
template <bool Profile>
__aicore__ inline uint64_t DispatchScatterWeightsSimt(GM_ADDR weights_gm, GM_ADDR dst_gm,
    GM_ADDR weights_buf_gm, int64_t route_count, int64_t aiv_index, int64_t aiv_count)
{
    // The caller supplies a valid weight slice and positive S*K.
    int64_t route_begin = 0;
    int64_t route_end = 0;
    DispatchSplitWeightRange(route_count, aiv_count, aiv_index, route_begin, route_end);
    // When there are fewer route groups than AIVs, some AIVs have no work.
    if (route_begin >= route_end) {
        return 0;
    }

    const uint32_t route_count_u32 = static_cast<uint32_t>(route_count);
    const uint32_t route_count_is_power_of_two =
        (route_count_u32 & (route_count_u32 - 1U)) == 0U ? 1U : 0U;
    uint32_t route_shift = 0;
    // Precompute the shift for power-of-two route_count, avoiding recomputation per SIMT thread.
    if (route_count_is_power_of_two != 0U) {
        for (uint32_t value = route_count_u32; value > 1U; value >>= 1U) {
            ++route_shift;
        }
    }

    __gm__ float *weights = reinterpret_cast<__gm__ float *>(weights_gm);
    __gm__ int32_t *encoded_destinations = reinterpret_cast<__gm__ int32_t *>(dst_gm);
    __gm__ float *weight_window = reinterpret_cast<__gm__ float *>(weights_buf_gm);
    const int32_t current_rank = aclshmem_my_pe();
    const uint32_t route_begin_u32 = static_cast<uint32_t>(route_begin);
    const uint32_t local_route_count = static_cast<uint32_t>(route_end - route_begin);
    const uint32_t local_group_count =
        (local_route_count + kWeightsPerGmConflictGroup - 1U) / kWeightsPerGmConflictGroup;
    const uint32_t first_group =
        (static_cast<uint32_t>(current_rank) + static_cast<uint32_t>(aiv_index)) % local_group_count;

    asc_vf_call<DispatchScatterWeightsSimtVf>(
        dim3(kWeightSimtThreadCount), weights, encoded_destinations, weight_window,
        route_begin_u32, local_route_count, route_count_u32, route_count_is_power_of_two,
        route_shift, first_group);

    // The scalar side waits for VF completion and ensures SIMT GM stores are visible to the later cross-PE barrier.
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // The non-profile kernel emits no byte-counter code.
    if constexpr (Profile) {
        return static_cast<uint64_t>(local_route_count) * sizeof(float);
    }
    return 0;
}

// Phase 3: expand duplicate hidden per plan directly on this rank's symmetric hidden output.
// Primary rows are bulk-loaded into the double-buffered hidden_stage and written back to
// GM once per duplicate, replacing the per-tile CopyLocalBytes round trip.
__aicore__ inline void DispatchEpilogue(GM_ADDR hidden_buf_gm, GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm, GM_ADDR dup_counts_gm, int64_t route_count, int64_t hidden_dim,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &mte_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &slot_select_buffer)
{
    const int64_t hidden_row_bytes = hidden_dim * sizeof(DataType);
    const int64_t aiv_index = AscendC::GetBlockIdx();
    const int64_t aiv_count = AscendC::GetBlockNum();
    __gm__ int32_t *duplicate_groups = reinterpret_cast<__gm__ int32_t *>(dup_groups_gm);
    __gm__ int32_t *duplicate_local_offsets = reinterpret_cast<__gm__ int32_t *>(dup_loffs_gm);
    __gm__ int32_t *duplicate_counts = reinterpret_cast<__gm__ int32_t *>(dup_counts_gm);
    int64_t number_of_groups = duplicate_counts[0];
    int64_t number_of_duplicate_offsets = duplicate_counts[1];
    if (number_of_groups <= 0 || number_of_duplicate_offsets <= 0) {
        return;
    }
    if (number_of_groups > route_count) {
        number_of_groups = route_count;
    }
    if (number_of_duplicate_offsets > route_count) {
        number_of_duplicate_offsets = route_count;
    }

    int64_t group_begin = 0;
    int64_t group_end = 0;
    DispatchSplitRange(number_of_groups, aiv_count, aiv_index, group_begin, group_end);
    if (group_begin >= group_end) {
        return;
    }

    AscendC::LocalTensor<int32_t> group_stage = mte_buffer.Get<int32_t>();
    AscendC::LocalTensor<int32_t> loff_stage = local_copy_buffer.Get<int32_t>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t hidden_stage_index = 0;

    for (int64_t tile_begin = group_begin; tile_begin < group_end;) {
        int64_t tile_count = group_end - tile_begin;
        if (tile_count > static_cast<int64_t>(kDuplicateGroupsPerTile)) {
            tile_count = kDuplicateGroupsPerTile;
        }
        CopyGmInt32ToUb(group_stage,
            duplicate_groups + tile_begin * kDuplicateGroupFields,
            static_cast<uint32_t>(tile_count * kDuplicateGroupFields));

        int64_t loff_span_begin = number_of_duplicate_offsets;
        int64_t loff_span_end = 0;
        for (int64_t local_group_index = 0; local_group_index < tile_count; ++local_group_index) {
            const uint32_t group_offset = static_cast<uint32_t>(local_group_index * kDuplicateGroupFields);
            const int32_t primary_local_offset = group_stage.GetValue(group_offset);
            const int32_t duplicate_list_begin = group_stage.GetValue(group_offset + 1);
            int64_t duplicate_count = group_stage.GetValue(group_offset + 2);
            if (primary_local_offset < 0 || duplicate_list_begin < 0 || duplicate_count <= 0 ||
                primary_local_offset >= route_count || duplicate_list_begin >= number_of_duplicate_offsets) {
                group_stage.SetValue(group_offset + 2, 0);
                continue;
            }
            const int64_t available_duplicates = number_of_duplicate_offsets - duplicate_list_begin;
            if (duplicate_count > available_duplicates) {
                duplicate_count = available_duplicates;
                group_stage.SetValue(group_offset + 2, static_cast<int32_t>(duplicate_count));
            }
            if (duplicate_list_begin < loff_span_begin) {
                loff_span_begin = duplicate_list_begin;
            }
            const int64_t duplicate_list_end = duplicate_list_begin + duplicate_count;
            if (duplicate_list_end > loff_span_end) {
                loff_span_end = duplicate_list_end;
            }
        }

        const int64_t loff_span = loff_span_end > loff_span_begin ?
            loff_span_end - loff_span_begin : 0;
        const bool stage_duplicate_offsets = loff_span > 0 &&
            loff_span <= static_cast<int64_t>(kDuplicateLoffStagingBytes / sizeof(int32_t));
        if (stage_duplicate_offsets) {
            CopyGmInt32ToUb(loff_stage, duplicate_local_offsets + loff_span_begin,
                static_cast<uint32_t>(loff_span));
        }

        for (int64_t local_group_index = 0; local_group_index < tile_count; ++local_group_index) {
            const uint32_t group_offset = static_cast<uint32_t>(local_group_index * kDuplicateGroupFields);
            // The span scan validated each group and normalized its count in UB.
            const int32_t duplicate_count = group_stage.GetValue(group_offset + 2);
            if (duplicate_count == 0) {
                continue;
            }
            const int32_t primary_local_offset = group_stage.GetValue(group_offset);
            const int32_t duplicate_list_begin = group_stage.GetValue(group_offset + 1);

            GM_ADDR primary_hidden_row =
                hidden_buf_gm + static_cast<int64_t>(primary_local_offset) * hidden_row_bytes;
            for (int64_t hidden_offset_bytes = 0; hidden_offset_bytes < hidden_row_bytes;
                hidden_offset_bytes += kDuplicateHiddenStageBytes) {
                int64_t current_hidden_bytes = hidden_row_bytes - hidden_offset_bytes;
                if (current_hidden_bytes > static_cast<int64_t>(kDuplicateHiddenStageBytes)) {
                    current_hidden_bytes = kDuplicateHiddenStageBytes;
                }
                const AscendC::TEventID event_id = hidden_stage_index == 0 ? EVENT_ID0 : EVENT_ID1;
                AscendC::LocalTensor<uint8_t> hidden_stage = slot_select_buffer.GetWithOffset<uint8_t>(
                    kDuplicateHiddenStageBytes, hidden_stage_index * kDuplicateHiddenStageBytes);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
                CopyGmBytesToUb(hidden_stage, primary_hidden_row + hidden_offset_bytes,
                    static_cast<uint32_t>(current_hidden_bytes), event_id);

                for (int64_t duplicate_index = 0; duplicate_index < duplicate_count; ++duplicate_index) {
                    const int64_t loff_index = duplicate_list_begin + duplicate_index;
                    const int32_t duplicate_local_offset = stage_duplicate_offsets ?
                        loff_stage.GetValue(static_cast<uint32_t>(loff_index - loff_span_begin)) :
                        duplicate_local_offsets[loff_index];
                    if (duplicate_local_offset < 0 || duplicate_local_offset >= route_count) {
                        continue;
                    }
                    GM_ADDR duplicate_hidden_chunk = hidden_buf_gm +
                        static_cast<int64_t>(duplicate_local_offset) * hidden_row_bytes + hidden_offset_bytes;
                    IssueUbBytesToGm(duplicate_hidden_chunk, hidden_stage,
                        static_cast<uint32_t>(current_hidden_bytes));
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
                hidden_stage_index ^= 1U;
            }
        }

        tile_begin += tile_count;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace DispatchMoonep

// ============================================================
// Dispatch kernel body — the bool Profile template parameter controls timing
// (cf. MoonEPDispatchKernelImpl, the UBMEM version on ascend-moonep-timing).
// One build produces both extern entries:
//   moonep_dispatch_udma_kernel         (Profile=false)
//   moonep_dispatch_udma_profile_kernel (Profile=true)
// ============================================================

template <bool Profile>
__forceinline__ __aicore__ void MoonEPDispatchUdmaKernelImpl(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    GM_ADDR profile_cycles_gm,   // int64 [kMoonEPAivNum, kMoonEPDispatchUdmaProfileFields], used only by the profile kernel
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic, DispatchMoonep::RankDispatchSchedule schedule)
{
    if constexpr (g_coreType == AscendC::AIV) {
        if (hidden_gm == nullptr || weights_gm == nullptr || dst_gm == nullptr ||
            dup_groups_gm == nullptr || dup_loffs_gm == nullptr || dup_counts_gm == nullptr ||
            hidden_buf_gm == nullptr || weights_buf_gm == nullptr ||
            sync_buffer_gm == nullptr) {
            return;
        }

        const int64_t hidden_dim = static_cast<int64_t>(tiling.H);
        const int64_t num_topk = static_cast<int64_t>(tiling.K);
        const uint32_t with_weights = tiling.with_weights;

        // The raw launcher can bypass tensor validation. Check the row layout
        // and the positive int32 route-encoding domain before device arithmetic.
        if (hidden_dim == 0 || hidden_dim % 8 != 0 ||
            hidden_dim > DispatchMoonep::kMaxHiddenRowBytes / sizeof(DispatchMoonep::DataType)) {
            return;
        }
        if constexpr (Profile) {
            if (profile_cycles_gm == nullptr) {
                return;
            }
        }

        const int32_t world_size = aclshmem_n_pes();
        if (world_size <= 0 || !ascend_moonep::SupportsRankUrma(world_size)) {
            return;
        }
        const uint64_t route_count_u64 = static_cast<uint64_t>(tiling.S) * tiling.K;
        if (route_count_u64 == 0 || route_count_u64 > ((1ULL << 31) - 1U) / world_size) {
            return;
        }
        const int64_t route_count = static_cast<int64_t>(route_count_u64);
        const uint32_t active_qp_count = DispatchMoonep::ActiveQps(world_size);
        const uint32_t collective = ascend_moonep::RankUrmaCollectiveAivs(tiling.block_dim);
        const uint32_t width = ascend_moonep::RankUrmaGroupWidth(world_size);
        const int64_t aiv_count = AscendC::GetBlockNum();
        const int64_t aiv_index = AscendC::GetBlockIdx();
        const bool separate_joins = schedule.issue_aivs != collective;
        const int64_t token_aiv_count = width * schedule.issue_groups;
        if (aiv_count != schedule.issue_aivs || aiv_count < token_aiv_count || active_qp_count == 0U) {
            return;
        }
        const bool token_worker = aiv_index < token_aiv_count;
        // With no spare AIVs, each token worker processes its weight slice
        // after retiring its own traffic. The output windows are disjoint.
        const int64_t weight_begin = aiv_count == token_aiv_count ? 0 : token_aiv_count;
        const bool weight_worker = with_weights != 0 && aiv_index >= weight_begin;
        const int64_t weight_aiv_index = aiv_index - weight_begin;
        const int64_t weight_aiv_count = aiv_count - weight_begin;

        // With Profile=true, per-phase cycles and byte counts go to the GM profile buffer;
        // with Profile=false UdmaProfileStart<Profile>() compiles to constant 0, zero cost.
        const uint64_t operator_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECOUT> udma_wqe_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> mte_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> local_copy_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> slot_select_buffer;
        pipe.InitBuffer(udma_wqe_buffer, DispatchMoonep::kUdmaWqeScratchBytes);
        pipe.InitBuffer(mte_buffer, DispatchMoonep::kMteUbBytes);
        const uint32_t copy_buffer_bytes = token_worker
            ? DispatchMoonep::LocalCopyBufferBytes(tiling.H * sizeof(DispatchMoonep::DataType))
            : DispatchMoonep::kLocalCopyBufferBytes;
        pipe.InitBuffer(local_copy_buffer, copy_buffer_bytes);
        pipe.InitBuffer(slot_select_buffer, DispatchMoonep::kSlotSelectUbBytes);
        __ubuf__ uint8_t *udma_wqe =
            reinterpret_cast<__ubuf__ uint8_t *>(udma_wqe_buffer.Get<uint8_t>().GetPhyAddr());

        // Wait until all ranks have prepared normal GM inputs and local symmetric windows.
        if (!separate_joins) {
            DispatchMoonep::PrepareTokenScatterPeerSignals(sync_buffer_gm, magic, width, active_qp_count);
        }

        // Scatter step 1: one Token AIV per lane; all other AIVs scatter Weight.
        uint64_t token_wqe_submit_packets = 0;
        const uint64_t token_scatter_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        uint64_t token_scatter_bytes = 0;
        if (token_worker) {
            token_scatter_bytes = DispatchMoonep::DispatchScatterToken<Profile>(
                hidden_gm, dst_gm, hidden_buf_gm, sync_buffer_gm,
                route_count, hidden_dim, num_topk, magic, active_qp_count, copy_buffer_bytes, schedule,
                token_wqe_submit_packets,
                udma_wqe, local_copy_buffer, slot_select_buffer);
        }
        const uint64_t token_scatter_end_cycle = token_worker ?
            DispatchMoonep::UdmaProfileStart<Profile>() : token_scatter_start_cycle;

        // Scatter step 2: SIMT Weight, normally concurrent with token scatter.
        const uint64_t weight_scatter_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        uint64_t weight_scatter_bytes = 0;
        if (weight_worker) {
            weight_scatter_bytes = DispatchMoonep::DispatchScatterWeightsSimt<Profile>(
                weights_gm, dst_gm, weights_buf_gm,
                route_count, weight_aiv_index, weight_aiv_count);
        }
        const uint64_t weight_scatter_end_cycle = weight_worker ?
            DispatchMoonep::UdmaProfileStart<Profile>() : weight_scatter_start_cycle;

        // Join Token and Weight before expanding duplicates.
        if (separate_joins) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            return;
        }
        aclshmemx_barrier_all_vec();
        if constexpr (!Profile) {
            if (schedule.expand_aivs != collective) return;
        }

        // Scatter step 3: once all remote output is visible, expand duplicates inside this rank's Hidden window.
        const uint64_t duplicate_start_cycle = DispatchMoonep::UdmaProfileStart<Profile>();
        DispatchMoonep::DispatchEpilogue(
            hidden_buf_gm, dup_groups_gm, dup_loffs_gm, dup_counts_gm,
            route_count, hidden_dim,
            mte_buffer, local_copy_buffer, slot_select_buffer);
        const uint64_t duplicate_end_cycle = DispatchMoonep::UdmaProfileStart<Profile>();

        // All ranks exit together after normal GM outputs complete; the host does no phase synchronization.
        aclshmemx_barrier_all_vec();
        const uint64_t operator_end_cycle = DispatchMoonep::UdmaProfileStart<Profile>();

        if constexpr (Profile) {
            // Per-phase cycles and bytes are first written to UB, then pushed to GM via
            // MTE3 DataCopy, with a final PipeBarrier so the host sees them. Direct
            // __gm__ scalar writes bypass the pipe; PipeBarrier/dcci cannot guarantee
            // they land, and the host would read back the -1 sentinel.
            AscendC::LocalTensor<int64_t> profile_ub = local_copy_buffer.Get<int64_t>();
            profile_ub.SetValue(0, static_cast<int64_t>(operator_end_cycle - operator_start_cycle));
            profile_ub.SetValue(1, static_cast<int64_t>(token_scatter_end_cycle - token_scatter_start_cycle));
            // Reserved legacy fields: inner WQE and sync timings are disabled.
            profile_ub.SetValue(2, 0);
            profile_ub.SetValue(3, 0);
            profile_ub.SetValue(4, static_cast<int64_t>(token_scatter_bytes));
            profile_ub.SetValue(5, static_cast<int64_t>(token_wqe_submit_packets));
            profile_ub.SetValue(
                6, static_cast<int64_t>(weight_scatter_end_cycle - weight_scatter_start_cycle));
            profile_ub.SetValue(7, static_cast<int64_t>(weight_scatter_bytes));
            profile_ub.SetValue(8, static_cast<int64_t>(duplicate_end_cycle - duplicate_start_cycle));

            // One row is 9 int64 = 72 bytes; plain DataCopy's 32B granularity would
            // drop the last field. Reuse IssueUbBytesToGm's byte-granular DataCopyPad,
            // then PipeBarrier to wait for MTE3, so the host reads all 9 fields.
            DispatchMoonep::IssueUbBytesToGm(
                profile_cycles_gm +
                    static_cast<uint64_t>(AscendC::GetBlockIdx()) *
                        ascend_moonep::kMoonEPDispatchUdmaProfileFields * sizeof(int64_t),
                profile_ub.ReinterpretCast<uint8_t>(),
                static_cast<uint32_t>(
                    ascend_moonep::kMoonEPDispatchUdmaProfileFields * sizeof(int64_t)));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// ============================================================
// AscendC kernel entry points — the two template<Profile> instantiations
// ============================================================

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void moonep_dispatch_udma_kernel(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic, DispatchMoonep::RankDispatchSchedule schedule)
{
    MoonEPDispatchUdmaKernelImpl<false>(
        hidden_gm, weights_gm, dst_gm,
        dup_groups_gm, dup_loffs_gm, dup_counts_gm,
        hidden_buf_gm, weights_buf_gm, sync_buffer_gm,
        hidden_buf_gm,   // dummy profile_cycles_gm: never dereferenced when Profile=false
        tiling, magic, schedule);
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void moonep_dispatch_udma_profile_kernel(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    GM_ADDR profile_cycles_gm,   // int64 [kMoonEPAivNum, kMoonEPDispatchUdmaProfileFields]
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic, DispatchMoonep::RankDispatchSchedule schedule)
{
    MoonEPDispatchUdmaKernelImpl<true>(
        hidden_gm, weights_gm, dst_gm,
        dup_groups_gm, dup_loffs_gm, dup_counts_gm,
        hidden_buf_gm, weights_buf_gm, sync_buffer_gm,
        profile_cycles_gm,
        tiling, magic, schedule);
}

// External joins keep all three WORLD barriers at the collective width
// when the host can launch more local work on this stream.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void moonep_dispatch_prepare(
    GM_ADDR sync, uint64_t magic, uint64_t ffts) {
    util_set_ffts_config(ffts);
    const uint32_t ranks = aclshmem_n_pes();
    DispatchMoonep::PrepareTokenScatterPeerSignals(sync, magic,
        ascend_moonep::RankUrmaGroupWidth(ranks), DispatchMoonep::ActiveQps(ranks));
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void moonep_dispatch_expand(
    GM_ADDR hidden_buf, GM_ADDR groups, GM_ADDR loffs, GM_ADDR counts,
    ascend_moonep::MoonEPDispatchTilingData tiling) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> meta, offsets, rows;
    pipe.InitBuffer(meta, DispatchMoonep::kMteUbBytes);
    pipe.InitBuffer(offsets, DispatchMoonep::kLocalCopyBufferBytes);
    pipe.InitBuffer(rows, DispatchMoonep::kDuplicateHiddenStagingBytes);
    DispatchMoonep::DispatchEpilogue(hidden_buf, groups, loffs, counts,
        static_cast<int64_t>(tiling.S) * tiling.K, tiling.H, meta, offsets, rows);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void moonep_dispatch_exit(uint64_t ffts) {
    util_set_ffts_config(ffts);
    aclshmemx_barrier_all_vec();
}

// ============================================================
// Host-side launcher (C-linkage, matches launch.h ABI)
// ============================================================

extern "C" __attribute__((visibility("default")))
void moonep_dispatch_udma_kernel_do(
    void* stream,
    uint8_t* hidden_sh,
    uint8_t* route_weights,
    uint8_t* dst,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* hidden_buf,
    uint8_t* weights_buf,
    uint8_t* sync_buffer,
    uint8_t* tiling_host,
    uint64_t magic)
{
    auto* td = reinterpret_cast<ascend_moonep::MoonEPDispatchTilingData*>(tiling_host);

    const uint32_t collective = ascend_moonep::RankUrmaCollectiveAivs(td->block_dim);
    const uint32_t local = ascend_moonep::RankUrmaLocalAivs(stream, td->block_dim);
    const auto schedule = DispatchMoonep::RankDispatchScheduleFor(td->R, collective, local,
        static_cast<uint64_t>(td->S) * td->K, td->H * sizeof(DispatchMoonep::DataType), td->with_weights);
    const bool separate_joins = schedule.issue_aivs != collective;
    if (separate_joins) {
        moonep_dispatch_prepare<<<collective, nullptr, stream>>>(sync_buffer, magic, shmemx_get_ffts_config());
    }
    moonep_dispatch_udma_kernel<<<schedule.issue_aivs, nullptr, stream>>>(
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        weights_buf,
        sync_buffer,
        *td,
        magic, schedule);
    if (separate_joins) {
        moonep_dispatch_exit<<<collective, nullptr, stream>>>(shmemx_get_ffts_config());
    }
    if (separate_joins || schedule.expand_aivs != collective) {
        moonep_dispatch_expand<<<schedule.expand_aivs, nullptr, stream>>>(hidden_buf, dup_groups, dup_loffs, dup_counts, *td);
        moonep_dispatch_exit<<<collective, nullptr, stream>>>(shmemx_get_ffts_config());
    }
}

// Profile keeps all phases inline to record per-AIV cycles and byte counts.
extern "C" __attribute__((visibility("default")))
void moonep_dispatch_udma_profile_kernel_do(
    void* stream,
    uint8_t* hidden_sh,
    uint8_t* route_weights,
    uint8_t* dst,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* hidden_buf,
    uint8_t* weights_buf,
    uint8_t* sync_buffer,
    uint8_t* profile_cycles,
    uint8_t* tiling_host,
    uint64_t magic)
{
    auto* td = reinterpret_cast<ascend_moonep::MoonEPDispatchTilingData*>(tiling_host);

    // The profiling ABI reserves at most kMoonEPAivNum rows. Keep its
    // expansion inline so the recorded phase covers actual execution.
    const uint32_t block_dim = ascend_moonep::RankUrmaCollectiveAivs(td->block_dim);
    const auto schedule = DispatchMoonep::RankDispatchScheduleFor(td->R, block_dim, block_dim,
        static_cast<uint64_t>(td->S) * td->K, td->H * sizeof(DispatchMoonep::DataType), td->with_weights);
    moonep_dispatch_udma_profile_kernel<<<block_dim, nullptr, stream>>>(
        hidden_sh,
        route_weights,
        dst,
        dup_groups,
        dup_loffs,
        dup_counts,
        hidden_buf,
        weights_buf,
        sync_buffer,
        profile_cycles,
        *td,
        magic, schedule);
}
