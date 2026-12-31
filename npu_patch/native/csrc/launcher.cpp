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

#include "launcher.h"

#include <acl/acl.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "ascend_moonep/kernels/launch.h"
#include "csrc/common/check.h"
#include "ascend_moonep/kernels/arch_config.h"

bool A3ServerAvailable() {
#if defined(ASCEND_MOONEP_ARCH_A3)
    return true;
#else
    return false;
#endif
}

void CheckMteServerShape(int64_t S, int64_t K, int64_t R, int64_t num_sms) {
    TORCH_CHECK(S > 0 && (K == 8 || K == 16) && R > 0 && R <= 1024 &&
                R % ascend_moonep::kServerRanksPerDomain == 0,
                "MTE server dedup requires positive S, K=8/16 and complete domains with R<=1024");
    TORCH_CHECK(num_sms >= 8 && num_sms <= 56, "MTE server requires num_sms in [8, 56], got ", num_sms);
    // Check before multiplying. Combine SplitRange uses ceil partitioning in
    // signed int32; allow room for the rounded end of its last core.
    TORCH_CHECK(S <= ((int64_t{1} << 31) - num_sms) / K / R,
                "MTE server dedup encoded destination/partition exceeds signed int32");
}

namespace {

aclrtStream GetCurrentAclStream() {
    return c10_npu::getCurrentNPUStream().stream();
}

uint8_t* BytePtr(void* ptr) {
    return static_cast<uint8_t*>(ptr);
}

}  // namespace

void LaunchDeviceBarrierBench(int32_t iterations, int32_t block_dim) {
    TORCH_CHECK(iterations > 0, "iterations must be positive, got ", iterations);
    TORCH_CHECK(block_dim > 0, "block_dim must be positive, got ", block_dim);
    aclrtStream stream = GetCurrentAclStream();
    device_barrier_bench_kernel_do(stream, iterations, block_dim);
}

void SynchronizeCurrentNpuStream() {
    ASCEND_MOONEP_CHECK_ACL(aclrtSynchronizeStream(GetCurrentAclStream()));
}

void LaunchMoonEPCombineKernel(
    torch::Tensor hidden_buf,
    torch::Tensor weight_buf,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_sk_out,
    torch::Tensor route_weights_sk_out,
    const ascend_moonep::MoonEPCombineTilingData& tiling, bool server_dedup) {
    aclrtStream stream = GetCurrentAclStream();
    moonep_combine_kernel_do(
        stream,
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(weight_buf.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_sk_out.data_ptr()),
        BytePtr(route_weights_sk_out.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPCombineTilingData*>(&tiling)), server_dedup);
}

void LaunchMoonEPDispatchKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    const ascend_moonep::MoonEPDispatchTilingData& tiling) {
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)));
}

void LaunchMoonEPDispatchUdmaLegacyKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    torch::Tensor sync_buffer,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    uint64_t magic) {
#if defined(ASCEND_MOONEP_UDMA)
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_udma_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)),
        magic);
#else
    (void)hidden_sh; (void)route_weights; (void)dst; (void)dup_groups;
    (void)dup_loffs; (void)dup_counts; (void)hidden_buf;
    (void)route_weights_buf; (void)sync_buffer; (void)tiling; (void)magic;
    TORCH_CHECK(false,
        "dispatch UDMA kernel support is not enabled in this build; "
        "A2/A3 do not provide the UDMA dispatch kernel");
#endif
}

void LaunchMoonEPDispatchUdmaLegacyProfileKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    torch::Tensor sync_buffer,
    torch::Tensor profile_cycles,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    uint64_t magic) {
#if defined(ASCEND_MOONEP_UDMA)
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_udma_profile_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        BytePtr(profile_cycles.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)),
        magic);
#else
    (void)hidden_sh; (void)route_weights; (void)dst; (void)dup_groups;
    (void)dup_loffs; (void)dup_counts; (void)hidden_buf;
    (void)route_weights_buf; (void)sync_buffer; (void)profile_cycles;
    (void)tiling; (void)magic;
    TORCH_CHECK(false,
        "dispatch profile UDMA kernel support is not enabled in this build; "
        "A2/A3 do not provide the UDMA dispatch kernel");
#endif
}

void LaunchMoonEPDispatchUdmaServerDedupKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    torch::Tensor sync_buffer,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    uint64_t magic) {
#if defined(ASCEND_MOONEP_UDMA)
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_udma_server_dedup_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)),
        magic);
#else
    (void)hidden_sh; (void)route_weights; (void)dst; (void)dup_groups;
    (void)dup_loffs; (void)dup_counts; (void)hidden_buf; (void)route_weights_buf;
    (void)sync_buffer; (void)tiling; (void)magic;
    TORCH_CHECK(false, "This kernel requires an Ascend950 UDMA build");
#endif
}

void LaunchMoonEPDispatchUdmaServerDedupProfileKernel(
    torch::Tensor hidden_sh,
    torch::Tensor route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    torch::Tensor route_weights_buf,
    torch::Tensor sync_buffer,
    torch::Tensor profile_cycles,
    const ascend_moonep::MoonEPDispatchTilingData& tiling,
    uint64_t magic) {
#if defined(ASCEND_MOONEP_UDMA)
    aclrtStream stream = GetCurrentAclStream();
    moonep_dispatch_udma_server_dedup_profile_kernel_do(
        stream,
        BytePtr(hidden_sh.data_ptr()),
        BytePtr(route_weights.data_ptr()),
        BytePtr(dst.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(hidden_buf.data_ptr()),
        BytePtr(route_weights_buf.data_ptr()),
        BytePtr(sync_buffer.data_ptr()),
        BytePtr(profile_cycles.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::MoonEPDispatchTilingData*>(&tiling)),
        magic);
#else
    (void)hidden_sh; (void)route_weights; (void)dst; (void)dup_groups;
    (void)dup_loffs; (void)dup_counts; (void)hidden_buf; (void)route_weights_buf;
    (void)sync_buffer; (void)profile_cycles; (void)tiling; (void)magic;
    TORCH_CHECK(false, "This kernel requires an Ascend950 UDMA build");
#endif
}

void LaunchPlanningLegacyKernel(
    torch::Tensor topk_idx,
    torch::Tensor dst,
    torch::Tensor cu_seqlens,
    torch::Tensor experts_to_copy,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor tpe_all,
    torch::Tensor tpe_prefix,
    torch::Tensor balance,
    torch::Tensor z_tensor,
    torch::Tensor alloc_tensor,
    torch::Tensor alloc_cumsum,
    torch::Tensor expert_offsets,
    torch::Tensor core_expert_counts,
    torch::Tensor dup_workspace,
    torch::Tensor dup_key_workspace,
    const ascend_moonep::PlanningTilingData& tiling,
    void* symmetric_buffer,
    uint64_t ffts_addr) {
    TORCH_CHECK(symmetric_buffer != nullptr,
                "planning symmetric_buffer must not be null");
    aclrtStream stream = GetCurrentAclStream();
    planning_kernel_do(
        stream,
        BytePtr(topk_idx.data_ptr()),
        BytePtr(symmetric_buffer),
        BytePtr(dst.data_ptr()),
        BytePtr(cu_seqlens.data_ptr()),
        BytePtr(experts_to_copy.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(tpe_all.data_ptr()),
        BytePtr(tpe_prefix.data_ptr()),
        BytePtr(balance.data_ptr()),
        BytePtr(z_tensor.data_ptr()),
        BytePtr(alloc_tensor.data_ptr()),
        BytePtr(alloc_cumsum.data_ptr()),
        BytePtr(expert_offsets.data_ptr()),
        BytePtr(core_expert_counts.data_ptr()),
        BytePtr(dup_workspace.data_ptr()),
        BytePtr(dup_key_workspace.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::PlanningTilingData*>(&tiling)),
        ffts_addr);
}

void LaunchPlanningServerDedupKernel(
    torch::Tensor topk_idx,
    torch::Tensor dst,
    torch::Tensor cu_seqlens,
    torch::Tensor experts_to_copy,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor tpe_all,
    torch::Tensor tpe_prefix,
    torch::Tensor balance,
    torch::Tensor z_tensor,
    torch::Tensor alloc_tensor,
    torch::Tensor alloc_cumsum,
    torch::Tensor expert_offsets,
    torch::Tensor core_expert_counts,
    torch::Tensor dup_workspace,
    torch::Tensor dup_key_workspace,
    const ascend_moonep::PlanningTilingData& tiling,
    void* symmetric_buffer,
    uint64_t ffts_addr) {
#if defined(ASCEND_MOONEP_UDMA)
    TORCH_CHECK(symmetric_buffer != nullptr,
                "planning symmetric_buffer must not be null");
    aclrtStream stream = GetCurrentAclStream();
    planning_server_dedup_kernel_do(
        stream,
        BytePtr(topk_idx.data_ptr()),
        BytePtr(symmetric_buffer),
        BytePtr(dst.data_ptr()),
        BytePtr(cu_seqlens.data_ptr()),
        BytePtr(experts_to_copy.data_ptr()),
        BytePtr(dup_groups.data_ptr()),
        BytePtr(dup_loffs.data_ptr()),
        BytePtr(dup_counts.data_ptr()),
        BytePtr(tpe_all.data_ptr()),
        BytePtr(tpe_prefix.data_ptr()),
        BytePtr(balance.data_ptr()),
        BytePtr(z_tensor.data_ptr()),
        BytePtr(alloc_tensor.data_ptr()),
        BytePtr(alloc_cumsum.data_ptr()),
        BytePtr(expert_offsets.data_ptr()),
        BytePtr(core_expert_counts.data_ptr()),
        BytePtr(dup_workspace.data_ptr()),
        BytePtr(dup_key_workspace.data_ptr()),
        reinterpret_cast<uint8_t*>(
            const_cast<ascend_moonep::PlanningTilingData*>(&tiling)),
        ffts_addr);
#else
    (void)topk_idx; (void)dst; (void)cu_seqlens; (void)experts_to_copy;
    (void)dup_groups; (void)dup_loffs; (void)dup_counts; (void)tpe_all;
    (void)tpe_prefix; (void)balance; (void)z_tensor; (void)alloc_tensor;
    (void)alloc_cumsum; (void)expert_offsets; (void)core_expert_counts; (void)dup_workspace;
    (void)dup_key_workspace; (void)tiling; (void)symmetric_buffer; (void)ffts_addr;
    TORCH_CHECK(false, "This kernel requires an Ascend950 UDMA build");
#endif
}

void LaunchMoonEPUdmaCombineServerDedupKernel(
    torch::Tensor hidden, torch::Tensor weights, torch::Tensor dst,
    torch::Tensor groups, torch::Tensor dups, torch::Tensor counts,
    torch::Tensor out, torch::Tensor outw, torch::Tensor workspace,
    torch::Tensor plan,
    const ascend_moonep::MoonEPUdmaCombineTilingData& tiling,
    uint64_t magic) {
#if defined(ASCEND_MOONEP_UDMA)
    moonep_udma_combine_server_dedup_kernel_do(
        GetCurrentAclStream(), BytePtr(hidden.data_ptr()), BytePtr(weights.data_ptr()),
        BytePtr(dst.data_ptr()), BytePtr(groups.data_ptr()), BytePtr(dups.data_ptr()),
        BytePtr(counts.data_ptr()), BytePtr(out.data_ptr()), BytePtr(outw.data_ptr()),
        BytePtr(workspace.data_ptr()), BytePtr(plan.data_ptr()),
        reinterpret_cast<uint8_t*>(const_cast<ascend_moonep::MoonEPUdmaCombineTilingData*>(&tiling)),
        magic);
#else
    (void)hidden; (void)weights; (void)dst; (void)groups;
    (void)dups; (void)counts; (void)out; (void)outw;
    (void)workspace; (void)plan; (void)tiling; (void)magic;
    TORCH_CHECK(false, "This kernel requires an Ascend950 UDMA build");
#endif
}

void LaunchMoonEPUdmaCombineLegacyKernel(
    torch::Tensor hidden, torch::Tensor weights,
    torch::Tensor dst, torch::Tensor groups, torch::Tensor dups,
    torch::Tensor counts, torch::Tensor out, torch::Tensor outw,
    void* local_workspace,
    const ascend_moonep::MoonEPUdmaCombineTilingData& tiling) {
#if defined(ASCEND_MOONEP_UDMA)
    TORCH_CHECK(local_workspace != nullptr, "local_workspace must not be null");
    moonep_udma_combine_kernel_do(
        GetCurrentAclStream(), BytePtr(hidden.data_ptr()), BytePtr(weights.data_ptr()),
        BytePtr(dst.data_ptr()), BytePtr(groups.data_ptr()), BytePtr(dups.data_ptr()),
        BytePtr(counts.data_ptr()), BytePtr(out.data_ptr()), BytePtr(outw.data_ptr()),
        BytePtr(local_workspace),
        reinterpret_cast<uint8_t*>(const_cast<ascend_moonep::MoonEPUdmaCombineTilingData*>(&tiling)));
#else
    (void)hidden; (void)weights; (void)dst;
    (void)groups; (void)dups; (void)counts; (void)out;
    (void)outw; (void)local_workspace; (void)tiling;
    TORCH_CHECK(false, "This kernel requires an Ascend950 UDMA build");
#endif
}

void LaunchPlanningMetadataOnly(
    torch::Tensor dst, torch::Tensor groups, torch::Tensor dups, torch::Tensor counts,
    const ascend_moonep::PlanningTilingData& tiling) {
#if defined(ASCEND_MOONEP_UDMA)
    planning_server_dedup_kernel_do(GetCurrentAclStream(), nullptr, nullptr, BytePtr(dst.data_ptr()),
        nullptr, nullptr, BytePtr(groups.data_ptr()), BytePtr(dups.data_ptr()), BytePtr(counts.data_ptr()),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        reinterpret_cast<uint8_t*>(const_cast<ascend_moonep::PlanningTilingData*>(&tiling)), 0);
#else
    (void)dst; (void)groups; (void)dups; (void)counts;
    (void)tiling;
    TORCH_CHECK(false, "This kernel requires an Ascend950 UDMA build");
#endif
}
