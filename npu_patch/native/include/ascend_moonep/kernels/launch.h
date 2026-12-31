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

#pragma once

#include <cstdint>

#if defined(__GNUC__)
#define ASCEND_MOONEP_EXPORT __attribute__((visibility("default")))
#else
#define ASCEND_MOONEP_EXPORT
#endif

extern "C" {

// Experimental native GR barrier; public tensor/SPI ABI remains unchanged.

ASCEND_MOONEP_EXPORT void device_barrier_bench_kernel_do(
    void* stream,
    int32_t iterations,
    int32_t block_dim);

ASCEND_MOONEP_EXPORT void moonep_combine_kernel_do(
    void* stream,
    uint8_t* hidden_buf,
    uint8_t* weight_buf,
    uint8_t* dst,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* hidden_sk_out,
    uint8_t* route_weights_sk_out,
    uint8_t* tiling_host, bool server_dedup = false);

// Rank GET uses local staging; only Server PUT has a signal generation.
ASCEND_MOONEP_EXPORT void moonep_udma_combine_kernel_do(
    void* stream, uint8_t* hidden, uint8_t* weights,
    uint8_t* dst, uint8_t* groups, uint8_t* dups, uint8_t* counts,
    uint8_t* out, uint8_t* outw, uint8_t* workspace, uint8_t* tiling);

// Server-level dedup combine: consumes the execution plan produced by
// planning_server_dedup_kernel_do.
ASCEND_MOONEP_EXPORT void moonep_udma_combine_server_dedup_kernel_do(
    void* stream, uint8_t* hidden, uint8_t* weights, uint8_t* dst,
    uint8_t* groups, uint8_t* dups, uint8_t* counts, uint8_t* out, uint8_t* outw,
    uint8_t* workspace, uint8_t* plan, uint8_t* tiling,
    uint64_t magic);

ASCEND_MOONEP_EXPORT void moonep_dispatch_kernel_do(
    void* stream,
    uint8_t* hidden_sh,
    uint8_t* route_weights,
    uint8_t* dst,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* hidden_buf,
    uint8_t* route_weights_buf,
    uint8_t* tiling_host);

ASCEND_MOONEP_EXPORT void moonep_dispatch_udma_kernel_do(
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
    uint64_t magic);

ASCEND_MOONEP_EXPORT void moonep_dispatch_udma_profile_kernel_do(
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
    uint64_t magic);

ASCEND_MOONEP_EXPORT void moonep_dispatch_udma_server_dedup_kernel_do(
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
    uint64_t magic);

ASCEND_MOONEP_EXPORT void moonep_dispatch_udma_server_dedup_profile_kernel_do(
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
    uint64_t magic);

ASCEND_MOONEP_EXPORT void planning_kernel_do(
    void* stream,
    uint8_t* topk_idx,
    uint8_t* symmetric_buffer,
    uint8_t* dst,
    uint8_t* cu_seqlens,
    uint8_t* experts_to_copy,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* tpe_all,
    uint8_t* tpe_prefix,
    uint8_t* balance,
    uint8_t* z_tensor,
    uint8_t* alloc_tensor,
    uint8_t* alloc_cumsum,
    uint8_t* expert_offsets,
    uint8_t* core_expert_counts,
    uint8_t* dup_workspace,
    uint8_t* dup_key_workspace,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

// Server-level dedup planner: also materializes the combine execution plan when
// the tiling requests the fused mode.
ASCEND_MOONEP_EXPORT void planning_server_dedup_kernel_do(
    void* stream,
    uint8_t* topk_idx,
    uint8_t* symmetric_buffer,
    uint8_t* dst,
    uint8_t* cu_seqlens,
    uint8_t* experts_to_copy,
    uint8_t* dup_groups,
    uint8_t* dup_loffs,
    uint8_t* dup_counts,
    uint8_t* tpe_all,
    uint8_t* tpe_prefix,
    uint8_t* balance,
    uint8_t* z_tensor,
    uint8_t* alloc_tensor,
    uint8_t* alloc_cumsum,
    uint8_t* expert_offsets,
    uint8_t* core_expert_counts,
    uint8_t* dup_workspace,
    uint8_t* dup_key_workspace,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_MOONEP_EXPORT int moonep_shmem_grad_reduce(
    void* stream,
    void* expert_grads,
    void* reduce_buffers,
    const int32_t* experts_to_copy,
    int32_t experts,
    int32_t hidden,
    int32_t projection,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    int32_t blocks);

// Local canonical target pointer table; source slots remain symmetric.
ASCEND_MOONEP_EXPORT int moonep_shmem_grad_reduce_targets(
    void* stream, void* target_ptrs, void* reduce_buffers,
    const int32_t* experts_to_copy, int32_t epn, int32_t hidden,
    int32_t projection, int32_t ranks, int32_t slots, int32_t rank,
    int32_t blocks);

ASCEND_MOONEP_EXPORT int moonep_shmem_grad_reduce_targets_udma(
    void* stream, void* target_ptrs, void* reduce_buffers, void* workspace,
    const int32_t* experts_to_copy, int32_t epn, int32_t hidden,
    int32_t projection, int32_t ranks, int32_t slots, int32_t rank,
    int32_t blocks);

ASCEND_MOONEP_EXPORT int moonep_shmem_grad_reduce_udma(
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
    int32_t blocks);

ASCEND_MOONEP_EXPORT void prefetch_weight_kernel_do(
    void* stream,
    uint8_t* remote_expert,
    uint8_t* prefetch_buffers,
    uint8_t* experts_to_copy,
    int64_t num_experts,
    int64_t hidden,
    int64_t hidden_prime,
    int64_t num_slots,
    int64_t block_dim);

ASCEND_MOONEP_EXPORT void prefetch_weight_kernel_udma_do(
    void* stream,
    uint8_t* remote_expert,
    uint8_t* prefetch_buffers,
    uint8_t* experts_to_copy,
    int64_t num_experts,
    int64_t hidden,
    int64_t hidden_prime,
    int64_t num_slots,
    int64_t block_dim);

ASCEND_MOONEP_EXPORT int moonep_prefetch_pointer_push_mte(
    void* stream,
    const uint64_t* source_ptrs,
    void* weight_slots,
    const int32_t* experts_to_copy,
    int64_t row_elements,
    int32_t local_experts,
    int32_t ranks,
    int32_t slots,
    int32_t rank,
    int32_t blocks);



ASCEND_MOONEP_EXPORT int prefetch_pointer_push_udma_available();
ASCEND_MOONEP_EXPORT int aclshmemx_barrier_all_on_stream_aiv(void* stream);
ASCEND_MOONEP_EXPORT int moonep_barrier_all_on_stream_aiv(void* stream, uint32_t blocks);
ASCEND_MOONEP_EXPORT int moonep_prefetch_pointer_push_udma(
    void* stream, uint8_t* pointers, uint8_t* slots, uint8_t* plan,
    int64_t experts, int64_t row_elements, int64_t num_slots);

}  // extern "C"
