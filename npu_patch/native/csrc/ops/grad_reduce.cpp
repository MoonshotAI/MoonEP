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

#include "csrc/ops/grad_reduce.h"

#include <algorithm>
#include <limits>

#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "ascend_moonep/kernels/launch.h"
#include "ascend_moonep/kernels/types.h"
#include "shmem.h"

namespace ascend_moonep::ops {

int64_t GradReduceWorkspaceElements(int64_t blocks) {
    if (blocks < 1 || blocks > kGradReduceMaxAivs) {
        return 0;
    }
    return std::min(blocks * kGradReduceElementsPerAiv, kGradReduceMaxElements);
}

namespace {

void CheckNpuContiguous(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(
        tensor.device().type() == c10::DeviceType::PrivateUse1,
        name,
        " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckInt32(int64_t value, const char* name) {
    TORCH_CHECK(
        value >= std::numeric_limits<int32_t>::min() &&
            value <= std::numeric_limits<int32_t>::max(),
        name,
        " is outside int32 range");
}

void CheckCommon(
    const torch::Tensor& reduce_buffers,
    const torch::Tensor& experts_to_copy,
    int64_t hidden,
    int64_t projection,
    int64_t ranks,
    int64_t slots,
    int64_t rank,
    int64_t blocks) {
    CheckNpuContiguous(reduce_buffers, "reduce_buffers");
    CheckNpuContiguous(experts_to_copy, "experts_to_copy");
    TORCH_CHECK(
        reduce_buffers.scalar_type() == torch::kFloat32,
        "reduce_buffers must be float32");
    TORCH_CHECK(
        experts_to_copy.scalar_type() == torch::kInt32,
        "experts_to_copy must be int32");
    TORCH_CHECK(
        reduce_buffers.device() == experts_to_copy.device(),
        "reduce_buffers and experts_to_copy must be on the same device");
    TORCH_CHECK(
        hidden > 0 && projection > 0 && ranks > 0 && slots >= 0 && rank >= 0 &&
            rank < ranks && blocks > 0,
        "invalid grad_reduce dimensions/rank/blocks");
    TORCH_CHECK(
        reduce_buffers.dim() == 3 && reduce_buffers.size(0) == slots &&
            reduce_buffers.size(1) == hidden &&
            reduce_buffers.size(2) == projection,
        "reduce_buffers must have shape [slots, hidden, projection]");
    TORCH_CHECK(
        experts_to_copy.dim() == 2 && experts_to_copy.size(0) == ranks &&
            experts_to_copy.size(1) == slots,
        "experts_to_copy must have shape [ranks, slots]");
    CheckInt32(hidden, "hidden");
    CheckInt32(projection, "projection");
    CheckInt32(ranks, "ranks");
    CheckInt32(slots, "slots");
    CheckInt32(rank, "rank");
    CheckInt32(blocks, "blocks");
}

}  // namespace

void GradReduce(
    torch::Tensor expert_grads,
    torch::Tensor reduce_buffers,
    torch::Tensor experts_to_copy,
    int64_t epn,
    int64_t hidden,
    int64_t projection,
    int64_t ranks,
    int64_t slots,
    int64_t rank,
    int64_t blocks,
    bool use_udma) {
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    CheckNpuContiguous(expert_grads, "expert_grads");
    TORCH_CHECK(
        expert_grads.scalar_type() == torch::kFloat32,
        "expert_grads must be float32");
    TORCH_CHECK(
        expert_grads.device() == reduce_buffers.device(),
        "expert_grads and reduce_buffers must be on the same device");
    TORCH_CHECK(
        expert_grads.dim() == 3 && expert_grads.size(0) == epn &&
            expert_grads.size(1) == hidden &&
            expert_grads.size(2) == projection,
        "expert_grads must have shape [epn, hidden, projection]");
    CheckCommon(
        reduce_buffers,
        experts_to_copy,
        hidden,
        projection,
        ranks,
        slots,
        rank,
        blocks);
    TORCH_CHECK(
        epn > 0,
        "epn must be positive");
    CheckInt32(epn, "epn");
    if (use_udma) {
#if defined(ASCEND_MOONEP_UDMA)
        const int64_t elements = GradReduceWorkspaceElements(blocks);
        TORCH_CHECK(elements > 0, "UDMA grad_reduce requires 1..64 AIVs");
        torch::Tensor workspace = torch::empty(elements, expert_grads.options());
        const int ret = moonep_shmem_grad_reduce_udma(
            stream,
            expert_grads.data_ptr(),
            reduce_buffers.data_ptr(),
            workspace.data_ptr(),
            experts_to_copy.data_ptr<int32_t>(),
            static_cast<int32_t>(epn),
            static_cast<int32_t>(hidden),
            static_cast<int32_t>(projection),
            static_cast<int32_t>(ranks),
            static_cast<int32_t>(slots),
            static_cast<int32_t>(rank),
            static_cast<int32_t>(blocks));
        TORCH_CHECK(ret == 0, "grad_reduce kernel failed with ACL error: ", ret);
#else
        TORCH_CHECK(false,
            "grad_reduce UDMA kernel support is not enabled in this build; "
            "A2/A3 do not provide the UDMA grad_reduce kernel");
#endif
    } else {
        const int ret = moonep_shmem_grad_reduce(
            stream,
            expert_grads.data_ptr(),
            reduce_buffers.data_ptr(),
            experts_to_copy.data_ptr<int32_t>(),
            static_cast<int32_t>(epn),
            static_cast<int32_t>(hidden),
            static_cast<int32_t>(projection),
            static_cast<int32_t>(ranks),
            static_cast<int32_t>(slots),
            static_cast<int32_t>(rank),
            static_cast<int32_t>(blocks));
        TORCH_CHECK(ret == 0, "grad_reduce kernel failed with ACL error: ", ret);
    }
}

void GradReduceTargets(
    torch::Tensor target_ptrs,
    torch::Tensor reduce_buffers,
    torch::Tensor experts_to_copy,
    int64_t epn,
    int64_t hidden,
    int64_t projection,
    int64_t ranks,
    int64_t slots,
    int64_t rank,
    int64_t blocks,
    bool use_udma,
    torch::Tensor udma_workspace) {
#if !defined(ASCEND_MOONEP_UDMA)
    TORCH_CHECK(!use_udma,
        "canonical grad_reduce UDMA kernel support is not enabled in this build");
#endif
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    CheckNpuContiguous(target_ptrs, "target_ptrs");
    TORCH_CHECK(
        target_ptrs.scalar_type() == torch::kInt64 &&
            target_ptrs.dim() == 1 && target_ptrs.numel() == epn,
        "canonical target pointers must be contiguous INT64 [epn]");
    TORCH_CHECK(
        target_ptrs.device() == reduce_buffers.device(),
        "target_ptrs and reduce_buffers must be on the same device");
    CheckCommon(reduce_buffers, experts_to_copy, hidden, projection,
                ranks, slots, rank, blocks);
    TORCH_CHECK(epn > 0, "epn must be positive");
    CheckInt32(epn, "epn");

    // All ranks publish slots before launch. The kernel joins readers before clearing.
    if (use_udma) {
#if defined(ASCEND_MOONEP_UDMA)
        TORCH_CHECK(udma_workspace.defined(), "UDMA grad_reduce requires setup-owned workspace");
        CheckNpuContiguous(udma_workspace, "udma_workspace");
        TORCH_CHECK(udma_workspace.scalar_type() == torch::kFloat32 &&
                        udma_workspace.device() == reduce_buffers.device(),
                    "udma_workspace device/dtype is invalid");
        const int64_t elements = GradReduceWorkspaceElements(blocks);
        TORCH_CHECK(elements > 0, "UDMA grad_reduce requires 1..64 AIVs");
        TORCH_CHECK(udma_workspace.numel() >= elements,
                    "udma_workspace must be local FP32 scratch with at least ",
                    elements, " elements on the source device");
        const int ret = moonep_shmem_grad_reduce_targets_udma(
            stream,
            target_ptrs.data_ptr(),
            reduce_buffers.data_ptr(),
            udma_workspace.data_ptr(),
            experts_to_copy.data_ptr<int32_t>(),
            static_cast<int32_t>(epn),
            static_cast<int32_t>(hidden),
            static_cast<int32_t>(projection),
            static_cast<int32_t>(ranks),
            static_cast<int32_t>(slots),
            static_cast<int32_t>(rank),
            static_cast<int32_t>(blocks));
        TORCH_CHECK(ret == 0, "canonical grad_reduce kernel failed with ACL error: ", ret);
#endif
    } else {
        const int ret = moonep_shmem_grad_reduce_targets(
            stream,
            target_ptrs.data_ptr(),
            reduce_buffers.data_ptr(),
            experts_to_copy.data_ptr<int32_t>(),
            static_cast<int32_t>(epn),
            static_cast<int32_t>(hidden),
            static_cast<int32_t>(projection),
            static_cast<int32_t>(ranks),
            static_cast<int32_t>(slots),
            static_cast<int32_t>(rank),
            static_cast<int32_t>(blocks));
        TORCH_CHECK(ret == 0, "canonical grad_reduce kernel failed with ACL error: ", ret);
    }
}

}  // namespace ascend_moonep::ops
