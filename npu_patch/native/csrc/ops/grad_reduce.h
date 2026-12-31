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

#include <torch/extension.h>

namespace ascend_moonep::ops {

// Shared local scratch for both URMA entries, in FP32 elements (0 for invalid blocks).
int64_t GradReduceWorkspaceElements(int64_t blocks);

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
    bool use_udma);

// Extension for canonical targets; the dense entry and its backend contract
// remain unchanged. use_udma selects MTE or UDMA; UDMA requires caller-owned
// local workspace. Both use pre/post barriers.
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
    bool use_udma = false,
    torch::Tensor udma_workspace = {});

}  // namespace ascend_moonep::ops
