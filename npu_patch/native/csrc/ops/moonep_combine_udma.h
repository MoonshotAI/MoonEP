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

#include <torch/extension.h>

namespace ascend_moonep::ops {

// Caller-owned-output overload selected by ASCEND_MOONEP_COMBINE_USE_UDMA.
// local_workspace is a Buffer-owned symmetric tensor used as this rank's
// gathered payload staging area, allocated in the same SHMEM heap as inputs.
void MoonEPUdmaCombine(
    torch::Tensor hidden_nvsh,
    c10::optional<torch::Tensor> route_weights_nvs,
    torch::Tensor sync_buffer,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor output_sh,
    c10::optional<torch::Tensor> output_sk,
    int64_t S,
    int64_t H,
    int64_t K,
    int64_t R,
    int64_t rank,
    torch::Tensor local_workspace,
    c10::optional<torch::Tensor> execution_plan = c10::nullopt);

int64_t RankUrmaCombineWorkspaceBytes(int64_t S, int64_t H, int64_t K, int64_t R);

// Rank Combine uses local staging, not the symmetric server PUT workspace.
void MoonEPUdmaCombineLegacy(
    torch::Tensor hidden_nvsh,
    c10::optional<torch::Tensor> route_weights_nvs,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor output_sh,
    c10::optional<torch::Tensor> output_sk,
    int64_t S,
    int64_t H,
    int64_t K,
    int64_t R,
    int64_t rank,
    torch::Tensor workspace,
    int64_t num_sms = 32);

}  // namespace ascend_moonep::ops
