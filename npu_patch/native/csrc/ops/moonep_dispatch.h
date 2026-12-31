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

// Plan-driven fused MoonEP dispatch + local duplicate expansion.
// Writes the local result directly into SHMEM-backed output tensors.
void
MoonEPDispatch(
    torch::Tensor hidden_sh,
    c10::optional<torch::Tensor> route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    c10::optional<torch::Tensor> route_weights_buf,
    torch::Tensor sync_buffer,
    int64_t S,
    int64_t H,
    int64_t K,
    int64_t R,
    int64_t rank,
    bool use_udma,
    int64_t num_sms = 32,
    bool server_dedup = false);

void
MoonEPDispatchProfile(
    torch::Tensor hidden_sh,
    c10::optional<torch::Tensor> route_weights,
    torch::Tensor dst,
    torch::Tensor dup_groups,
    torch::Tensor dup_loffs,
    torch::Tensor dup_counts,
    torch::Tensor hidden_buf,
    c10::optional<torch::Tensor> route_weights_buf,
    torch::Tensor sync_buffer,
    torch::Tensor profile_cycles,
    int64_t S,
    int64_t H,
    int64_t K,
    int64_t R,
    int64_t rank,
    bool use_udma,
    bool server_dedup);

}  // namespace ascend_moonep::ops
