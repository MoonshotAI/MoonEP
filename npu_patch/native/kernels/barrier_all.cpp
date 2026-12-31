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

// SPDX-License-Identifier: Apache-2.0
#include "ascend_moonep/kernels/launch.h"
#include "acl/acl.h"
#include "kernel_operator.h"
#include "shmem.h"

// Match the SDK mixed barrier algorithm, using AIVs and no AIC.
// This is a barrier (quiet + team sync), not the vector sync-only wrapper.
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__
void aclshmemi_barrier_all_on_stream_aiv_kernel(uint64_t ffts_config) {
    util_set_ffts_config(ffts_config);
    aclshmemi_barrier_algo<true>(ACLSHMEM_TEAM_WORLD);
}

extern "C" ASCEND_MOONEP_EXPORT int aclshmemx_barrier_all_on_stream_aiv(void* stream) {
    return moonep_barrier_all_on_stream_aiv(stream, 1);
}

extern "C" ASCEND_MOONEP_EXPORT int moonep_barrier_all_on_stream_aiv(void* stream, uint32_t blocks) {
    (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
    aclshmemi_barrier_all_on_stream_aiv_kernel<<<blocks, nullptr, stream>>>(shmemx_get_ffts_config());
    return aclrtGetLastError(ACL_RT_THREAD_LEVEL);
}
