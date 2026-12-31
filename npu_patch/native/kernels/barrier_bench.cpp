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

#include "kernel_operator.h"
#include "shmem.h"

#include "ascend_moonep/kernels/launch.h"

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
device_barrier_bench_kernel(int32_t iterations) {
    for (int32_t i = 0; i < iterations; ++i) {
        aclshmemx_barrier_all_vec();
    }
}

extern "C" ASCEND_MOONEP_EXPORT void device_barrier_bench_kernel_do(
    void* stream,
    int32_t iterations,
    int32_t block_dim) {
    device_barrier_bench_kernel<<<block_dim, nullptr, stream>>>(iterations);
}
