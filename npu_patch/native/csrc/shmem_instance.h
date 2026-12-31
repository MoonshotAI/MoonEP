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

#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <torch/custom_class.h>

class ShmemInstance : public torch::jit::CustomClassHolder {
public:
    ShmemInstance(
        int64_t rank,
        int64_t world_size,
        std::string ip_port);

    ~ShmemInstance();

    ShmemInstance(const ShmemInstance&) = delete;
    ShmemInstance& operator=(const ShmemInstance&) = delete;

    void Init();
    void Init(int64_t local_mem_size);
    void Barrier();
    void WaitHandle(aclrtStream stream) const;
    void Synchronize(aclrtStream stream) const;
    void Destroy();

    uint64_t FftsAddr() const;
    bool Initialized() const;
    bool IsAvailable() const;
    int64_t Rank() const;
    int64_t WorldSize() const;

private:
    void InitRuntime();
    void DestroyNoThrow() noexcept;

    int rank_;
    int world_size_;
    uint64_t local_mem_size_;
    std::string ip_port_;
    bool initialized_;
    bool acquired_global_runtime_;

    uint64_t ffts_addr_;
};
