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
#include "shmem.h"
#include <sstream>
#include <stdexcept>
#include <string>

inline void CheckAclStatus(aclError status, const char* expression, const char* file, int line) {
    if (status == ACL_SUCCESS) {
        return;
    }
    std::ostringstream oss;
    oss << "ACL call failed: " << expression << ", status=" << status
        << ", location=" << file << ':' << line;
    throw std::runtime_error(oss.str());
}

inline void CheckShmemStatus(int status, const char* expression, const char* file, int line) {
    if (status == ACLSHMEM_SUCCESS) {
        return;
    }
    std::ostringstream oss;
    oss << "CANN SHMEM call failed: " << expression << ", status=" << status
        << ", location=" << file << ':' << line;
    throw std::runtime_error(oss.str());
}

#define ASCEND_MOONEP_CHECK_ACL(expr) CheckAclStatus((expr), #expr, __FILE__, __LINE__)
#define ASCEND_MOONEP_CHECK_SHMEM(expr) CheckShmemStatus((expr), #expr, __FILE__, __LINE__)
