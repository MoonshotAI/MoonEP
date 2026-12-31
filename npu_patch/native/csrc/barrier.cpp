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

#include "barrier.h"

#include <atomic>
#include <cstdlib>
#include <limits>
#include <torch/extension.h>
#include "shmem.h"
#include "host_device/shmem_common_types.h"
#include "ascend_moonep/kernels/launch.h"

// Same active-instance state used by the pinned SHMEM host barrier. Use its
// actual default stream, including after an instance context switch.
extern aclshmem_host_state_t g_state_host;

namespace ascend_moonep {
namespace {
enum class Mode : uint32_t { Unbound, Mixed, Aiv, Unified };
struct Policy {
    Mode mode = Mode::Unbound;
    uint32_t num_sms = 0;
};
std::atomic<Policy> world_policy{Policy{}};

Mode ParseMode(std::string_view mode) {
    if (mode == "mixed") return Mode::Mixed;
    if (mode == "aiv") return Mode::Aiv;
    TORCH_CHECK(mode == "aiv-unified",
                "ASCEND_MOONEP_BARRIER_MODE must be mixed, aiv, or aiv-unified");
    return Mode::Unified;
}
} // namespace

void SetWorldBarrierPolicy(std::string_view mode, int64_t num_sms, bool validate_only) {
    TORCH_CHECK(aclshmemx_init_status() != ACLSHMEM_STATUS_IS_INITIALIZED,
                "configure MoonEP WORLD barrier before SHMEM initialization");
    TORCH_CHECK(num_sms > 0 && num_sms <= std::numeric_limits<uint32_t>::max(),
                "MoonEP Buffer num_sms must be a positive uint32");
    const Policy requested{ParseMode(mode), static_cast<uint32_t>(num_sms)};
    auto current = world_policy.load();
    if (!validate_only && current.mode == Mode::Unbound &&
        world_policy.compare_exchange_strong(current, requested)) return;
    if (current.mode == Mode::Unbound) return;
    TORCH_CHECK(current.mode == requested.mode,
                "all Buffers in one SHMEM WORLD must use the same barrier_mode");
    TORCH_CHECK(current.mode != Mode::Unified || current.num_sms == requested.num_sms,
                "all Buffers using aiv-unified in one SHMEM WORLD must use the same num_sms; expected ",
                current.num_sms, ", got ", requested.num_sms);
}

void ResetWorldBarrierPolicy() {
    world_policy.store(Policy{});
}

void BarrierAllOnStream(aclrtStream stream) {
    auto policy = world_policy.load();
    if (policy.mode == Mode::Unbound) {
        const char* setting = std::getenv("ASCEND_MOONEP_BARRIER_MODE");
        policy = {setting == nullptr ? Mode::Unified : ParseMode(setting), 32};
    }
    if (policy.mode == Mode::Mixed) {
        aclshmemx_barrier_all_on_stream(stream);
        return;
    }
    TORCH_CHECK(aclshmemx_init_status() == ACLSHMEM_STATUS_IS_INITIALIZED,
                "shmem is not initialized, please initialize first");
    if (stream == nullptr) stream = g_state_host.default_stream;
    if (policy.mode == Mode::Aiv) {
        TORCH_CHECK(aclshmemx_barrier_all_on_stream_aiv(stream) == ACL_SUCCESS,
                    "single AIV barrier launch failed");
        return;
    }
    TORCH_CHECK(moonep_barrier_all_on_stream_aiv(stream, policy.num_sms) == ACL_SUCCESS,
                "unified AIV barrier launch failed (num_sms=", policy.num_sms, ")");
}
}
