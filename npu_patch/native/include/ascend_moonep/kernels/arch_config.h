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

// Architecture-dependent planning-kernel parameters, centralized here so the
// host/device code selects the right values purely from the ASCEND_MOONEP_ARCH_*
// macros injected by the build (see native/CMakeLists.txt) instead of open-coding
// per-arch constants at each call site.
//
//   A2 / A3 : Ascend910B / Ascend910_93, NPU arch 2201, non-SIMT
//   A5      : Ascend950,           NPU arch 3510, SIMT

#include <cstdint>

namespace ascend_moonep {

#if defined(ASCEND_MOONEP_ARCH_A5)
// A5 (3510 / SIMT)
inline constexpr uint32_t kPlanningUbSizeBytes = 216 * 1024;
#else
// A2 / A3 (2201 / non-SIMT)
inline constexpr uint32_t kPlanningUbSizeBytes = 192 * 1024;
#endif

// A5 MTE consumes the SIMT server plan built with UDMA support.
#if defined(ASCEND_MOONEP_ARCH_A3) || (defined(ASCEND_MOONEP_ARCH_A5) && defined(ASCEND_MOONEP_UDMA))
inline constexpr bool kMteServerAvailable = true;
#else
inline constexpr bool kMteServerAvailable = false;
#endif

#if defined(ASCEND_MOONEP_ARCH_A5) && defined(ASCEND_MOONEP_UDMA)
inline constexpr bool kUdmaAvailable = true;
#else
inline constexpr bool kUdmaAvailable = false;
#endif

// Physical server domain; rank-mode metadata is unchanged.
#ifndef ASCEND_MOONEP_RANKS_PER_SERVER
#if defined(ASCEND_MOONEP_ARCH_A3)
#define ASCEND_MOONEP_RANKS_PER_SERVER 16
#else
#define ASCEND_MOONEP_RANKS_PER_SERVER 8
#endif
#endif
inline constexpr uint32_t kServerRanksPerDomain = ASCEND_MOONEP_RANKS_PER_SERVER;
#if defined(ASCEND_MOONEP_ARCH_A3)
static_assert(kServerRanksPerDomain == 8 || kServerRanksPerDomain == 16, "Unsupported A3 server domain");
#else
static_assert(kServerRanksPerDomain == 8, "SIMT server planning requires 8 ranks per domain");
#endif

} // namespace ascend_moonep
