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

namespace ascend_moonep {

inline constexpr uint32_t kRankUrmaMaxGroupWidth = 16;
inline constexpr uint32_t kRankUrmaSignalBytes = 512;
inline constexpr uint32_t kRankUrmaSignalSlots = 6;
inline constexpr uint32_t kRankUrmaSyncBytesPerRank =
    kRankUrmaMaxGroupWidth * kRankUrmaSignalSlots * kRankUrmaSignalBytes;

// The extension links the host functions. Bisheng builds local copies in
// the same translation unit as the rank kernels, never in the server library.
#if !defined(USE_SIMT) || !defined(ASCEND_MOONEP_UDMA)
bool UseRankUrmaStripe(uint32_t ranks);
bool SupportsRankUrma(uint32_t ranks);
uint32_t RankUrmaGroupWidth(uint32_t ranks);
#endif

}  // namespace ascend_moonep
