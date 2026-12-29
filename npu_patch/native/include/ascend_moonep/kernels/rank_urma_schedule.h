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
