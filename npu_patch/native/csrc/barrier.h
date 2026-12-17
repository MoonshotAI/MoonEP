#pragma once
#include <acl/acl.h>
#include <cstdint>
#include <string_view>

namespace ascend_moonep {
void SetWorldBarrierPolicy(std::string_view mode, int64_t num_sms, bool validate_only);
void ResetWorldBarrierPolicy();

// Process-wide on-stream policy, independent of the payload transport.
void BarrierAllOnStream(aclrtStream stream);
}
