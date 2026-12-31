#pragma once
#include "rdna2/profile.h"
#include "rdna3/profile.h"
#include "rdna4/profile.h"
#include <string_view>

namespace nc::gpu {

// HIP may append target feature flags, e.g. gfx1100:xnack-. HIPRTC takes
// the base processor name. All shuffle and reduction kernels require wave32.
constexpr std::string_view hip_processor(std::string_view target) {
    return target.substr(0, target.find(':'));
}
constexpr int hip_generation(std::string_view target, int wave) {
    const auto id = hip_processor(target);
    if (wave != 32 || id.size() != 7 || id.find_first_not_of("0123456789abcdef", 5) != id.npos) return 0;
    if (rdna2::matches(id)) return 2;
    if (rdna3::matches(id)) return 3;
    if (rdna4::matches(id)) return 4;
    return 0;
}

} // namespace nc::gpu
