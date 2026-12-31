#pragma once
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
    if (id == "gfx1030") return 2;
    if (id.starts_with("gfx11")) return 3;
    if (id.starts_with("gfx12")) return 4;
    return 0;
}

} // namespace nc::gpu
