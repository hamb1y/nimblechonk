#pragma once
#include <algorithm>
#include <string>
#include <vector>

namespace nc::gpu {

// Emit PTX for the device when possible. Older NVRTC can still supply forward-compatible
// PTX, but architecture-specific "a" targets must match the hardware exactly.
inline std::string select_nvrtc_target(int sm, int version, const std::vector<int>& supported) {
    if (sm < 80) return {};
    int target = sm;
    if (!supported.empty()) {
        target = 0;
        for (int cc : supported)
            if (cc >= 80 && cc <= sm) target = std::max(target, cc);
        if (!target) return {};
    }
    bool accelerated = target == sm &&
        ((sm == 90 && version >= 120) ||
         ((sm == 100 || sm == 120) && version >= 128) ||
         ((sm == 103 || sm == 121) && version >= 129));
    return "compute_" + std::to_string(target) + (accelerated ? "a" : "");
}

} // namespace nc::gpu
