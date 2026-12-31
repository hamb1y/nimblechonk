// blackwell_dc_kernels.h — NVIDIA Datacenter Blackwell (sm_100 B200/GB200, sm_103 B300/GB300) profile.
#pragma once

#include <string>
#include <vector>

namespace nc::gpu::blackwell_dc {

struct Profile {
    static constexpr const char* kName = "blackwell-dc";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = true;
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = true;
    static constexpr bool kHasWgmma = false;          // Replaced by tcgen05.mma
    static constexpr bool kHasTma = true;             // Supports 2-CTA TMA multicast
    static constexpr bool kHasTcgen05 = true;         // Requires compute_100a / compute_103a
    static constexpr bool kHasTmem = true;            // 256 KB dedicated TMEM / SM
    static constexpr bool kHasMmaBlockScale = false;  // Uses tcgen05.mma block_scale
    static constexpr int kDefaultSmemPerBlock = 227 * 1024;
    static constexpr int kGemmTcBmLarge = 128;        // 228 KB SMEM/SM + 126 MB L2
    static constexpr int kGemmTcBmSmall = 64;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> compiler_defines() {
        return {
            "NC_GPU_ARCH_BLACKWELL_DC=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=1",
            "NC_HAS_L2_EVICT_FIRST=1",
            "NC_HAS_NVFP4=1",
            "NC_HAS_WGMMA=0",
            "NC_HAS_TMA=1",
            "NC_HAS_TCGEN05=1",
            "NC_HAS_TMEM=1",
            "NC_HAS_MMA_BLOCK_SCALE=0",
        };
    }
};

} // namespace nc::gpu::blackwell_dc
