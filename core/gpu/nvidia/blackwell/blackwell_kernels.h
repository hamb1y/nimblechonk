// blackwell_kernels.h — NVIDIA Consumer / Pro Blackwell (sm_120 / sm_121: RTX 5060–5090, RTX PRO 6000) profile.
#pragma once

#include <string>
#include <vector>

namespace nc::gpu::blackwell {

struct Profile {
    static constexpr const char* kName = "blackwell-rtx";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = true;
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = true;
    static constexpr bool kHasWgmma = false;          // Consumer sm_120 uses warp-sync mma.sync
    static constexpr bool kHasTma = true;             // Unicast TMA (cluster dim 1x1x1)
    static constexpr bool kHasTcgen05 = false;        // No tcgen05 / TMEM on sm_120
    static constexpr bool kHasTmem = false;
    static constexpr bool kHasMmaBlockScale = true;   // mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale (compute_120a)
    static constexpr int kDefaultSmemPerBlock = 99 * 1024;
    static constexpr int kGemmTcBmLarge = 64;
    static constexpr int kGemmTcBmSmall = 32;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> compiler_defines() {
        return {
            "NC_GPU_ARCH_BLACKWELL=1",
            "NC_GPU_ARCH_BLACKWELL_RTX=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=1",
            "NC_HAS_L2_EVICT_FIRST=1",
            "NC_HAS_NVFP4=1",
            "NC_HAS_WGMMA=0",
            "NC_HAS_TMA=1",
            "NC_HAS_TCGEN05=0",
            "NC_HAS_TMEM=0",
            "NC_HAS_MMA_BLOCK_SCALE=1",
        };
    }
};

} // namespace nc::gpu::blackwell
