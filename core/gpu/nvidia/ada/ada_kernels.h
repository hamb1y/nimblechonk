// ada_kernels.h — NVIDIA Ada Lovelace (sm_89: RTX 4060–4090, L4, L40, L40S, RTX 4000–6000 Ada) profile.
#pragma once

#include <string>
#include <vector>

namespace nc::gpu::ada {

struct Profile {
    static constexpr const char* kName = "ada";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = true;          // mma.sync.m16n8k32 e4m3/e5m2 (GeForce FP32-acc half-rate)
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = false;          // No native hardware FP4 / e2m1 on Ada
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTma = false;            // cp.async only
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTmem = false;
    static constexpr bool kHasMmaBlockScale = false;
    static constexpr int kDefaultSmemPerBlock = 99 * 1024;
    static constexpr int kGemmTcBmLarge = 64;
    static constexpr int kGemmTcBmSmall = 32;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> compiler_defines() {
        return {
            "NC_GPU_ARCH_ADA=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=1",
            "NC_HAS_L2_EVICT_FIRST=1",
            "NC_HAS_NVFP4=0",
            "NC_HAS_WGMMA=0",
            "NC_HAS_TMA=0",
            "NC_HAS_TCGEN05=0",
            "NC_HAS_TMEM=0",
            "NC_HAS_MMA_BLOCK_SCALE=0",
        };
    }
};

} // namespace nc::gpu::ada
