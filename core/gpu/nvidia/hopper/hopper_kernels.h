// hopper_kernels.h — NVIDIA Hopper (sm_90 / sm_90a: H100, H200, GH200, H20) GPU kernel profile.
#pragma once

#include <string>
#include <vector>

namespace nc::gpu::hopper {

struct Profile {
    static constexpr const char* kName = "hopper";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = true;
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = false;          // No native hardware FP4 / e2m1 on Hopper
    static constexpr bool kHasWgmma = true;           // Requires sm_90a NVRTC target
    static constexpr bool kHasTma = true;             // cp.async.bulk.tensor
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTmem = false;
    static constexpr bool kHasMmaBlockScale = false;
    static constexpr int kDefaultSmemPerBlock = 227 * 1024;
    static constexpr int kGemmTcBmLarge = 128;        // 228 KB SMEM/SM + 50 MB L2
    static constexpr int kGemmTcBmSmall = 64;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> compiler_defines() {
        return {
            "NC_GPU_ARCH_HOPPER=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=1",
            "NC_HAS_L2_EVICT_FIRST=1",
            "NC_HAS_NVFP4=0",
            "NC_HAS_WGMMA=1",
            "NC_HAS_TMA=1",
            "NC_HAS_TCGEN05=0",
            "NC_HAS_TMEM=0",
            "NC_HAS_MMA_BLOCK_SCALE=0",
        };
    }
};

} // namespace nc::gpu::hopper
