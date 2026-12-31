// ampere_kernels.h — NVIDIA Ampere profiles:
//   * ProfileA100  (sm_80: A100 40/80GB, A30 24GB — 164 KB SMEM/SM, 24–40 MB L2, full-rate BF16)
//   * ProfileGA10x (sm_86: RTX 3060–3090 Ti, A10, A40, RTX A4000–A6000 — 100 KB SMEM/SM, 3–6 MB L2)
#pragma once

#include <string>
#include <vector>

namespace nc::gpu::ampere {

struct ProfileA100 {
    static constexpr const char* kName = "ampere-a100";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = false;         // Bit-exact software E4M3 decode fallback
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = false;
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTma = false;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTmem = false;
    static constexpr bool kHasMmaBlockScale = false;
    static constexpr int kDefaultSmemPerBlock = 163 * 1024;
    static constexpr int kGemmTcBmLarge = 128;        // 164 KB SMEM/SM + 40 MB L2
    static constexpr int kGemmTcBmSmall = 64;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> compiler_defines() {
        return {
            "NC_GPU_ARCH_AMPERE=1",
            "NC_GPU_ARCH_AMPERE_SM80=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=0",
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

struct ProfileGA10x {
    static constexpr const char* kName = "ampere-ga10x";
    static constexpr bool kHasTcBf16 = true;
    static constexpr bool kHasHwE4M3 = false;         // Bit-exact software E4M3 decode fallback
    static constexpr bool kHasL2EvictFirst = true;
    static constexpr bool kHasNvfp4 = false;
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTma = false;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTmem = false;
    static constexpr bool kHasMmaBlockScale = false;
    static constexpr int kDefaultSmemPerBlock = 99 * 1024;
    static constexpr int kGemmTcBmLarge = 64;         // Keep working sets inside 3–6 MB L2
    static constexpr int kGemmTcBmSmall = 32;
    static constexpr int kPexpTcDefault = 1;

    static std::vector<std::string> compiler_defines() {
        return {
            "NC_GPU_ARCH_AMPERE=1",
            "NC_GPU_ARCH_AMPERE_SM86=1",
            "NC_HAS_TC_BF16=1",
            "NC_HAS_HW_E4M3=0",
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

using Profile = ProfileGA10x;

} // namespace nc::gpu::ampere
