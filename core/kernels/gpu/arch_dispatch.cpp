// arch_dispatch.cpp — Runtime GPU architecture dispatcher.
#include "arch_dispatch.h"
#include "cuda.h"
#ifndef NC_HIP
#include "blackwell/blackwell_kernels.h"
#include "ada/ada_kernels.h"
#include "ampere/ampere_kernels.h"
#endif

#include <cstdio>

namespace nc::gpu {

namespace {

#ifdef NC_HIP
// HIP init requires gfx1030 with wave32. Neither CUDA tensor cores nor
// NVIDIA cache policies are available; use the software decode paths.
struct Rdna2Profile {
    static constexpr const char* kName = "rdna2";
    static constexpr bool kHasTcBf16 = false;
    static constexpr bool kHasHwE4M3 = false;
    static constexpr bool kHasL2EvictFirst = false;
    static constexpr bool kHasNvfp4 = false;
    static constexpr int kGemmTcBmLarge = 0;
    static constexpr int kGemmTcBmSmall = 0;
    static constexpr int kPexpTcDefault = 0;

    static std::vector<std::string> nvrtc_defines() {
        return {
            "NC_GPU_ARCH_RDNA2=1",
            "NC_HAS_TC_BF16=0",
            "NC_HAS_HW_E4M3=0",
            "NC_HAS_L2_EVICT_FIRST=0",
            "NC_HAS_NVFP4=0",
        };
    }
};
#endif

template <class P>
GpuKernelProfile make_profile(GpuArch a, int sm) {
    GpuKernelProfile p;
    p.arch = a;
    p.name = P::kName;
    p.sm = sm;
    p.has_tc_bf16 = P::kHasTcBf16;
    p.has_hw_e4m3 = P::kHasHwE4M3;
    p.has_l2_evict_first = P::kHasL2EvictFirst;
    p.has_nvfp4 = P::kHasNvfp4;
    p.gemm_tc_bm_large = P::kGemmTcBmLarge;
    p.gemm_tc_bm_small = P::kGemmTcBmSmall;
    p.pexp_tc_default = P::kPexpTcDefault;
    p.nvrtc_defines = P::nvrtc_defines();
    return p;
}

} // namespace

const GpuKernelProfile& kernel_profile() {
    static const GpuKernelProfile prof = []() {
#ifdef NC_HIP
        return make_profile<Rdna2Profile>(GpuArch::RDNA2, 0);
#else
        const int sm = arch();
        if (sm >= 100) return make_profile<blackwell::Profile>(GpuArch::Blackwell, sm);
        if (sm >= 89)  return make_profile<ada::Profile>(GpuArch::Ada, sm);
        return make_profile<ampere::Profile>(GpuArch::Ampere, sm);
#endif
    }();
    return prof;
}

std::string kernel_profile_desc() {
    const GpuKernelProfile& p = kernel_profile();
    char buf[256];
#ifdef NC_HIP
    const char* target = "gfx1030, wave32";
#else
    char target[24];
    snprintf(target, sizeof(target), "sm_%d", p.sm);
#endif
    snprintf(buf, sizeof(buf), "%s (%s): TC-BF16=%s, HW-E4M3=%s, L2-evict=%s, NVFP4=%s",
             p.name, target,
             p.has_tc_bf16 ? "on" : "off",
             p.has_hw_e4m3 ? "on" : "sw",
             p.has_l2_evict_first ? "on" : "off",
             p.has_nvfp4 ? "on" : "sw");
    return buf;
}

} // namespace nc::gpu
