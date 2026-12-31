// arch_dispatch.cpp — Runtime GPU architecture dispatcher across Ampere, Ada, Hopper, and Blackwell.
#include "arch_dispatch.h"
#include "cuda.h"
#include "hip_target.h"
#include "blackwell/blackwell_kernels.h"
#include "blackwell/blackwell_dc_kernels.h"
#include "hopper/hopper_kernels.h"
#include "ada/ada_kernels.h"
#include "ampere/ampere_kernels.h"

#include <cstdio>
#include <cstring>

namespace nc::gpu {

namespace {

bool name_is_geforce(const char* dev_name) {
    if (!dev_name || !*dev_name) return false;
    return std::strstr(dev_name, "GeForce") != nullptr;
}

template <class P>
GpuKernelProfile make_profile(GpuArch a, int sm, const char* dev_name) {
    GpuKernelProfile p;
    p.arch = a;
    p.name = P::kName;
    p.sm = sm;
    p.is_consumer_geforce = name_is_geforce(dev_name);
    p.has_tc_bf16 = P::kHasTcBf16;
    p.has_hw_e4m3 = P::kHasHwE4M3;
    p.has_l2_evict_first = P::kHasL2EvictFirst;
    p.has_nvfp4 = P::kHasNvfp4;
    p.has_wgmma = P::kHasWgmma;
    p.has_tma = P::kHasTma;
    p.has_tcgen05 = P::kHasTcgen05;
    p.has_tmem = P::kHasTmem;
    p.has_mma_block_scale = P::kHasMmaBlockScale;
    p.is_sm103 = (sm == 103);
    p.max_smem_per_block = P::kDefaultSmemPerBlock;
    p.gemm_tc_bm_large = P::kGemmTcBmLarge;
    p.gemm_tc_bm_small = P::kGemmTcBmSmall;
    p.pexp_tc_default = P::kPexpTcDefault;
    p.nvrtc_defines = P::nvrtc_defines();
    if (p.is_sm103) p.nvrtc_defines.push_back("NC_SM_103=1");
    if (p.is_consumer_geforce) p.nvrtc_defines.push_back("NC_IS_GEFORCE=1");
    return p;
}

} // namespace

GpuKernelProfile resolve_profile(int sm, const char* dev_name) {
    if (sm >= 120) return make_profile<blackwell::Profile>(GpuArch::BlackwellRTX, sm, dev_name);
    if (sm >= 100) return make_profile<blackwell_dc::Profile>(GpuArch::BlackwellDC, sm, dev_name);
    if (sm >= 90)  return make_profile<hopper::Profile>(GpuArch::Hopper, sm, dev_name);
    if (sm >= 89)  return make_profile<ada::Profile>(GpuArch::Ada, sm, dev_name);
    if (sm >= 86)  return make_profile<ampere::ProfileGA10x>(GpuArch::AmpereGA10x, sm, dev_name);
    return make_profile<ampere::ProfileA100>(GpuArch::AmpereA100, sm, dev_name);
}

const GpuKernelProfile& kernel_profile() {
    static const GpuKernelProfile prof = []() {
#ifdef NC_HIP
        GpuKernelProfile p;
        const int gen = hip_generation(arch_nvrtc_target(), 32);
        NC_CHECK(gen, "HIP profile requested before device initialization");
        switch (gen) {
        case 2: p.arch = GpuArch::RDNA2; p.name = "rdna2"; break;
        case 3: p.arch = GpuArch::RDNA3; p.name = "rdna3"; break;
        case 4: p.arch = GpuArch::RDNA4; p.name = "rdna4"; break;
        }
        p.sm = 0;
        p.has_tc_bf16 = p.has_l2_evict_first = false;
        p.gemm_tc_bm_large = p.gemm_tc_bm_small = p.pexp_tc_default = 0;
        p.nvrtc_defines = {strf("NC_GPU_ARCH_RDNA%d=1", gen),
                           "NC_HAS_TC_BF16=0", "NC_HAS_HW_E4M3=0", "NC_HAS_L2_EVICT_FIRST=0", "NC_HAS_NVFP4=0"};
#else
        GpuKernelProfile p = resolve_profile(arch(), device_name());
#endif
        p.sm_count = sm_count();
        p.l2_bytes = l2_cache_bytes();
        p.max_smem_per_sm = max_smem_per_sm();
        if (max_smem_per_block() > 0) p.max_smem_per_block = max_smem_per_block();
        return p;
    }();
    return prof;
}

std::string kernel_profile_desc() {
    const GpuKernelProfile& p = kernel_profile();
#ifdef NC_HIP
    return strf("%s (%s, wave32) software kernels", p.name, arch_nvrtc_target().c_str());
#else
    char buf[320];
    snprintf(buf, sizeof(buf),
             "%s (sm_%d): TC-BF16=%s, HW-E4M3=%s, L2-evict=%s, NVFP4=%s%s%s%s",
             p.name, p.sm,
             p.has_tc_bf16 ? "on" : "off",
             p.has_hw_e4m3 ? "on" : "sw",
             p.has_l2_evict_first ? "on" : "off",
             p.has_nvfp4 ? "on" : "sw",
             p.has_wgmma ? ", WGMMA=on" : "",
             p.has_tcgen05 ? ", tcgen05=on" : "",
             p.has_mma_block_scale ? ", mma-bs=on" : "");
    return buf;
#endif
}

} // namespace nc::gpu
