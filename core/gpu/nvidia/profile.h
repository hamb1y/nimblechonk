// profile.h — Runtime GPU architecture dispatcher across Ampere, Ada, Hopper, and Blackwell.
#pragma once
#include "gpu/dispatch.h"
#include "blackwell/blackwell_kernels.h"
#include "blackwell/blackwell_dc_kernels.h"
#include "hopper/hopper_kernels.h"
#include "ada/ada_kernels.h"
#include "ampere/ampere_kernels.h"

#include <cstdio>
#include <cstring>

namespace nc::gpu {

namespace detail {

inline bool name_is_geforce(const char* dev_name) {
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
    p.compiler_defines = P::compiler_defines();
    if (p.is_sm103) p.compiler_defines.push_back("NC_SM_103=1");
    if (p.is_consumer_geforce) p.compiler_defines.push_back("NC_IS_GEFORCE=1");
    return p;
}

} // namespace

inline GpuKernelProfile resolve_profile(int sm, const char* dev_name = "") {
    if (sm >= 120) return detail::make_profile<blackwell::Profile>(GpuArch::BlackwellRTX, sm, dev_name);
    if (sm >= 100) return detail::make_profile<blackwell_dc::Profile>(GpuArch::BlackwellDC, sm, dev_name);
    if (sm >= 90)  return detail::make_profile<hopper::Profile>(GpuArch::Hopper, sm, dev_name);
    if (sm >= 89)  return detail::make_profile<ada::Profile>(GpuArch::Ada, sm, dev_name);
    if (sm >= 86)  return detail::make_profile<ampere::ProfileGA10x>(GpuArch::AmpereGA10x, sm, dev_name);
    return detail::make_profile<ampere::ProfileA100>(GpuArch::AmpereA100, sm, dev_name);
}

} // namespace nc::gpu
