#include "gpu/driver.h"
#include "hip_target.h"

namespace nc::gpu {
GpuKernelProfile device_profile() {
    GpuKernelProfile p;
    switch (hip_generation(compiler_target(), 32)) {
    case 2: p.arch = GpuArch::RDNA2; p.name = rdna2::name; p.compiler_defines = {rdna2::define}; break;
    case 3: p.arch = GpuArch::RDNA3; p.name = rdna3::name; p.compiler_defines = {rdna3::define}; break;
    case 4: p.arch = GpuArch::RDNA4; p.name = rdna4::name; p.compiler_defines = {rdna4::define}; break;
    default: die("unsupported or uninitialized HIP device");
    }
    p.sm = 0;
    p.has_tc_bf16 = p.has_l2_evict_first = false;
    p.gemm_tc_bm_large = p.gemm_tc_bm_small = p.pexp_tc_default = 0;
    p.compiler_defines.insert(p.compiler_defines.end(), {
        "NC_HAS_TC_BF16=0", "NC_HAS_HW_E4M3=0", "NC_HAS_L2_EVICT_FIRST=0", "NC_HAS_NVFP4=0"});
    return p;
}

std::string kernel_profile_desc() {
    return strf("%s (%s, wave32, experimental)", kernel_profile().name, compiler_target().c_str());
}
}
