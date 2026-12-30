// arch_dispatch.h — Runtime GPU architecture detector & kernel profile loader.
// HIP targets RDNA2; CUDA selects a profile by compute capability (gpu::arch()).
#pragma once

#include <string>
#include <vector>

namespace nc::gpu {

enum class GpuArch { Ampere = 0, Ada = 1, Blackwell = 2, RDNA2 = 3 };

struct GpuKernelProfile {
    GpuArch arch = GpuArch::Ampere;
    const char* name = "ampere";
    int sm = 80;                       // CUDA compute capability; 0 on HIP
    bool has_tc_bf16 = true;
    bool has_hw_e4m3 = false;
    bool has_l2_evict_first = true;
    bool has_nvfp4 = false;
    int gemm_tc_bm_large = 64;
    int gemm_tc_bm_small = 32;
    int pexp_tc_default = 1;
    std::vector<std::string> nvrtc_defines;
};

// Returns the kernel profile for the active device.
const GpuKernelProfile& kernel_profile();

// Human-readable one-line summary for startup logs (e.g., "blackwell (sm_120): TC-BF16, HW-E4M3, L2-evict, NVFP4").
std::string kernel_profile_desc();

} // namespace nc::gpu
