// arch_dispatch.h — Runtime GPU architecture detector & kernel profile loader.
// Selects core/kernels/gpu/{blackwell,hopper,ada,ampere} profiles from live CUDA compute capability.
#pragma once

#include <string>
#include <vector>

namespace nc::gpu {

enum class GpuArch {
    AmpereA100 = 0,   // sm_80 (A100, A30)
    AmpereGA10x = 1,  // sm_86 / sm_87 (RTX 30-series, A10, A40, RTX A4000–A6000)
    Ada = 2,          // sm_89 (RTX 40-series, L4, L40, L40S, RTX 4000–6000 Ada)
    Hopper = 3,       // sm_90 / sm_90a (H100, H200, GH200, H20)
    BlackwellDC = 4,  // sm_100 / sm_103 (B200, GB200, B300, GB300)
    BlackwellRTX = 5, // sm_120 / sm_121 (RTX 5060–5090, RTX PRO 6000 Blackwell)
    RDNA2 = 6,        // gfx1030 wave32
    RDNA3 = 7,        // gfx11 wave32
    RDNA4 = 8,        // gfx12 wave32
};

struct GpuKernelProfile {
    GpuArch arch = GpuArch::AmpereGA10x;
    const char* name = "ampere-ga10x";
    int sm = 86;
    int sm_count = 0;
    int l2_bytes = 0;
    int max_smem_per_sm = 0;
    int max_smem_per_block = 99 * 1024;
    bool is_consumer_geforce = false;   // Half-rate FP32-acc BF16/FP8 on GeForce RTX 30/40/50
    bool has_tc_bf16 = true;
    bool has_hw_e4m3 = false;
    bool has_l2_evict_first = true;
    bool has_nvfp4 = false;
    bool has_wgmma = false;
    bool has_tma = false;
    bool has_tcgen05 = false;
    bool has_tmem = false;
    bool has_mma_block_scale = false;
    bool is_sm103 = false;
    int gemm_tc_bm_large = 64;
    int gemm_tc_bm_small = 32;
    int pexp_tc_default = 1;
    std::vector<std::string> nvrtc_defines;
};

// Pure helper mapping (sm, device_name) -> profile (also used by unit tests).
GpuKernelProfile resolve_profile(int sm, const char* dev_name = "");

// Detects the active GPU architecture via gpu::arch() + queried CUDA attributes.
const GpuKernelProfile& kernel_profile();

// Human-readable one-line summary for startup logs & JSON telemetry.
std::string kernel_profile_desc();

} // namespace nc::gpu
