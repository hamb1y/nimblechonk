#include "gpu/dispatch.h"
#include "gpu/backend.h"
#include "gpu/driver.h"

namespace nc::gpu {
const GpuKernelProfile& kernel_profile() {
    static const GpuKernelProfile prof = []() {
        GpuKernelProfile p = device_profile();
        p.sm_count = sm_count();
        p.l2_bytes = l2_cache_bytes();
        p.max_smem_per_sm = max_smem_per_sm();
        if (max_smem_per_block() > 0) p.max_smem_per_block = max_smem_per_block();
        return p;
    }();
    return prof;
}

} // namespace nc::gpu
