#include "profile.h"
#include "nvml.h"
#include "gpu/driver.h"

namespace nc::gpu {
int compute_capability();
const MemoryMonitor* memory_monitor() {
    static const MemoryMonitor monitor{
        [] { return nvml::memory_open(pci_bus_id().c_str()); }, nvml::memory
    };
    return &monitor;
}

GpuKernelProfile device_profile() {
    return resolve_profile(compute_capability(), device_name());
}

std::string kernel_profile_desc() {
    const GpuKernelProfile& p = kernel_profile();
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
}

} // namespace nc::gpu
