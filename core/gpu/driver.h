#pragma once
#include "gpu/backend.h"
#include "gpu/dispatch.h"

namespace nc::gpu {
GpuKernelProfile device_profile();
// Called under the budget lock. Must never re-enter the memory manager.
size_t driver_free();
struct MemoryMonitor {
    bool (*open)();
    bool (*read)(u64*, u64*);
};
// A null monitor means driver_free() already reports physical free memory.
const MemoryMonitor* memory_monitor();
}
