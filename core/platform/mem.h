// mem.h — Aligned, virtual, hugepage, and pinned memory allocation + system/process RAM queries.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nc::plat {

// Page-aligned virtual memory allocation (mmap + MADV_HUGEPAGE >= 2 MiB on Linux; VirtualAlloc on Win32).
void* vm_alloc(size_t bytes, uint32_t* sys_err = nullptr);
bool vm_free(void* ptr, size_t bytes = 0);
bool vm_decommit(void* ptr, size_t bytes);

// Pin pages into physical RAM (best-effort mlock + MADV_WILLNEED on Linux; VirtualLock on Win32).
bool vm_lock(void* ptr, size_t bytes, uint32_t* sys_err = nullptr);
void vm_unlock(void* ptr, size_t bytes);

// Aligned heap allocation (returns nullptr on failure).
void* aligned_alloc(size_t bytes, size_t align = 64);
void aligned_free(void* ptr);

// Process working-set quota (no-op on Linux; Get/SetProcessWorkingSetSize on Win32).
struct WorkingSetState {
    size_t min_bytes = 0;
    size_t max_bytes = 0;
    bool valid = false;
};
WorkingSetState query_working_set();
bool set_working_set(size_t min_bytes, size_t max_bytes, uint32_t* sys_err = nullptr);

// System physical and commit memory snapshot.
struct SystemMemory {
    uint64_t total_phys = 0;
    uint64_t avail_phys = 0;
    uint64_t total_commit = 0;
    uint64_t avail_commit = 0;
    uint32_t load_pct = 0;
};
bool query_system_memory(SystemMemory* out);
double mem_available_gib();

// Current process resident & committed memory snapshot.
struct ProcessMemory {
    uint64_t rss_bytes = 0;
    uint64_t peak_rss_bytes = 0;
    uint64_t commit_bytes = 0;
    uint64_t peak_commit_bytes = 0;
};
bool query_process_memory(ProcessMemory* out);

} // namespace nc::plat
