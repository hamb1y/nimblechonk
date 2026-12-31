// mem_win32.cpp — Win32 virtual/pinned/aligned memory and system/process memory queries.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <malloc.h>

#include "platform/mem.h"

namespace nc::plat {

void* vm_alloc(size_t bytes, uint32_t* sys_err) {
    if (bytes == 0) bytes = 4096;
    void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (sys_err) *sys_err = p ? 0u : static_cast<uint32_t>(GetLastError());
    return p;
}

bool vm_free(void* ptr, size_t /*bytes*/) {
    if (!ptr) return true;
    return VirtualFree(ptr, 0, MEM_RELEASE) != 0;
}

bool vm_decommit(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return true;
    return VirtualFree(ptr, bytes, MEM_DECOMMIT) != 0;
}

bool vm_lock(void* ptr, size_t bytes, uint32_t* sys_err) {
    if (!ptr || bytes == 0) {
        if (sys_err) *sys_err = 0;
        return true;
    }
    BOOL ok = VirtualLock(ptr, bytes);
    if (sys_err) *sys_err = ok ? 0u : static_cast<uint32_t>(GetLastError());
    return ok != 0;
}

void vm_unlock(void* ptr, size_t bytes) {
    if (ptr && bytes > 0) VirtualUnlock(ptr, bytes);
}

void* aligned_alloc(size_t bytes, size_t align) {
    if (align < sizeof(void*)) align = sizeof(void*);
    return _aligned_malloc(bytes ? bytes : align, align);
}

void aligned_free(void* ptr) {
    _aligned_free(ptr);
}

WorkingSetState query_working_set() {
    WorkingSetState st{};
    SIZE_T mn = 0, mx = 0;
    if (GetProcessWorkingSetSize(GetCurrentProcess(), &mn, &mx)) {
        st.min_bytes = static_cast<size_t>(mn);
        st.max_bytes = static_cast<size_t>(mx);
        st.valid = true;
    }
    return st;
}

bool set_working_set(size_t min_bytes, size_t max_bytes, uint32_t* sys_err) {
    BOOL ok = SetProcessWorkingSetSize(GetCurrentProcess(), static_cast<SIZE_T>(min_bytes),
                                       static_cast<SIZE_T>(max_bytes));
    if (sys_err) *sys_err = ok ? 0u : static_cast<uint32_t>(GetLastError());
    return ok != 0;
}

bool query_system_memory(SystemMemory* out) {
    if (!out) return false;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    out->total_phys = ms.ullTotalPhys;
    out->avail_phys = ms.ullAvailPhys;
    out->total_commit = ms.ullTotalPageFile;
    out->avail_commit = ms.ullAvailPageFile;
    out->load_pct = ms.dwMemoryLoad;
    return true;
}

double mem_available_gib() {
    SystemMemory sm{};
    if (!query_system_memory(&sm)) return 0.0;
    return static_cast<double>(sm.avail_phys) / (1024.0 * 1024.0 * 1024.0);
}

bool query_process_memory(ProcessMemory* out) {
    if (!out) return false;
    PROCESS_MEMORY_COUNTERS pc{};
    pc.cb = sizeof(pc);
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pc, sizeof(pc))) return false;
    out->rss_bytes = pc.WorkingSetSize;
    out->peak_rss_bytes = pc.PeakWorkingSetSize;
    out->commit_bytes = pc.PagefileUsage;
    out->peak_commit_bytes = pc.PeakPagefileUsage;
    return true;
}

} // namespace nc::plat
