// cpu_win32.cpp — Win32 CPU topology, affinity, monotonic clock, and error formatting.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "platform/cpu.h"
#include "platform/platform.h"

#include <cstdio>
#include <string>
#include <vector>

namespace nc::plat {

uint32_t last_error() {
    return static_cast<uint32_t>(GetLastError());
}

std::string error_string(uint32_t err) {
    char buf[256] = {};
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                             nullptr, static_cast<DWORD>(err), 0, buf, sizeof(buf), nullptr);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '.')) {
        buf[--n] = '\0';
    }
    if (n > 0) return std::string(buf, n);
    return "error " + std::to_string(err);
}

std::vector<CpuCoreInfo> query_cpu_cores() {
    std::vector<CpuCoreInfo> out;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return out;
    std::vector<uint8_t> buf(len);
    auto* ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, ptr, &len)) return out;
    for (DWORD off = 0; off < len;) {
        auto* e = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (e->Relationship == RelationProcessorCore && e->Processor.GroupCount > 0 &&
            e->Processor.GroupMask[0].Group == 0) {
            CpuCoreInfo info{};
            info.logical_mask = static_cast<uint64_t>(e->Processor.GroupMask[0].Mask);
            info.efficiency_class = e->Processor.EfficiencyClass;
            out.push_back(info);
        }
        off += e->Size;
    }
    return out;
}

int physical_core_count() {
    auto cores = query_cpu_cores();
    return cores.empty() ? 1 : static_cast<int>(cores.size());
}

bool query_process_affinity(uint64_t* proc_mask, uint64_t* sys_mask) {
    DWORD_PTR pm = 0, sm = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm)) return false;
    if (proc_mask) *proc_mask = static_cast<uint64_t>(pm);
    if (sys_mask) *sys_mask = static_cast<uint64_t>(sm);
    return true;
}

uint64_t set_current_thread_affinity(uint64_t mask) {
    if (!mask) return 0;
    return static_cast<uint64_t>(SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(mask)));
}

void unpin_current_thread() {
    uint64_t pm = 0, sm = 0;
    if (query_process_affinity(&pm, &sm) && pm) {
        (void)SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(pm));
    }
}

void set_current_thread_low_priority() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
}

uint64_t current_thread_id() {
    return static_cast<uint64_t>(GetCurrentThreadId());
}

uint32_t current_process_id() {
    return static_cast<uint32_t>(GetCurrentProcessId());
}

double loadavg_1m() {
    return 0.0;
}

int64_t monotonic_ns() {
    static const double kScale = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return 1e9 / static_cast<double>(f.QuadPart);
    }();
    LARGE_INTEGER c{};
    QueryPerformanceCounter(&c);
    return static_cast<int64_t>(static_cast<double>(c.QuadPart) * kScale);
}

void sleep_ms(uint32_t ms) {
    Sleep(static_cast<DWORD>(ms));
}

void yield_thread() {
    SwitchToThread();
}

} // namespace nc::plat
