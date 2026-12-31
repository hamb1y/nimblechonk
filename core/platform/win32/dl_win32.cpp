// dl_win32.cpp — Win32 LoadLibrary/GetProcAddress dynamic library backend.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "platform/dl.h"

#include <cstring>
#include <string>

namespace nc::plat {

LibHandle dl_open(const char* name) {
    if (!name || !*name) return nullptr;
    if (std::strcmp(name, "nvcuda") == 0) name = "nvcuda.dll";
    else if (std::strcmp(name, "nvml") == 0) return dl_open_system("nvml.dll");
    HMODULE h = GetModuleHandleA(name);
    if (h) return static_cast<LibHandle>(h);
    return static_cast<LibHandle>(LoadLibraryA(name));
}

LibHandle dl_open_system(const char* name) {
    if (!name || !*name) return nullptr;
    std::string s(name);
    if (s == "nvml" || s == "nvml.dll") {
        HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (h) return static_cast<LibHandle>(h);
        wchar_t path[MAX_PATH];
        const DWORD n = ExpandEnvironmentStringsW(L"%ProgramW6432%\\NVIDIA Corporation\\NVSMI\\nvml.dll", path, MAX_PATH);
        if (n == 0 || n > MAX_PATH || path[0] == L'%') return nullptr;
        return static_cast<LibHandle>(LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
    }
    return static_cast<LibHandle>(LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
}

void* dl_sym(LibHandle lib, const char* symbol) {
    if (!lib || !symbol) return nullptr;
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), symbol));
}

void dl_close(LibHandle lib) {
    if (lib) FreeLibrary(static_cast<HMODULE>(lib));
}

void dl_add_search_dir(const char* dir) {
    SetDllDirectoryA(dir);
}

} // namespace nc::plat
