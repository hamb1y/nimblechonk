// dl_win32.cpp — Win32 LoadLibrary/GetProcAddress dynamic library backend.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "platform/dl.h"

#include "platform/fs.h"

#include <filesystem>
#include <cstring>
#include <string>

namespace nc::plat {

namespace {
HMODULE load_dll(const std::string& name) {
    const auto file = std::filesystem::u8path(name);
    if (!file.has_parent_path()) return LoadLibraryW(file.c_str());
    const auto path = std::filesystem::u8path(full_path(name));
    return LoadLibraryExW(path.c_str(), nullptr,
                          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
}

HMODULE find_nvrtc(const std::string& dir) {
    if (dir.empty()) return nullptr;
    const auto entries = list_dir(dir, "nvrtc64_*.dll");
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        if (it->is_dir || it->name.find(".alt.") != std::string::npos) continue;
        if (auto h = load_dll(dir + "\\" + it->name)) return h;
    }
    return nullptr;
}
} // namespace

LibHandle dl_open(const char* name) {
    if (!name || !*name) return nullptr;
    if (std::strcmp(name, "nvcuda") == 0 || std::strcmp(name, "nvcuda.dll") == 0) {
        static LibHandle driver = dl_open_system("nvcuda.dll");
        return driver;
    }
    if (std::strcmp(name, "nvml") == 0) return dl_open_system("nvml.dll");
    if (std::strcmp(name, "nvrtc") == 0) {
        if (auto h = find_nvrtc(executable_dir())) return h;
        const auto toolkit = get_env("CUDA_PATH");
        if (toolkit.empty()) return nullptr;
        if (auto h = find_nvrtc(toolkit + "\\bin\\x64")) return h;
        return find_nvrtc(toolkit + "\\bin");
    }
    return load_dll(name);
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
    if (lib && lib != GetModuleHandleW(L"nvcuda.dll")) FreeLibrary(static_cast<HMODULE>(lib));
}

void dl_add_search_dir(const char* dir) {
    SetDllDirectoryW(dir ? std::filesystem::u8path(dir).c_str() : nullptr);
}

} // namespace nc::plat
