// dl_linux.cpp — Linux dlopen/dlsym backend with CUDA/NVML/NVRTC library resolution.
#include "platform/dl.h"

#include <dlfcn.h>

#include <mutex>
#include <string>

namespace nc::plat {

namespace {

std::mutex g_dl_mu;
void* g_libcuda = nullptr;
void* g_libnvml = nullptr;
void* g_libnvrtc = nullptr;

std::string norm_name(const char* name) {
    std::string s = name ? name : "";
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
    return s;
}

} // namespace

LibHandle dl_open(const char* name) {
    if (!name || !*name) return nullptr;
    std::string s = norm_name(name);
    std::lock_guard<std::mutex> lk(g_dl_mu);
    if (s.find("nvcuda") != std::string::npos || s.find("libcuda") != std::string::npos) {
        if (!g_libcuda) g_libcuda = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!g_libcuda) g_libcuda = ::dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
        return g_libcuda;
    }
    if (s.find("nvml") != std::string::npos || s.find("libnvidia-ml") != std::string::npos) {
        if (!g_libnvml) g_libnvml = ::dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!g_libnvml) g_libnvml = ::dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
        return g_libnvml;
    }
    if (s.find("nvrtc") != std::string::npos) {
        if (!g_libnvrtc) {
            const char* cands[] = {
                s.c_str(),
                "/opt/cuda/lib64/libnvrtc.so",
                "/opt/cuda/targets/x86_64-linux/lib/libnvrtc.so",
                "/usr/local/cuda/lib64/libnvrtc.so",
                "libnvrtc.so",
                "libnvrtc.so.13",
                "libnvrtc.so.12",
            };
            for (const char* c : cands) {
                g_libnvrtc = ::dlopen(c, RTLD_NOW | RTLD_GLOBAL);
                if (g_libnvrtc) break;
            }
        }
        return g_libnvrtc;
    }
    return ::dlopen(s.c_str(), RTLD_NOW | RTLD_LOCAL);
}

LibHandle dl_open_system(const char* name) {
    return dl_open(name);
}

void* dl_sym(LibHandle lib, const char* symbol) {
    if (!lib || !symbol) return nullptr;
    return ::dlsym(lib, symbol);
}

void dl_close(LibHandle lib) {
    if (!lib) return;
    std::lock_guard<std::mutex> lk(g_dl_mu);
    if (lib == g_libcuda || lib == g_libnvml || lib == g_libnvrtc) return;
    ::dlclose(lib);
}

void dl_add_search_dir(const char* /*dir*/) {}

} // namespace nc::plat
