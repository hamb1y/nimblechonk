// dl.h — Cross-platform dynamic library loading (dlopen/dlsym on Linux; LoadLibrary/GetProcAddress on Win32).
#pragma once

#ifdef _WIN32
#define NC_STDCALL __stdcall
#else
#define NC_STDCALL
#endif

namespace nc::plat {

using LibHandle = void*;

// Open a shared library / DLL by logical or platform name.
// Logical names "nvcuda", "nvml", and "nvrtc" automatically map to platform library names
// (e.g. libcuda.so.1 / nvcuda.dll, libnvidia-ml.so.1 / nvml.dll, libnvrtc.so / nvrtc64_*.dll).
LibHandle dl_open(const char* name);

// Open a system library from standard system search locations only (used for NVML).
LibHandle dl_open_system(const char* name);

// Look up a symbol in a loaded library.
void* dl_sym(LibHandle lib, const char* symbol);

// Close a handle returned by dl_open (no-op for cached driver libraries).
void dl_close(LibHandle lib);

// Add a directory to the DLL search path (SetDllDirectoryA on Win32; no-op on Linux).
void dl_add_search_dir(const char* dir);

} // namespace nc::plat
