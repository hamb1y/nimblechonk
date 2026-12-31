// fs.h — Cross-platform filesystem, paths, environment, process args, UTF-8 stdio, random bytes, SHA-256.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace nc::plat {

std::string normalize_path(const std::string& path);
std::string executable_path();
std::string executable_dir();
std::string current_dir();
bool set_current_dir(const std::string& path);
std::string full_path(const std::string& path);

std::string get_env(const char* name);
bool set_env(const char* name, const char* value); // nullptr unsets

// Process command-line arguments excluding argv[0], as UTF-8 strings.
std::vector<std::string> process_args();

bool path_exists(const std::string& path);
bool is_directory(const std::string& path);
bool is_regular_file(const std::string& path);
bool create_directory(const std::string& path);
bool remove_file(const std::string& path);
bool replace_file(const std::string& src, const std::string& dst, uint32_t* sys_err = nullptr);
bool disk_free_bytes(const std::string& dir, uint64_t* avail_bytes);

struct DirEntry {
    std::string name;
    bool is_dir = false;
    uint64_t size = 0;
};
std::vector<DirEntry> list_dir(const std::string& dir, const std::string& glob_pattern = "*");

// UTF-8 path stdio helpers + 64-bit file offsets.
FILE* fopen_utf8(const std::string& path, const char* mode);
int fseek64(FILE* f, int64_t off, int origin);
int64_t ftell64(FILE* f);

// Cryptographic random bytes (getrandom / /dev/urandom on Linux; BCryptGenRandom on Win32).
bool random_bytes(void* dst, size_t n);

// Portable SHA-256 digest (replaces Win32 BCrypt SHA-256 shim).
void sha256(const void* data, size_t n, uint8_t out[32]);

} // namespace nc::plat
