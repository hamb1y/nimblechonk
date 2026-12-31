// fs_win32.cpp — Win32 filesystem, paths, env, process args, random bytes, and SHA-256.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <shellapi.h>

#include "platform/fs.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace nc::plat {

namespace {

std::wstring u8_to_w(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::wstring u8_to_w_path(const std::string& s) {
    std::wstring w = u8_to_w(s);
    for (wchar_t& c : w) {
        if (c == L'/') c = L'\\';
    }
    return w;
}

std::string w_to_u8(const wchar_t* w, int len = -1) {
    if (!w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, len, s.data(), n, nullptr, nullptr);
    if (len < 0 && !s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

struct Sha256State {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64]{};
    size_t blen = 0;
    uint64_t total = 0;

    static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

    void block(const uint8_t* p) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
                   (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t n) {
        total += n;
        while (n > 0) {
            size_t take = std::min(n, 64 - blen);
            std::memcpy(buf + blen, data, take);
            blen += take;
            data += take;
            n -= take;
            if (blen == 64) {
                block(buf);
                blen = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        uint64_t bits = total * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (blen != 56) update(&zero, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(lenb, 8);
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>(h[i] >> 24);
            out[4 * i + 1] = static_cast<uint8_t>(h[i] >> 16);
            out[4 * i + 2] = static_cast<uint8_t>(h[i] >> 8);
            out[4 * i + 3] = static_cast<uint8_t>(h[i]);
        }
    }
};

} // namespace

std::string normalize_path(const std::string& path) {
    std::string s = path;
    for (char& c : s) {
        if (c == '/') c = '\\';
    }
    return s;
}

std::string executable_path() {
    std::wstring w(32768, L'\0');
    DWORD n = GetModuleFileNameW(nullptr, w.data(), static_cast<DWORD>(w.size()));
    w.resize(n);
    return w_to_u8(w.c_str(), static_cast<int>(w.size()));
}

std::string executable_dir() {
    std::string p = executable_path();
    size_t cut = p.find_last_of("\\/");
    return (cut == std::string::npos) ? std::string(".") : p.substr(0, cut);
}

std::string current_dir() {
    DWORD need = GetCurrentDirectoryW(0, nullptr);
    if (need == 0) return {};
    std::wstring w(need, L'\0');
    DWORD got = GetCurrentDirectoryW(need, w.data());
    if (got == 0 || got >= need) return {};
    w.resize(got);
    return w_to_u8(w.c_str(), static_cast<int>(w.size()));
}

bool set_current_dir(const std::string& path) {
    return SetCurrentDirectoryW(u8_to_w_path(path).c_str()) != 0;
}

std::string full_path(const std::string& path) {
    std::wstring w = u8_to_w_path(path);
    DWORD need = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
    if (need == 0) return path;
    std::wstring out(need, L'\0');
    DWORD got = GetFullPathNameW(w.c_str(), need, out.data(), nullptr);
    if (got == 0 || got >= need) return path;
    out.resize(got);
    return w_to_u8(out.c_str(), static_cast<int>(out.size()));
}

std::string get_env(const char* name) {
    if (!name || !*name) return {};
    std::wstring k = u8_to_w(name);
    std::wstring v(256, L'\0');
    for (;;) {
        DWORD n = GetEnvironmentVariableW(k.c_str(), v.data(), static_cast<DWORD>(v.size()));
        if (n == 0) return {};
        if (n < v.size()) return w_to_u8(v.data(), static_cast<int>(n));
        v.resize(n);
    }
}

bool set_env(const char* name, const char* value) {
    if (!name || !*name) return false;
    std::wstring k = u8_to_w(name);
    if (!value) {
        SetEnvironmentVariableW(k.c_str(), nullptr);
        _wputenv_s(k.c_str(), L"");
        return true;
    }
    std::wstring v = u8_to_w(value);
    BOOL ok = SetEnvironmentVariableW(k.c_str(), v.c_str());
    _wputenv_s(k.c_str(), v.c_str());
    return ok != 0;
}

std::vector<std::string> process_args() {
    int n = 0;
    LPWSTR* w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w) return {};
    std::vector<std::string> out;
    for (int i = 1; i < n; ++i) {
        out.push_back(w_to_u8(w[i]));
    }
    LocalFree(w);
    return out;
}

bool path_exists(const std::string& path) {
    return GetFileAttributesW(u8_to_w_path(path).c_str()) != INVALID_FILE_ATTRIBUTES;
}

bool is_directory(const std::string& path) {
    DWORD a = GetFileAttributesW(u8_to_w_path(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

bool is_regular_file(const std::string& path) {
    DWORD a = GetFileAttributesW(u8_to_w_path(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

bool create_directory(const std::string& path) {
    if (CreateDirectoryW(u8_to_w_path(path).c_str(), nullptr)) return true;
    return GetLastError() == ERROR_ALREADY_EXISTS && is_directory(path);
}

bool remove_file(const std::string& path) {
    return DeleteFileW(u8_to_w_path(path).c_str()) != 0;
}

bool replace_file(const std::string& src, const std::string& dst, uint32_t* sys_err) {
    BOOL ok = MoveFileExW(u8_to_w_path(src).c_str(), u8_to_w_path(dst).c_str(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
    if (sys_err) *sys_err = ok ? 0u : static_cast<uint32_t>(GetLastError());
    return ok != 0;
}

bool disk_free_bytes(const std::string& dir, uint64_t* avail_bytes) {
    if (!avail_bytes) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(u8_to_w_path(dir.empty() ? "." : dir).c_str(), &avail, nullptr, nullptr)) {
        return false;
    }
    *avail_bytes = avail.QuadPart;
    return true;
}

std::vector<DirEntry> list_dir(const std::string& dir, const std::string& glob_pattern) {
    std::vector<DirEntry> out;
    std::string pat = dir;
    if (!pat.empty() && pat.back() != '/' && pat.back() != '\\') pat.push_back('\\');
    pat += glob_pattern.empty() ? "*" : glob_pattern;
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW(u8_to_w_path(pat).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        std::string nm = w_to_u8(fd.cFileName);
        if (nm == "." || nm == "..") continue;
        DirEntry de;
        de.name = std::move(nm);
        de.is_dir = (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        de.size = (static_cast<uint64_t>(fd.nFileSizeHigh) << 32) | static_cast<uint64_t>(fd.nFileSizeLow);
        out.push_back(std::move(de));
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(out.begin(), out.end(), [](const DirEntry& a, const DirEntry& b) { return a.name < b.name; });
    return out;
}

FILE* fopen_utf8(const std::string& path, const char* mode) {
    return _wfopen(u8_to_w_path(path).c_str(), u8_to_w(mode ? mode : "rb").c_str());
}

int fseek64(FILE* f, int64_t off, int origin) {
    return _fseeki64(f, off, origin);
}

int64_t ftell64(FILE* f) {
    return _ftelli64(f);
}

bool random_bytes(void* dst, size_t n) {
    if (n == 0) return true;
    return BCryptGenRandom(nullptr, static_cast<PUCHAR>(dst), static_cast<ULONG>(n),
                           BCRYPT_USE_SYSTEM_PREFERRED_RNG) >= 0;
}

void sha256(const void* data, size_t n, uint8_t out[32]) {
    Sha256State st;
    if (n > 0 && data) st.update(static_cast<const uint8_t*>(data), n);
    st.finish(out);
}

} // namespace nc::plat
