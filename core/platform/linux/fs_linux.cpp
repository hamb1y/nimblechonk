// fs_linux.cpp — Linux filesystem, paths, env, process args, random bytes, and SHA-256.
#include "platform/fs.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <limits.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace nc::plat {

namespace {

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
    if (s.rfind("\\\\?\\", 0) == 0) s = s.substr(4);
    for (char& c : s) {
        if (c == '\\') c = '/';
    }
    while (s.size() > 1 && s[0] == '/' && s[1] == '/') s.erase(s.begin());
    return s;
}

std::string executable_path() {
    char buf[PATH_MAX];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    return std::string(buf, static_cast<size_t>(n));
}

std::string executable_dir() {
    std::string p = executable_path();
    size_t cut = p.find_last_of('/');
    return (cut == std::string::npos) ? std::string(".") : p.substr(0, cut);
}

std::string current_dir() {
    char buf[PATH_MAX];
    if (!::getcwd(buf, sizeof(buf))) return {};
    return std::string(buf);
}

bool set_current_dir(const std::string& path) {
    std::string p = normalize_path(path);
    return ::chdir(p.c_str()) == 0;
}

std::string full_path(const std::string& path) {
    std::string p = normalize_path(path);
    if (p.empty()) return p;
    std::string abs = (p[0] == '/') ? p : (current_dir() + "/" + p);
    char rp[PATH_MAX];
    if (::realpath(abs.c_str(), rp)) return std::string(rp);
    return abs;
}

std::string get_env(const char* name) {
    if (!name || !*name) return {};
    const char* v = ::getenv(name);
    return v ? std::string(v) : std::string();
}

bool set_env(const char* name, const char* value) {
    if (!name || !*name) return false;
    if (!value) return ::unsetenv(name) == 0;
    return ::setenv(name, value, 1) == 0;
}

std::vector<std::string> process_args() {
    std::vector<std::string> out;
    std::ifstream f("/proc/self/cmdline", std::ios::binary);
    if (!f) return out;
    std::string raw((std::istreambuf_iterator<char>(f)), {});
    size_t i = 0;
    bool first = true;
    while (i < raw.size()) {
        size_t j = raw.find('\0', i);
        if (j == std::string::npos) j = raw.size();
        if (!first) out.emplace_back(raw, i, j - i);
        first = false;
        i = j + 1;
    }
    return out;
}

bool path_exists(const std::string& path) {
    std::string p = normalize_path(path);
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0;
}

bool is_directory(const std::string& path) {
    std::string p = normalize_path(path);
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool is_regular_file(const std::string& path) {
    std::string p = normalize_path(path);
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && !S_ISDIR(st.st_mode);
}

bool create_directory(const std::string& path) {
    std::string p = normalize_path(path);
    if (::mkdir(p.c_str(), 0755) == 0) return true;
    return errno == EEXIST && is_directory(p);
}

bool remove_file(const std::string& path) {
    std::string p = normalize_path(path);
    return ::unlink(p.c_str()) == 0;
}

bool replace_file(const std::string& src, const std::string& dst, uint32_t* sys_err) {
    std::string s = normalize_path(src);
    std::string d = normalize_path(dst);
    if (::rename(s.c_str(), d.c_str()) == 0) {
        if (sys_err) *sys_err = 0;
        return true;
    }
    if (sys_err) *sys_err = static_cast<uint32_t>(errno);
    return false;
}

bool disk_free_bytes(const std::string& dir, uint64_t* avail_bytes) {
    if (!avail_bytes) return false;
    std::string p = normalize_path(dir);
    struct statvfs sv{};
    if (::statvfs(p.empty() ? "." : p.c_str(), &sv) != 0) return false;
    *avail_bytes = static_cast<uint64_t>(sv.f_bavail) * static_cast<uint64_t>(sv.f_frsize);
    return true;
}

std::vector<DirEntry> list_dir(const std::string& dir, const std::string& glob_pattern) {
    std::vector<DirEntry> out;
    std::string dpath = normalize_path(dir);
    if (dpath.empty()) dpath = ".";
    DIR* d = ::opendir(dpath.c_str());
    if (!d) return out;
    while (struct dirent* e = ::readdir(d)) {
        if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
        if (!glob_pattern.empty() && glob_pattern != "*" &&
            ::fnmatch(glob_pattern.c_str(), e->d_name, 0) != 0) {
            continue;
        }
        DirEntry de;
        de.name = e->d_name;
        struct stat st{};
        if (::stat((dpath + "/" + de.name).c_str(), &st) == 0) {
            de.is_dir = S_ISDIR(st.st_mode);
            de.size = static_cast<uint64_t>(st.st_size);
        }
        out.push_back(std::move(de));
    }
    ::closedir(d);
    std::sort(out.begin(), out.end(), [](const DirEntry& a, const DirEntry& b) { return a.name < b.name; });
    return out;
}

FILE* fopen_utf8(const std::string& path, const char* mode) {
    std::string p = normalize_path(path);
    return ::fopen(p.c_str(), mode);
}

int fseek64(FILE* f, int64_t off, int origin) {
    return ::fseeko(f, static_cast<off_t>(off), origin);
}

int64_t ftell64(FILE* f) {
    return static_cast<int64_t>(::ftello(f));
}

bool random_bytes(void* dst, size_t n) {
    if (n == 0) return true;
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::getrandom(p + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        got += static_cast<size_t>(r);
    }
    if (got == n) return true;
    int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        got += static_cast<size_t>(r);
    }
    ::close(fd);
    return true;
}

void sha256(const void* data, size_t n, uint8_t out[32]) {
    Sha256State st;
    if (n > 0 && data) st.update(static_cast<const uint8_t*>(data), n);
    st.finish(out);
}

} // namespace nc::plat
