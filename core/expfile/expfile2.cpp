// expfile2.cpp — see expfile2.h and docs/EXPFILE.md ("Version 2 file").
#include "expfile2.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

#include "kernels/cpu/compact.h"
#include "kernels/cpu/expert_kernel.h"
#include "load/ckpt.h"
#include "load/dense.h"
#include "platform/io.h"
#include "platform/mem.h"
#include "platform/platform.h"

namespace nc::expfile2 {

namespace {

constexpr u64 P1 = 0x9E3779B185EBCA87ull;
constexpr u64 P2 = 0xC2B2AE3D27D4EB4Full;
constexpr u64 P3 = 0x165667B19E3779F9ull;
constexpr u64 P4 = 0x85EBCA77C2B2AE63ull;
constexpr u64 P5 = 0x27D4EB2F165667C5ull;

inline u64 rotl(u64 x, int r) { return (x << r) | (x >> (64 - r)); }
inline u64 rd64(const u8* p) { u64 v; memcpy(&v, p, 8); return v; }
inline u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }
inline u64 xround(u64 acc, u64 in) { acc += in * P2; acc = rotl(acc, 31); return acc * P1; }
inline u64 xmerge(u64 acc, u64 v) { acc ^= xround(0, v); return acc * P1 + P4; }

u64 fnv(u64 h, u64 v) {
    for (int i = 0; i < 8; i++) {
        h = (h ^ ((v >> (8 * i)) & 0xFF)) * 0x100000001B3ull;
    }
    return h;
}

} // namespace

u64 xxh64(const void* data, size_t n, u64 seed) {
    const u8* p = static_cast<const u8*>(data);
    const u8* const end = p + n;
    u64 h;
    if (n >= 32) {
        u64 v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        const u8* const lim = end - 32;
        do {
            v1 = xround(v1, rd64(p));
            v2 = xround(v2, rd64(p + 8));
            v3 = xround(v3, rd64(p + 16));
            v4 = xround(v4, rd64(p + 24));
            p += 32;
        } while (p <= lim);
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
        h = xmerge(h, v1);
        h = xmerge(h, v2);
        h = xmerge(h, v3);
        h = xmerge(h, v4);
    } else {
        h = seed + P5;
    }
    h += (u64)n;
    while (p + 8 <= end) {
        h ^= xround(0, rd64(p));
        h = rotl(h, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= (u64)rd32(p) * P1;
        h = rotl(h, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h ^= (u64)(*p) * P5;
        h = rotl(h, 11) * P1;
        p++;
    }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

u64 header_hash(const Header& h) { return xxh64(&h, offsetof(Header, header_hash)); }
u64 entry_check(const Entry& e) { return xxh64(&e, offsetof(Entry, check)); }
u64 data_offset_for(u64 n_records) {
    const u64 MiB = 1ull << 20;
    return (HEADER_BYTES + (u64)ENTRY_BYTES * n_records + MiB - 1) / MiB * MiB;
}

void make_probe_canonical(u8* dst, size_t n) {
    u64 s = 0x45424F525058434Eull; // "NCXPROBE"
    for (size_t i = 0; i < n; i += 8) {
        u64 z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        memcpy(dst + i, &z, std::min<size_t>(8, n - i));
    }
}

bool read_at(plat::FileHandle h, u64 off, void* dst, u32 n, u32* got) {
    u32 g = 0;
    plat::IoStatus st = plat::pread_exact(h, off, dst, n, &g);
    if (got) *got = g;
    return st == plat::IoStatus::Ok && (got || g == n);
}

bool write_at(plat::FileHandle h, u64 off, const void* src, u32 n) {
    u32 w = 0;
    plat::IoStatus st = plat::pwrite_exact(h, off, src, n, &w);
    return st == plat::IoStatus::Ok && w == n;
}

Identity checkpoint_identity(const Checkpoint& ck) {
    const ModelConfig& c = ck.cfg;
    const int n_ord_all = c.n_moe + (c.has_mtp ? 1 : 0);
    const size_t rec = expert_bytes(c);
    u64 id = 0xCBF29CE484222325ull;
    id = fnv(id, (u64)ck.n_shards());
    for (int s = 0; s < ck.n_shards(); s++) id = fnv(id, ck.shard_size(s));
    id = fnv(id, (u64)c.n_experts);
    id = fnv(id, (u64)c.latent);
    id = fnv(id, (u64)c.exp_hidden);
    id = fnv(id, (u64)n_ord_all);
    const std::vector<ExpertLoc> l0 = expert_locs(ck, 0);
    for (const ExpertLoc& x : l0) {
        id = fnv(id, (u64)x.shard);
        id = fnv(id, x.offset);
    }
    Identity r;
    r.layout = id;
    const int n_exp = c.n_experts;
    const int pick[3] = {0, n_exp / 2, n_exp - 1};
    const size_t span = (size_t)round_sector(rec) + SECTOR;
    u8* buf = static_cast<u8*>(plat::vm_alloc(span));
    if (!buf) die("expfile2: cannot allocate %zu bytes", span);
    for (int e : pick) {
        const ExpertLoc& L = l0[(size_t)e];
        uint32_t err = 0;
        plat::FileHandle h = plat::open_file(ck.shard_path(L.shard),
                                             plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC,
                                             nullptr, &err);
        if (!h) {
            plat::vm_free(buf);
            die("expfile2: cannot open shard %d (%s)", L.shard, plat::error_string(err).c_str());
        }
        const u64 a0 = L.offset & ~(SECTOR - 1);
        const u64 a1 = round_sector(L.offset + rec);
        u32 got = 0;
        if (!read_at(h, a0, buf, (u32)(a1 - a0), &got) || got < (L.offset - a0) + rec) {
            plat::close_file(h);
            plat::vm_free(buf);
            die("expfile2: identity read of expert %d failed", e);
        }
        plat::close_file(h);
        const u8* p = buf + (L.offset - a0);
        u64 hh = id;
        size_t i = 0;
        for (; i + 8 <= rec; i += 8) {
            u64 v;
            memcpy(&v, p + i, 8);
            hh = (hh ^ v) * 0x100000001B3ull;
            hh ^= hh >> 29;
        }
        for (; i < rec; i++) hh = (hh ^ p[i]) * 0x100000001B3ull;
        id = fnv(hh, (u64)e);
    }
    plat::vm_free(buf);
    r.full = id;
    return r;
}

u64 compact_probe() {
    std::vector<u8> can(ek::RECORD_BYTES), raw(ek::RECORD_BYTES), out(2 * cx::MAX_BYTES);
    size_t used = 0;
    for (int variant = 0; variant < 2; variant++) {
        make_probe_canonical(can.data(), can.size());
        u8* w1s = can.data() + ek::CANON_W1_NIB;
        u8* w2n = w1s + ek::CANON_W1_SCALE;
        u8* w2s = w2n + ek::CANON_W2_NIB;
        auto map = [&](u8 s) { return variant == 0 ? (u8)(112 + s % 12) : (u8)(120 + (s & 1)); };
        for (size_t i = 0; i < ek::CANON_W1_SCALE; i++) w1s[i] = map(w1s[i]);
        for (size_t i = 0; i < ek::CANON_W2_SCALE; i++) w2s[i] = map(w2s[i]);
        // dead units: every unit j with j % 7 == 3 (variant 0) or j % 5 == 1 (variant 1): zero codes, sign = parity
        for (int o = 0; o < ek::NO; o++)
            for (int j = 0; j < ek::NH; j++) {
                if (!(variant == 0 ? j % 7 == 3 : j % 5 == 1)) continue;
                const size_t k = (size_t)o * ek::NH + j;
                const unsigned c = ((o + j) & 1) ? 8u : 0u;
                w2n[k >> 1] = (u8)((w2n[k >> 1] & ~(15u << ((k & 1) * 4))) | (c << ((k & 1) * 4)));
            }
        ek::convert_expert({can.data(), w1s, w2n, w2s}, raw.data());
        const size_t n = cx::encode(raw.data(), out.data() + used);
        if (!n) return 0;
        used += n;
    }
    return xxh64(out.data(), used);
}

std::vector<u64> best_classes(const std::vector<u64>& sizes, int k) {
    std::vector<u64> v(sizes);
    for (auto& s : v) s = round_sector(s);
    std::sort(v.begin(), v.end());
    std::vector<u64> u;
    std::vector<u64> cnt;
    for (u64 s : v) { if (u.empty() || u.back() != s) { u.push_back(s); cnt.push_back(0); } cnt.back()++; }
    const int n = (int)u.size();
    if (n == 0) return {};
    if (k > n) k = n;
    std::vector<u64> cum(n + 1, 0);
    for (int i = 0; i < n; i++) cum[i + 1] = cum[i] + cnt[i];
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> best(k + 1, std::vector<double>(n, INF));
    std::vector<std::vector<int>> arg(k + 1, std::vector<int>(n, -1));
    for (int j = 0; j < n; j++) best[1][j] = (double)cum[j + 1] * (double)u[j];
    for (int c = 2; c <= k; c++)
        for (int j = 0; j < n; j++)
            for (int i = c - 1; i <= j; i++) {
                const double cost = best[c - 1][i - 1] + (double)(cum[j + 1] - cum[i]) * (double)u[j];
                if (cost < best[c][j]) { best[c][j] = cost; arg[c][j] = i; }
            }
    int c = k;
    while (c > 1 && arg[c][n - 1] < 0) c--;
    std::vector<u64> cls;
    int j = n - 1;
    for (; c >= 1; c--) {
        cls.push_back(u[j]);
        if (c == 1) break;
        j = arg[c][j] - 1;
    }
    std::sort(cls.begin(), cls.end());
    return cls;
}

// ------------------------------------------------------------------------------------------------ reader
File::~File() { close(); }
void File::close() {
    if (h_) plat::close_file(h_);
    table_.clear();
    hd_ = Header{};
}

bool File::open(const std::string& path, const Expect& want, std::string* why) {
    close();
    std::string tmp;
    std::string& w = why ? *why : tmp;
    char m[256];
    auto fail = [&](const char* s) { w = s; close(); return false; };
    uint32_t err = 0;
    plat::FileHandle h = plat::open_file(path, plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC,
                                         nullptr, &err);
    if (!h) {
        snprintf(m, sizeof m, "cannot open %s (%s)", path.c_str(), plat::error_string(err).c_str());
        return fail(m);
    }
    h_ = h;
    u8* sec = static_cast<u8*>(plat::vm_alloc(HEADER_BYTES));
    if (!sec) return fail("out of memory");
    u32 got = 0;
    const bool rd = read_at(h, 0, sec, HEADER_BYTES, &got) && got == HEADER_BYTES;
    memcpy(&hd_, sec, HEADER_BYTES);
    plat::vm_free(sec);
    const Header& d = hd_;
    if (!rd) return fail("cannot read the header sector");
    if (memcmp(d.magic, MAGIC, 8)) return fail("not a version-2 expert file (bad magic)");
    if (d.endian != ENDIAN_MARK) return fail("wrong byte order");
    if (d.format_version != FORMAT_VERSION) return fail("unknown format version");
    if (d.header_bytes != HEADER_BYTES) return fail("unexpected header size");
    if (d.header_hash != header_hash(d)) return fail("header checksum mismatch (corrupt header)");
    if (d.kind != KIND_FULL && !(want.allow_partial && d.kind == KIND_PARTIAL)) return fail("partial (test) file: not usable");
    if (d.layout_version != want.layout_version) return fail("compact record layout version differs from the reader's");
    if (d.layout_probe != want.layout_probe) return fail("encoder probe differs from the reader's encoder");
    if (want.ident != 0 && (want.ident_has_content ? d.ident_full : d.ident_layout) != want.ident) return fail("written for a different checkpoint (identity)");
    if (d.n_ord < want.n_ord || d.n_experts != want.n_experts || d.latent != want.latent || d.hidden != want.hidden || d.raw_record_bytes != want.raw_record_bytes)
        return fail("geometry differs");
    if ((d.kind == KIND_FULL ? d.n_records != (u64)d.n_ord * d.n_experts : (d.n_records == 0 || d.n_records > (u64)d.n_ord * d.n_experts)) || d.table_offset != HEADER_BYTES || d.entry_bytes != ENTRY_BYTES ||
        d.data_offset != data_offset_for(d.n_records) || d.hash_algo != HASH_XXH64 || d.n_classes < 1 || d.n_classes > MAX_CLASSES)
        return fail("inconsistent header fields");
    if (d.state != STATE_COMPLETE) return fail("incomplete file (the build did not finish)");
    uint64_t sz = 0;
    if (!plat::file_size(h, &sz)) return fail("cannot query the file size");
    if (sz != d.file_bytes) return fail("file size differs from the header (truncated or extended)");
    if (d.n_scale255) return fail("the source records have scale bytes equal to 255");
    for (u32 c = 0; c < d.n_classes; c++)
        if (d.class_bytes[c] % SECTOR || (c && d.class_bytes[c] <= d.class_bytes[c - 1])) return fail("bad size-class table");
    const u64 tbytes = d.n_records * ENTRY_BYTES, tread = round_sector(tbytes);
    u8* tb = static_cast<u8*>(plat::vm_alloc((size_t)tread));
    if (!tb) return fail("out of memory");
    const bool trd = read_at(h, d.table_offset, tb, (u32)tread, &got) && got == tread;
    if (trd) { table_.resize((size_t)d.n_records); memcpy(table_.data(), tb, (size_t)tbytes); }
    const u64 th = trd ? xxh64(tb, (size_t)tbytes) : 0;
    plat::vm_free(tb);
    if (!trd) return fail("cannot read the record table");
    if (th != d.table_hash) return fail("record table checksum mismatch");
    u64 off = d.data_offset, total = 0, cc[MAX_CLASSES] = {};
    for (size_t i = 0; i < table_.size(); i++) {
        const Entry& e = table_[i];
        if (e.state != ENTRY_DONE || e.g != (u32)i || e.check != entry_check(e) || e.rec_kind != REC_COMPACT || e.reserved)
            { snprintf(m, sizeof m, "record table entry %zu is invalid", i); return fail(m); }
        if (e.offset != off || e.length % 64 || e.length < cx::CODES_OFF + 64 || e.length > cx::MAX_BYTES || e.size_class >= d.n_classes ||
            round_sector(e.length) > d.class_bytes[e.size_class] || (e.size_class && round_sector(e.length) <= d.class_bytes[e.size_class - 1]))
            { snprintf(m, sizeof m, "record table entry %zu: inconsistent offset, length or size class", i); return fail(m); }
        off += round_sector(e.length);
        total += e.length;
        cc[e.size_class]++;
    }
    if (off != d.file_bytes || total != d.total_record_bytes) return fail("record extents disagree with the header");
    for (u32 c = 0; c < d.n_classes; c++) if (cc[c] != d.class_count[c]) return fail("class counts disagree with the table");
    return true;
}

bool File::check(int g, const u8* record, std::string* why) const {
    if (g < 0 || (size_t)g >= table_.size()) { if (why) *why = "no such record"; return false; }
    const Entry& e = table_[(size_t)g];
    if (xxh64(record, e.length) != e.hash) { if (why) *why = "checksum mismatch"; return false; }
    if (!cx::validate(record, e.length, why)) return false;
    cx::Header h;
    memcpy(&h, record, sizeof h);
    if (h.total_bytes != e.length || h.n_live != e.n_live) { if (why) *why = "the record's header disagrees with its table entry (length or live units)"; return false; }
    return true;
}

bool File::spot_check(int n_random, u64 seed, std::string* why) const {
    std::string tmp;
    std::string& w = why ? *why : tmp;
    if (!h_) { w = "the file is not open"; return false; }
    u8* buf = static_cast<u8*>(plat::vm_alloc((size_t)round_sector(cx::MAX_BYTES)));
    if (!buf) { w = "out of memory"; return false; }
    const u64 n = hd_.n_records;
    u64 s = seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
    if (!s) s = 1;
    bool ok = true;
    char m[160];
    for (int k = 0; k < n_random + 2 && ok; k++) {
        u64 g = 0;
        if (k == 1) g = n - 1;
        else if (k > 1) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; g = s % n; }
        u32 got = 0;
        const u32 nb = read_bytes((int)g);
        std::string r;
        if (!read_at(h_, offset((int)g), buf, nb, &got) || got != nb) { snprintf(m, sizeof m, "record %llu cannot be read", (unsigned long long)g); w = m; ok = false; }
        else if (!check((int)g, buf, &r)) { snprintf(m, sizeof m, "record %llu: %s", (unsigned long long)g, r.c_str()); w = m; ok = false; }
    }
    plat::vm_free(buf);
    return ok;
}

} // namespace nc::expfile2
