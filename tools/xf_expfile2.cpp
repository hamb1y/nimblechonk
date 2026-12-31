// xf_expfile2.cpp — builds, verifies, describes and benchmarks data/experts2.ncx (compact records,
// docs/EXPFILE.md "Version 2 file") directly from a Mistral checkpoint (NC_CKPT).
//
//   xf_expfile2 build   [--out F] [--budget-s S] [--classes K] [--subset N]   resumable; exit 3 = run again
//   xf_expfile2 verify  [--file F] [--from G] [--to G] [--inputs K] [--threads T] [--real FILE]
//   xf_expfile2 info    [--file F]
//   xf_expfile2 bench   --real FILE [--ords a,b,..] [--tokens N] [--passes P] [--threads T] [--cx-spf 0|1] [--cx-touch 0|1] [--cx-pf B]
//   xf_expfile2 open    [--file F] [--allow-partial] [--spot N] [--seed S]
//   xf_expfile2 sizes   --out F [--file F]
//   xf_expfile2 poke    --file F --offset O [--xor X]
//   xf_expfile2 selftest
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

#include "common/cpudispatch.h"
#include "expfile/expfile2.h"
#include "kernels/cpu/canon.h"
#include "kernels/cpu/compact.h"
#include "kernels/cpu/expert_kernel.h"
#include "load/ckpt.h"
#include "load/dense.h"
#include "load/json.h"
#include "platform/cpu.h"
#include "platform/fs.h"
#include "platform/io.h"
#include "platform/mem.h"
#include "platform/platform.h"

using namespace nc;
namespace x2 = nc::expfile2;
namespace plat = nc::plat;
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

static const char* TOOL_ID = "xf_expfile2 2 / compact layout 1";

static double now_s() { return plat::monotonic_sec(); }
static u8* valloc_bytes(size_t n) {
    uint32_t err = 0;
    u8* p = static_cast<u8*>(plat::vm_alloc(n ? n : 4096, &err));
    if (!p) die("vm_alloc(%zu) failed: %s", n, plat::error_string(err).c_str());
    return p;
}
static void vfree_bytes(void* p) { if (p) plat::vm_free(p); }
static std::string root_dir() { const std::string r = env_utf8("NC_ROOT"); return r.empty() ? "." : r; }
static void match_raw_arithmetic() { if (!nc::cpu_use_avx512()) plat::set_env("NC_EXACT_W1", "1"); }

struct Args {
    std::vector<std::string> v;
    bool has(const char* k) const { return std::find(v.begin(), v.end(), k) != v.end(); }
    std::string get(const char* k, const std::string& d = "") const {
        for (size_t i = 0; i + 1 < v.size(); i++) if (v[i] == k) return v[i + 1];
        return d;
    }
    double num(const char* k, double d) const {
        std::string s = get(k);
        return s.empty() ? d : atof(s.c_str());
    }
};

// ------------------------------------------------------------------------------------------------ source (checkpoint shards)
struct Source {
    Checkpoint ck;
    x2::Identity id;
    std::vector<ExpertLoc> locs;
    int n_ord = 0, n_trunk = 0, n_exp = 0;

    Source() : ck(Checkpoint::open(ckpt_dir())) {
        const ModelConfig& c = ck.cfg;
        n_trunk = c.n_moe;
        n_ord = c.n_moe + (c.has_mtp ? 1 : 0);
        n_exp = c.n_experts;
        if (c.latent != cx::NI || c.exp_hidden != cx::NH || expert_bytes(c) != cx::RAW_BYTES)
            die("not the Nano geometry: compact records are Nano-only");
        if (ck.is_ncxmodel)
            die("NC_CKPT is already a .ncxmodel bundle (contains pre-compacted experts2.ncx)");
        id = x2::checkpoint_identity(ck);
        locs.reserve((size_t)n_ord * n_exp);
        for (int o = 0; o < n_ord; ++o) {
            auto lo = expert_locs(ck, o);
            locs.insert(locs.end(), lo.begin(), lo.end());
        }
    }

    static std::string ckpt_dir() {
        const std::string d = env_utf8("NC_CKPT");
        if (d.empty()) die("set NC_CKPT (the model folder)");
        return d;
    }

    void read_raw(int g, u8* raw_out, u8* can_scratch) const {
        const ExpertLoc& L = locs[(size_t)g];
        ck.read_bytes(L.shard, L.offset, cx::RAW_BYTES, can_scratch);
        ek::convert_expert({can_scratch,
                            can_scratch + ek::CANON_W1_NIB,
                            can_scratch + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                            can_scratch + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB},
                           raw_out);
    }

    x2::Expect expect2() const {
        x2::Expect e;
        e.ident = id.full;
        e.n_ord = (u32)n_ord;
        e.n_experts = (u32)n_exp;
        e.latent = cx::NI;
        e.hidden = cx::NH;
        e.raw_record_bytes = cx::RAW_BYTES;
        e.layout_version = cx::LAYOUT_VERSION;
        e.layout_probe = x2::compact_probe();
        return e;
    }
};

// ------------------------------------------------------------------------------------------------ build
static int cmd_build(const Args& a) {
    const std::string out = a.get("--out", root_dir() + "/data/experts2.ncx");
    const double budget = a.num("--budget-s", 170);
    const int k_classes = (int)a.num("--classes", 4);
    const int subset = (int)a.num("--subset", 0);
    if (k_classes < 1 || k_classes > x2::MAX_CLASSES) die("--classes must be 1..8");
    const double t0 = now_s();
    Source S;
    const u64 n_rec = subset > 0 ? (u64)subset : (u64)S.n_ord * S.n_exp;
    const u64 dofs = x2::data_offset_for(n_rec), slot_max = x2::round_sector(cx::MAX_BYTES), bound = dofs + n_rec * slot_max;
    const u64 probe = x2::compact_probe();
    if (!probe) die("encoder probe failed");

    plat::OpenError oe = plat::OpenError::Ok;
    uint32_t sys_err = 0;
    const uint32_t rw_flags = plat::OPEN_READ | plat::OPEN_WRITE | plat::OPEN_DIRECT |
                              plat::OPEN_WRITE_THROUGH | plat::OPEN_ASYNC | plat::OPEN_EXCLUSIVE;
    plat::FileHandle f = plat::open_file(out, rw_flags | plat::OPEN_EXISTING, &oe, &sys_err);
    u8* head = valloc_bytes(dofs);
    x2::Header& H = *(x2::Header*)head;
    x2::Entry* T = (x2::Entry*)(head + x2::HEADER_BYTES);

    if (!f) {
        if (oe != plat::OpenError::NotFound)
            die("cannot open %s (%s)", out.c_str(), plat::error_string(sys_err).c_str());
        uint64_t freeb = 0;
        const size_t slash = out.find_last_of("/\\");
        const std::string dir = (slash == std::string::npos) ? "." : out.substr(0, slash + 1);
        if (!plat::disk_free_bytes(dir, &freeb)) die("cannot query the free disk space");
        if (freeb < bound + 60ull * 1000000000ull)
            die("not enough free disk space: %.1f GB free, %.1f GB needed + 60 GB margin", freeb / 1e9, bound / 1e9);
        f = plat::open_file(out, rw_flags | plat::OPEN_CREATE_NEW, &oe, &sys_err);
        if (!f) die("cannot create %s (%s)", out.c_str(), plat::error_string(sys_err).c_str());
        if (!plat::set_file_size(f, bound)) die("cannot reserve %llu bytes", (unsigned long long)bound);
        memset(head, 0, dofs);
        memcpy(H.magic, x2::MAGIC, 8);
        H.format_version = x2::FORMAT_VERSION; H.endian = x2::ENDIAN_MARK; H.header_bytes = x2::HEADER_BYTES;
        H.kind = subset > 0 ? x2::KIND_PARTIAL : x2::KIND_FULL; H.state = x2::STATE_BUILDING; H.layout_version = cx::LAYOUT_VERSION;
        H.layout_probe = probe; H.ident_full = S.id.full; H.ident_layout = S.id.layout;
        H.n_ord = (u32)S.n_ord; H.n_trunk_ord = (u32)S.n_trunk; H.n_experts = (u32)S.n_exp; H.latent = cx::NI; H.hidden = cx::NH;
        H.hash_algo = x2::HASH_XXH64; H.raw_record_bytes = cx::RAW_BYTES; H.n_records = n_rec; H.table_offset = x2::HEADER_BYTES;
        H.entry_bytes = x2::ENTRY_BYTES; H.data_offset = dofs;
        H.source_header_hash = 0; H.source_table_hash = 0;
        snprintf(H.tool, sizeof H.tool, "%s", TOOL_ID);
        H.header_hash = x2::header_hash(H);
        if (!x2::write_at(f, 0, head, (u32)dofs)) die("cannot write the head");
        printf("created %s: %llu records, %.2f GB reserved (the exact size is set at completion)\n",
               out.c_str(), (unsigned long long)n_rec, bound / 1e9);
    } else {
        u32 got = 0;
        if (!x2::read_at(f, 0, head, (u32)dofs, &got) || got != dofs) die("cannot read the head of %s", out.c_str());
        if (memcmp(H.magic, x2::MAGIC, 8) || H.header_hash != x2::header_hash(H)) die("%s: bad magic or header checksum: not resumable", out.c_str());
        if (H.state == x2::STATE_COMPLETE) { printf("%s is already complete\n", out.c_str()); plat::close_file(f); vfree_bytes(head); return 0; }
        if (H.state != x2::STATE_BUILDING || H.layout_probe != probe || H.ident_full != S.id.full || H.n_records != n_rec || H.data_offset != dofs)
            die("%s was started by another encoder, for another source or with other parameters: not resumable", out.c_str());
        uint64_t sz = 0;
        if (!plat::file_size(f, &sz) || sz != bound)
            die("%s: size %llu differs from the reservation: not resumable", out.c_str(), (unsigned long long)sz);
    }

    u64 g0 = 0, off = dofs;
    while (g0 < n_rec && T[g0].state == x2::ENTRY_DONE) {
        const x2::Entry& e = T[g0];
        if (e.check != x2::entry_check(e) || e.g != (u32)g0 || e.offset != off)
            die("entry %llu is inconsistent: not resumable", (unsigned long long)g0);
        off += x2::round_sector(e.length);
        g0++;
    }
    for (u64 g = g0; g < n_rec; g++) if (T[g].state) die("entry %llu is set after the first missing one: not resumable", (unsigned long long)g);
    printf("resuming at record %llu (offset %llu)\n", (unsigned long long)g0, (unsigned long long)off);

    u8* can_buf = valloc_bytes(cx::RAW_BYTES);
    u8* raw_buf = valloc_bytes(cx::RAW_BYTES);
    u8* outb = valloc_bytes(slot_max);

    double t_read = 0, t_enc = 0, t_write = 0;
    u64 bytes = 0, done = 0, raw_total = 0;
    bool stopped = false;
    for (u64 g = g0; g < n_rec; g++) {
        double t = now_s();
        S.read_raw((int)g, raw_buf, can_buf);
        t_read += now_s() - t;

        t = now_s();
        cx::Info info;
        const size_t len = cx::encode(raw_buf, outb, &info);
        if (!len) die("record %llu has %d scale byte(s) equal to 255", (unsigned long long)g, info.n255);
        const u32 wl = (u32)x2::round_sector(len);
        memset(outb + len, 0, wl - len);
        x2::Entry& e = T[g];
        memset(&e, 0, sizeof e);
        e.offset = off; e.length = (u32)len; e.g = (u32)g;
        e.hash = x2::xxh64(outb, len); e.n_live = (u32)info.n_live; e.rec_kind = x2::REC_COMPACT;
        t_enc += now_s() - t;

        t = now_s();
        if (!x2::write_at(f, off, outb, wl)) die("write of record %llu failed", (unsigned long long)g);
        e.state = x2::ENTRY_DONE;
        e.check = x2::entry_check(e);
        const u64 eo = x2::HEADER_BYTES + g * x2::ENTRY_BYTES;
        const u64 s0 = eo & ~(x2::SECTOR - 1), s1 = x2::round_sector(eo + x2::ENTRY_BYTES);
        if (!x2::write_at(f, s0, head + s0, (u32)(s1 - s0))) die("cannot write the table");
        t_write += now_s() - t;

        off += wl; bytes += wl; raw_total += cx::RAW_BYTES; done++;
        if (now_s() - t0 > budget && g + 1 < n_rec) {
            stopped = true;
            break;
        }
    }

    const double el = now_s() - t0;
    printf("encoded %llu records in %.1f s: %.2f GB written (%.2f %% of the source bytes), read %.1f s, encode + hash %.1f s, write %.1f s, %.3f GB/s\n",
           (unsigned long long)done, el, bytes / 1e9, raw_total ? 100.0 * bytes / raw_total : 0.0,
           t_read, t_enc, t_write, bytes / 1e9 / std::max(1e-9, el));
    int code = 0;
    if (stopped) {
        printf("budget reached: run again to continue\n");
        code = 3;
    } else {
        std::vector<u64> sizes;
        sizes.reserve((size_t)n_rec);
        for (u64 g = 0; g < n_rec; g++) sizes.push_back(T[g].length);
        std::vector<u64> cls = x2::best_classes(sizes, k_classes);
        H.n_classes = (u32)cls.size();
        for (size_t c = 0; c < cls.size(); c++) H.class_bytes[c] = cls[c];
        u64 total = 0;
        for (u64 g = 0; g < n_rec; g++) {
            x2::Entry& e = T[g];
            const u64 rs4 = x2::round_sector(e.length);
            int c = 0;
            while (H.class_bytes[c] < rs4) c++;
            e.size_class = (u16)c;
            e.check = x2::entry_check(e);
            H.class_count[c]++;
            total += e.length;
        }
        H.total_record_bytes = total;
        H.file_bytes = off;
        if (!plat::flush_file(f)) die("flush failed");
        if (!plat::set_file_size(f, off)) die("cannot set the final size");
        if (!x2::write_at(f, x2::HEADER_BYTES, head + x2::HEADER_BYTES, (u32)(dofs - x2::HEADER_BYTES))) die("cannot write the table");
        if (!plat::flush_file(f)) die("flush failed");
        H.table_hash = x2::xxh64(T, n_rec * x2::ENTRY_BYTES);
        H.complete_time = (u64)time(nullptr);
        H.state = x2::STATE_COMPLETE;
        H.header_hash = x2::header_hash(H);
        if (!x2::write_at(f, 0, head, x2::HEADER_BYTES)) die("cannot write the final header");
        if (!plat::flush_file(f)) die("flush failed");
        printf("COMPLETE: %llu records, %llu bytes of records, file %llu bytes (%.3f GB); classes:",
               (unsigned long long)n_rec, (unsigned long long)total, (unsigned long long)off, off / 1e9);
        for (u32 c = 0; c < H.n_classes; c++)
            printf(" %llu (%llu)", (unsigned long long)H.class_bytes[c], (unsigned long long)H.class_count[c]);
        printf("\n");
    }
    plat::close_file(f);
    vfree_bytes(can_buf); vfree_bytes(raw_buf); vfree_bytes(outb); vfree_bytes(head);
    return code;
}

// ------------------------------------------------------------------------------------------------ inputs
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    int below(int n) { return (int)(next() % (u64)n); }
    float unif() { return (float)((next() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }
};

static void make_input(int kind, u64 seed, float* x) {
    Rng r(seed);
    for (int i = 0; i < cx::NI; i++) x[i] = r.unif();
    switch (kind) {
    case 1: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(x[i], 60); break;
    case 2: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(x[i], -100); break;
    case 3: for (int b = 0; b < cx::NB1; b++) { const int e = -140 + r.below(261); for (int i = 0; i < 32; i++) x[32 * b + i] = std::ldexp(x[32 * b + i], e); } break;
    case 4: { const float sp[] = {NAN, INFINITY, -INFINITY, FLT_MAX, -FLT_MAX, 1e-40f, -1e-40f, 0.0f, -0.0f, 1e-45f}; for (int k = 0; k < 40; k++) x[r.below(cx::NI)] = sp[r.below(10)]; break; }
    case 5: for (int i = 0; i < cx::NI; i++) x[i] = NAN; break;
    case 6: for (int i = 0; i < cx::NI; i++) x[i] = ((i >> 5) & 1) ? INFINITY : -INFINITY; break;
    case 7: for (int i = 0; i < cx::NI; i++) x[i] = (i & 1) ? -0.0f : 0.0f; break;
    case 8: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(std::fabs(x[i]), 20); break;
    case 9: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(x[i], -130); break;
    default: break;
    }
}

struct RealInputs {
    int n_ord = 0, n_tok = 0, k = 0;
    std::vector<float> r;
    std::vector<int> ids;
    bool load(const std::string& p) {
        FILE* f = plat::fopen_utf8(p, "rb");
        if (!f) return false;
        int hd[4];
        if (fread(hd, 4, 4, f) != 4 || hd[2] != cx::NI) { fclose(f); return false; }
        n_ord = hd[0]; n_tok = hd[1]; k = hd[3];
        r.resize((size_t)n_ord * n_tok * cx::NI); ids.resize((size_t)n_ord * n_tok * k);
        const bool ok = fread(r.data(), 4, r.size(), f) == r.size() && fread(ids.data(), 4, ids.size(), f) == ids.size();
        fclose(f);
        return ok;
    }
    const float* at(int o, int t) const { return r.data() + ((size_t)o * n_tok + t) * cx::NI; }
};

// ------------------------------------------------------------------------------------------------ verify
static int cmd_verify(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    const std::string realp = a.get("--real");
    const int K = (int)a.num("--inputs", 8);
    const int threads = (int)a.num("--threads", 6);
    const double t0 = now_s();
    Source S;
    x2::File F;
    std::string why;
    x2::Expect e2 = S.expect2();
    e2.allow_partial = a.has("--allow-partial");
    if (!F.open(file, e2, &why)) { printf("REFUSED: %s\n", why.c_str()); return 4; }
    const x2::Header& H = F.header();
    const int from = (int)a.num("--from", 0), to = (int)a.num("--to", (double)H.n_records);
    RealInputs R;
    const bool have_real = !realp.empty() && R.load(realp);
    if (!realp.empty() && !have_real) die("cannot read the real inputs %s", realp.c_str());
    match_raw_arithmetic();
    printf("verify %s records %d..%d against checkpoint (%d inputs per record%s, %d threads)\n",
           file.c_str(), from, to, K, have_real ? " incl. 2 real MoE inputs" : "", threads);
    ek::Pool::Options eo; eo.leave_first_core = true; eo.spin_us = 2000;
    ek::Pool ekp(eo);
    cx::Pool::Options co; for (int t = 0; t < ekp.threads(); t++) co.masks.push_back(ekp.thread_mask(t)); co.spin_us = 2000;
    cx::Pool cxp(co);
    constexpr int BATCH = 16;
    std::vector<u8*> raw(BATCH), cmp(BATCH);
    std::vector<u8> can_tmp(cx::RAW_BYTES);
    for (int i = 0; i < BATCH; i++) {
        raw[i] = valloc_bytes(cx::RAW_BYTES);
        cmp[i] = valloc_bytes(x2::round_sector(cx::MAX_BYTES));
    }
    plat::AsyncIoQueue ioq(64);
    ioq.bind_file(F.handle(), 1);
    u64 n_ok = 0, n_full = 0, n_dead_rec = 0, bad = 0, evals = 0, nontrivial = 0, kevals = 0, cevals = 0;
    double t_io = 0, t_canon = 0, t_kern = 0;
    for (int g0 = from; g0 < to; g0 += BATCH) {
        const int nb = std::min(BATCH, to - g0);
        double t = now_s();
        {
            std::vector<plat::IoRequest> reqs((size_t)nb);
            for (int i = 0; i < nb; i++) {
                reqs[(size_t)i] = plat::IoRequest{F.handle(), F.offset(g0 + i), cmp[i], F.read_bytes(g0 + i), 1, (void*)(uintptr_t)i, false};
            }
            if (ioq.submit_batch(reqs.data(), (size_t)nb) != (size_t)nb) die("compact batch read submit failed");
            for (int i = 0; i < nb; i++) S.read_raw(g0 + i, raw[i], can_tmp.data());
            for (int done = 0; done < nb; ) {
                plat::IoCompletion comps[BATCH];
                size_t got_n = ioq.drain_completions(comps, (size_t)(nb - done), 30000);
                if (got_n == 0) die("compact batch read timed out");
                for (size_t ci = 0; ci < got_n; ++ci) {
                    const int idx = (int)(uintptr_t)comps[ci].user_ptr;
                    if (!comps[ci].ok || comps[ci].bytes != F.read_bytes(g0 + idx))
                        die("compact read of record %d failed", g0 + idx);
                    done++;
                }
            }
        }
        t_io += now_s() - t;
        std::vector<int> rec_bad(nb, 0), rec_dead(nb, 0), rec_full(nb, 0), rec_nt(nb, 0);
        std::vector<std::string> rec_why(nb);
        std::atomic<int> next{0};
        t = now_s();
        auto worker = [&]() {
            std::vector<u8> can(cx::RAW_BYTES);
            std::vector<float> x(cx::NI), y0(cx::NO), y1(cx::NO), hh(cx::NH);
            for (int i = next++; i < nb; i = next++) {
                const int g = g0 + i;
                std::string w;
                if (!F.check(g, cmp[i], &w)) { rec_bad[i] = 1; rec_why[i] = "record: " + w; continue; }
                cx::RawCheck rc;
                if (!cx::check_against_raw(cmp[i], raw[i], &w, &rc)) { rec_bad[i] = 1; rec_why[i] = "expansion: " + w; continue; }
                rec_dead[i] = rc.n_dead > 0;
                rec_full[i] = rc.full_identity;
                ek::unconvert_expert(raw[i], {can.data(), can.data() + ek::CANON_W1_NIB, can.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                                              can.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB});
                u8 dead[cx::NH];
                cx::dead_units(raw[i], dead);
                const int kinds[6] = {1, 3, 4, 8, 9, 5 + g % 3};
                for (int k = 0; k < 6; k++) {
                    if (k == 0 && have_real && g / 512 < R.n_ord) memcpy(x.data(), R.at(g / 512, g % R.n_tok), sizeof(float) * cx::NI);
                    else make_input(kinds[k], (u64)g * 131 + k, x.data());
                    canon::eval_canonical(can.data(), cx::NI, cx::NH, 16.0f, x.data(), y0.data(), hh.data());
                    cx::eval_canonical(cmp[i], x.data(), y1.data());
                    if (memcmp(y0.data(), y1.data(), sizeof(float) * cx::NO)) { rec_bad[i] = 1; rec_why[i] = "canonical outputs differ"; break; }
                    bool nt = false;
                    for (int j = 0; j < cx::NH; j++) nt |= dead[j] && hh[j] != 0.0f;
                    rec_nt[i] += nt;
                }
            }
        };
        std::vector<std::thread> th;
        for (int i = 0; i < threads; i++) th.emplace_back(worker);
        for (auto& x : th) x.join();
        t_canon += now_s() - t;
        cevals += (u64)nb * 6 * 2;

        t = now_s();
        std::vector<float> x(cx::NI), ya((size_t)nb * cx::NO), yb((size_t)nb * cx::NO);
        std::vector<float*> oa(nb), ob(nb);
        for (int i = 0; i < nb; i++) { oa[i] = ya.data() + (size_t)i * cx::NO; ob[i] = yb.data() + (size_t)i * cx::NO; }
        for (int k = 0; k < K; k++) {
            if (k < 2 && have_real) { const int o = (g0 / 512) % R.n_ord; memcpy(x.data(), R.at(o, (g0 / BATCH * 3 + k * 17) % R.n_tok), sizeof(float) * cx::NI); }
            else { static const int kk[8] = {0, 2, 1, 3, 4, 8, 9, 5}; make_input(k == 7 ? 5 + (g0 / BATCH) % 3 : kk[k], (u64)g0 * 977 + k, x.data()); }
            ekp.evaluate_each(x.data(), (const u8* const*)raw.data(), nb, oa.data());
            cxp.evaluate_each(x.data(), (const u8* const*)cmp.data(), nb, ob.data());
            for (int i = 0; i < nb; i++) if (memcmp(oa[i], ob[i], sizeof(float) * cx::NO)) { if (!rec_bad[i]) rec_why[i] = "kernel outputs differ"; rec_bad[i] = 1; }
            kevals += (u64)nb * 2;
        }
        t_kern += now_s() - t;
        for (int i = 0; i < nb; i++) {
            evals += 6;
            nontrivial += (u64)rec_nt[i];
            if (rec_bad[i]) { bad++; if (bad <= 20) printf("DIFFERENCE record %d: %s\n", g0 + i, rec_why[i].c_str()); }
            else { n_ok++; n_full += rec_full[i]; n_dead_rec += rec_dead[i]; }
        }
    }
    const double el = now_s() - t0;
    printf("records %d..%d: %llu ok, %llu different; %llu without dead units, %llu with dead units; "
           "canonical evaluations %llu (%llu of %llu inputs with a dead unit active), kernel evaluations %llu (%s); "
           "%.1f s (I/O %.1f, canonical %.1f, kernels %.1f)\n",
           from, to, (unsigned long long)n_ok, (unsigned long long)bad, (unsigned long long)n_full, (unsigned long long)n_dead_rec,
           (unsigned long long)cevals, (unsigned long long)nontrivial, (unsigned long long)evals, (unsigned long long)kevals,
           nc::cpu_kernel_name(), el, t_io, t_canon, t_kern);
    for (int i = 0; i < BATCH; i++) { vfree_bytes(raw[i]); vfree_bytes(cmp[i]); }
    if (bad) { printf("VERIFY FAILED\n"); return 4; }
    printf("VERIFY OK\n");
    return 0;
}

// ------------------------------------------------------------------------------------------------ info
static int cmd_info(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    plat::FileHandle f = plat::open_file(file, plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC);
    if (!f) die("cannot open %s", file.c_str());
    u8* s = valloc_bytes(x2::HEADER_BYTES);
    u32 got = 0;
    if (!x2::read_at(f, 0, s, x2::HEADER_BYTES, &got)) die("cannot read the header");
    const x2::Header& H = *(const x2::Header*)s;
    printf("magic %.8s format %u state %s kind %u layout %u probe %016llx (encoder now %016llx)\n", H.magic, H.format_version,
           H.state == x2::STATE_COMPLETE ? "COMPLETE" : H.state == x2::STATE_BUILDING ? "BUILDING" : "?", H.kind, H.layout_version,
           (unsigned long long)H.layout_probe, (unsigned long long)x2::compact_probe());
    printf("identity full %016llx layout %016llx; source header %016llx table %016llx; header hash %s\n", (unsigned long long)H.ident_full,
           (unsigned long long)H.ident_layout, (unsigned long long)H.source_header_hash, (unsigned long long)H.source_table_hash,
           H.header_hash == x2::header_hash(H) ? "ok" : "BAD");
    printf("records %llu, data at %llu, file %llu bytes, records %llu bytes (%.3f %% of %llu raw bytes)\n", (unsigned long long)H.n_records,
           (unsigned long long)H.data_offset, (unsigned long long)H.file_bytes, (unsigned long long)H.total_record_bytes,
           100.0 * H.total_record_bytes / (double)(H.n_records * H.raw_record_bytes), (unsigned long long)(H.n_records * H.raw_record_bytes));
    for (u32 c = 0; c < H.n_classes; c++)
        printf("  class %u: %llu bytes, %llu records\n", c, (unsigned long long)H.class_bytes[c], (unsigned long long)H.class_count[c]);
    vfree_bytes(s);
    plat::close_file(f);
    return 0;
}

// ------------------------------------------------------------------------------------------------ bench
static int cmd_bench(const Args& a) {
    const std::string realp = a.get("--real");
    const int ntok = (int)a.num("--tokens", 20), passes = (int)a.num("--passes", 5), nthreads = (int)a.num("--threads", 0);
    const bool interleave = a.num("--interleave", 0) != 0;
    std::vector<int> ords;
    {
        std::string s = a.get("--ords", "0,1,3,10,20,27");
        for (size_t p = 0; p < s.size();) {
            size_t q = s.find(',', p);
            if (q == std::string::npos) q = s.size();
            ords.push_back(atoi(s.substr(p, q - p).c_str()));
            p = q + 1;
        }
    }
    RealInputs R;
    match_raw_arithmetic();
    if (realp.empty() || !R.load(realp)) die("bench needs --real FILE");
    Source S;
    ek::Pool::Options eo; eo.leave_first_core = true; eo.threads = nthreads;
    ek::Pool ekp(eo);
    cx::Pool::Options co; for (int t = 0; t < ekp.threads(); t++) co.masks.push_back(ekp.thread_mask(t));
    cx::Pool cxp(co);
    cxp.prefetch_scales = a.num("--cx-spf", 1) != 0; cxp.touch_w2 = a.num("--cx-touch", 1) != 0; cxp.next_w1_prefetch = (int)a.num("--cx-pf", 8192);
    constexpr int NA = 4;
    printf("bench: %d threads, %d tokens per ordinal, %d passes; microseconds per expert, arms raw / cx / cxnp / cx8\n", ekp.threads(), ntok, passes);
    printf("%4s %5s %8s %7s | %-34s | %-34s | %-34s | %s\n", "ord", "exp", "dead/exp", "cx/raw%", "cold, 10 per call", "single, 1 per call", "warm, 1 per call", "bits");
    std::vector<u8> can_tmp(cx::RAW_BYTES);
    for (int o : ords) {
        std::vector<int> ex;
        for (int t = 0; t < ntok; t++)
            for (int k = 0; k < R.k; k++) {
                const int e = R.ids[((size_t)o * R.n_tok + t) * R.k + k];
                if (std::find(ex.begin(), ex.end(), e) == ex.end()) ex.push_back(e);
            }
        const int ne = (int)ex.size();
        std::vector<u8*> rec[NA];
        for (auto& v : rec) v.resize(ne);
        u64 dead = 0, cbytes = 0;
        for (int i = 0; i < ne; i++) {
            rec[0][i] = valloc_bytes(cx::RAW_BYTES);
            const int g = o * 512 + ex[i];
            S.read_raw(g, rec[0][i], can_tmp.data());
            cx::Info info;
            const size_t len = cx::encoded_size(rec[0][i], &info);
            rec[1][i] = valloc_bytes(len);
            cx::encode(rec[0][i], rec[1][i]);
            rec[2][i] = valloc_bytes(len);
            cx::encode(rec[0][i], rec[2][i]);
            rec[3][i] = valloc_bytes(cx::MAX_BYTES);
            cx::encode(rec[0][i], rec[3][i], nullptr, nullptr, 8);
            dead += (u64)info.n_dead; cbytes += len;
        }
        auto idx = [&](int t, int k) { const int e = R.ids[((size_t)o * R.n_tok + t) * R.k + k]; return (int)(std::find(ex.begin(), ex.end(), e) - ex.begin()); };
        std::vector<float> ya(10 * cx::NO), yb(10 * cx::NO);
        float* oa[10]; float* ob[10];
        for (int i = 0; i < 10; i++) { oa[i] = ya.data() + i * cx::NO; ob[i] = yb.data() + i * cx::NO; }
        bool same = true;
        auto run = [&](int arm, const float* x, const u8* const* r, int n) {
            if (arm == 0) { ekp.evaluate_each(x, r, n, oa); return; }
            cxp.pair_w1 = arm != 2;
            cxp.evaluate_each(x, r, n, ob);
        };
        std::vector<double> cold[NA], single[NA], warm[NA];
        for (int p = 0; p < passes; p++) {
            double tc[NA] = {}, ts[NA] = {}, tw[NA] = {};
            auto do_cold = [&](int arm, int tk) {
                const u8* r10[10];
                for (int k = 0; k < 10; k++) r10[k] = rec[arm][(size_t)idx(tk, k)];
                const double t = now_s();
                run(arm, R.at(o, tk), r10, 10);
                tc[arm] += now_s() - t;
                if (arm && p == 0) {
                    const u8* q10[10];
                    for (int k = 0; k < 10; k++) q10[k] = rec[0][(size_t)idx(tk, k)];
                    ekp.evaluate_each(R.at(o, tk), q10, 10, oa);
                    same &= memcmp(ya.data(), yb.data(), sizeof(float) * 10 * cx::NO) == 0;
                }
            };
            auto do_single = [&](int arm, int i0) {
                const double t = now_s();
                for (int i = i0; i < ne && i < i0 + 10; i++) { const u8* r1[1] = {rec[arm][(size_t)i]}; run(arm, R.at(o, i % ntok), r1, 1); }
                ts[arm] += now_s() - t;
            };
            auto do_warm = [&](int arm, int e8) {
                const u8* r1[1] = {rec[arm][(size_t)((e8 * 37) % ne)]};
                for (int i = 0; i < 5; i++) run(arm, R.at(o, 0), r1, 1);
                const double t = now_s();
                for (int i = 0; i < 40; i++) run(arm, R.at(o, i % ntok), r1, 1);
                tw[arm] += now_s() - t;
            };
            if (interleave) {
                for (int tk = 0; tk < ntok; tk++) for (int s0 = 0; s0 < NA; s0++) { plat::sleep_ms(25); do_cold((s0 + tk + p) % NA, tk); }
                for (int i0 = 0; i0 < ne; i0 += 10) for (int s0 = 0; s0 < NA; s0++) { plat::sleep_ms(25); do_single((s0 + i0 / 10 + p) % NA, i0); }
                for (int e8 = 0; e8 < 8; e8++) for (int s0 = 0; s0 < NA; s0++) { plat::sleep_ms(25); do_warm((s0 + e8 + p) % NA, e8); }
            } else {
                for (int s0 = 0; s0 < NA; s0++) {
                    const int arm = (s0 + p) % NA;
                    plat::sleep_ms(30);
                    for (int tk = 0; tk < ntok; tk++) do_cold(arm, tk);
                    for (int i0 = 0; i0 < ne; i0 += 10) do_single(arm, i0);
                    for (int e8 = 0; e8 < 8; e8++) do_warm(arm, e8);
                }
            }
            for (int arm = 0; arm < NA; arm++) {
                cold[arm].push_back(tc[arm] / (10.0 * ntok) * 1e6);
                single[arm].push_back(ts[arm] / ne * 1e6);
                warm[arm].push_back(tw[arm] / 320 * 1e6);
            }
        }
        auto med = [](std::vector<double> v) { if (v.size() > 1) v.erase(v.begin()); std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        printf("%4d %5d %8.0f %7.2f | %7.2f %7.2f %7.2f %7.2f | %7.2f %7.2f %7.2f %7.2f | %7.2f %7.2f %7.2f %7.2f | %s\n", o, ne, (double)dead / ne,
               100.0 * cbytes / ((double)ne * cx::RAW_BYTES), med(cold[0]), med(cold[1]), med(cold[2]), med(cold[3]), med(single[0]), med(single[1]),
               med(single[2]), med(single[3]), med(warm[0]), med(warm[1]), med(warm[2]), med(warm[3]), same ? "identical" : "DIFFERENT");
        fflush(stdout);
        for (auto& v : rec) for (u8* q : v) vfree_bytes(q);
        if (!same) return 4;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ open / poke / sizes
static int cmd_open(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    Source S;
    x2::Expect e2 = S.expect2();
    e2.allow_partial = a.has("--allow-partial");
    x2::File F;
    std::string why;
    if (!F.open(file, e2, &why)) { printf("REFUSED: %s\n", why.c_str()); return 4; }
    if (!F.spot_check((int)a.num("--spot", 6), (u64)a.num("--seed", 1), &why)) { printf("REFUSED (spot check): %s\n", why.c_str()); return 4; }
    printf("OPEN OK: %llu records\n", (unsigned long long)F.header().n_records);
    return 0;
}

static int cmd_poke(const Args& a) {
    const std::string file = a.get("--file");
    std::string low = file;
    for (auto& c : low) c = (char)tolower(c == '\\' ? '/' : c);
    std::string b = root_dir() + "/build/";
    for (auto& c : b) c = (char)tolower(c == '\\' ? '/' : c);
    if (file.empty() || low.compare(0, b.size(), b) != 0 || low.find("..") != std::string::npos)
        die("poke: only files under %s", b.c_str());
    const u64 off = (u64)a.num("--offset", 0);
    const int x = (int)a.num("--xor", 1);
    plat::FileHandle f = plat::open_file(file, plat::OPEN_READ | plat::OPEN_WRITE | plat::OPEN_EXISTING |
                                               plat::OPEN_DIRECT | plat::OPEN_WRITE_THROUGH | plat::OPEN_ASYNC | plat::OPEN_EXCLUSIVE);
    if (!f) die("cannot open %s", file.c_str());
    u8* s = valloc_bytes(4096);
    const u64 so = off & ~4095ull;
    u32 got = 0;
    if (!x2::read_at(f, so, s, 4096, &got) || got != 4096) die("cannot read the sector");
    s[off - so] ^= (u8)x;
    if (!x2::write_at(f, so, s, 4096)) die("cannot write the sector");
    plat::close_file(f);
    vfree_bytes(s);
    printf("flipped 0x%02x at %llu\n", x, (unsigned long long)off);
    return 0;
}

static int cmd_sizes(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    const std::string out = a.get("--out");
    if (out.empty()) die("sizes: --out FILE");
    plat::FileHandle f = plat::open_file(file, plat::OPEN_READ | plat::OPEN_EXISTING | plat::OPEN_DIRECT | plat::OPEN_ASYNC);
    if (!f) die("cannot open %s", file.c_str());
    u8* s = valloc_bytes(x2::HEADER_BYTES);
    u32 got = 0;
    if (!x2::read_at(f, 0, s, x2::HEADER_BYTES, &got)) die("cannot read the header");
    const x2::Header H = *(const x2::Header*)s;
    if (H.header_hash != x2::header_hash(H) || H.state != x2::STATE_COMPLETE) die("not a complete version-2 file");
    u8* t = valloc_bytes(H.data_offset);
    if (!x2::read_at(f, 0, t, (u32)H.data_offset, &got) || x2::xxh64(t + x2::HEADER_BYTES, H.n_records * x2::ENTRY_BYTES) != H.table_hash)
        die("table unreadable or damaged");
    FILE* o = plat::fopen_utf8(out, "wb");
    if (!o) die("cannot create %s", out.c_str());
    for (u64 g = 0; g < H.n_records; g++) {
        const x2::Entry& e = ((const x2::Entry*)(t + x2::HEADER_BYTES))[g];
        const u32 v[3] = {e.length, e.n_live, e.size_class};
        fwrite(v, 4, 3, o);
    }
    fclose(o);
    vfree_bytes(s); vfree_bytes(t); plat::close_file(f);
    printf("%llu records written to %s\n", (unsigned long long)H.n_records, out.c_str());
    return 0;
}

// ------------------------------------------------------------------------------------------------ selftest
static int cmd_selftest() {
    int bad = 0;
    const u64 p1 = x2::compact_probe(), p2 = x2::compact_probe();
    printf("encoder probe %016llx (%s)\n", (unsigned long long)p1, p1 && p1 == p2 ? "stable" : "UNSTABLE");
    bad += !(p1 && p1 == p2);
    Rng r(7);
    for (int trial = 0; trial < 200; trial++) {
        std::vector<u64> s;
        const int n = 1 + r.below(12);
        for (int i = 0; i < n; i++) s.push_back(4096ull * (1 + r.below(9)));
        const int k = 1 + r.below(4);
        std::vector<u64> c = x2::best_classes(s, k);
        auto cost = [&](const std::vector<u64>& cl) -> u64 {
            u64 t = 0;
            for (u64 v : s) {
                u64 b = ~u64(0);
                for (u64 x : cl) if (x >= v && x < b) b = x;
                if (b == ~u64(0)) return ~u64(0);
                t += b;
            }
            return t;
        };
        std::vector<u64> u(s); std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
        u64 best = ~u64(0);
        for (u32 m = 0; m < (1u << u.size()); m++) {
            if (__builtin_popcount(m) > k || !(m >> (u.size() - 1) & 1)) continue;
            std::vector<u64> cl;
            for (size_t i = 0; i < u.size(); i++) if (m >> i & 1) cl.push_back(u[i]);
            best = std::min(best, cost(cl));
        }
        if (cost(c) != best || (int)c.size() > k) {
            bad++;
            if (bad < 5) printf("best_classes mismatch: %llu vs brute force %llu\n", (unsigned long long)cost(c), (unsigned long long)best);
        }
    }
    printf("best_classes: 200 random populations against brute force: %s\n", bad ? "MISMATCH" : "ok");
    puts(bad ? "SELFTEST FAILED" : "SELFTEST OK");
    return bad ? 1 : 0;
}

int main() {
    Args a;
    a.v = args_utf8();
    const std::string cmd = a.v.empty() ? "" : a.v[0];
    if (!a.v.empty()) a.v.erase(a.v.begin());
    if (cmd == "build") return cmd_build(a);
    if (cmd == "verify") return cmd_verify(a);
    if (cmd == "info") return cmd_info(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "selftest") return cmd_selftest();
    if (cmd == "open") return cmd_open(a);
    if (cmd == "poke") return cmd_poke(a);
    if (cmd == "sizes") return cmd_sizes(a);
    fprintf(stderr, "usage: xf_expfile2 build|verify|info|open|selftest|bench|sizes|poke [options]\n");
    return 1;
}
