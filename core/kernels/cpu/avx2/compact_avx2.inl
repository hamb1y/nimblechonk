// compact_avx2.inl - the 256-bit kernel of the compact expert record (layout: compact.h, arithmetic: canon.h), included by
// compact_avx2.cpp and ../avxvnni/compact_avxvnni.cpp. Everything is in an unnamed namespace: the two translation units are
// compiled for different instruction sets and must not share a symbol.
//
// Differences from the AVX-512 kernel that are not just the vector width:
//   * A scale unit is decoded to fp32 once, before its codes are read (decode_scales), whatever its width. The multiply loops
//     load the result, so they need no variant per palette width, and the inputs of a batch share the decoded scales.
//   * W1 runs one half group (8 rows) at a time over the four lines of a tile, so that all accumulators of up to four
//     inputs stay in the 16 registers.
//   * The magnitudes are looked up with an 8-entry vpermps and the sign bit is xored in. An activation is finite and >= +0, so
//     this gives the bits of the 16-entry table, -0 included.
#include "compact.h"
#include "expert_kernel.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace nc::cx {

const u8* alt_w1_stream(const u8* rec, int u);     // compact.cpp
void alt_hint_next(const u8* rec, int u);

namespace {

#define CX_INLINE NC_FORCE_INLINE

CX_INLINE u64 rd64(const u8* p) { u64 v; memcpy(&v, p, 8); return v; }
CX_INLINE u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }
CX_INLINE u16 rd16(const u8* p) { u16 v; memcpy(&v, p, 2); return v; }
CX_INLINE __m256i bcast4(const int8_t* p) { int v; memcpy(&v, p, 4); return _mm256_set1_epi32(v); }

using ek::XDigits;

alignas(32) const float MAGF[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
// code -> 12 + 2 * value, in [0, 24] (XDigits::corr takes the 12 out again)
alignas(16) const u8 CODE_U8[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

// ---- the integer dot product: four lines of u8 [0, 24] x s8, then the sum of the low-nibble and high-nibble halves
CX_INLINE __m256i dot_step(__m256i acc, __m256i u, __m256i s) {
#if defined(NC_USE_AVXVNNI)
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#else
    return _mm256_add_epi16(acc, _mm256_maddubs_epi16(u, s));     // |sum of 4 steps| <= 4 * 2 * 24 * 128 = 24576: no saturation
#endif
}
CX_INLINE __m256i dot_sum(__m256i l, __m256i h) {
#if defined(NC_USE_AVXVNNI)
    return _mm256_add_epi32(l, h);
#else
    const __m256i one = _mm256_set1_epi16(1);
    return _mm256_add_epi32(_mm256_madd_epi16(l, one), _mm256_madd_epi16(h, one));
#endif
}

// the default W1 arithmetic uses the top digit of the input only, as the AVX-512 and the GPU kernels do; NC_EXACT_W1=1: all three
inline bool exact_w1() {
    static const bool on = [] { const char* e = std::getenv("NC_EXACT_W1"); return e && e[0] == '1'; }();
    return on;
}

// ---- scales
CX_INLINE __m256 to_scale(__m256i bytes) {                 // 2^(s - 127) (s == 0: the denormal 2^-127)
    return _mm256_castsi256_ps(_mm256_max_epu32(_mm256_slli_epi32(bytes, 23), _mm256_set1_epi32(0x00400000)));
}
CX_INLINE __m256i load8(const u8* p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p)); }
// The scale unit at p (V vectors of 16) -> out[16 V]; returns the unit's size. Eight fields of w bits are w bytes, so
// field group i starts at byte w * i. Reads at most 3 bytes past the unit (TAIL_PAD).
size_t decode_scales(const u8* p, int V, float* out) {
    const int w = p[0], n = 2 * V;
    if (w == 0) {
        const __m256 s = to_scale(_mm256_set1_epi32(p[1]));
        for (int i = 0; i < n; i++) _mm256_store_ps(out + 8 * i, s);
        return 2;
    }
    if (w == 8) {
        for (int i = 0; i < n; i++) _mm256_store_ps(out + 8 * i, to_scale(load8(p + 1 + 8 * i)));
        return 1 + (size_t)16 * V;
    }
    const int np = 1 << w;
    const u8* idx = p + 1 + np;
    const __m256i sh = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(w));
    if (w <= 3) {                                          // vpermps reads 3 bits: the palette is repeated to 8 entries
        u8 rep[8];
        for (int i = 0; i < 8; i++) rep[i] = p[1 + (i & (np - 1))];
        const __m256 pal = to_scale(load8(rep));
        for (int i = 0; i < n; i++)
            _mm256_store_ps(out + 8 * i, _mm256_permutevar8x32_ps(pal, _mm256_srlv_epi32(_mm256_set1_epi32((int)rd32(idx + w * i)), sh)));
    } else {
        const __m256 lo = to_scale(load8(p + 1)), hi = to_scale(load8(p + 9));
        for (int i = 0; i < n; i++) {
            const __m256i ix = _mm256_srlv_epi32(_mm256_set1_epi32((int)rd32(idx + 4 * i)), sh);
            _mm256_store_ps(out + 8 * i, _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, ix), _mm256_permutevar8x32_ps(hi, ix),
                                                          _mm256_castsi256_ps(_mm256_slli_epi32(ix, 28))));
        }
    }
    return 1 + (size_t)np + (size_t)2 * w * V;
}

// what one task needs besides its record
struct alignas(64) TaskState {
    float acc[NO];
    float hg[8][64];
    float s1[2][NB1 * 16];
    float s2[2][NO];
    const u8* pf_cur;
    const u8* pf_end;
    u32 sink;
};

// ---- W1: HALVES half groups (8 rows each; 4 = an interleaved pair) for N inputs -> pre-activations z[i][8 * half].
// Tile b at gp + ts * b, its line q ls bytes further, the second group's tile 256 bytes further. In a short group the lanes
// past its last row read codes of other rows: their results are finite and the caller masks them off.
template <int HALVES, int N, bool EXACT>
void w1_groups(const u8* gp, size_t ts, size_t ls, const float (*sc)[NB1 * 16], const XDigits* const* xqs, float (*zout)[64], int z0) {
    constexpr int D = EXACT ? 3 : 1;
    const __m256i tbl = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)CODE_U8));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256 c65536 = _mm256_set1_ps(65536.0f);
    __m256 z[N][HALVES];
    for (int i = 0; i < N; i++) for (int k = 0; k < HALVES; k++) z[i][k] = _mm256_setzero_ps();
    for (int b = 0; b < NB1; b++)
        for (int k = 0; k < HALVES; k++) {
            const u8* t = gp + ts * (size_t)b + 256 * (size_t)(k >> 1) + 32 * (size_t)(k & 1);
            __m256i l[N][D], h[N][D];
            for (int i = 0; i < N; i++) for (int d = 0; d < D; d++) l[i][d] = h[i][d] = _mm256_setzero_si256();
#pragma GCC unroll 4
            for (int q = 0; q < 4; q++) {
                const __m256i v = _mm256_loadu_si256((const __m256i*)(t + ls * (size_t)q));
                const __m256i wl = _mm256_shuffle_epi8(tbl, _mm256_and_si256(v, m0f));
                const __m256i wh = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f));
                const int o = 32 * b + 8 * q;
                for (int i = 0; i < N; i++)
                    for (int d = 0; d < D; d++) {
                        const int8_t* x = xqs[i]->d[EXACT ? d : 2] + o;
                        l[i][d] = dot_step(l[i][d], wl, bcast4(x));
                        h[i][d] = dot_step(h[i][d], wh, bcast4(x + 4));
                    }
            }
            const __m256 s = _mm256_load_ps(sc[k >> 1] + 16 * b + 8 * (k & 1));
            for (int i = 0; i < N; i++) {
                const XDigits& xq = *xqs[i];
                __m256i S[D];
                for (int d = 0; d < D; d++) S[d] = _mm256_add_epi32(dot_sum(l[i][d], h[i][d]), _mm256_set1_epi32(xq.corr[EXACT ? d : 2][b]));
                __m256 f;
                if constexpr (EXACT) f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(S[2]), c65536, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(S[1], 8), S[0])));
                else f = _mm256_mul_ps(_mm256_cvtepi32_ps(S[0]), c65536);
                z[i][k] = _mm256_fmadd_ps(_mm256_mul_ps(f, _mm256_set1_ps(xq.half_step[b])), s, z[i][k]);
            }
        }
    for (int i = 0; i < N; i++) for (int k = 0; k < HALVES; k++) _mm256_store_ps(zout[i] + z0 + 8 * k, z[i][k]);
}
template <int HALVES>
CX_INLINE void w1_batch(const u8* gp, size_t ts, size_t ls, const float (*sc)[NB1 * 16], const XDigits* const* xqs, int n, float (*z)[64], int z0) {
    int i = 0;
    if (exact_w1()) { for (; i < n; i++) w1_groups<HALVES, 1, true>(gp, ts, ls, sc, xqs + i, z + i, z0); return; }
    for (; n - i >= 4; i += 4) w1_groups<HALVES, 4, false>(gp, ts, ls, sc, xqs + i, z + i, z0);
    for (; n - i >= 2; i += 2) w1_groups<HALVES, 2, false>(gp, ts, ls, sc, xqs + i, z + i, z0);
    if (i < n) w1_groups<HALVES, 1, false>(gp, ts, ls, sc, xqs + i, z + i, z0);
}

// ---- W2: one pass over N active columns of a block; the last pass applies the block's scales
template <int N, bool FIRST, bool LAST>
void w2_pass(float* acc, float* out, const float* sc, const u8* const* cols, const float* hv) {
    const __m256 mag = _mm256_load_ps(MAGF), sign = _mm256_set1_ps(-0.0f);
    __m256 T[N];
    for (int n = 0; n < N; n++) T[n] = _mm256_mul_ps(mag, _mm256_set1_ps(hv[n]));
    for (int c = 0; c < NO / 16; c++) {                    // 8 bytes of a column: rows o .. o+7 (low nibbles), o+16 .. o+23
        const int o = 32 * (c >> 1) + 8 * (c & 1);
        __m256 lo = FIRST ? _mm256_setzero_ps() : _mm256_load_ps(acc + o);
        __m256 hi = FIRST ? _mm256_setzero_ps() : _mm256_load_ps(acc + o + 16);
#pragma GCC unroll 4
        for (int n = 0; n < N; n++) {
            const __m256i ix = load8(cols[n] + 8 * c);
            const __m256 sl = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ix, 28)), sign);
            const __m256 sh = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ix, 24)), sign);
            lo = _mm256_add_ps(lo, _mm256_xor_ps(_mm256_permutevar8x32_ps(T[n], ix), sl));
            hi = _mm256_add_ps(hi, _mm256_xor_ps(_mm256_permutevar8x32_ps(T[n], _mm256_srli_epi32(ix, 4)), sh));
        }
        if (LAST) {
            _mm256_store_ps(out + o, _mm256_fmadd_ps(lo, _mm256_load_ps(sc + o), _mm256_load_ps(out + o)));
            _mm256_store_ps(out + o + 16, _mm256_fmadd_ps(hi, _mm256_load_ps(sc + o + 16), _mm256_load_ps(out + o + 16)));
        } else {
            _mm256_store_ps(acc + o, lo);
            _mm256_store_ps(acc + o + 16, hi);
        }
    }
}
template <int N>
CX_INLINE void w2_pass_n(bool first, bool last, float* acc, float* out, const float* sc, const u8* const* cols, const float* hv) {
    if (first) { if (last) w2_pass<N, true, true>(acc, out, sc, cols, hv); else w2_pass<N, true, false>(acc, out, sc, cols, hv); }
    else       { if (last) w2_pass<N, false, true>(acc, out, sc, cols, hv); else w2_pass<N, false, false>(acc, out, sc, cols, hv); }
}
CX_INLINE void prefetch_step(TaskState& w, int lines) {
    for (; lines > 0 && w.pf_cur < w.pf_end; lines--, w.pf_cur += 64) _mm_prefetch((const char*)w.pf_cur, _MM_HINT_T0);
}
void w2_block(TaskState& w, float* out, const u8* base, const float* h, u32 mask, const float* sc) {
    const u8* cols[32];
    float hv[32];
    int n = 0;
    for (; mask; mask &= mask - 1, n++) { const int j = (int)_tzcnt_u32(mask); cols[n] = base + 384 * (size_t)j; hv[n] = h[j]; }
    for (int k = 0; k < n;) {
        const int rem = n - k, nc = rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        const bool first = k == 0, last = nc == rem;
        prefetch_step(w, 4 * nc);
        if (nc == 4) w2_pass_n<4>(first, last, w.acc, out, sc, cols + k, hv + k);
        else if (nc == 2) w2_pass_n<2>(first, last, w.acc, out, sc, cols + k, hv + k);
        else w2_pass_n<1>(first, last, w.acc, out, sc, cols + k, hv + k);
        k += nc;
    }
}

// ---- one canonical task (units 64u .. 64u+63 of one expert) for n_in inputs: the codes and scales are read once
void run_task(TaskState& w, const XDigits* const* xqs, int n_in, const u8* rec, int u, float* const* outs, bool touch) {
    for (int i = 0; i < n_in; i++) memset(outs[i], 0, sizeof(float) * NO);
    const u64 m = rd64(rec + MASK_OFF + 8 * u);
    const int n = (int)_mm_popcnt_u64(m);
    if (!n) return;
    Header hd;
    memcpy(&hd, rec, sizeof hd);
    const int p0 = rd16(rec + PREFIX_OFF + 2 * u);
    const u8* tc = rec + CODES_OFF + 384ull * p0;
    const u8* sp = rec + hd.scales_off + rd32(rec + SOFF_OFF + 4 * u);
    const u8* se = rec + hd.scales_off + rd32(rec + SOFF_OFF + 4 * (u + 1)) + TAIL_PAD;
    for (const u8* p = (const u8*)((uintptr_t)sp & ~(uintptr_t)63); p < se; p += 64) _mm_prefetch((const char*)p, _MM_HINT_T0);

    const int full = n >> 4, pairs = full >> 1;            // compact.h, LAYOUT: pairs, an unpaired full group, the short group
    for (int p = 0; p < pairs; p++) {
        sp += decode_scales(sp, NB1, w.s1[0]);
        sp += decode_scales(sp, NB1, w.s1[1]);
        w1_batch<4>(tc + 12288 * (size_t)p, 512, 64, w.s1, xqs, n_in, w.hg, 32 * p);
    }
    for (int gi = 2 * pairs; 16 * gi < n; gi++) {
        const int r = n - 16 * gi < 16 ? n - 16 * gi : 16;
        sp += decode_scales(sp, NB1, w.s1[0]);
        const u8* gp = tc + 6144 * (size_t)gi;
        if (r > 8) w1_batch<2>(gp, (size_t)16 * r, (size_t)4 * r, w.s1, xqs, n_in, w.hg, 16 * gi);
        else w1_batch<1>(gp, (size_t)16 * r, (size_t)4 * r, w.s1, xqs, n_in, w.hg, 16 * gi);
    }

    u64 hm[8], any = 0;
    for (int i = 0; i < n_in; i++) {
        hm[i] = 0;
        for (int k = 0; k < n; k += 8) {
            const __m256 h = ek::act_ps_avx2(_mm256_load_ps(w.hg[i] + k));
            _mm256_store_ps(w.hg[i] + k, h);
            hm[i] |= (u64)(u32)_mm256_movemask_ps(_mm256_cmp_ps(h, _mm256_setzero_ps(), _CMP_NEQ_UQ)) << k;
        }
        if (n < 64) hm[i] &= (1ull << n) - 1;
        any |= hm[i];
    }

    const int na = (int)_mm_popcnt_u32((u32)m), nb = n - na;
    const u8* c2 = rec + hd.w2_off + 384ull * p0;
    if (na) sp += decode_scales(sp, 48, w.s2[0]);
    if (nb) decode_scales(sp, 48, w.s2[1]);
    if (touch) {                                           // all lines of the active columns requested at once
        u32 a = 0;
        for (u64 t = any; t; t &= t - 1) {
            const u8* c = c2 + 384ull * _tzcnt_u64(t);
            for (int l = 0; l < 384; l += 64) a ^= rd32(c + l);
        }
        w.sink ^= a;
    }
    for (int i = 0; i < n_in; i++) {
        const u32 ma = (u32)(hm[i] & ((1ull << na) - 1)), mb = nb ? (u32)(hm[i] >> na) : 0u;
        w2_block(w, outs[i], c2, w.hg[i], ma, w.s2[0]);
        w2_block(w, outs[i], c2 + 384ull * na, w.hg[i] + na, mb, w.s2[1]);
    }
}

void alt_task_batch(const XDigits* const* xqs, int n_act, const u8* rec, int u, float* const* outs, void* scratch, const u8* pf,
                    const u8* pf_end, bool touch_w2) {
    TaskState& w = *(TaskState*)scratch;
    w.pf_cur = pf;
    w.pf_end = pf_end;
    run_task(w, xqs, n_act, rec, u, outs, touch_w2);
}
void alt_task(const XDigits& xq, const u8* rec, int u, float* out, void* scratch, const u8* pf, const u8* pf_end, bool touch_w2) {
    const XDigits* xqs[1] = {&xq};
    float* outs[1] = {out};
    alt_task_batch(xqs, 1, rec, u, outs, scratch, pf, pf_end, touch_w2);
}

const ek::AltKernel ALT_KERNEL = {alt_task, alt_w1_stream, alt_hint_next, sizeof(TaskState), alt_task_batch};

} // namespace
} // namespace nc::cx
