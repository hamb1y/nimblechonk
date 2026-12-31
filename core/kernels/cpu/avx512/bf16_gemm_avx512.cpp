// bf16_gemm_avx512.cpp — AVX-512 BF16 (vdpbf16ps) 6x4 micro-kernel for high-throughput CPU ViT inference.
// Compiled in its own translation unit with -march=x86-64-v4 -mavx512bf16.
#include "bf16_gemm_avx512.h"

#include <cstring>
#include <immintrin.h>

namespace nc::cpu::avx512 {

namespace {
inline __m512bh load_bh(const u16* p) {
    __m512bh v;
    std::memcpy(&v, p, 64);
    return v;
}
inline f32 bf16_scalar(u16 h) {
    u32 u = (u32)h << 16;
    f32 f;
    std::memcpy(&f, &u, 4);
    return f;
}
} // namespace

void f32_to_bf16(const f32* src, u16* dst, size_t n) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 lo = _mm512_loadu_ps(src + i);
        __m512 hi = _mm512_loadu_ps(src + i + 16);
        __m512bh out = _mm512_cvtne2ps_pbh(hi, lo);
        std::memcpy(dst + i, &out, 64);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        __m256bh out = _mm512_cvtneps_pbh(v);
        std::memcpy(dst + i, &out, 32);
    }
    for (; i < n; i++) {
        u32 u;
        std::memcpy(&u, src + i, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = (u16)(u >> 16);
    }
}

void bf16_gemm_tile(const u16* X, const u16* W, f32* Y, int N, int K,
                    int m0, int m1, int n0, int n1, bool accum) {
    const int k32 = K & ~31;
    // Process in 6x4 blocks (24 ZMM accumulators -> zero spills in 32-register AVX-512 RF)
    int m = m0;
    for (; m + 6 <= m1; m += 6) {
        const u16* x0 = X + (size_t)(m + 0) * K;
        const u16* x1 = X + (size_t)(m + 1) * K;
        const u16* x2 = X + (size_t)(m + 2) * K;
        const u16* x3 = X + (size_t)(m + 3) * K;
        const u16* x4 = X + (size_t)(m + 4) * K;
        const u16* x5 = X + (size_t)(m + 5) * K;

        int n = n0;
        for (; n + 4 <= n1; n += 4) {
            const u16* w0 = W + (size_t)(n + 0) * K;
            const u16* w1 = W + (size_t)(n + 1) * K;
            const u16* w2 = W + (size_t)(n + 2) * K;
            const u16* w3 = W + (size_t)(n + 3) * K;

            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps(), c42 = _mm512_setzero_ps(), c43 = _mm512_setzero_ps();
            __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps(), c52 = _mm512_setzero_ps(), c53 = _mm512_setzero_ps();

            for (int k = 0; k < k32; k += 32) {
                const __m512bh a0 = load_bh(x0 + k);
                const __m512bh a1 = load_bh(x1 + k);
                const __m512bh a2 = load_bh(x2 + k);
                const __m512bh a3 = load_bh(x3 + k);
                const __m512bh a4 = load_bh(x4 + k);
                const __m512bh a5 = load_bh(x5 + k);

                const __m512bh b0 = load_bh(w0 + k);
                c00 = _mm512_dpbf16_ps(c00, a0, b0);
                c10 = _mm512_dpbf16_ps(c10, a1, b0);
                c20 = _mm512_dpbf16_ps(c20, a2, b0);
                c30 = _mm512_dpbf16_ps(c30, a3, b0);
                c40 = _mm512_dpbf16_ps(c40, a4, b0);
                c50 = _mm512_dpbf16_ps(c50, a5, b0);

                const __m512bh b1 = load_bh(w1 + k);
                c01 = _mm512_dpbf16_ps(c01, a0, b1);
                c11 = _mm512_dpbf16_ps(c11, a1, b1);
                c21 = _mm512_dpbf16_ps(c21, a2, b1);
                c31 = _mm512_dpbf16_ps(c31, a3, b1);
                c41 = _mm512_dpbf16_ps(c41, a4, b1);
                c51 = _mm512_dpbf16_ps(c51, a5, b1);

                const __m512bh b2 = load_bh(w2 + k);
                c02 = _mm512_dpbf16_ps(c02, a0, b2);
                c12 = _mm512_dpbf16_ps(c12, a1, b2);
                c22 = _mm512_dpbf16_ps(c22, a2, b2);
                c32 = _mm512_dpbf16_ps(c32, a3, b2);
                c42 = _mm512_dpbf16_ps(c42, a4, b2);
                c52 = _mm512_dpbf16_ps(c52, a5, b2);

                const __m512bh b3 = load_bh(w3 + k);
                c03 = _mm512_dpbf16_ps(c03, a0, b3);
                c13 = _mm512_dpbf16_ps(c13, a1, b3);
                c23 = _mm512_dpbf16_ps(c23, a2, b3);
                c33 = _mm512_dpbf16_ps(c33, a3, b3);
                c43 = _mm512_dpbf16_ps(c43, a4, b3);
                c53 = _mm512_dpbf16_ps(c53, a5, b3);
            }

            f32 s[6][4] = {
                {_mm512_reduce_add_ps(c00), _mm512_reduce_add_ps(c01), _mm512_reduce_add_ps(c02), _mm512_reduce_add_ps(c03)},
                {_mm512_reduce_add_ps(c10), _mm512_reduce_add_ps(c11), _mm512_reduce_add_ps(c12), _mm512_reduce_add_ps(c13)},
                {_mm512_reduce_add_ps(c20), _mm512_reduce_add_ps(c21), _mm512_reduce_add_ps(c22), _mm512_reduce_add_ps(c23)},
                {_mm512_reduce_add_ps(c30), _mm512_reduce_add_ps(c31), _mm512_reduce_add_ps(c32), _mm512_reduce_add_ps(c33)},
                {_mm512_reduce_add_ps(c40), _mm512_reduce_add_ps(c41), _mm512_reduce_add_ps(c42), _mm512_reduce_add_ps(c43)},
                {_mm512_reduce_add_ps(c50), _mm512_reduce_add_ps(c51), _mm512_reduce_add_ps(c52), _mm512_reduce_add_ps(c53)},
            };
            if (k32 < K) {
                const u16* xs[6] = {x0, x1, x2, x3, x4, x5};
                const u16* ws[4] = {w0, w1, w2, w3};
                for (int k = k32; k < K; k++)
                    for (int i = 0; i < 6; i++) {
                        const f32 xv = bf16_scalar(xs[i][k]);
                        for (int j = 0; j < 4; j++) s[i][j] += xv * bf16_scalar(ws[j][k]);
                    }
            }
            for (int i = 0; i < 6; i++) {
                f32* yr = Y + (size_t)(m + i) * N + n;
                if (accum) {
                    yr[0] += s[i][0]; yr[1] += s[i][1]; yr[2] += s[i][2]; yr[3] += s[i][3];
                } else {
                    yr[0] = s[i][0]; yr[1] = s[i][1]; yr[2] = s[i][2]; yr[3] = s[i][3];
                }
            }
        }
        // Tail columns
        for (; n < n1; n++) {
            const u16* wn = W + (size_t)n * K;
            const u16* xs[6] = {x0, x1, x2, x3, x4, x5};
            __m512 c[6];
            for (int i = 0; i < 6; i++) c[i] = _mm512_setzero_ps();
            for (int k = 0; k < k32; k += 32) {
                const __m512bh b = load_bh(wn + k);
                for (int i = 0; i < 6; i++) c[i] = _mm512_dpbf16_ps(c[i], load_bh(xs[i] + k), b);
            }
            for (int i = 0; i < 6; i++) {
                f32 v = _mm512_reduce_add_ps(c[i]);
                for (int k = k32; k < K; k++) v += bf16_scalar(xs[i][k]) * bf16_scalar(wn[k]);
                f32& dst = Y[(size_t)(m + i) * N + n];
                dst = accum ? (dst + v) : v;
            }
        }
    }
    // Tail rows
    for (; m < m1; m++) {
        const u16* xm = X + (size_t)m * K;
        f32* yr = Y + (size_t)m * N;
        int n = n0;
        for (; n + 4 <= n1; n += 4) {
            const u16* w0 = W + (size_t)(n + 0) * K;
            const u16* w1 = W + (size_t)(n + 1) * K;
            const u16* w2 = W + (size_t)(n + 2) * K;
            const u16* w3 = W + (size_t)(n + 3) * K;
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
            for (int k = 0; k < k32; k += 32) {
                const __m512bh a = load_bh(xm + k);
                c0 = _mm512_dpbf16_ps(c0, a, load_bh(w0 + k));
                c1 = _mm512_dpbf16_ps(c1, a, load_bh(w1 + k));
                c2 = _mm512_dpbf16_ps(c2, a, load_bh(w2 + k));
                c3 = _mm512_dpbf16_ps(c3, a, load_bh(w3 + k));
            }
            f32 s[4] = {_mm512_reduce_add_ps(c0), _mm512_reduce_add_ps(c1), _mm512_reduce_add_ps(c2), _mm512_reduce_add_ps(c3)};
            for (int k = k32; k < K; k++) {
                const f32 xv = bf16_scalar(xm[k]);
                s[0] += xv * bf16_scalar(w0[k]); s[1] += xv * bf16_scalar(w1[k]);
                s[2] += xv * bf16_scalar(w2[k]); s[3] += xv * bf16_scalar(w3[k]);
            }
            if (accum) { yr[n] += s[0]; yr[n + 1] += s[1]; yr[n + 2] += s[2]; yr[n + 3] += s[3]; }
            else { yr[n] = s[0]; yr[n + 1] = s[1]; yr[n + 2] = s[2]; yr[n + 3] = s[3]; }
        }
        for (; n < n1; n++) {
            const u16* wn = W + (size_t)n * K;
            __m512 c = _mm512_setzero_ps();
            for (int k = 0; k < k32; k += 32) c = _mm512_dpbf16_ps(c, load_bh(xm + k), load_bh(wn + k));
            f32 v = _mm512_reduce_add_ps(c);
            for (int k = k32; k < K; k++) v += bf16_scalar(xm[k]) * bf16_scalar(wn[k]);
            yr[n] = accum ? (yr[n] + v) : v;
        }
    }
}

f32 dot_f32(const f32* a, const f32* b, int n) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16) acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    f32 s = _mm512_reduce_add_ps(acc0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

void axpy_f32(f32* acc, f32 alpha, f32 p, const f32* v, int n) {
    const __m512 va = _mm512_set1_ps(alpha);
    const __m512 vp = _mm512_set1_ps(p);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 cur = _mm512_mul_ps(_mm512_loadu_ps(acc + i), va);
        cur = _mm512_fmadd_ps(vp, _mm512_loadu_ps(v + i), cur);
        _mm512_storeu_ps(acc + i, cur);
    }
    for (; i < n; i++) acc[i] = acc[i] * alpha + p * v[i];
}

void add_scaled_f32(f32* acc, f32 p, const f32* v, int n) {
    const __m512 vp = _mm512_set1_ps(p);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vp, _mm512_loadu_ps(v + i), _mm512_loadu_ps(acc + i)));
        _mm512_storeu_ps(acc + i + 16, _mm512_fmadd_ps(vp, _mm512_loadu_ps(v + i + 16), _mm512_loadu_ps(acc + i + 16)));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(vp, _mm512_loadu_ps(v + i), _mm512_loadu_ps(acc + i)));
    }
    for (; i < n; i++) acc[i] += p * v[i];
}

// Fast 16-wide AVX-512 exp(x) for x <= 0 (degree-5 Cephes minimax polynomial, max rel err < 2e-7).
static inline __m512 exp_neg_avx512(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.0f);
    x = _mm512_max_ps(x, lo);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 z = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(z, ln2_hi, x);
    r = _mm512_fnmadd_ps(z, ln2_lo, r);
    // p(r) = 1 + r + c2*r^2 + c3*r^3 + c4*r^4 + c5*r^5
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i zi = _mm512_add_epi32(_mm512_cvtps_epi32(z), _mm512_set1_epi32(127));
    __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(zi, 23));
    return _mm512_mul_ps(p, pow2);
}

f32 softmax_inplace_f32(f32* scores, int n, f32 max_val) {
    const __m512 vmax = _mm512_set1_ps(max_val);
    const __m512 vcut = _mm512_set1_ps(-18.0f);
    const __m512 vzero = _mm512_setzero_ps();
    __m512 vsum = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(scores + i), vmax);
        __mmask16 keep = _mm512_cmp_ps_mask(d, vcut, _CMP_GT_OQ);
        __m512 e = keep ? _mm512_mask_blend_ps(keep, vzero, exp_neg_avx512(d)) : vzero;
        _mm512_storeu_ps(scores + i, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    f32 sum = _mm512_reduce_add_ps(vsum);
    for (; i < n; i++) {
        const f32 d = scores[i] - max_val;
        const f32 e = (d > -18.0f) ? std::exp(d) : 0.0f;
        scores[i] = e;
        sum += e;
    }
    return sum;
}

} // namespace nc::cpu::avx512
