// bf16_gemm_avx2.cpp — Portable AVX2 + FMA BF16 GEMM fallback (compiled with -march=x86-64-v3).
#include "bf16_gemm_avx2.h"

#include <cstring>
#include <immintrin.h>

namespace nc::cpu::avx2 {

namespace {
inline __m256 load_bf16_f32(const u16* p) {
    __m128i h = _mm_loadu_si128((const __m128i*)p);
    __m256i i32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
    return _mm256_castsi256_ps(i32);
}
inline f32 hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    return _mm_cvtss_f32(_mm_add_ss(lo, sh));
}
inline f32 bf16_scalar(u16 h) {
    u32 u = (u32)h << 16;
    f32 f;
    std::memcpy(&f, &u, 4);
    return f;
}
} // namespace

void f32_to_bf16(const f32* src, u16* dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        u32 u;
        std::memcpy(&u, src + i, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = (u16)(u >> 16);
    }
}

void bf16_gemm_tile(const u16* X, const u16* W, f32* Y, int N, int K,
                    int m0, int m1, int n0, int n1, bool accum) {
    const int k8 = K & ~7;
    int m = m0;
    for (; m + 4 <= m1; m += 4) {
        const u16* x0 = X + (size_t)(m + 0) * K;
        const u16* x1 = X + (size_t)(m + 1) * K;
        const u16* x2 = X + (size_t)(m + 2) * K;
        const u16* x3 = X + (size_t)(m + 3) * K;
        int n = n0;
        for (; n + 2 <= n1; n += 2) {
            const u16* w0 = W + (size_t)(n + 0) * K;
            const u16* w1 = W + (size_t)(n + 1) * K;
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            for (int k = 0; k < k8; k += 8) {
                const __m256 a0 = load_bf16_f32(x0 + k);
                const __m256 a1 = load_bf16_f32(x1 + k);
                const __m256 a2 = load_bf16_f32(x2 + k);
                const __m256 a3 = load_bf16_f32(x3 + k);
                const __m256 b0 = load_bf16_f32(w0 + k);
                const __m256 b1 = load_bf16_f32(w1 + k);
                c00 = _mm256_fmadd_ps(a0, b0, c00); c01 = _mm256_fmadd_ps(a0, b1, c01);
                c10 = _mm256_fmadd_ps(a1, b0, c10); c11 = _mm256_fmadd_ps(a1, b1, c11);
                c20 = _mm256_fmadd_ps(a2, b0, c20); c21 = _mm256_fmadd_ps(a2, b1, c21);
                c30 = _mm256_fmadd_ps(a3, b0, c30); c31 = _mm256_fmadd_ps(a3, b1, c31);
            }
            f32 s[4][2] = {
                {hsum256(c00), hsum256(c01)}, {hsum256(c10), hsum256(c11)},
                {hsum256(c20), hsum256(c21)}, {hsum256(c30), hsum256(c31)}
            };
            const u16* xs[4] = {x0, x1, x2, x3};
            for (int k = k8; k < K; k++) {
                const f32 bv0 = bf16_scalar(w0[k]), bv1 = bf16_scalar(w1[k]);
                for (int i = 0; i < 4; i++) {
                    const f32 xv = bf16_scalar(xs[i][k]);
                    s[i][0] += xv * bv0; s[i][1] += xv * bv1;
                }
            }
            for (int i = 0; i < 4; i++) {
                f32* yr = Y + (size_t)(m + i) * N + n;
                if (accum) { yr[0] += s[i][0]; yr[1] += s[i][1]; }
                else { yr[0] = s[i][0]; yr[1] = s[i][1]; }
            }
        }
        for (; n < n1; n++) {
            const u16* wn = W + (size_t)n * K;
            const u16* xs[4] = {x0, x1, x2, x3};
            for (int i = 0; i < 4; i++) {
                __m256 c = _mm256_setzero_ps();
                for (int k = 0; k < k8; k += 8) c = _mm256_fmadd_ps(load_bf16_f32(xs[i] + k), load_bf16_f32(wn + k), c);
                f32 v = hsum256(c);
                for (int k = k8; k < K; k++) v += bf16_scalar(xs[i][k]) * bf16_scalar(wn[k]);
                f32& dst = Y[(size_t)(m + i) * N + n];
                dst = accum ? (dst + v) : v;
            }
        }
    }
    for (; m < m1; m++) {
        const u16* xm = X + (size_t)m * K;
        f32* yr = Y + (size_t)m * N;
        for (int n = n0; n < n1; n++) {
            const u16* wn = W + (size_t)n * K;
            __m256 c = _mm256_setzero_ps();
            for (int k = 0; k < k8; k += 8) c = _mm256_fmadd_ps(load_bf16_f32(xm + k), load_bf16_f32(wn + k), c);
            f32 v = hsum256(c);
            for (int k = k8; k < K; k++) v += bf16_scalar(xm[k]) * bf16_scalar(wn[k]);
            yr[n] = accum ? (yr[n] + v) : v;
        }
    }
}

f32 dot_f32(const f32* a, const f32* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    f32 s = hsum256(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

void axpy_f32(f32* acc, f32 alpha, f32 p, const f32* v, int n) {
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vp = _mm256_set1_ps(p);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 cur = _mm256_mul_ps(_mm256_loadu_ps(acc + i), va);
        cur = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v + i), cur);
        _mm256_storeu_ps(acc + i, cur);
    }
    for (; i < n; i++) acc[i] = acc[i] * alpha + p * v[i];
}

void add_scaled_f32(f32* acc, f32 p, const f32* v, int n) {
    const __m256 vp = _mm256_set1_ps(p);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vp, _mm256_loadu_ps(v + i), _mm256_loadu_ps(acc + i)));
    }
    for (; i < n; i++) acc[i] += p * v[i];
}

f32 softmax_inplace_f32(f32* scores, int n, f32 max_val) {
    f32 sum = 0.0f;
    for (int i = 0; i < n; i++) {
        const f32 d = scores[i] - max_val;
        const f32 e = (d > -18.0f) ? std::exp(d) : 0.0f;
        scores[i] = e;
        sum += e;
    }
    return sum;
}

} // namespace nc::cpu::avx2
