#pragma once
namespace nc::gpu {
// ------------------------------------------------------------------------------------------------ Tensor Core BF16 GEMM (sm_80+)
// High-throughput mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 kernel for prefill dense GEMMs (K_FP8 & K_BF16).
// 128 threads (4 warps), tile BM (64 or 32) x BN (128) x BK (32), double-buffered BF16 shared memory (zero bank conflicts).
inline constexpr const char* GEMM_TC_SRC = R"KS(
typedef unsigned short u16;
__device__ __forceinline__ u32 tc_f32x2_bf16x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 800
    u32 h2;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(lo), "f"(hi));
    return h2;
#else
    u32 a = __float_as_uint(lo) + 0x7FFFu + ((__float_as_uint(lo) >> 16) & 1u);
    u32 b = __float_as_uint(hi) + 0x7FFFu + ((__float_as_uint(hi) >> 16) & 1u);
    return (a >> 16) | (b & 0xFFFF0000u);
#endif
}
#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ float2 tc_e4m3x2_f32x2(u32 pair16) {
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((u16)pair16));
    float f0, f1;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((u16)(h2 & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"((u16)(h2 >> 16)));
    return make_float2(f0, f1);
}
#endif
__device__ __forceinline__ float tc_epi(float v, float old, int flags, float c) {
    if (flags & 1) v += old;
    if (flags & 2) { const float t = c * tanhf(v / c); v = v > 0.f ? t * t : 0.f; }
    return v;
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void tc_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern "C" __global__ void __launch_bounds__((BM == 128) ? 256 : 128) gemm_tc(
        const float* __restrict__ X, long long ldx, const unsigned char* __restrict__ W, long long rbw,
        const unsigned char* __restrict__ S, const u32* __restrict__ XP, const u32* __restrict__ XE,
        float* __restrict__ Y, long long ldy,
        int M, int N, int K, int tiles_m, int tiles_n, int group_m, int flags, float clampv) {
    constexpr int BN = 128, BK = 32, STR = 40;
    constexpr int NT = (BM == 128) ? 256 : 128;
    constexpr int AQ = (BM * 8) / NT;
    constexpr int WM_T = (BM == 32) ? 1 : 2;
    constexpr int WN_T = 8;
    __shared__ __align__(16) u16 As[2][BM * STR];
    __shared__ __align__(16) u16 Bs[2][BN * STR];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int wm0 = (BM == 32) ? (warp >> 1) * 16 : (warp >> 1) * 32;
    const int wn0 = (warp & 1) * 64;

    const int bid = blockIdx.x, per_group = group_m * tiles_n;
    const int g = bid / per_group, first_m = g * group_m;
    const int gs = min(tiles_m - first_m, group_m);
    const int rem = bid - g * per_group;
    const int m0 = (first_m + rem % gs) * BM, n0 = (rem / gs) * BN;

    const float* ap[AQ];
#pragma unroll
    for (int i = 0; i < AQ; ++i) {
        const int q = tid + NT * i, m = q >> 3, kq = q & 7;
        ap[i] = (m0 + m < M) ? (X + (size_t)(m0 + m) * (size_t)ldx + 4 * kq) : nullptr;
    }
#if KIND == 0
    constexpr int BQ = 256 / NT;
    const unsigned char* bwr[BQ];
    const unsigned char* bsr[BQ];
    uint4 rw[BQ];
    u32 rs[BQ];
#pragma unroll
    for (int i = 0; i < BQ; ++i) {
        const int u = tid + NT * i, row = u >> 1, half = u & 1;
        if (n0 + row < N) {
            bwr[i] = W + (size_t)(n0 + row) * (size_t)rbw + 16 * half;
            bsr[i] = S + (size_t)(n0 + row) * (size_t)(K >> 5);
        } else {
            bwr[i] = nullptr;
            bsr[i] = nullptr;
        }
    }
#elif KIND == 3
    constexpr int BQ = 256 / NT;
    const unsigned char* bwr[BQ];
    uint4 rw[BQ];
    uint2 rd[BQ];
    u32 rs[BQ];
#pragma unroll
    for (int i = 0; i < BQ; ++i) {
        const int u = tid + NT * i, row = u >> 1;
        bwr[i] = (n0 + row < N) ? (W + (size_t)(n0 + row) * (size_t)rbw) : nullptr;
    }
#else
    constexpr int BQ = 512 / NT;
    const unsigned char* bwr[BQ];
    uint4 rw[BQ];
#pragma unroll
    for (int i = 0; i < BQ; ++i) {
        const int u = tid + NT * i, row = u >> 2, chk = u & 3;
        bwr[i] = (n0 + row < N) ? (W + (size_t)(n0 + row) * (size_t)rbw + 16 * chk) : nullptr;
    }
#endif
    float4 ra[AQ];

    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < AQ; ++i) ra[i] = ap[i] ? *(const float4*)(ap[i] + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
#if KIND == 0
#pragma unroll
        for (int i = 0; i < BQ; ++i) {
            if (bwr[i]) {
                rw[i] = *(const uint4*)(bwr[i] + k0);
                rs[i] = bsr[i][k0 >> 5];
            } else {
                rw[i] = make_uint4(0u, 0u, 0u, 0u);
                rs[i] = 127u;
            }
        }
#elif KIND == 3
#pragma unroll
        for (int i = 0; i < BQ; ++i) {
            const int half = (tid + NT * i) & 1;
            if (bwr[i]) {
                rw[i] = *(const uint4*)(bwr[i] + k0 + 16 * half);
                rd[i] = *(const uint2*)(bwr[i] + K + (k0 >> 1) + 8 * half);
                rs[i] = bwr[i][K + (K >> 1) + (k0 >> 5)];
            } else {
                rw[i] = make_uint4(0u, 0u, 0u, 0u);
                rd[i] = make_uint2(0u, 0u);
                rs[i] = 0u;
            }
        }
#else
#pragma unroll
        for (int i = 0; i < BQ; ++i) {
            rw[i] = bwr[i] ? *(const uint4*)(bwr[i] + 2 * (size_t)k0) : make_uint4(0u, 0u, 0u, 0u);
        }
#endif
    };

    auto sstore = [&](int buf) {
#pragma unroll
        for (int i = 0; i < AQ; ++i) {
            const int q = tid + NT * i, m = q >> 3, kq = q & 7;
            *(uint2*)&As[buf][m * STR + 4 * kq] = make_uint2(
                tc_f32x2_bf16x2(ra[i].x, ra[i].y),
                tc_f32x2_bf16x2(ra[i].z, ra[i].w));
        }
#if KIND == 0
#pragma unroll
        for (int i = 0; i < BQ; ++i) {
            const int u = tid + NT * i, row = u >> 1, half = u & 1;
            u32* bdst = (u32*)&Bs[buf][row * STR + 16 * half];
            const u32 s = rs[i];
            const bool fast_sc = (s >= 1u && s <= 254u);
            const float fa = fast_sc ? __uint_as_float(s << 23) : sc1(s);
            const float fb = fast_sc ? 1.0f : sc2(s);
            const u32 wv[4] = {rw[i].x, rw[i].y, rw[i].z, rw[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 w = wv[j];
#if __CUDA_ARCH__ >= 890
                float2 p0 = tc_e4m3x2_f32x2(w & 0xFFFFu);
                float2 p1 = tc_e4m3x2_f32x2(w >> 16);
                if (fast_sc) {
                    bdst[2 * j + 0] = tc_f32x2_bf16x2(p0.x * fa, p0.y * fa);
                    bdst[2 * j + 1] = tc_f32x2_bf16x2(p1.x * fa, p1.y * fa);
                } else {
                    bdst[2 * j + 0] = tc_f32x2_bf16x2((p0.x * fa) * fb, (p0.y * fa) * fb);
                    bdst[2 * j + 1] = tc_f32x2_bf16x2((p1.x * fa) * fb, (p1.y * fa) * fb);
                }
#else
                float f0 = (dec8(w & 0xFFu) * fa) * fb;
                float f1 = (dec8((w >> 8) & 0xFFu) * fa) * fb;
                float f2 = (dec8((w >> 16) & 0xFFu) * fa) * fb;
                float f3 = (dec8(w >> 24) * fa) * fb;
                bdst[2 * j + 0] = tc_f32x2_bf16x2(f0, f1);
                bdst[2 * j + 1] = tc_f32x2_bf16x2(f2, f3);
#endif
            }
        }
#elif KIND == 3
#pragma unroll
        for (int i = 0; i < BQ; ++i) {
            const int u = tid + NT * i, row = u >> 1, half = u & 1;
            u32* bdst = (u32*)&Bs[buf][row * STR + 16 * half];
            const u32 Eb = rs[i] << 7;
            const u32 wv[4] = {rw[i].x, rw[i].y, rw[i].z, rw[i].w};
            const u32 dv2[2] = {rd[i].x, rd[i].y};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 w = wv[j];
                const u32 dv = (dv2[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
                const u32 b0 = w & 0xFFu,         d0 = dv & 15u;
                const u32 b1 = (w >> 8) & 0xFFu,  d1 = (dv >> 4) & 15u;
                const u32 b2 = (w >> 16) & 0xFFu, d2 = (dv >> 8) & 15u;
                const u32 b3 = (w >> 24),         d3 = (dv >> 12) & 15u;
                const u32 h0 = (d0 == 15u) ? 0u : (((((b0 & 0x80u) << 8) | (b0 & 0x7Fu)) + Eb - (d0 << 7)) & 0xFFFFu);
                const u32 h1 = (d1 == 15u) ? 0u : (((((b1 & 0x80u) << 8) | (b1 & 0x7Fu)) + Eb - (d1 << 7)) & 0xFFFFu);
                const u32 h2 = (d2 == 15u) ? 0u : (((((b2 & 0x80u) << 8) | (b2 & 0x7Fu)) + Eb - (d2 << 7)) & 0xFFFFu);
                const u32 h3 = (d3 == 15u) ? 0u : (((((b3 & 0x80u) << 8) | (b3 & 0x7Fu)) + Eb - (d3 << 7)) & 0xFFFFu);
                bdst[2 * j + 0] = h0 | (h1 << 16);
                bdst[2 * j + 1] = h2 | (h3 << 16);
            }
        }
#else
#pragma unroll
        for (int i = 0; i < BQ; ++i) {
            const int u = tid + NT * i, row = u >> 2, chk = u & 3;
            *(uint4*)&Bs[buf][row * STR + 8 * chk] = rw[i];
        }
#endif
    };

    float acc[WM_T][WN_T][4];
#pragma unroll
    for (int mi = 0; mi < WM_T; ++mi)
#pragma unroll
        for (int ni = 0; ni < WN_T; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    gload(0);
    sstore(0);
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + BK < K) gload(k0 + BK);
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            u32 af[WM_T][4];
#pragma unroll
            for (int mi = 0; mi < WM_T; ++mi) {
                const int rm = wm0 + 16 * mi + gid;
                af[mi][0] = *(const u32*)&As[cur][rm * STR + ks + 2 * t4];
                af[mi][1] = *(const u32*)&As[cur][(rm + 8) * STR + ks + 2 * t4];
                af[mi][2] = *(const u32*)&As[cur][rm * STR + ks + 8 + 2 * t4];
                af[mi][3] = *(const u32*)&As[cur][(rm + 8) * STR + ks + 8 + 2 * t4];
            }
#pragma unroll
            for (int ni = 0; ni < WN_T; ++ni) {
                const int rn = wn0 + 8 * ni + gid;
                const u32 b0 = *(const u32*)&Bs[cur][rn * STR + ks + 2 * t4];
                const u32 b1 = *(const u32*)&Bs[cur][rn * STR + ks + 8 + 2 * t4];
#pragma unroll
                for (int mi = 0; mi < WM_T; ++mi) {
                    tc_mma_m16n8k16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                    af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
                }
            }
        }
        if (k0 + BK < K) {
            cur ^= 1;
            sstore(cur);
            __syncthreads();
        }
    }

#if KIND == 3
    // Add sparse packed-12 exceptions for the thread's output columns (usually 0 entries per row)
#pragma unroll
    for (int ni = 0; ni < WN_T; ++ni) {
        const int cn = n0 + wn0 + 8 * ni + 2 * t4;
#pragma unroll
        for (int co = 0; co < 2; ++co) {
            const int n = cn + co;
            if (n < N) {
                const u32 e1 = XP[n + 1];
                for (u32 e = XP[n]; e < e1; ++e) {
                    const u32 en = XE[e];
                    const float w = __uint_as_float(en << 16);
                    const size_t col = en >> 16;
#pragma unroll
                    for (int mi = 0; mi < WM_T; ++mi) {
                        const int m_lo = m0 + wm0 + 16 * mi + gid;
                        const int m_hi = m_lo + 8;
                        if (m_lo < M) acc[mi][ni][co] = fmaf(w, X[(size_t)m_lo * (size_t)ldx + col], acc[mi][ni][co]);
                        if (m_hi < M) acc[mi][ni][2 + co] = fmaf(w, X[(size_t)m_hi * (size_t)ldx + col], acc[mi][ni][2 + co]);
                    }
                }
            }
        }
    }
#endif

#pragma unroll
    for (int mi = 0; mi < WM_T; ++mi) {
        const int m_lo = m0 + wm0 + 16 * mi + gid;
        const int m_hi = m_lo + 8;
        float* y_lo = (m_lo < M) ? (Y + (size_t)m_lo * (size_t)ldy) : nullptr;
        float* y_hi = (m_hi < M) ? (Y + (size_t)m_hi * (size_t)ldy) : nullptr;
#pragma unroll
        for (int ni = 0; ni < WN_T; ++ni) {
            const int cn = n0 + wn0 + 8 * ni + 2 * t4;
            if (cn < N) {
                if (y_lo) {
                    y_lo[cn] = tc_epi(acc[mi][ni][0], (flags & 1) ? y_lo[cn] : 0.f, flags, clampv);
                    if (cn + 1 < N) y_lo[cn + 1] = tc_epi(acc[mi][ni][1], (flags & 1) ? y_lo[cn + 1] : 0.f, flags, clampv);
                }
                if (y_hi) {
                    y_hi[cn] = tc_epi(acc[mi][ni][2], (flags & 1) ? y_hi[cn] : 0.f, flags, clampv);
                    if (cn + 1 < N) y_hi[cn + 1] = tc_epi(acc[mi][ni][3], (flags & 1) ? y_hi[cn + 1] : 0.f, flags, clampv);
                }
            }
        }
    }
}
#endif
)KS";

}
