// Real-device kernel checks, using synthetic Nano-shaped inputs and scalar host references.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/cpu/canon.h"
#include "kernels/gpu/attn.h"
#include "kernels/gpu/expert.h"
#include "kernels/gpu/gemm.h"

using namespace nc;
using Floats = std::vector<float>;

static gpu::dptr output(size_t n) {
    const auto p = gpu::alloc_n<float>(n);
    gpu::fill8(p, 0xff, n * sizeof(float));  // unwritten outputs must fail, even for an expected zero
    return p;
}

static void check(const char* name, gpu::dptr y, const Floats& want, float tol = 0) {
    const auto got = gpu::download_vec<float>(y, want.size());
    float worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const float err = std::fabs(got[i] - want[i]);
        if (!std::isfinite(err) || err > tol * (1 + std::fabs(want[i])))
            die("%s[%zu]: device %.9g, reference %.9g (error %.9g)", name, i, got[i], want[i], err);
        worst = std::max(worst, err);
    }
    std::printf("[PASS] %s: %zu values, max error %.3g\n", name, want.size(), worst);
}

static float fp8_dot32(const u8* w, u8 scale, const float* x) {
    float mx = 0;
    for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(x[i]));
    const float inv = mx > 0 ? 1.0f / mx : 0;
    float p[4] = {};
    for (int i = 0; i < 32; ++i) {
        const float a = (_Float16)(x[i] * inv);
        // E4M3 times half plus the half accumulator is exact in double here. Round only
        // once to half, not via an fp32 FMA that can land on a half-way value.
        p[i & 3] = (_Float16)((double)e4m3_to_f32(w[i]) * a + p[i & 3]);
    }
    // hadd2 combines corresponding halves of the two packed accumulators.
    const float lo = (_Float16)(p[0] + p[2]), hi = (_Float16)(p[1] + p[3]);
    return (lo + hi) * (mx * e8m0_to_f32(scale));
}

static float mv_ref(const HostMat& h, int r, const float* row, const float* x, int batch) {
    // MV_SRC: each lane owns 32 columns, then lane zero contributes one sum per warp.
    float sum = 0;
    for (int base = 0; base < h.cols; base += 32 * 32) {
        float lanes[32] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int c = base + 32 * lane;
            if (c >= h.cols) break;
            if (h.kind == MatKind::FP8) {
                const int k = r * h.cols + c;
                lanes[lane] = fp8_dot32(h.w.data() + k, h.s[k / 32], x + c);
            } else {
                float p[4] = {};
                for (int i = 0; i < 32; ++i) {
                    const float a = batch >= 3 ? round_bf16(x[c + i]) : x[c + i];
                    p[i & 3] = std::fma(row[c + i], a, p[i & 3]);
                }
                lanes[lane] = (p[0] + p[1]) + (p[2] + p[3]);
            }
        }
        for (int offset = 16; offset; offset >>= 1)
            for (int i = 0; i < offset; ++i) lanes[i] += lanes[i + offset];
        sum += lanes[0];
    }
    return sum;
}

static void dense(MatKind kind) {
    // Indexer-width projection; both dimensions of the prefill output have partial tiles.
    constexpr int cols = 3072, rows = 132, B = 3, M = 67;
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> sample(-1, 1);
    const bool fp8 = kind == MatKind::FP8;
    HostMat h{kind, rows, cols};
    h.w.resize(rows * cols * (fp8 ? 1 : 2));
    if (fp8) {
        h.s.resize(rows * cols / 32);
        for (auto& s : h.s) s = 112 + rng() % 4;
        for (auto& w : h.w) {
            const unsigned code = rng() % 254;
            w = (u8)(code + (code >= 127));  // skip the two E4M3 NaN codes
        }
    } else {
        for (int i = 0; i < rows * cols; ++i) {
            const u16 w = f32_to_bf16(sample(rng) / 32);
            std::memcpy(h.w.data() + 2 * i, &w, sizeof(w));
        }
    }
    Floats x(M * cols), seq(M * rows), mv(B * rows), mv1(rows), row(cols);
    if (fp8) {
        // Exact half-grid ratios keep reciprocal rounding away from half-way cases.
        // Include all-zero blocks and non-power-of-two maxima to exercise rescaling.
        for (int b = 0; b < B * cols / 32; ++b) {
            const float mx = b % 17 == 0 ? 0.0f : (3 + b % 5) / 4.0f;
            x[b * 32] = (b & 1) ? -mx : mx;
            for (int i = 1; i < 32; ++i) x[b * 32 + i] = mx * ((int)(rng() % 2049) - 1024) / 1024;
        }
    }
    for (int i = fp8 ? B * cols : 0; i < M * cols; ++i) x[i] = sample(rng);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) row[c] = host_mat_get(h, r, c);
        for (int m = 0; m < M; ++m) {
            // GEMM specifies a sequential fp32 FMA chain. The mat-vec uses a different reduction tree.
            float sum = 0;
            for (int c = 0; c < cols; ++c) sum = std::fma(row[c], x[m * cols + c], sum);
            seq[m * rows + r] = sum;
            if (m < B) mv[m * rows + r] = mv_ref(h, r, row.data(), x.data() + m * cols, B);
        }
        // The same unrounded input takes the fp32 activation path for BF16 at B=1.
        mv1[r] = fp8 ? mv[r] : mv_ref(h, r, row.data(), x.data(), 1);
    }
    auto W = gpu::mat_upload(h);
    const auto X = gpu::upload_new(x), Y = output(seq.size());
    gpu::mv(W, X, Y, 1);
    check(fp8 ? "FP8 mv B=1" : "BF16 mv B=1", Y, mv1, 2e-6f);
    gpu::fill8(Y, 0xff, mv1.size() * sizeof(float));
    gpu::mv(W, X, Y, B);
    check(fp8 ? "FP8 mv B=3" : "BF16 mv B=3", Y, mv, 2e-6f);
    gpu::fill8(Y, 0xff, mv.size() * sizeof(float));
    gpu::gemm(W, X, Y, M);
    check(fp8 ? "FP8 prefill GEMM" : "BF16 prefill GEMM", Y, seq);
    gpu::release(Y);
    gpu::release(X);
    gpu::mat_release(W);
}

static void experts() {
    constexpr int L = 768, F = 4096, N = 2;
    constexpr float clamp = 16;
    std::mt19937 rng(73);
    std::uniform_real_distribution<float> sample(-0.95f, 0.95f);
    Floats x(L), want(N * L);
    // Default W1 rounds to int8 using max(|x|)/127. Fix each live block's maximum so its
    // step is exactly 1/128, representable without further rounding by the scalar evaluator.
    for (int b = 1; b < L / 32; ++b) {
        x[b * 32] = (b & 1 ? -127 : 127) / 128.0f;
        for (int i = 1; i < 32; ++i) x[b * 32 + i] = sample(rng);
    }
    const auto X = gpu::upload_new(x);
    const char* exact = std::getenv("NC_EXACT_W1");
    if (!exact || exact[0] != '1')
        for (float& v : x) v = std::nearbyint(v * 128) / 128;

    auto* slab = gpu::slab_create_dims(L, F, 8, N);
    const int slots[N] = {0, 1}, rows[N] = {1, 0};
    std::vector<u8> rec(gpu::expert_record_bytes(L, F));
    for (int e = 0; e < N; ++e) {
        u8* p = rec.data();
        for (int matrix = 0; matrix < 2; ++matrix) {
            for (int i = 0; i < L * F / 2; ++i) *p++ = (u8)rng();
            for (int i = 0; i < L * F / 32; ++i) *p++ = 118 + rng() % 5;
        }
        gpu::slab_upload(slab, slots[e], rec.data());
        canon::eval_canonical(rec.data(), L, F, clamp, x.data(), want.data() + rows[e] * L);
    }
    for (bool cols : {false, true}) {
        gpu::slab_set_cols(slab, cols);
        const auto Y = output(want.size());
        gpu::experts_run_y(slab, X, Y, N, slots, rows, clamp);
        check(cols ? "MXFP4 expert (W2 columns)" : "MXFP4 expert (W2 rows)", Y, want);
        gpu::release(Y);
    }
    gpu::slab_free(slab);
    gpu::release(X);
}

static void attention() {
    constexpr gpu::AttDims d{3072, 16, 256, 4, 128, 2048, 1e-5f};
    constexpr int prefix = 35, B = 4, n = prefix + B, hd = d.head_dim;
    const int stride = d.qkv_cols(), width = d.out_cols();
    std::mt19937 rng(97);
    Floats qkv(n * stride), ikw(n * d.ikw_cols()), want(B * width);
    // Multiples of 1/16 in [-1,1] survive block-scaled E4M3 exactly. Both cache formats
    // must therefore implement the same causal softmax, including the partially filled last block.
    for (float& v : qkv) v = ((int)(rng() % 33) - 16) / 16.0f;
    for (float& v : ikw) v = ((int)(rng() % 33) - 16) / 16.0f;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < d.heads; ++h) {
            const float* q = qkv.data() + (prefix + b) * stride + h * hd;
            double den = 0, sum[hd] = {};
            for (int j = 0; j <= prefix + b; ++j) {
                const float* k = qkv.data() + j * stride + width;
                const float* v = k + hd;
                double dot = 0;
                for (int i = 0; i < hd; ++i) dot += (double)q[i] * k[i];
                const double weight = std::exp(dot / std::sqrt((double)hd));
                den += weight;
                for (int i = 0; i < hd; ++i) sum[i] += weight * v[i];
            }
            for (int i = 0; i < hd; ++i) want[b * width + h * hd + i] = (float)(sum[i] / den);
        }
    }
    const auto Q = gpu::upload_new(qkv), I = gpu::upload_new(ikw);
    for (bool fp8 : {false, true}) {
        gpu::AttOpts opts;
        opts.fp8 = fp8;
        auto* a = gpu::attn_create(d, Floats(d.dim, 1), Floats(d.dim), Floats(d.idx_dim, 1), Floats(d.idx_dim), n, opts);
        const auto Y = output(want.size());
        gpu::attn_append_rows(a, Q, I, prefix, 0);
        gpu::attn_step(a, Q + prefix * stride * sizeof(float), I + prefix * d.ikw_cols() * sizeof(float), 0, Y, B, prefix);
        check(fp8 ? "causal MQA (FP8 KV)" : "causal MQA (FP32 KV)", Y, want, 2e-6f);
        gpu::release(Y);
        gpu::attn_destroy(a);
    }
    gpu::release(I);
    gpu::release(Q);
}

int main() {
    gpu::init();
    std::printf("device: %s\n", gpu::device_name());
    dense(MatKind::BF16);
    dense(MatKind::FP8);
    experts();
    attention();
    return 0;
}
