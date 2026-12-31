// vision.cpp — Native CPU Pixtral vision encoder (AVX-512 BF16 vdpbf16ps + AVX2 FMA fallback).
#include "vision.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

#include "common/cpudispatch.h"
#include "kernels/cpu/avx2/bf16_gemm_avx2.h"
#include "kernels/cpu/avx512/bf16_gemm_avx512.h"
#include "platform/cpu.h"

namespace nc::vision {

namespace {

// Lightweight persistent thread pool for a single encode() call (unpinned off engine core C11).
class CpuPool {
  public:
    explicit CpuPool(int nthreads) : nt_(std::max(1, nthreads)) {
        for (int t = 1; t < nt_; t++) {
            workers_.emplace_back([this]() {
                plat::unpin_current_thread();
                worker_loop();
            });
        }
    }
    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_++;
        }
        cv_.notify_all();
        for (auto& th : workers_) th.join();
    }

    int threads() const { return nt_; }

    // Runs fn(idx) for idx in [0, total) dynamically across all threads.
    void run(int total, const std::function<void(int)>& fn) {
        if (total <= 0) return;
        if (nt_ <= 1 || total == 1) {
            for (int i = 0; i < total; i++) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            total_ = total;
            next_.store(0, std::memory_order_relaxed);
            done_.store(0, std::memory_order_relaxed);
            in_flight_.store(nt_ - 1, std::memory_order_release);
            gen_++;
        }
        cv_.notify_all();
        run_local();
        // Wait for all tasks AND all workers to exit run_local() before fn goes out of scope.
        while (done_.load(std::memory_order_acquire) < total ||
               in_flight_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

  private:
    void run_local() {
        const std::function<void(int)>* f = fn_;
        const int tot = total_;
        for (;;) {
            const int idx = next_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tot) break;
            (*f)(idx);
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    void worker_loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            run_local();
            in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    int nt_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    const std::function<void(int)>* fn_ = nullptr;
    int total_ = 0;
    std::atomic<int> next_{0};
    std::atomic<int> done_{0};
    std::atomic<int> in_flight_{0};
};

void build_rope_2d_tables(int gh, int gw, int head_dim, f32 theta, std::vector<f32>& cos_out, std::vector<f32>& sin_out) {
    const int half = head_dim / 2;
    const int quarter = head_dim / 4;
    const int N = gh * gw;
    std::vector<double> inv_freq((size_t)half);
    for (int i = 0; i < half; i++) {
        inv_freq[(size_t)i] = 1.0 / std::pow((double)theta, (2.0 * (double)i) / (double)head_dim);
    }
    cos_out.resize((size_t)N * (size_t)half);
    sin_out.resize((size_t)N * (size_t)half);
    for (int y = 0; y < gh; y++) {
        for (int x = 0; x < gw; x++) {
            const size_t base = (size_t)(y * gw + x) * (size_t)half;
            for (int j = 0; j < quarter; j++) {
                const double ah = (double)y * inv_freq[(size_t)(2 * j)];
                cos_out[base + (size_t)j] = (f32)std::cos(ah);
                sin_out[base + (size_t)j] = (f32)std::sin(ah);
                const double aw = (double)x * inv_freq[(size_t)(2 * j + 1)];
                cos_out[base + (size_t)(quarter + j)] = (f32)std::cos(aw);
                sin_out[base + (size_t)(quarter + j)] = (f32)std::sin(aw);
            }
        }
    }
}

void read_bf16_matrix(const Checkpoint& ck, const std::string& name, int expect_rows, int expect_cols, std::vector<u16>& dst) {
    const TensorInfo& t = ck.get(name);
    if (t.dtype != DType::BF16) die("vision: \"%s\" has dtype %s, expected BF16", name.c_str(), dtype_name(t.dtype));
    const i64 expect = (i64)expect_rows * (i64)expect_cols;
    if (t.numel() != expect)
        die("vision: \"%s\" has %lld elements, expected %d x %d (%lld)", name.c_str(), (long long)t.numel(), expect_rows, expect_cols, (long long)expect);
    dst.resize((size_t)expect);
    ck.read(t, dst.data());
}

} // namespace

// ================================================================================================ VisionEncoder
bool VisionEncoder::available(const Checkpoint& ck) {
    return ck.has("vision_encoder.patch_conv.weight") &&
           ck.has("vision_encoder.ln_pre.weight") &&
           ck.has("vision_encoder.transformer.layers.0.attention.wq.weight") &&
           ck.has("patch_merger.merging_layer.weight") &&
           ck.has("vision_language_adapter.w_in.weight") &&
           ck.has("vision_language_adapter.w_out.weight");
}

VisionConfig VisionEncoder::effective_config(const Checkpoint& ck) {
    VisionConfig vc = ck.cfg.vision;
    if (ck.cfg.has_vision) return vc;
    if (const TensorInfo* pc = ck.find("vision_encoder.patch_conv.weight"); pc && pc->shape.size() == 4) {
        vc.hidden_size = (int)pc->shape[0];
        vc.num_channels = (int)pc->shape[1];
        vc.patch_size = (int)pc->shape[2];
    }
    if (const TensorInfo* w1 = ck.find("vision_encoder.transformer.layers.0.feed_forward.w1.weight"); w1 && w1->shape.size() == 2) {
        vc.intermediate_size = (int)w1->shape[0];
    }
    if (const TensorInfo* pm = ck.find("patch_merger.merging_layer.weight"); pm && pm->shape.size() == 2 && vc.hidden_size > 0) {
        const int ratio = (int)(pm->shape[1] / vc.hidden_size);
        const int s = (int)std::lround(std::sqrt((double)ratio));
        if (s * s == ratio && s > 0) vc.spatial_merge_size = s;
    }
    int layers = 0;
    while (ck.has(strf("vision_encoder.transformer.layers.%d.attention.wq.weight", layers))) layers++;
    if (layers > 0) vc.num_layers = layers;
    if (vc.hidden_size % 128 == 0) {
        vc.head_dim = 128;
        vc.num_heads = vc.hidden_size / 128;
    } else if (vc.num_heads > 0) {
        vc.head_dim = vc.hidden_size / vc.num_heads;
    }
    vc.pre_mm_projector_norm = ck.has("pre_mm_projector_norm.weight");
    return vc;
}

VisionEncoder::VisionEncoder(const Checkpoint& ck, int threads) : ck_(ck), cfg_(effective_config(ck)) {
    if (!available(ck_)) die("vision: checkpoint does not contain vision_encoder tensors");
    if (cfg_.hidden_size % 32 != 0 || cfg_.intermediate_size % 32 != 0 || ck_.cfg.dim % 32 != 0)
        die("vision: dimensions (%d, %d, %d) must be multiples of 32", cfg_.hidden_size, cfg_.intermediate_size, ck_.cfg.dim);
    if (cfg_.head_dim <= 0 || cfg_.head_dim > 256 || (cfg_.head_dim % 4) != 0)
        die("vision: unsupported head_dim = %d", cfg_.head_dim);
    const int hw_t = std::max(1, (int)std::thread::hardware_concurrency());
    threads_ = threads > 0 ? threads : std::max(1, hw_t / 2);
    use_avx512_bf16_ = cpu_use_avx512_bf16();
}

const char* VisionEncoder::kernel_name() const {
    return use_avx512_bf16_ ? "AVX-512 BF16" : "AVX2 FMA";
}

EncodedImage VisionEncoder::encode(const PreprocessedImage& img, const std::function<bool()>& cancel,
                                   const std::function<void(int, int)>& on_layer) {
    Timer t_enc;
    const int gh = img.grid_h, gw = img.grid_w;
    const int mh = img.merged_h, mw = img.merged_w;
    const int N = img.num_patches();
    const int M = img.num_merged_tokens();
    const int D = cfg_.hidden_size;
    const int F = cfg_.intermediate_size;
    const int TD = ck_.cfg.dim;
    const int P = cfg_.patch_size;
    const int S = cfg_.spatial_merge_size;
    const int S2 = S * S;
    const int n_heads = cfg_.num_heads;
    const int head_dim = cfg_.head_dim;

    if (N < 1 || M < 1 || img.chw.size() != (size_t)3 * (size_t)img.height * (size_t)img.width)
        die("vision: invalid PreprocessedImage (%dx%d, grid %dx%d)", img.width, img.height, gh, gw);

    CpuPool pool(threads_);
    const bool use512 = use_avx512_bf16_;

    auto to_bf16_parallel = [&](const f32* src, u16* dst, int rows, int cols) {
        const int blk = std::max(1, (rows + pool.threads() * 2 - 1) / (pool.threads() * 2));
        const int ntasks = (rows + blk - 1) / blk;
        pool.run(ntasks, [&](int t) {
            const int r0 = t * blk, r1 = std::min(rows, r0 + blk);
            const size_t off = (size_t)r0 * (size_t)cols;
            const size_t cnt = (size_t)(r1 - r0) * (size_t)cols;
            if (use512) nc::cpu::avx512::f32_to_bf16(src + off, dst + off, cnt);
            else nc::cpu::avx2::f32_to_bf16(src + off, dst + off, cnt);
        });
    };

    // Tiled parallel BF16 GEMM: Y[rows, out_cols] = (accum ? Y : 0) + X_bf16[rows, in_cols] @ W_bf16[out_cols, in_cols]^T
    auto gemm_bf16 = [&](const u16* X, const u16* W, f32* Y, int rows, int out_cols, int in_cols, bool accum) {
        // Choose tile sizes that fit cleanly in L1/L2 cache (~48x64 tiles -> ~256 KB per core)
        constexpr int TM = 48;
        constexpr int TN = 64;
        const int nm = (rows + TM - 1) / TM;
        const int nn = (out_cols + TN - 1) / TN;
        pool.run(nm * nn, [&](int tid) {
            const int bm = tid / nn;
            const int bn = tid - bm * nn;
            const int m0 = bm * TM, m1 = std::min(rows, m0 + TM);
            const int n0 = bn * TN, n1 = std::min(out_cols, n0 + TN);
            if (use512) nc::cpu::avx512::bf16_gemm_tile(X, W, Y, out_cols, in_cols, m0, m1, n0, n1, accum);
            else nc::cpu::avx2::bf16_gemm_tile(X, W, Y, out_cols, in_cols, m0, m1, n0, n1, accum);
        });
    };

    auto rmsnorm_parallel = [&](const f32* in, const f32* g, f32* out, int rows, int cols, f32 eps) {
        const int blk = std::max(1, (rows + pool.threads() * 2 - 1) / (pool.threads() * 2));
        const int ntasks = (rows + blk - 1) / blk;
        pool.run(ntasks, [&](int t) {
            const int r0 = t * blk, r1 = std::min(rows, r0 + blk);
            for (int r = r0; r < r1; r++) {
                const f32* xr = in + (size_t)r * cols;
                f32* yr = out + (size_t)r * cols;
                const f32 ss = use512 ? nc::cpu::avx512::dot_f32(xr, xr, cols)
                                      : nc::cpu::avx2::dot_f32(xr, xr, cols);
                const f32 inv = 1.0f / std::sqrt(ss / (f32)cols + eps);
                for (int c = 0; c < cols; c++) yr[c] = xr[c] * inv * g[c];
            }
        });
    };

    // Reusable buffers (all freed automatically at end of encode())
    std::vector<u16> h_w;
    std::vector<f32> x((size_t)N * D);
    std::vector<f32> xn((size_t)N * D);
    std::vector<u16> x_bf16((size_t)N * std::max({D, F, 3 * P * P}));

    // ---- 1. patch_conv: unfold patches [N, 3*P*P] -> BF16 GEMM with patch_conv.weight [D, 3*P*P]
    {
        const int K = 3 * P * P;
        const int H = img.height, W = img.width;
        const size_t hw = (size_t)H * W;
        std::vector<f32> patches((size_t)N * K);
        pool.run(N, [&](int p) {
            const int py0 = (p / gw) * P;
            const int px0 = (p % gw) * P;
            f32* dst = patches.data() + (size_t)p * K;
            int idx = 0;
            for (int c = 0; c < 3; c++) {
                const f32* plane = img.chw.data() + (size_t)c * hw;
                for (int dy = 0; dy < P; dy++) {
                    const f32* row = plane + (size_t)(py0 + dy) * W + px0;
                    std::memcpy(dst + idx, row, (size_t)P * sizeof(f32));
                    idx += P;
                }
            }
        });
        to_bf16_parallel(patches.data(), x_bf16.data(), N, K);
        read_bf16_matrix(ck_, "vision_encoder.patch_conv.weight", D, K, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), x.data(), N, D, K, false);
    }

    // ln_pre
    {
        std::vector<f32> g = ck_.read_f32("vision_encoder.ln_pre.weight");
        if ((int)g.size() != D) die("vision: ln_pre has %zu elements, expected %d", g.size(), D);
        rmsnorm_parallel(x.data(), g.data(), x.data(), N, D, cfg_.norm_eps);
    }

    // ---- 2. 2D RoPE cos/sin tables
    std::vector<f32> h_cos, h_sin;
    build_rope_2d_tables(gh, gw, head_dim, cfg_.rope_theta, h_cos, h_sin);

    // Working buffers for ViT layers (reused across all 30 layers)
    std::vector<f32> Q((size_t)N * D);
    std::vector<f32> Kbuf((size_t)N * D);
    std::vector<f32> V((size_t)N * D);
    std::vector<f32> O((size_t)N * D);
    std::vector<f32> Kh((size_t)n_heads * N * head_dim);
    std::vector<f32> Vh((size_t)n_heads * N * head_dim);
    std::vector<f32> gate((size_t)N * F);
    std::vector<f32> up((size_t)N * F);

    const f32 attn_scale = 1.0f / std::sqrt((f32)head_dim);
    const int half_hd = head_dim / 2;

    // ---- 3. ViT transformer layers (streamed one matrix at a time)
    for (int l = 0; l < cfg_.num_layers; l++) {
        if (cancel && cancel()) return EncodedImage();
        const std::string pfx = strf("vision_encoder.transformer.layers.%d.", l);

        // Attention norm + BF16 quantize xn ONCE for wq, wk, wv
        {
            std::vector<f32> g = ck_.read_f32(pfx + "attention_norm.weight");
            rmsnorm_parallel(x.data(), g.data(), xn.data(), N, D, cfg_.norm_eps);
        }
        to_bf16_parallel(xn.data(), x_bf16.data(), N, D);

        read_bf16_matrix(ck_, pfx + "attention.wq.weight", D, D, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), Q.data(), N, D, D, false);

        read_bf16_matrix(ck_, pfx + "attention.wk.weight", D, D, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), Kbuf.data(), N, D, D, false);

        read_bf16_matrix(ck_, pfx + "attention.wv.weight", D, D, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), V.data(), N, D, D, false);

        // In-place 2D RoPE on Q & K + pack K/V into contiguous head-major [h][N][head_dim] for L2-friendly attention!
        {
            const int blk = std::max(1, (N + pool.threads() * 2 - 1) / (pool.threads() * 2));
            const int ntasks = (N + blk - 1) / blk;
            pool.run(ntasks, [&](int t) {
                const int p0 = t * blk, p1 = std::min(N, p0 + blk);
                for (int p = p0; p < p1; p++) {
                    const f32* ctab = h_cos.data() + (size_t)p * half_hd;
                    const f32* stab = h_sin.data() + (size_t)p * half_hd;
                    for (int h = 0; h < n_heads; h++) {
                        f32* qp = Q.data() + (size_t)p * D + (size_t)h * head_dim;
                        f32* kp = Kbuf.data() + (size_t)p * D + (size_t)h * head_dim;
                        const f32* vp = V.data() + (size_t)p * D + (size_t)h * head_dim;
                        f32* kh_dst = Kh.data() + ((size_t)h * N + (size_t)p) * head_dim;
                        f32* vh_dst = Vh.data() + ((size_t)h * N + (size_t)p) * head_dim;
                        for (int j = 0; j < half_hd; j++) {
                            const f32 c = ctab[j], s = stab[j];
                            const f32 q0 = qp[2 * j], q1 = qp[2 * j + 1];
                            qp[2 * j]     = q0 * c - q1 * s;
                            qp[2 * j + 1] = q0 * s + q1 * c;
                            const f32 k0 = kp[2 * j], k1 = kp[2 * j + 1];
                            kh_dst[2 * j]     = k0 * c - k1 * s;
                            kh_dst[2 * j + 1] = k0 * s + k1 * c;
                        }
                        std::memcpy(vh_dst, vp, (size_t)head_dim * sizeof(f32));
                    }
                }
            });
        }

        // Fast L1-resident 2-pass bidirectional self-attention across (head, query_chunk):
        // Uses 16-wide AVX-512 vectorized exp + skips zero-weight V rows (exp(d < -18) = 0) -> ~10x faster than scalar online softmax!
        {
            constexpr int QBLK = 32;
            const int nqb = (N + QBLK - 1) / QBLK;
            pool.run(n_heads * nqb, [&](int tid) {
                const int h = tid / nqb;
                const int qb = tid - h * nqb;
                const int q0 = qb * QBLK, q1 = std::min(N, q0 + QBLK);
                const f32* kh = Kh.data() + (size_t)h * N * head_dim;
                const f32* vh = Vh.data() + (size_t)h * N * head_dim;
                thread_local std::vector<f32> scores;
                if ((int)scores.size() < N) scores.resize((size_t)N);
                f32 acc[256];
                for (int qi = q0; qi < q1; qi++) {
                    const f32* qrow = Q.data() + (size_t)qi * D + (size_t)h * head_dim;
                    f32 m_max = -1e38f;
                    if (use512) {
                        for (int j = 0; j < N; j++) {
                            const f32 sc = nc::cpu::avx512::dot_f32(qrow, kh + (size_t)j * head_dim, head_dim) * attn_scale;
                            scores[(size_t)j] = sc;
                            if (sc > m_max) m_max = sc;
                        }
                    } else {
                        for (int j = 0; j < N; j++) {
                            const f32 sc = nc::cpu::avx2::dot_f32(qrow, kh + (size_t)j * head_dim, head_dim) * attn_scale;
                            scores[(size_t)j] = sc;
                            if (sc > m_max) m_max = sc;
                        }
                    }
                    const f32 l_sum = use512 ? nc::cpu::avx512::softmax_inplace_f32(scores.data(), N, m_max)
                                             : nc::cpu::avx2::softmax_inplace_f32(scores.data(), N, m_max);
                    std::memset(acc, 0, (size_t)head_dim * sizeof(f32));
                    if (use512) {
                        for (int j = 0; j < N; j++) {
                            const f32 p = scores[(size_t)j];
                            if (p != 0.0f) nc::cpu::avx512::add_scaled_f32(acc, p, vh + (size_t)j * head_dim, head_dim);
                        }
                    } else {
                        for (int j = 0; j < N; j++) {
                            const f32 p = scores[(size_t)j];
                            if (p != 0.0f) nc::cpu::avx2::add_scaled_f32(acc, p, vh + (size_t)j * head_dim, head_dim);
                        }
                    }
                    const f32 inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
                    f32* orow = O.data() + (size_t)qi * D + (size_t)h * head_dim;
                    for (int d = 0; d < head_dim; d++) orow[d] = acc[d] * inv_l;
                }
            });
        }

        // wo + residual
        to_bf16_parallel(O.data(), x_bf16.data(), N, D);
        read_bf16_matrix(ck_, pfx + "attention.wo.weight", D, D, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), x.data(), N, D, D, true);

        // SwiGLU FFN block
        {
            std::vector<f32> g = ck_.read_f32(pfx + "ffn_norm.weight");
            rmsnorm_parallel(x.data(), g.data(), xn.data(), N, D, cfg_.norm_eps);
        }
        to_bf16_parallel(xn.data(), x_bf16.data(), N, D);

        read_bf16_matrix(ck_, pfx + "feed_forward.w1.weight", F, D, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), gate.data(), N, F, D, false);

        read_bf16_matrix(ck_, pfx + "feed_forward.w3.weight", F, D, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), up.data(), N, F, D, false);

        // Parallel SwiGLU + fused BF16 quantization for w2
        {
            const int blk = std::max(1, (N + pool.threads() * 2 - 1) / (pool.threads() * 2));
            const int ntasks = (N + blk - 1) / blk;
            pool.run(ntasks, [&](int t) {
                const int r0 = t * blk, r1 = std::min(N, r0 + blk);
                for (int r = r0; r < r1; r++) {
                    f32* gr = gate.data() + (size_t)r * F;
                    const f32* ur = up.data() + (size_t)r * F;
                    for (int c = 0; c < F; c++) {
                        const f32 v = gr[c];
                        gr[c] = (v / (1.0f + std::exp(-v))) * ur[c];
                    }
                    u16* dst = x_bf16.data() + (size_t)r * F;
                    if (use512) nc::cpu::avx512::f32_to_bf16(gr, dst, (size_t)F);
                    else nc::cpu::avx2::f32_to_bf16(gr, dst, (size_t)F);
                }
            });
        }

        read_bf16_matrix(ck_, pfx + "feed_forward.w2.weight", D, F, h_w);
        gemm_bf16(x_bf16.data(), h_w.data(), x.data(), N, D, F, true);
        if (on_layer) on_layer(l + 1, cfg_.num_layers);
    }

    if (cancel && cancel()) return EncodedImage();

    // Free layer scratch before projector allocations
    Q.clear(); Q.shrink_to_fit();
    Kbuf.clear(); Kbuf.shrink_to_fit();
    V.clear(); V.shrink_to_fit();
    O.clear(); O.shrink_to_fit();
    Kh.clear(); Kh.shrink_to_fit();
    Vh.clear(); Vh.shrink_to_fit();
    gate.clear(); gate.shrink_to_fit();
    up.clear(); up.shrink_to_fit();

    // ---- 4. pre_mm_projector_norm
    if (cfg_.pre_mm_projector_norm && ck_.has("pre_mm_projector_norm.weight")) {
        std::vector<f32> g = ck_.read_f32("pre_mm_projector_norm.weight");
        rmsnorm_parallel(x.data(), g.data(), x.data(), N, D, ck_.cfg.norm_eps > 0 ? ck_.cfg.norm_eps : cfg_.norm_eps);
    }

    // ---- 5. PatchMerger (2x2 spatial unfold -> merging_layer)
    const int unfold_cols = D * S2;
    std::vector<f32> unfolded((size_t)M * unfold_cols);
    pool.run(M, [&](int mp) {
        const int my = mp / mw;
        const int mx = mp - my * mw;
        f32* dst = unfolded.data() + (size_t)mp * unfold_cols;
        for (int c = 0; c < D; c++) {
            for (int kh = 0; kh < S; kh++) {
                for (int kw = 0; kw < S; kw++) {
                    const int iy = my * S + kh;
                    const int ix = mx * S + kw;
                    dst[(c * S + kh) * S + kw] = x[(size_t)(iy * gw + ix) * D + (size_t)c];
                }
            }
        }
    });

    std::vector<u16> proj_bf16((size_t)M * std::max({unfold_cols, D, TD}));
    to_bf16_parallel(unfolded.data(), proj_bf16.data(), M, unfold_cols);
    std::vector<f32> merged((size_t)M * D);
    read_bf16_matrix(ck_, "patch_merger.merging_layer.weight", D, unfold_cols, h_w);
    gemm_bf16(proj_bf16.data(), h_w.data(), merged.data(), M, D, unfold_cols, false);

    // ---- 6. VisionLanguageAdapter (w_in -> GELU -> w_out)
    to_bf16_parallel(merged.data(), proj_bf16.data(), M, D);
    std::vector<f32> proj((size_t)M * TD);
    read_bf16_matrix(ck_, "vision_language_adapter.w_in.weight", TD, D, h_w);
    gemm_bf16(proj_bf16.data(), h_w.data(), proj.data(), M, TD, D, false);

    {
        const bool ut = cfg_.gelu_tanh;
        const int blk = std::max(1, (M + pool.threads() * 2 - 1) / (pool.threads() * 2));
        const int ntasks = (M + blk - 1) / blk;
        pool.run(ntasks, [&](int t) {
            const int r0 = t * blk, r1 = std::min(M, r0 + blk);
            for (int r = r0; r < r1; r++) {
                f32* row = proj.data() + (size_t)r * TD;
                for (int c = 0; c < TD; c++) {
                    const f32 v = row[c];
                    if (ut) {
                        const f32 k = 0.7978845608028654f;
                        row[c] = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
                    } else {
                        row[c] = 0.5f * v * (1.0f + std::erf(v * 0.7071067811865475f));
                    }
                }
                u16* dst = proj_bf16.data() + (size_t)r * TD;
                if (use512) nc::cpu::avx512::f32_to_bf16(row, dst, (size_t)TD);
                else nc::cpu::avx2::f32_to_bf16(row, dst, (size_t)TD);
            }
        });
    }

    EncodedImage out;
    out.merged_h = mh;
    out.merged_w = mw;
    out.dim = TD;
    out.embeds.resize((size_t)M * TD);
    read_bf16_matrix(ck_, "vision_language_adapter.w_out.weight", TD, TD, h_w);
    gemm_bf16(proj_bf16.data(), h_w.data(), out.embeds.data(), M, TD, TD, false);
    out.encode_ms = t_enc.ms();
    return out;
}

bool VisionEncoder::encode_bytes(const u8* data, size_t len, EncodedImage& out, std::string* err,
                                 const std::function<bool()>& cancel,
                                 const std::function<void(int, int)>& on_layer) {
    Timer t_dec;
    RgbImage rgb;
    if (!decode_image_bytes(data, len, rgb, err)) return false;
    const double dec_ms = t_dec.ms();

    Timer t_pre;
    PreprocessedImage pre = preprocess_pixtral(rgb, cfg_);
    const double pre_ms = t_pre.ms();

    out = encode(pre, cancel, on_layer);
    out.decode_ms = dec_ms;
    out.preprocess_ms = pre_ms;
    return !out.embeds.empty();
}

} // namespace nc::vision
