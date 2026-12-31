// vision_gpu.cpp — GPU-borrowed Pixtral ViT encoder (NVRTC gemm_tc + rmsnorm_batch + vision kernels, zero cuBLAS).
#include "vision/vision_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "kernels/gpu/cuda.h"
#include "kernels/gpu/gemm.h"
#include "kernels/gpu/linear.h"

namespace nc::vision {
namespace {

constexpr size_t align256(size_t b) { return (b + 255u) & ~size_t(255u); }

// RAII guard for Engine::borrow_vram_begin()/end() + transient arena allocation.
// Engine::borrow_vram_begin() enters loan mode even if it returns false (see engine.h),
// so borrow_vram_end() MUST always run in the destructor once borrow_vram_begin() is called.
struct BorrowVramGuard {
    Engine* eng = nullptr;
    gpu::dptr arena = 0;
    bool active = false;

    BorrowVramGuard(Engine& e, size_t bytes) : eng(&e) {
        active = true;
        if (eng->borrow_vram_begin(bytes)) {
            arena = gpu::try_alloc(bytes);
        }
    }
    bool ok() const { return arena != 0; }
    ~BorrowVramGuard() {
        if (arena) {
            gpu::sync();
            gpu::release(arena);
            arena = 0;
        }
        if (active && eng) {
            eng->borrow_vram_end();
            active = false;
        }
    }
    BorrowVramGuard(const BorrowVramGuard&) = delete;
    BorrowVramGuard& operator=(const BorrowVramGuard&) = delete;
};

struct PinnedHostGuard {
    void* ptr = nullptr;
    explicit PinnedHostGuard(size_t bytes) : ptr(bytes ? gpu::alloc_pinned(bytes) : nullptr) {}
    ~PinnedHostGuard() {
        if (ptr) {
            gpu::sync();
            gpu::free_pinned(ptr);
            ptr = nullptr;
        }
    }
    PinnedHostGuard(const PinnedHostGuard&) = delete;
    PinnedHostGuard& operator=(const PinnedHostGuard&) = delete;
};

const char* VISION_COMMON_SRC = R"KS(
extern "C" __global__ void k_vit_im2col(
        const float* __restrict__ img, int H, int W, int gw, int P, int K, int K_pad, float* __restrict__ out) {
    const int p = (int)blockIdx.x;
    const int py0 = (p / gw) * P;
    const int px0 = (p % gw) * P;
    const int pp = P * P;
    const size_t hw = (size_t)H * (size_t)W;
    float* dst = out + (size_t)p * (size_t)K_pad;
    for (int e = (int)threadIdx.x; e < K_pad; e += (int)blockDim.x) {
        if (e < K) {
            const int c = e / pp;
            const int rem = e - c * pp;
            const int dy = rem / P;
            const int dx = rem - dy * P;
            dst[e] = img[(size_t)c * hw + (size_t)(py0 + dy) * (size_t)W + (size_t)(px0 + dx)];
        } else {
            dst[e] = 0.0f;
        }
    }
}

extern "C" __global__ void k_vit_rope_2d(
        float* __restrict__ Q, float* __restrict__ K,
        int N, int D, int n_heads, int head_dim,
        const float* __restrict__ cos_tab, const float* __restrict__ sin_tab) {
    const int half = head_dim >> 1;
    const size_t total = (size_t)N * (size_t)n_heads * (size_t)half;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int j = (int)(idx % (size_t)half);
        const size_t ph = idx / (size_t)half;
        const int h = (int)(ph % (size_t)n_heads);
        const int p = (int)(ph / (size_t)n_heads);
        const float c = cos_tab[(size_t)p * (size_t)half + (size_t)j];
        const float s = sin_tab[(size_t)p * (size_t)half + (size_t)j];
        const size_t off = (size_t)p * (size_t)D + (size_t)h * (size_t)head_dim + (size_t)(2 * j);
        const float q0 = Q[off], q1 = Q[off + 1];
        Q[off]     = q0 * c - q1 * s;
        Q[off + 1] = q0 * s + q1 * c;
        const float k0 = K[off], k1 = K[off + 1];
        K[off]     = k0 * c - k1 * s;
        K[off + 1] = k0 * s + k1 * c;
    }
}

extern "C" __global__ void k_vit_swiglu(float* __restrict__ gate, const float* __restrict__ up, size_t cnt) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        const float v = gate[i];
        gate[i] = (v / (1.0f + expf(-v))) * up[i];
    }
}

extern "C" __global__ void k_vit_unfold_merge(
        const float* __restrict__ x, int gw, int mw, int D, int S, float* __restrict__ out) {
    const int mp = (int)blockIdx.x;
    const int my = mp / mw;
    const int mx = mp - my * mw;
    const int s2 = S * S;
    const int unfold_cols = D * s2;
    float* dst = out + (size_t)mp * (size_t)unfold_cols;
    for (int e = (int)threadIdx.x; e < unfold_cols; e += (int)blockDim.x) {
        const int c = e / s2;
        const int rem = e - c * s2;
        const int kh = rem / S;
        const int kw = rem - kh * S;
        const int iy = my * S + kh;
        const int ix = mx * S + kw;
        dst[e] = x[(size_t)(iy * gw + ix) * (size_t)D + (size_t)c];
    }
}

extern "C" __global__ void k_vit_gelu(float* __restrict__ x, size_t cnt, int gelu_tanh) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < cnt;
         i += (size_t)gridDim.x * blockDim.x) {
        const float v = x[i];
        if (gelu_tanh) {
            const float k = 0.7978845608028654f;
            x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
        } else {
            x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        }
    }
}
)KS";

// FlashAttention-style tiled online-softmax bidirectional self-attention (zero N*N VRAM buffer!).
// 8 warps (256 threads) per block, 1 warp per query row, KV tile BK in {32, 16}.
const char* VISION_ATTN_SRC = R"KS(
#define WARPS 8
#define R_ELEMS ((HD + 31) / 32)

extern "C" __global__ void __launch_bounds__(WARPS * 32) k_vit_attn(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ O, int N, int D, float scale) {
    __shared__ __align__(16) float sK[BK * HD];
    __shared__ __align__(16) float sV[BK * HD];
    __shared__ float sS[WARPS][BK];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = (int)blockIdx.y;
    const int qi = (int)blockIdx.x * WARPS + warp;
    const int h_off = h * HD;

    float qreg[R_ELEMS];
    float oreg[R_ELEMS];
#pragma unroll
    for (int r = 0; r < R_ELEMS; ++r) {
        const int d = lane + (r << 5);
        qreg[r] = (qi < N && d < HD) ? Q[(size_t)qi * (size_t)D + (size_t)(h_off + d)] : 0.0f;
        oreg[r] = 0.0f;
    }
    float m_i = -1e38f;
    float l_i = 0.0f;

    const int hd4 = HD >> 2;
    for (int kv0 = 0; kv0 < N; kv0 += BK) {
        const int tile_n = (kv0 + BK <= N) ? BK : (N - kv0);
        const int total4 = tile_n * hd4;
        for (int idx = tid; idx < total4; idx += WARPS * 32) {
            const int j = idx / hd4;
            const int d4 = idx - j * hd4;
            const size_t src_off = (size_t)(kv0 + j) * (size_t)D + (size_t)(h_off + (d4 << 2));
            ((float4*)sK)[idx] = *(const float4*)(K + src_off);
            ((float4*)sV)[idx] = *(const float4*)(V + src_off);
        }
        __syncthreads();

        if (qi < N) {
            for (int j = 0; j < tile_n; ++j) {
                const float* kj = sK + j * HD;
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < R_ELEMS; ++r) {
                    const int d = lane + (r << 5);
                    if (d < HD) dot = fmaf(qreg[r], kj[d], dot);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
                if (lane == 0) sS[warp][j] = dot * scale;
            }
            __syncwarp();

            const float sc = (lane < tile_n) ? sS[warp][lane] : -1e38f;
            float m_tile = sc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, o));
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (kv0 == 0) ? 0.0f : expf(m_i - m_new);
            const float p = (lane < tile_n) ? expf(sc - m_new) : 0.0f;
            float l_tile = p;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) l_tile += __shfl_xor_sync(0xFFFFFFFFu, l_tile, o);
            l_i = l_i * alpha + l_tile;
            m_i = m_new;
#pragma unroll
            for (int r = 0; r < R_ELEMS; ++r) oreg[r] *= alpha;
            if (lane < tile_n) sS[warp][lane] = p;
            __syncwarp();

            for (int j = 0; j < tile_n; ++j) {
                const float pj = sS[warp][j];
                const float* vj = sV + j * HD;
#pragma unroll
                for (int r = 0; r < R_ELEMS; ++r) {
                    const int d = lane + (r << 5);
                    if (d < HD) oreg[r] = fmaf(pj, vj[d], oreg[r]);
                }
            }
        }
        __syncthreads();
    }

    if (qi < N) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* orow = O + (size_t)qi * (size_t)D + (size_t)h_off;
#pragma unroll
        for (int r = 0; r < R_ELEMS; ++r) {
            const int d = lane + (r << 5);
            if (d < HD) orow[d] = oreg[r] * inv_l;
        }
    }
}
)KS";

struct VisionKernels {
    gpu::Fn im2col = nullptr;
    gpu::Fn rope_2d = nullptr;
    gpu::Fn swiglu = nullptr;
    gpu::Fn unfold_merge = nullptr;
    gpu::Fn gelu = nullptr;
};

const VisionKernels& common_kernels() {
    static std::mutex mu;
    static VisionKernels k;
    std::lock_guard<std::mutex> lk(mu);
    if (!k.im2col) {
        gpu::Module* m = gpu::compile("vision_common", VISION_COMMON_SRC);
        k.im2col = gpu::function(m, "k_vit_im2col");
        k.rope_2d = gpu::function(m, "k_vit_rope_2d");
        k.swiglu = gpu::function(m, "k_vit_swiglu");
        k.unfold_merge = gpu::function(m, "k_vit_unfold_merge");
        k.gelu = gpu::function(m, "k_vit_gelu");
    }
    return k;
}

gpu::Fn attn_kernel(int head_dim) {
    static std::mutex mu;
    static std::map<int, gpu::Fn> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(head_dim);
    if (it != cache.end()) return it->second;
    const int bk = (head_dim <= 128) ? 32 : 16;
    gpu::Module* m = gpu::compile(strf("vision_attn_hd%d", head_dim).c_str(), VISION_ATTN_SRC,
                                  {strf("HD=%d", head_dim), strf("BK=%d", bk)});
    gpu::Fn f = gpu::function(m, "k_vit_attn");
    cache[head_dim] = f;
    return f;
}

u32 grid1d(size_t cnt, u32 block = 256) {
    return (u32)std::max<size_t>(1, std::min<size_t>((cnt + block - 1) / block, 65535u * 4u));
}

void build_rope_2d_tables_host(int gh, int gw, int head_dim, f32 theta,
                               std::vector<f32>& cos_out, std::vector<f32>& sin_out) {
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

bool read_bf16_matrix_checked(const Checkpoint& ck, const std::string& name,
                              int expect_rows, int expect_cols, u16* dst, std::string* err) {
    const TensorInfo* t = ck.find(name);
    if (!t) {
        if (err) *err = "vision_gpu: missing tensor " + name;
        return false;
    }
    if (t->dtype != DType::BF16) {
        if (err) *err = "vision_gpu: tensor " + name + " is not BF16";
        return false;
    }
    const i64 expect = (i64)expect_rows * (i64)expect_cols;
    if (t->numel() != expect) {
        if (err) *err = strf("vision_gpu: %s has %lld elems, expected %d x %d",
                             name.c_str(), (long long)t->numel(), expect_rows, expect_cols);
        return false;
    }
    ck.read(*t, dst);
    return true;
}

} // namespace

bool compute_borrow_layout(const VisionConfig& cfg, int text_dim, const PreprocessedImage& img,
                           BorrowVisionLayout& out) {
    out = BorrowVisionLayout{};
    const int gh = img.grid_h, gw = img.grid_w;
    const int mh = img.merged_h, mw = img.merged_w;
    const int N = img.num_patches();
    const int M = img.num_merged_tokens();
    const int D = cfg.hidden_size;
    const int F = cfg.intermediate_size;
    const int TD = text_dim;
    const int P = cfg.patch_size;
    const int S = cfg.spatial_merge_size;
    const int S2 = S * S;
    if (N < 1 || M < 1 || img.height < P || img.width < P) return false;
    if (D <= 0 || F <= 0 || TD <= 0 || (D % 32) != 0 || (F % 32) != 0 || (TD % 32) != 0) return false;
    if (cfg.head_dim <= 0 || cfg.head_dim > 256 || (cfg.head_dim % 4) != 0) return false;
    if (cfg.num_heads <= 0 || cfg.num_heads * cfg.head_dim != D) return false;
    if (P <= 0 || S <= 0) return false;

    const int K_patch = 3 * P * P;
    const int K_patch_pad = (K_patch + 31) & ~31;

    out.H = img.height;
    out.W = img.width;
    out.gh = gh;
    out.gw = gw;
    out.N = N;
    out.mh = mh;
    out.mw = mw;
    out.M = M;
    out.D = D;
    out.F = F;
    out.TD = TD;
    out.P = P;
    out.S = S;
    out.S2 = S2;
    out.K_patch = K_patch;
    out.K_patch_pad = K_patch_pad;
    out.n_heads = cfg.num_heads;
    out.head_dim = cfg.head_dim;

    const size_t max_w_elems = std::max<size_t>({
        (size_t)D * (size_t)K_patch_pad,
        (size_t)D * (size_t)D,
        (size_t)F * (size_t)D,
        (size_t)D * (size_t)D * (size_t)S2,
        (size_t)TD * (size_t)D,
        (size_t)TD * (size_t)TD,
    });
    out.max_w_bytes = align256(max_w_elems * sizeof(u16));

    size_t off = 0;
    auto take = [&](size_t b) {
        const size_t o = off;
        off += align256(b);
        return o;
    };

    const size_t nd = (size_t)N * (size_t)D * sizeof(f32);
    const size_t nf = (size_t)N * (size_t)F * sizeof(f32);
    const size_t rope_bytes = (size_t)N * (size_t)(cfg.head_dim / 2) * sizeof(f32);

    out.o_w = take(out.max_w_bytes);
    out.o_norm = take((size_t)std::max(D, TD) * sizeof(f32));
    out.o_cos = take(rope_bytes);
    out.o_sin = take(rope_bytes);
    out.o_x = take(nd);
    out.o_xn = take(nd);

    // Scratch union (disjoint from persistent o_x, o_xn, o_w, o_norm, o_cos, o_sin)
    const size_t phase1 = align256((size_t)3 * (size_t)img.height * (size_t)img.width * sizeof(f32)) +
                          align256((size_t)N * (size_t)K_patch_pad * sizeof(f32));
    const size_t phase2a = 4u * align256(nd); // Q, K, V, O
    const size_t phase2b = 2u * align256(nf); // gate, up
    const size_t phase3 = align256((size_t)M * (size_t)D * (size_t)S2 * sizeof(f32)) +
                          align256((size_t)M * (size_t)D * sizeof(f32)) +
                          2u * align256((size_t)M * (size_t)TD * sizeof(f32));
    out.work_bytes = std::max<size_t>({phase1, phase2a, phase2b, phase3});
    out.o_work = take(out.work_bytes);
    out.total_bytes = off + 4096u;
    return true;
}

bool encode_gpu_borrowed(const Checkpoint& ck, const VisionConfig& cfg, const PreprocessedImage& img,
                         Engine& eng, EncodedImage& out, std::string* err,
                         const std::function<bool()>& cancel,
                         const std::function<void(int, int)>& on_layer) {
    if (!gpu::is_init()) {
        if (err) *err = "CUDA not initialized";
        return false;
    }
    BorrowVisionLayout lo;
    if (!compute_borrow_layout(cfg, ck.cfg.dim, img, lo)) {
        if (err) *err = "invalid vision dimensions for GPU-borrowed layout";
        return false;
    }
    if (img.chw.size() != (size_t)3 * (size_t)lo.H * (size_t)lo.W) {
        if (err) *err = "preprocessed image buffer size mismatch";
        return false;
    }
    if (cancel && cancel()) return false;

    Timer t_enc;
    BorrowVramGuard guard(eng, lo.total_bytes);
    if (!guard.ok()) {
        if (err) *err = strf("unable to borrow %.1f MiB transient VRAM (%.1f MiB free)",
                             (double)lo.total_bytes / 1048576.0, (double)gpu::mem_free() / 1048576.0);
        return false;
    }

    const VisionKernels& vk = common_kernels();
    gpu::Fn f_attn = attn_kernel(lo.head_dim);

    PinnedHostGuard h_pin(lo.max_w_bytes);
    u16* h_w = static_cast<u16*>(h_pin.ptr);
    std::vector<u16> h_w_fallback;
    if (!h_w) {
        h_w_fallback.resize(lo.max_w_bytes / sizeof(u16));
        h_w = h_w_fallback.data();
    }

    const gpu::dptr base = guard.arena;
    const gpu::dptr d_w = base + lo.o_w;
    const gpu::dptr d_norm = base + lo.o_norm;
    const gpu::dptr d_cos = base + lo.o_cos;
    const gpu::dptr d_sin = base + lo.o_sin;
    const gpu::dptr d_x = base + lo.o_x;
    const gpu::dptr d_xn = base + lo.o_xn;
    const gpu::dptr d_work = base + lo.o_work;

    const int N = lo.N, M = lo.M, D = lo.D, F = lo.F, TD = lo.TD;
    const size_t nd_aligned = align256((size_t)N * (size_t)D * sizeof(f32));
    const size_t nf_aligned = align256((size_t)N * (size_t)F * sizeof(f32));

    auto run_linear = [&](const std::string& name, int rows, int cols, gpu::dptr X, gpu::dptr Y,
                          int batch_rows, unsigned flags = 0) -> bool {
        if (!read_bf16_matrix_checked(ck, name, rows, cols, h_w, err)) return false;
        gpu::upload(d_w, h_w, (size_t)rows * (size_t)cols * sizeof(u16));
        gpu::Mat mbf{MatKind::BF16, rows, cols, d_w, 0, 1.0f};
        gpu::gemm_ex(mbf, X, cols, Y, rows, batch_rows, flags, 0.0f);
        return true;
    };

    auto run_norm = [&](const std::string& name, gpu::dptr X, gpu::dptr Y, int rows, int dim, f32 eps) -> bool {
        std::vector<f32> g = ck.read_f32(name);
        if ((int)g.size() != dim) {
            if (err) *err = strf("vision_gpu: %s has %zu elems, expected %d", name.c_str(), g.size(), dim);
            return false;
        }
        gpu::upload(d_norm, g.data(), (size_t)dim * sizeof(f32));
        gpu::rmsnorm_batch(X, d_norm, Y, rows, dim, eps);
        return true;
    };

    // ---- 1. Patch conv: im2col (padded to K_patch_pad % 32 == 0) + BF16 GEMM + ln_pre
    {
        const gpu::dptr d_img = d_work;
        const gpu::dptr d_patches = d_work + align256((size_t)3 * (size_t)lo.H * (size_t)lo.W * sizeof(f32));
        gpu::upload(d_img, img.chw.data(), img.chw.size() * sizeof(f32));
        int H = lo.H, W = lo.W, gw = lo.gw, P = lo.P, K = lo.K_patch, K_pad = lo.K_patch_pad;
        gpu::dptr p_img = d_img, p_out = d_patches;
        gpu::launch1(vk.im2col, (u32)N, 128u, p_img, H, W, gw, P, K, K_pad, p_out);

        // Read patch_conv.weight [D, K_patch] and zero-pad each row to K_patch_pad for gemm_ex (K % 32 == 0)
        std::vector<u16> raw_pc((size_t)D * (size_t)K);
        if (!read_bf16_matrix_checked(ck, "vision_encoder.patch_conv.weight", D, K, raw_pc.data(), err)) return false;
        if (K_pad == K) {
            std::memcpy(h_w, raw_pc.data(), raw_pc.size() * sizeof(u16));
        } else {
            for (int r = 0; r < D; ++r) {
                u16* dst_r = h_w + (size_t)r * (size_t)K_pad;
                std::memcpy(dst_r, raw_pc.data() + (size_t)r * (size_t)K, (size_t)K * sizeof(u16));
                std::memset(dst_r + K, 0, (size_t)(K_pad - K) * sizeof(u16));
            }
        }
        gpu::upload(d_w, h_w, (size_t)D * (size_t)K_pad * sizeof(u16));
        gpu::Mat mpc{MatKind::BF16, D, K_pad, d_w, 0, 1.0f};
        gpu::gemm_ex(mpc, d_patches, K_pad, d_x, D, N, 0, 0.0f);

        if (!run_norm("vision_encoder.ln_pre.weight", d_x, d_x, N, D, cfg.norm_eps)) return false;
    }

    // ---- 2. Upload 2D RoPE cos/sin tables (computed in double precision, identical to CPU VisionEncoder)
    {
        std::vector<f32> h_cos, h_sin;
        build_rope_2d_tables_host(lo.gh, lo.gw, lo.head_dim, cfg.rope_theta, h_cos, h_sin);
        gpu::upload(d_cos, h_cos.data(), h_cos.size() * sizeof(f32));
        gpu::upload(d_sin, h_sin.data(), h_sin.size() * sizeof(f32));
    }

    // Aliased scratch pointers for ViT attention & FFN
    const gpu::dptr d_Q = d_work;
    const gpu::dptr d_K = d_work + nd_aligned;
    const gpu::dptr d_V = d_work + 2u * nd_aligned;
    const gpu::dptr d_O = d_work + 3u * nd_aligned;
    const gpu::dptr d_gate = d_work;
    const gpu::dptr d_up = d_work + nf_aligned;

    const f32 attn_scale = 1.0f / std::sqrt((f32)lo.head_dim);
    const size_t rope_total = (size_t)N * (size_t)lo.n_heads * (size_t)(lo.head_dim / 2);
    const size_t nf_total = (size_t)N * (size_t)F;

    // ---- 3. ViT transformer layers (weights streamed one matrix at a time)
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cancel && cancel()) return false;
        const std::string pfx = strf("vision_encoder.transformer.layers.%d.", l);

        if (!run_norm(pfx + "attention_norm.weight", d_x, d_xn, N, D, cfg.norm_eps)) return false;
        if (!run_linear(pfx + "attention.wq.weight", D, D, d_xn, d_Q, N)) return false;
        if (!run_linear(pfx + "attention.wk.weight", D, D, d_xn, d_K, N)) return false;
        if (!run_linear(pfx + "attention.wv.weight", D, D, d_xn, d_V, N)) return false;

        // 2D RoPE on Q and K in place
        {
            gpu::dptr pQ = d_Q, pK = d_K, pCos = d_cos, pSin = d_sin;
            int n_arg = N, d_arg = D, nh = lo.n_heads, hd = lo.head_dim;
            gpu::launch1(vk.rope_2d, grid1d(rope_total), 256u, pQ, pK, n_arg, d_arg, nh, hd, pCos, pSin);
        }

        // FlashAttention-style tiled bidirectional attention
        {
            gpu::dptr pQ = d_Q, pK = d_K, pV = d_V, pO = d_O;
            int n_arg = N, d_arg = D;
            f32 sc = attn_scale;
            void* args[] = {&pQ, &pK, &pV, &pO, &n_arg, &d_arg, &sc};
            const u32 gx = (u32)((N + 7) / 8);
            const u32 gy = (u32)lo.n_heads;
            gpu::launch(f_attn, gx, gy, 1u, 256u, 1u, 1u, 0u, args);
        }

        // wo + residual into d_x
        if (!run_linear(pfx + "attention.wo.weight", D, D, d_O, d_x, N, gpu::GEMM_ACCUM)) return false;

        // SwiGLU FFN + residual into d_x
        if (!run_norm(pfx + "ffn_norm.weight", d_x, d_xn, N, D, cfg.norm_eps)) return false;
        if (!run_linear(pfx + "feed_forward.w1.weight", F, D, d_xn, d_gate, N)) return false;
        if (!run_linear(pfx + "feed_forward.w3.weight", F, D, d_xn, d_up, N)) return false;
        {
            gpu::dptr pg = d_gate, pu = d_up;
            size_t cnt = nf_total;
            gpu::launch1(vk.swiglu, grid1d(cnt), 256u, pg, pu, cnt);
        }
        if (!run_linear(pfx + "feed_forward.w2.weight", D, F, d_gate, d_x, N, gpu::GEMM_ACCUM)) return false;

        if (on_layer) on_layer(l + 1, cfg.num_layers);
    }

    if (cancel && cancel()) return false;

    // ---- 4. pre_mm_projector_norm
    if (cfg.pre_mm_projector_norm && ck.has("pre_mm_projector_norm.weight")) {
        const f32 pre_eps = ck.cfg.norm_eps > 0 ? ck.cfg.norm_eps : cfg.norm_eps;
        if (!run_norm("pre_mm_projector_norm.weight", d_x, d_x, N, D, pre_eps)) return false;
    }

    // ---- 5. PatchMerger (2x2 spatial unfold -> merging_layer)
    const int unfold_cols = D * lo.S2;
    const gpu::dptr d_unfolded = d_work;
    const gpu::dptr d_merged = d_unfolded + align256((size_t)M * (size_t)unfold_cols * sizeof(f32));
    const gpu::dptr d_proj = d_merged + align256((size_t)M * (size_t)D * sizeof(f32));
    const gpu::dptr d_out = d_proj + align256((size_t)M * (size_t)TD * sizeof(f32));

    {
        gpu::dptr px = d_x, po = d_unfolded;
        int gw = lo.gw, mw = lo.mw, d_arg = D, s_arg = lo.S;
        gpu::launch1(vk.unfold_merge, (u32)M, 256u, px, gw, mw, d_arg, s_arg, po);
    }
    if (!run_linear("patch_merger.merging_layer.weight", D, unfold_cols, d_unfolded, d_merged, M)) return false;

    // ---- 6. VisionLanguageAdapter (w_in -> GELU -> w_out)
    if (!run_linear("vision_language_adapter.w_in.weight", TD, D, d_merged, d_proj, M)) return false;
    {
        gpu::dptr pp = d_proj;
        size_t cnt = (size_t)M * (size_t)TD;
        int gt = cfg.gelu_tanh ? 1 : 0;
        gpu::launch1(vk.gelu, grid1d(cnt), 256u, pp, cnt, gt);
    }
    if (!run_linear("vision_language_adapter.w_out.weight", TD, TD, d_proj, d_out, M)) return false;

    out.merged_h = lo.mh;
    out.merged_w = lo.mw;
    out.dim = TD;
    out.embeds.resize((size_t)M * (size_t)TD);
    gpu::download(out.embeds.data(), d_out, out.embeds.size() * sizeof(f32));
    out.encode_ms = t_enc.ms();
    return true;
}

bool vision_gpu_selftest(std::string* err) {
    if (!gpu::is_init()) {
        if (err) *err = "CUDA not initialized";
        return false;
    }
    const VisionKernels& vk = common_kernels();

    // Dimensions exercising multi-tile online softmax (N = 48 > BK = 32), Nano head_dim = 128,
    // K_patch_pad = 608 (padded from 588), BF16 gemm_ex (including GEMM_ACCUM), and rmsnorm_batch.
    const int P = 14, gh = 6, gw = 8, H = gh * P, W = gw * P, N = gh * gw;
    const int S = 2, mh = gh / S, mw = gw / S, M = mh * mw;
    const int D = 256, n_heads = 2, hd = 128;
    const int K = 3 * P * P, K_pad = (K + 31) & ~31;

    // 1. Test im2col + padded BF16 gemm_ex + rmsnorm_batch parity
    std::vector<f32> h_img((size_t)3 * H * W);
    for (size_t i = 0; i < h_img.size(); ++i) h_img[i] = std::sin((f32)i * 0.013f) * 0.5f;
    std::vector<f32> ref_pt((size_t)N * K_pad, 0.0f);
    for (int p = 0; p < N; ++p) {
        const int py0 = (p / gw) * P, px0 = (p % gw) * P;
        int idx = 0;
        for (int c = 0; c < 3; ++c)
            for (int dy = 0; dy < P; ++dy)
                for (int dx = 0; dx < P; ++dx)
                    ref_pt[(size_t)p * K_pad + (size_t)idx++] = h_img[((size_t)c * H + py0 + dy) * W + px0 + dx];
    }
    gpu::dptr d_img = gpu::upload_new(h_img);
    gpu::dptr d_pt = gpu::alloc_n<f32>((size_t)N * K_pad);
    int aH = H, aW = W, agw = gw, aP = P, aK = K, aKpad = K_pad;
    gpu::launch1(vk.im2col, (u32)N, 128u, d_img, aH, aW, agw, aP, aK, aKpad, d_pt);
    auto got_pt = gpu::download_vec<f32>(d_pt, (size_t)N * K_pad);
    for (size_t i = 0; i < ref_pt.size(); ++i) {
        if (std::fabs(got_pt[i] - ref_pt[i]) > 1e-6f) {
            gpu::release(d_img); gpu::release(d_pt);
            if (err) *err = strf("im2col mismatch at %zu: got=%g ref=%g", i, got_pt[i], ref_pt[i]);
            return false;
        }
    }

    // Padded BF16 patch_conv GEMM + in-place rmsnorm_batch parity
    std::vector<u16> h_wpc((size_t)D * K_pad, 0);
    for (int r = 0; r < D; ++r) {
        for (int c = 0; c < K; ++c) {
            f32 v = std::cos((f32)(r * 7 + c * 3) * 0.011f) * 0.05f;
            u32 bits; std::memcpy(&bits, &v, 4);
            h_wpc[(size_t)r * K_pad + c] = (u16)(bits >> 16);
        }
    }
    std::vector<f32> h_ln(D, 1.0f);
    for (int d = 0; d < D; ++d) h_ln[d] = 0.8f + 0.4f * std::sin((f32)d * 0.1f);
    std::vector<f32> ref_x((size_t)N * D, 0.0f);
    for (int p = 0; p < N; ++p) {
        for (int r = 0; r < D; ++r) {
            f32 acc = 0.0f;
            for (int c = 0; c < K; ++c) {
                u32 bits = (u32)h_wpc[(size_t)r * K_pad + c] << 16;
                f32 wv; std::memcpy(&wv, &bits, 4);
                acc += wv * ref_pt[(size_t)p * K_pad + c];
            }
            ref_x[(size_t)p * D + r] = acc;
        }
        f32 ss = 0.0f;
        for (int d = 0; d < D; ++d) ss += ref_x[(size_t)p * D + d] * ref_x[(size_t)p * D + d];
        const f32 inv = 1.0f / std::sqrt(ss / (f32)D + 1e-5f);
        for (int d = 0; d < D; ++d) ref_x[(size_t)p * D + d] = ref_x[(size_t)p * D + d] * inv * h_ln[d];
    }
    gpu::dptr d_wpc = gpu::upload_new(h_wpc);
    gpu::dptr d_ln = gpu::upload_new(h_ln);
    gpu::dptr d_x = gpu::alloc_n<f32>((size_t)N * D);
    gpu::Mat mpc{MatKind::BF16, D, K_pad, d_wpc, 0, 1.0f};
    gpu::gemm_ex(mpc, d_pt, K_pad, d_x, D, N, 0, 0.0f);
    gpu::rmsnorm_batch(d_x, d_ln, d_x, N, D, 1e-5f);
    auto got_x = gpu::download_vec<f32>(d_x, (size_t)N * D);
    for (gpu::dptr p : {d_img, d_pt, d_wpc, d_ln, d_x}) gpu::release(p);
    f32 max_gemm_err = 0.0f;
    for (size_t i = 0; i < ref_x.size(); ++i) max_gemm_err = std::max(max_gemm_err, std::fabs(got_x[i] - ref_x[i]));
    if (max_gemm_err > 5e-2f) { // BF16 TC inputs vs FP32 reference: tolerance accounts for BF16 X quantization in gemm_tc
        if (err) *err = strf("patch_conv+rmsnorm max abs err = %g > 5e-2", max_gemm_err);
        return false;
    }

    // 2. Test 2D RoPE + FlashAttention-style bidirectional attention parity
    std::vector<f32> h_Q((size_t)N * D), h_K((size_t)N * D), h_V((size_t)N * D);
    for (size_t i = 0; i < h_Q.size(); ++i) {
        h_Q[i] = std::sin((f32)i * 0.031f);
        h_K[i] = std::cos((f32)i * 0.027f);
        h_V[i] = std::sin((f32)i * 0.019f + 0.4f);
    }
    std::vector<f32> h_cos, h_sin;
    build_rope_2d_tables_host(gh, gw, hd, 10000.0f, h_cos, h_sin);

    std::vector<f32> ref_Q = h_Q, ref_K = h_K;
    const int half = hd / 2;
    for (int p = 0; p < N; ++p) {
        for (int h = 0; h < n_heads; ++h) {
            for (int j = 0; j < half; ++j) {
                const f32 c = h_cos[(size_t)p * half + j], s = h_sin[(size_t)p * half + j];
                const size_t off = (size_t)p * D + (size_t)h * hd + (size_t)(2 * j);
                const f32 q0 = ref_Q[off], q1 = ref_Q[off + 1];
                ref_Q[off] = q0 * c - q1 * s; ref_Q[off + 1] = q0 * s + q1 * c;
                const f32 k0 = ref_K[off], k1 = ref_K[off + 1];
                ref_K[off] = k0 * c - k1 * s; ref_K[off + 1] = k0 * s + k1 * c;
            }
        }
    }
    const f32 scale = 1.0f / std::sqrt((f32)hd);
    std::vector<f32> ref_O((size_t)N * D, 0.0f);
    for (int h = 0; h < n_heads; ++h) {
        for (int qi = 0; qi < N; ++qi) {
            std::vector<f32> sc(N);
            f32 mx = -1e38f;
            for (int j = 0; j < N; ++j) {
                f32 dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += ref_Q[(size_t)qi * D + h * hd + d] * ref_K[(size_t)j * D + h * hd + d];
                sc[j] = dot * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            f32 sum = 0.0f;
            for (int j = 0; j < N; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
            for (int d = 0; d < hd; ++d) {
                f32 acc = 0.0f;
                for (int j = 0; j < N; ++j) acc += (sc[j] / sum) * h_V[(size_t)j * D + h * hd + d];
                ref_O[(size_t)qi * D + h * hd + d] = acc;
            }
        }
    }

    gpu::dptr d_Q = gpu::upload_new(h_Q), d_K = gpu::upload_new(h_K), d_V = gpu::upload_new(h_V);
    gpu::dptr d_O = gpu::alloc_n<f32>((size_t)N * D);
    gpu::dptr d_cos = gpu::upload_new(h_cos), d_sin = gpu::upload_new(h_sin);
    int aN = N, aD = D, anh = n_heads, ahd = hd;
    gpu::launch1(vk.rope_2d, grid1d((size_t)N * n_heads * half), 256u, d_Q, d_K, aN, aD, anh, ahd, d_cos, d_sin);
    gpu::Fn fa = attn_kernel(hd);
    f32 asc = scale;
    void* aargs[] = {&d_Q, &d_K, &d_V, &d_O, &aN, &aD, &asc};
    gpu::launch(fa, (u32)((N + 7) / 8), (u32)n_heads, 1u, 256u, 1u, 1u, 0u, aargs);
    auto got_O = gpu::download_vec<f32>(d_O, (size_t)N * D);
    for (gpu::dptr p : {d_Q, d_K, d_V, d_O, d_cos, d_sin}) gpu::release(p);

    f32 max_attn_err = 0.0f;
    for (size_t i = 0; i < ref_O.size(); ++i) {
        max_attn_err = std::max(max_attn_err, std::fabs(got_O[i] - ref_O[i]));
    }
    if (max_attn_err > 1e-4f) {
        if (err) *err = strf("rope+attn max abs err = %g > 1e-4", max_attn_err);
        return false;
    }

    // 3. Test SwiGLU + 2x2 Unfold + GELU(tanh) parity
    std::vector<f32> h_g((size_t)N * D), h_u((size_t)N * D), ref_sg((size_t)N * D);
    for (size_t i = 0; i < h_g.size(); ++i) {
        h_g[i] = std::sin((f32)i * 0.05f) * 2.0f;
        h_u[i] = std::cos((f32)i * 0.03f);
        ref_sg[i] = (h_g[i] / (1.0f + std::exp(-h_g[i]))) * h_u[i];
    }
    std::vector<f32> ref_unf((size_t)M * D * S * S);
    for (int mp = 0; mp < M; ++mp) {
        const int my = mp / mw, mx = mp - my * mw;
        for (int c = 0; c < D; ++c)
            for (int kh = 0; kh < S; ++kh)
                for (int kw = 0; kw < S; ++kw)
                    ref_unf[(size_t)mp * (D * S * S) + (size_t)((c * S + kh) * S + kw)] =
                        ref_sg[(size_t)((my * S + kh) * gw + (mx * S + kw)) * D + c];
    }
    for (f32& v : ref_unf) {
        const f32 k = 0.7978845608028654f;
        v = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
    }

    gpu::dptr d_g = gpu::upload_new(h_g), d_u = gpu::upload_new(h_u);
    gpu::dptr d_unf = gpu::alloc_n<f32>((size_t)M * D * S * S);
    size_t n_sg = h_g.size();
    gpu::launch1(vk.swiglu, grid1d(n_sg), 256u, d_g, d_u, n_sg);
    int amw = mw, aS = S;
    gpu::launch1(vk.unfold_merge, (u32)M, 256u, d_g, agw, amw, aD, aS, d_unf);
    size_t n_unf = ref_unf.size();
    int gt = 1;
    gpu::launch1(vk.gelu, grid1d(n_unf), 256u, d_unf, n_unf, gt);
    auto got_unf = gpu::download_vec<f32>(d_unf, n_unf);
    for (gpu::dptr p : {d_g, d_u, d_unf}) gpu::release(p);

    f32 max_tail_err = 0.0f;
    for (size_t i = 0; i < ref_unf.size(); ++i) {
        max_tail_err = std::max(max_tail_err, std::fabs(got_unf[i] - ref_unf[i]));
    }
    if (max_tail_err > 1e-5f) {
        if (err) *err = strf("swiglu+unfold+gelu max abs err = %g > 1e-5", max_tail_err);
        return false;
    }
    return true;
}

} // namespace nc::vision
