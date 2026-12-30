// dflash2_gpu.cpp — see dflash2_gpu.h.
#include "dflash2_gpu.h"
#include "gemm.h"
#include "graph.h"
#include "load/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace nc::gpu {

const char* dflash_quant_name(DFlashQuant q) {
    switch (q) {
        case DFlashQuant::BF16: return "bf16";
        case DFlashQuant::FP8:  return "fp8";
        case DFlashQuant::Q4:   return "q4";
    }
    return "q4";
}

DFlashQuant dflash_quant_parse(const std::string& s) {
    if (s == "bf16" || s == "BF16") return DFlashQuant::BF16;
    if (s == "fp8"  || s == "FP8")  return DFlashQuant::FP8;
    if (s == "q4"   || s == "Q4")   return DFlashQuant::Q4;
    die("dflash2: unknown quant mode '%s' (expected q4, fp8, or bf16)", s.c_str());
}

// =================================================================================================
// Pure CPU helpers (no GPU initialization required)
// =================================================================================================

static int seek64(FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

bool SafeTensorsFile::open(const std::string& path, std::string* err) {
    tensors_.clear();
    path_ = path;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 1, 8, f) != 8 || hdr_len == 0 || hdr_len > (128u << 20)) {
        fclose(f);
        if (err) *err = "invalid safetensors header length in " + path;
        return false;
    }
    std::vector<char> hdr_buf((size_t)hdr_len);
    if (fread(hdr_buf.data(), 1, (size_t)hdr_len, f) != (size_t)hdr_len) {
        fclose(f);
        if (err) *err = "truncated safetensors header in " + path;
        return false;
    }
    fclose(f);
    data_base_ = 8 + hdr_len;

    Json j = Json::parse(hdr_buf.data(), hdr_buf.size());
    if (!j.is_object()) {
        if (err) *err = "safetensors header is not a JSON object";
        return false;
    }
    for (size_t i = 0; i < j.size(); i++) {
        const std::string& k = j.key(i);
        if (k == "__metadata__") continue;
        const Json& v = j.at(i);
        SafeTensorInfo info;
        info.dtype = v.at("dtype").as_string();
        const Json& sh = v.at("shape");
        for (size_t d = 0; d < sh.size(); d++) info.shape.push_back(sh.at(d).as_i64());
        const Json& off = v.at("data_offsets");
        info.off0 = (uint64_t)off.at(0).as_i64();
        info.off1 = (uint64_t)off.at(1).as_i64();
        if (info.off1 < info.off0) {
            if (err) *err = "invalid data_offsets for tensor " + k;
            return false;
        }
        tensors_.emplace(k, std::move(info));
    }
    return true;
}

const SafeTensorInfo* SafeTensorsFile::info(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

void SafeTensorsFile::read_raw(const std::string& name, void* dst) const {
    const SafeTensorInfo* ti = info(name);
    if (!ti) die("safetensors: missing tensor '%s' in %s", name.c_str(), path_.c_str());
    FILE* f = fopen(path_.c_str(), "rb");
    if (!f) die("safetensors: cannot reopen %s", path_.c_str());
    if (seek64(f, data_base_ + ti->off0) != 0) {
        fclose(f);
        die("safetensors: seek failed for '%s'", name.c_str());
    }
    const size_t n = ti->nbytes();
    u8* p = (u8*)dst;
    size_t got = 0;
    while (got < n) {
        const size_t chunk = std::min(n - got, (size_t)(64 << 20));
        const size_t r = fread(p + got, 1, chunk, f);
        if (r == 0) {
            fclose(f);
            die("safetensors: short read for '%s' (%zu / %zu)", name.c_str(), got, n);
        }
        got += r;
    }
    fclose(f);
}

void SafeTensorsFile::read_bf16(const std::string& name, std::vector<u16>& out) const {
    const SafeTensorInfo* ti = info(name);
    if (!ti) die("safetensors: missing tensor '%s'", name.c_str());
    if (ti->dtype != "BF16") die("safetensors: tensor '%s' is %s (expected BF16)", name.c_str(), ti->dtype.c_str());
    out.resize(ti->numel());
    if (ti->nbytes() != out.size() * 2) die("safetensors: byte size mismatch for '%s'", name.c_str());
    read_raw(name, out.data());
}

void SafeTensorsFile::read_f32(const std::string& name, std::vector<f32>& out) const {
    const SafeTensorInfo* ti = info(name);
    if (!ti) die("safetensors: missing tensor '%s'", name.c_str());
    if (ti->dtype == "F32") {
        out.resize(ti->numel());
        read_raw(name, out.data());
        return;
    }
    if (ti->dtype != "BF16") die("safetensors: tensor '%s' is %s (expected BF16 or F32)", name.c_str(), ti->dtype.c_str());
    std::vector<u16> tmp;
    read_bf16(name, tmp);
    out.resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); i++) out[i] = bf16_to_f32(tmp[i]);
}

DFlash2ModelCfg DFlash2ModelCfg::load(const std::string& path) {
    Json j = Json::parse_file(path);
    DFlash2ModelCfg c;
    c.vocab_size = (int)j.i64_or("vocab_size", c.vocab_size);
    c.hidden_size = (int)j.i64_or("hidden_size", c.hidden_size);
    c.intermediate_size = (int)j.i64_or("intermediate_size", c.intermediate_size);
    c.num_hidden_layers = (int)j.i64_or("num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads = (int)j.i64_or("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = (int)j.i64_or("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = (int)j.i64_or("head_dim", c.hidden_size / std::max(1, c.num_attention_heads));
    c.sliding_window = (int)j.i64_or("sliding_window", c.sliding_window);
    c.rms_norm_eps = (f32)j.double_or("rms_norm_eps", c.rms_norm_eps);
    c.rope_theta = (f32)j.double_or("rope_theta", c.rope_theta);

    c.layer_is_sliding.assign((size_t)c.num_hidden_layers, 0);
    if (const Json* lt = j.find("layer_types"); lt && lt->is_array()) {
        for (size_t i = 0; i < lt->size() && i < (size_t)c.num_hidden_layers; i++)
            c.layer_is_sliding[i] = (lt->at(i).as_string() == "sliding_attention") ? 1 : 0;
    }
    c.layer_no_rope.assign((size_t)c.num_hidden_layers, 0);
    if (const Json* nr = j.find("no_rope_layers"); nr && nr->is_array()) {
        for (size_t i = 0; i < nr->size(); i++) {
            int l = (int)nr->at(i).as_i64();
            if (l >= 0 && l < c.num_hidden_layers) c.layer_no_rope[(size_t)l] = 1;
        }
    }
    if (const Json* dc = j.find("dflash_config"); dc && dc->is_object()) {
        c.block_size = (int)dc->i64_or("block_size", c.block_size);
        c.conv_group_size = (int)dc->i64_or("conv_group_size", c.conv_group_size);
        c.conv_kernel_size = (int)dc->i64_or("conv_kernel_size", c.conv_kernel_size);
        c.mask_token_id = (int)dc->i64_or("mask_token_id", c.mask_token_id);
        c.selector_rank = (int)dc->i64_or("selector_rank", c.selector_rank);
        c.selector_top_k = (int)dc->i64_or("selector_top_k", c.selector_top_k);
        if (const Json* tl = dc->find("target_layer_ids"); tl && tl->is_array()) {
            c.target_layer_ids.clear();
            for (size_t i = 0; i < tl->size(); i++) c.target_layer_ids.push_back((int)tl->at(i).as_i64());
        }
    }
    return c;
}

// IEEE 754 binary16 conversion
u16 f32_to_f16(f32 x) {
    u32 f = f32_bits(x);
    u32 sign = (f >> 16) & 0x8000u;
    u32 exp = (f >> 23) & 0xFFu;
    u32 mant = f & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant) return (u16)(sign | 0x7E00u); // quiet NaN
        return (u16)(sign | 0x7C00u);           // Inf
    }
    int new_exp = (int)exp - 127 + 15;
    if (new_exp >= 31) return (u16)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return (u16)sign;
        mant |= 0x00800000u;
        int shift = 14 - new_exp;
        u32 round = 1u << (shift - 1);
        u32 rem = mant & ((1u << shift) - 1u);
        u32 m16 = mant >> shift;
        if (rem > round || (rem == round && (m16 & 1u))) m16++;
        return (u16)(sign | m16);
    }
    u32 round = mant & 0x1FFFu;
    u32 m16 = mant >> 13;
    if (round > 0x1000u || (round == 0x1000u && (m16 & 1u))) {
        m16++;
        if (m16 == 0x400u) {
            m16 = 0;
            new_exp++;
            if (new_exp >= 31) return (u16)(sign | 0x7C00u);
        }
    }
    return (u16)(sign | ((u32)new_exp << 10) | m16);
}

f32 f16_to_f32(u16 h) {
    u32 sign = ((u32)h & 0x8000u) << 16;
    u32 exp = ((u32)h >> 10) & 0x1Fu;
    u32 mant = (u32)h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        exp = 1;
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        mant &= 0x03FFu;
        u32 e32 = exp + (127 - 15);
        return bits_f32(sign | (e32 << 23) | (mant << 13));
    }
    if (exp == 31) return bits_f32(sign | 0x7F800000u | (mant << 13));
    u32 e32 = exp + (127 - 15);
    return bits_f32(sign | (e32 << 23) | (mant << 13));
}

void quantize_fp8_mx(const u16* bf16, int rows, int cols, HostMat& out) {
    if (cols % 32 != 0) die("quantize_fp8_mx: cols=%d not divisible by 32", cols);
    const int nb = cols / 32;
    out.kind = MatKind::FP8;
    out.rows = rows;
    out.cols = cols;
    out.w.resize((size_t)rows * (size_t)cols);
    out.s.resize((size_t)rows * (size_t)nb);
    for (int r = 0; r < rows; r++) {
        const u16* src = bf16 + (size_t)r * (size_t)cols;
        u8* dw = out.w.data() + (size_t)r * (size_t)cols;
        u8* ds = out.s.data() + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            f32 vals[32];
            f32 amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                f32 v = bf16_to_f32(src[b * 32 + j]);
                if (!std::isfinite(v)) v = 0.0f;
                vals[j] = v;
                f32 a = std::fabs(v);
                if (a > amax) amax = a;
            }
            int e8 = 127;
            if (amax > 0.0f) {
                int exp_i = (int)std::ceil(std::log2((double)amax / 448.0));
                e8 = std::clamp(exp_i + 127, 1, 254);
            }
            const f32 inv_s = std::ldexp(1.0f, 127 - e8);
            ds[b] = (u8)e8;
            for (int j = 0; j < 32; j++) {
                u8 c = f32_to_e4m3(vals[j] * inv_s);
                if ((c & 0x7Fu) == 0x7Fu) c = (c & 0x80u) | 0x7Eu; // guarantee zero NaN codes
                dw[b * 32 + j] = c;
            }
        }
    }
}

void dequantize_fp8_mx(const HostMat& m, std::vector<f32>& out) {
    const int nb = m.cols / 32;
    out.resize((size_t)m.rows * (size_t)m.cols);
    for (int r = 0; r < m.rows; r++) {
        for (int b = 0; b < nb; b++) {
            const f32 sc = e8m0_to_f32(m.s[(size_t)r * nb + b]);
            for (int j = 0; j < 32; j++) {
                out[(size_t)r * m.cols + b * 32 + j] = e4m3_to_f32(m.w[(size_t)r * m.cols + b * 32 + j]) * sc;
            }
        }
    }
}

void quantize_q4_b32(const u16* bf16, int rows, int cols, std::vector<u8>& q4_out, std::vector<u16>& scales_f16_out) {
    if (cols % 32 != 0) die("quantize_q4_b32: cols=%d not divisible by 32", cols);
    const int nb = cols / 32;
    q4_out.resize((size_t)rows * (size_t)(cols / 2));
    scales_f16_out.resize((size_t)rows * (size_t)nb);
    for (int r = 0; r < rows; r++) {
        const u16* src = bf16 + (size_t)r * (size_t)cols;
        u8* dq = q4_out.data() + (size_t)r * (size_t)(cols / 2);
        u16* ds = scales_f16_out.data() + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; b++) {
            f32 vals[32];
            f32 amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                f32 v = bf16_to_f32(src[b * 32 + j]);
                if (!std::isfinite(v)) v = 0.0f;
                vals[j] = v;
                f32 a = std::fabs(v);
                if (a > amax) amax = a;
            }
            const u16 sf16 = f32_to_f16(amax / 7.0f);
            const f32 sc = f16_to_f32(sf16);
            const f32 inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            ds[b] = sf16;
            for (int j = 0; j < 32; j += 2) {
                int q0 = (int)std::clamp((f32)std::nearbyint(vals[j] * inv_sc), -7.0f, 7.0f);
                int q1 = (int)std::clamp((f32)std::nearbyint(vals[j + 1] * inv_sc), -7.0f, 7.0f);
                dq[b * 16 + (j >> 1)] = (u8)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

void dequantize_q4_b32(const u8* q4, const u16* scales_f16, int rows, int cols, std::vector<f32>& out) {
    const int nb = cols / 32;
    out.resize((size_t)rows * (size_t)cols);
    for (int r = 0; r < rows; r++) {
        const u8* rq = q4 + (size_t)r * (size_t)(cols / 2);
        const u16* rs = scales_f16 + (size_t)r * (size_t)nb;
        f32* dst = out.data() + (size_t)r * (size_t)cols;
        for (int b = 0; b < nb; b++) {
            const f32 sc = f16_to_f32(rs[b]);
            for (int j = 0; j < 32; j += 2) {
                const u8 byte = rq[b * 16 + (j >> 1)];
                int q0 = (int)((int32_t)(byte & 0x0F) << 28) >> 28;
                int q1 = (int)((int32_t)(byte >> 4) << 28) >> 28;
                dst[b * 32 + j]     = (f32)q0 * sc;
                dst[b * 32 + j + 1] = (f32)q1 * sc;
            }
        }
    }
}

void grouped_dynamic_causal_conv_cpu(const f32* hidden, const f32* dyn, const f32* base,
                                     int seq_len, int hidden_size, int kernel_size,
                                     int group_size, int block_size, int branch, f32* out) {
    const int groups = hidden_size / group_size;
    for (int t = 0; t < seq_len; t++) {
        const int pos_in_block = t % block_size;
        const size_t d_base = ((size_t)t * 2 + (size_t)branch) * (size_t)kernel_size * (size_t)groups;
        const size_t b_base = (size_t)branch * (size_t)kernel_size * (size_t)hidden_size;
        f32* o = out + (size_t)t * (size_t)hidden_size;
        for (int c = 0; c < hidden_size; c++) {
            const int g = c / group_size;
            f32 acc = 0.0f;
            for (int off = 0; off < kernel_size; off++) {
                if (pos_in_block < off) continue;
                const f32 x = hidden[(size_t)(t - off) * (size_t)hidden_size + (size_t)c];
                const f32 w = base[b_base + (size_t)off * (size_t)hidden_size + (size_t)c]
                            + dyn[d_base + (size_t)off * (size_t)groups + (size_t)g];
                acc += w * x;
            }
            o[c] = acc;
        }
    }
}

void q4_gemm_cpu(const u8* q4, const u16* scales_f16, const f32* X, f32* Y, int M, int rows, int cols) {
    const int nb = cols / 32;
    for (int m = 0; m < M; m++) {
        const f32* xm = X + (size_t)m * (size_t)cols;
        f32* ym = Y + (size_t)m * (size_t)rows;
        for (int r = 0; r < rows; r++) {
            const u8* rq = q4 + (size_t)r * (size_t)(cols / 2);
            const u16* rs = scales_f16 + (size_t)r * (size_t)nb;
            f32 acc = 0.0f;
            for (int b = 0; b < nb; b++) {
                const f32 sc = f16_to_f32(rs[b]);
                const f32* xb = xm + (size_t)b * 32;
                f32 dot = 0.0f;
                for (int j = 0; j < 32; j += 2) {
                    const u8 byte = rq[b * 16 + (j >> 1)];
                    int q0 = (int)((int32_t)(byte & 0x0F) << 28) >> 28;
                    int q1 = (int)((int32_t)(byte >> 4) << 28) >> 28;
                    dot = std::fma((f32)q0, xb[j], dot);
                    dot = std::fma((f32)q1, xb[j + 1], dot);
                }
                acc = std::fma(dot, sc, acc);
            }
            ym[r] = acc;
        }
    }
}

double cosine_similarity(const f32* a, const f32* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double av = (double)a[i], bv = (double)b[i];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// =================================================================================================
// NVRTC CUDA kernels
// =================================================================================================
namespace {

const char* DFLASH2_KSRC = R"KS(
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float bf16_f32(u16 h) {
    return __uint_as_float(((u32)h) << 16);
}
__device__ __forceinline__ u16 f32_bf16(float x) {
    u32 u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u16)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}
__device__ __forceinline__ float f16_f32(u16 h) {
#ifdef NC_HIP
    return nc_half_float(h);
#else
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// ---- Tap copy: src[B, H] -> tap_buf[B, 5, H] at slot tap_idx
extern "C" __global__ void df_tap_copy(const float* __restrict__ src, float* __restrict__ dst,
                                       int B, int H, int tap_idx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || i >= H) return;
    dst[((size_t)b * 5 + (size_t)tap_idx) * (size_t)H + (size_t)i] = src[(size_t)b * (size_t)H + (size_t)i];
}

// ---- Tap read directly from post-block streams S[B, 3, H] -> tap_buf[B, 5, H]
extern "C" __global__ void df_tap_read_streams(const float* __restrict__ S, float* __restrict__ dst,
                                               int H, int tap_idx,
                                               float r0, float r1, float r2,
                                               const float* __restrict__ gain,
                                               float eps, int do_norm, int stream_idx,
                                               const u32* __restrict__ run_if) {
    if (run_if && *(const volatile u32*)run_if != 1u) return;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int T = blockDim.x;
    const float* Sb = S + (size_t)b * 3 * (size_t)H;
    float* out = dst + ((size_t)b * 5 + (size_t)tap_idx) * (size_t)H;
    if (stream_idx >= 0) {
        const float* src = Sb + (size_t)stream_idx * (size_t)H;
        for (int c = tid; c < H; c += T) out[c] = src[c];
        return;
    }
    if (!do_norm) {
        for (int c = tid; c < H; c += T) {
            out[c] = fmaf(r2, Sb[2 * (size_t)H + c], fmaf(r1, Sb[(size_t)H + c], r0 * Sb[c]));
        }
        return;
    }
    float ss = 0.0f;
    for (int c = tid; c < H; c += T) {
        float m = fmaf(r2, Sb[2 * (size_t)H + c], fmaf(r1, Sb[(size_t)H + c], r0 * Sb[c]));
        ss = fmaf(m, m, ss);
    }
    __shared__ float red[32];
    __shared__ float inv_rms;
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if ((tid >> 5) == 0) {
        int nw = T >> 5;
        float t = (tid < nw) ? red[tid] : 0.0f;
        t = warp_sum(t);
        if (tid == 0) inv_rms = rsqrtf(t / (float)H + eps);
    }
    __syncthreads();
    const float k = inv_rms;
    for (int c = tid; c < H; c += T) {
        float m = fmaf(r2, Sb[2 * (size_t)H + c], fmaf(r1, Sb[(size_t)H + c], r0 * Sb[c]));
        float g = gain ? gain[c] : 1.0f;
        out[c] = m * k * g;
    }
}

// ---- Zero-branch 4x signed-nibble -> 4x signed-int8 unpack (exact for [-7..7], zero inter-byte carry!)
__device__ __forceinline__ int df_s4x4(u32 nibs) {
    const u32 lo = nibs & 0x0F0F0F0Fu;
    return (int)(lo | ((lo & 0x08080808u) * 0x1Eu));
}
#ifndef NC_HIP
__device__ __forceinline__ u64 df_ef_pol() { u64 p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint4 df_ld4_ef(const void* q, u64 p) { uint4 v; asm("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q), "l"(p)); return v; }
#endif

// ---- Pre-quantize X[M, cols] -> Q8_0 blocks [M, cols/32, 9] u32 (xe[4], xo[4], xs_f32):
//   grid = (nb, M), block = 32 (1 warp per 32-element block, 100% coalesced, ~0.003 ms!)
extern "C" __global__ void df_quant_x_q8(const float* __restrict__ X, u32* __restrict__ Xq, int M, int cols) {
    const int b = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int nb = cols >> 5;
    if (m >= M || b >= nb) return;
    const float v = X[(size_t)m * (size_t)cols + (size_t)(b << 5) + lane];
    float mx = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float inv_s = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    const u32 q = (u32)((int)rintf(v * inv_s) & 255);
    // Pack even lanes (0,2,4,6 -> xe[0], etc.) and odd lanes (1,3,5,7 -> xo[0], etc.) across warp
    const u32 q0 = __shfl_sync(0xFFFFFFFFu, q, (lane & 3) * 8 + ((lane >> 2) & 1) + 0);
    const u32 q1 = __shfl_sync(0xFFFFFFFFu, q, (lane & 3) * 8 + ((lane >> 2) & 1) + 2);
    const u32 q2 = __shfl_sync(0xFFFFFFFFu, q, (lane & 3) * 8 + ((lane >> 2) & 1) + 4);
    const u32 q3 = __shfl_sync(0xFFFFFFFFu, q, (lane & 3) * 8 + ((lane >> 2) & 1) + 6);
    u32* dst = Xq + ((size_t)m * (size_t)nb + (size_t)b) * 9;
    if (lane < 8) {
        dst[lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    } else if (lane == 8) {
        dst[8] = __float_as_uint(mx * (1.0f / 127.0f));
    }
}

// ---- Blackwell Q4xQ8_0 __dp4a GEMM reading pre-quantized L1-resident Xq (ZERO shared mem, ZERO syncthreads!)
template <int TM>
__device__ __forceinline__ void df_q4_gemm_impl(const u8* __restrict__ W, const u16* __restrict__ S,
                                                const u32* __restrict__ Xq, float* __restrict__ Y,
                                                int M, int rows, int cols) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * TM;
    if (r >= rows || m0 >= M) return;

    const int nb = cols >> 5;
    const uint4* rw = (const uint4*)(W + (size_t)r * (size_t)(cols >> 1));
    const u16* rs = S + (size_t)r * (size_t)nb;
#ifndef NC_HIP
    const u64 pol = df_ef_pol();
#endif

    float acc[TM];
    #pragma unroll
    for (int t = 0; t < TM; t++) acc[t] = 0.0f;

    const int m_lim = min(TM, M - m0);
    for (int b = lane; b < nb; b += 32) {
#ifdef NC_HIP
        const uint4 pk = rw[b];
#else
        const uint4 pk = df_ld4_ef(rw + b, pol);
#endif
        const float sc = f16_f32(rs[b]);
        const int we0 = df_s4x4(pk.x), wo0 = df_s4x4(pk.x >> 4);
        const int we1 = df_s4x4(pk.y), wo1 = df_s4x4(pk.y >> 4);
        const int we2 = df_s4x4(pk.z), wo2 = df_s4x4(pk.z >> 4);
        const int we3 = df_s4x4(pk.w), wo3 = df_s4x4(pk.w >> 4);

        #pragma unroll
        for (int t = 0; t < TM; t++) {
            if (t < m_lim) {
                const u32* xp = Xq + ((size_t)(m0 + t) * (size_t)nb + (size_t)b) * 9;
                int D = 0;
                D = __dp4a(we0, (int)xp[0], D); D = __dp4a(wo0, (int)xp[4], D);
                D = __dp4a(we1, (int)xp[1], D); D = __dp4a(wo1, (int)xp[5], D);
                D = __dp4a(we2, (int)xp[2], D); D = __dp4a(wo2, (int)xp[6], D);
                D = __dp4a(we3, (int)xp[3], D); D = __dp4a(wo3, (int)xp[7], D);
                acc[t] = fmaf((float)D, sc * __uint_as_float(xp[8]), acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TM; t++) {
        float v = warp_sum(acc[t]);
        if (lane == 0 && t < m_lim) Y[(size_t)(m0 + t) * (size_t)rows + (size_t)r] = v;
    }
}

extern "C" __global__ void df_q4_gemm1(const u8* W, const u16* S, const u32* Xq, float* Y, int M, int rows, int cols) {
    df_q4_gemm_impl<1>(W, S, Xq, Y, M, rows, cols);
}
extern "C" __global__ void df_q4_gemm2(const u8* W, const u16* S, const u32* Xq, float* Y, int M, int rows, int cols) {
    df_q4_gemm_impl<2>(W, S, Xq, Y, M, rows, cols);
}
extern "C" __global__ void df_q4_gemm4(const u8* W, const u16* S, const u32* Xq, float* Y, int M, int rows, int cols) {
    df_q4_gemm_impl<4>(W, S, Xq, Y, M, rows, cols);
}
extern "C" __global__ void df_q4_gemm8(const u8* W, const u16* S, const u32* Xq, float* Y, int M, int rows, int cols) {
    df_q4_gemm_impl<8>(W, S, Xq, Y, M, rows, cols);
}

// ---- RMSNorm over rows [N, D]
extern "C" __global__ void df_rmsnorm(const float* __restrict__ x, const float* __restrict__ g,
                                      float* __restrict__ y, int N, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int T = blockDim.x;
    const float* xr = x + (size_t)row * (size_t)D;
    float* yr = y + (size_t)row * (size_t)D;
    float ss = 0.0f;
    for (int c = tid; c < D; c += T) {
        float v = xr[c];
        ss = fmaf(v, v, ss);
    }
    __shared__ float red[32];
    __shared__ float inv;
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if ((tid >> 5) == 0) {
        int nw = T >> 5;
        float t = (tid < nw) ? red[tid] : 0.0f;
        t = warp_sum(t);
        if (tid == 0) inv = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    const float k = inv;
    for (int c = tid; c < D; c += T) yr[c] = xr[c] * k * (g ? g[c] : 1.0f);
}

// ---- GroupedDynamicCausalConv (within-block zero-padded)
extern "C" __global__ void df_conv(const float* __restrict__ x, const float* __restrict__ dyn,
                                   const float* __restrict__ base, float* __restrict__ out,
                                   int seq_len, int H, int klen, int group_size, int branch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= seq_len || c >= H) return;
    const int groups = H / group_size;
    const int g = c / group_size;
    const size_t d_base = ((size_t)t * 2 + (size_t)branch) * (size_t)klen * (size_t)groups;
    const size_t b_base = (size_t)branch * (size_t)klen * (size_t)H;
    float acc = 0.0f;
    for (int off = 0; off < klen; off++) {
        if (t < off) break;
        float xv = x[(size_t)(t - off) * (size_t)H + (size_t)c];
        float w = base[b_base + (size_t)off * (size_t)H + (size_t)c]
                + dyn[d_base + (size_t)off * (size_t)groups + (size_t)g];
        acc = fmaf(w, xv, acc);
    }
    out[(size_t)t * (size_t)H + (size_t)c] = acc;
}

// ---- Neox-style RoPE in-place on [N, n_heads, hd]
extern "C" __global__ void df_rope_neox(float* __restrict__ x, const float* __restrict__ inv_freq,
                                        int N, int n_heads, int hd, int pos_base) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half = hd >> 1;
    const int total = N * n_heads * half;
    if (idx >= total) return;
    const int i = idx % half;
    const int q = idx / half;
    const int h = q % n_heads;
    const int t = q / n_heads;
    const float angle = (float)(pos_base + t) * inv_freq[i];
    float s, c;
    __sincosf(angle, &s, &c);
    float* p = x + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)hd;
    const float x0 = p[i];
    const float x1 = p[i + half];
    p[i]        = fmaf(-x1, s, x0 * c);
    p[i + half] = fmaf( x0, s, x1 * c);
}

// ---- Append K, V [n_ctx, n_kv, hd] (fp32) into BF16 ring/full cache [kv_cap, n_kv, hd]
extern "C" __global__ void df_kv_append(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                        u16* __restrict__ k_cache, u16* __restrict__ v_cache,
                                        int n_ctx, int n_kv, int hd, int cache_len, int kv_cap) {
    const int row_dim = n_kv * hd;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= n_ctx || d >= row_dim) return;
    const int dst_t = (cache_len + t) % kv_cap;
    const size_t src_i = (size_t)t * (size_t)row_dim + (size_t)d;
    const size_t dst_i = (size_t)dst_t * (size_t)row_dim + (size_t)d;
    k_cache[dst_i] = f32_bf16(k_in[src_i]);
    v_cache[dst_i] = f32_bf16(v_in[src_i]);
}

// ---- Non-causal GQA attention with online softmax
// 1 warp per (q_head, qt), lane owns d = lane, lane+32, lane+64, lane+96 (hd == 128).
extern "C" __global__ void df_gqa_attn(const float* __restrict__ q,
                                       const u16* __restrict__ k_cache, const u16* __restrict__ v_cache,
                                       const float* __restrict__ k_noise, const float* __restrict__ v_noise,
                                       float* __restrict__ out,
                                       int B_d, int n_q, int n_kv, int hd,
                                       int new_cache_len, int kv_cap, int start_pos,
                                       int sliding_window, float scale) {
    const int qh = blockIdx.x;
    const int qt = blockIdx.y;
    const int lane = threadIdx.x;
    if (qh >= n_q || qt >= B_d || lane >= 32) return;
    const int kv_group = n_q / n_kv;
    const int kvh = qh / kv_group;
    const int q_pos = start_pos + qt;
    const float* qp = q + ((size_t)qt * (size_t)n_q + (size_t)qh) * (size_t)hd;
    const float4 qv = ((const float4*)qp)[lane];
    float q0 = qv.x, q1 = qv.y, q2 = qv.z, q3 = qv.w;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    int kp_lo = (new_cache_len > kv_cap) ? (new_cache_len - kv_cap) : 0;
    if (sliding_window > 0) {
        int sw_lo = q_pos - sliding_window + 1;
        if (sw_lo > kp_lo) kp_lo = sw_lo;
    }
    int kp_hi = new_cache_len;
    if (sliding_window > 0) {
        int sw_hi = q_pos + sliding_window;
        if (sw_hi < kp_hi) kp_hi = sw_hi;
    }

    const size_t kv_stride = (size_t)n_kv * (size_t)hd;
    const size_t kvh_off = (size_t)kvh * (size_t)hd;

    // 1. Cached context keys (BF16, vectorized 64-bit uint2 loads = 4 coalesced BF16/lane = 128B/warp transaction!)
    for (int kp = kp_lo; kp < kp_hi; kp++) {
        const int slot = kp % kv_cap;
        const uint2 kw = ((const uint2*)(k_cache + (size_t)slot * kv_stride + kvh_off))[lane];
        float dot = q0 * __uint_as_float(kw.x << 16) + q1 * __uint_as_float(kw.x & 0xFFFF0000u)
                  + q2 * __uint_as_float(kw.y << 16) + q3 * __uint_as_float(kw.y & 0xFFFF0000u);
        dot = warp_sum(dot) * scale;
        float m_new = fmaxf(m_max, dot);
        float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
        float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        const uint2 vw = ((const uint2*)(v_cache + (size_t)slot * kv_stride + kvh_off))[lane];
        o0 = fmaf(p, __uint_as_float(vw.x << 16),          o0 * alpha);
        o1 = fmaf(p, __uint_as_float(vw.x & 0xFFFF0000u),  o1 * alpha);
        o2 = fmaf(p, __uint_as_float(vw.y << 16),          o2 * alpha);
        o3 = fmaf(p, __uint_as_float(vw.y & 0xFFFF0000u),  o3 * alpha);
    }

    // 2. Noise block keys (FP32, bidirectional within block, vectorized float4 loads!)
    for (int nt = 0; nt < B_d; nt++) {
        const int n_pos = start_pos + nt;
        if (sliding_window > 0 && abs(q_pos - n_pos) >= sliding_window) continue;
        const float4 kv = ((const float4*)(k_noise + (size_t)nt * kv_stride + kvh_off))[lane];
        float dot = q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w;
        dot = warp_sum(dot) * scale;
        float m_new = fmaxf(m_max, dot);
        float alpha = (l_sum > 0.0f) ? __expf(m_max - m_new) : 0.0f;
        float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        const float4 vv = ((const float4*)(v_noise + (size_t)nt * kv_stride + kvh_off))[lane];
        o0 = fmaf(p, vv.x, o0 * alpha);
        o1 = fmaf(p, vv.y, o1 * alpha);
        o2 = fmaf(p, vv.z, o2 * alpha);
        o3 = fmaf(p, vv.w, o3 * alpha);
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4* op = (float4*)(out + ((size_t)qt * (size_t)n_q + (size_t)qh) * (size_t)hd);
    op[lane] = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
}

extern "C" __global__ void df_conv_add(const float* __restrict__ x, const float* __restrict__ dyn,
                                       const float* __restrict__ base, float* __restrict__ resid,
                                       int seq_len, int H, int klen, int group_size, int branch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= seq_len || c >= H) return;
    const int groups = H / group_size;
    const int g = c / group_size;
    const size_t d_base = ((size_t)t * 2 + (size_t)branch) * (size_t)klen * (size_t)groups;
    const size_t b_base = (size_t)branch * (size_t)klen * (size_t)H;
    float acc = 0.0f;
    for (int off = 0; off < klen; off++) {
        if (t < off) break;
        float xv = x[(size_t)(t - off) * (size_t)H + (size_t)c];
        float w = base[b_base + (size_t)off * (size_t)H + (size_t)c]
                + dyn[d_base + (size_t)off * (size_t)groups + (size_t)g];
        acc = fmaf(w, xv, acc);
    }
    resid[(size_t)t * (size_t)H + (size_t)c] += acc;
}

// ---- SwiGLU + residual add
extern "C" __global__ void df_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                                     float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
}

extern "C" __global__ void df_add_inplace(float* __restrict__ a, const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] += b[i];
}

// ---- Two-stage exact top-K per row (descending val, lower id on ties, NaN never wins)
// Stage 1: grid = (n_blocks, n_pos), block = 256. Each block reduces up to 2048 elements (8/thread) -> top K.
#define DF_TOPK_NEG -3.402823466e+38f
__device__ __forceinline__ bool df_better(float va, int ia, float vb, int ib) {
    if (va > vb) return true;
    if (va == vb && ia < ib) return true;
    return false;
}

extern "C" __global__ void df_topk_s1(const float* __restrict__ logits, int vocab, int K,
                                      int* __restrict__ part_id, float* __restrict__ part_val,
                                      int n_blocks) {
    const int b = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const float* x = logits + (size_t)row * (size_t)vocab;
    const int start = b * 2048;

    float lv[8];
    int li[8];
    float best_v = DF_TOPK_NEG;
    int best_i = 0x7FFFFFFF;
    int best_j = -1;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int idx = start + j * 256 + tid;
        float v = (idx < vocab) ? x[idx] : DF_TOPK_NEG;
        if (v != v) v = DF_TOPK_NEG; // NaN never wins
        lv[j] = v;
        li[j] = (idx < vocab) ? idx : 0x7FFFFFFF;
        if (df_better(lv[j], li[j], best_v, best_i)) { best_v = lv[j]; best_i = li[j]; best_j = j; }
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float gv;
    __shared__ int gi;

    int* out_i = part_id + ((size_t)row * (size_t)n_blocks + (size_t)b) * (size_t)K;
    float* out_v = part_val + ((size_t)row * (size_t)n_blocks + (size_t)b) * (size_t)K;

    for (int r = 0; r < K; r++) {
        float wv = best_v;
        int wi = best_i;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, o);
            if (df_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = wv; si[tid >> 5] = wi; }
        __syncthreads();
        if (tid < 32) {
            float cv = (tid < 8) ? sv[tid] : DF_TOPK_NEG;
            int ci = (tid < 8) ? si[tid] : 0x7FFFFFFF;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, cv, o);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, ci, o);
                if (df_better(ov, oi, cv, ci)) { cv = ov; ci = oi; }
            }
            if (tid == 0) { gv = cv; gi = ci; out_v[r] = cv; out_i[r] = ci; }
        }
        __syncthreads();
        if (best_i == gi && best_j >= 0) {
            lv[best_j] = DF_TOPK_NEG;
            li[best_j] = 0x7FFFFFFF;
            best_v = DF_TOPK_NEG;
            best_i = 0x7FFFFFFF;
            best_j = -1;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (df_better(lv[j], li[j], best_v, best_i)) { best_v = lv[j]; best_i = li[j]; best_j = j; }
            }
        }
    }
}

// Stage 2: merge n_blocks * K candidates per row -> top K. Up to 128*64 = 8192 -> 32 elements/thread.
extern "C" __global__ void df_topk_s2(const int* __restrict__ part_id, const float* __restrict__ part_val,
                                      int n_cand, int K,
                                      int* __restrict__ out_id, float* __restrict__ out_val) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int* pi = part_id + (size_t)row * (size_t)n_cand;
    const float* pv = part_val + (size_t)row * (size_t)n_cand;

    float best_v = DF_TOPK_NEG;
    int best_i = 0x7FFFFFFF;
    for (int j = tid; j < n_cand; j += 256) {
        float v = pv[j];
        int id = pi[j];
        if (df_better(v, id, best_v, best_i)) { best_v = v; best_i = id; }
    }

    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int chosen[64];
    int* oi_row = out_id + (size_t)row * (size_t)K;
    float* ov_row = out_val + (size_t)row * (size_t)K;

    for (int r = 0; r < K; r++) {
        // Refresh best if it was already chosen on previous round
        if (r > 0 && best_i == chosen[r - 1]) {
            best_v = DF_TOPK_NEG;
            best_i = 0x7FFFFFFF;
            for (int j = tid; j < n_cand; j += 256) {
                int id = pi[j];
                bool skip = false;
                for (int p = 0; p < r; p++) if (id == chosen[p]) { skip = true; break; }
                if (skip) continue;
                float v = pv[j];
                if (df_better(v, id, best_v, best_i)) { best_v = v; best_i = id; }
            }
        }
        float wv = best_v;
        int wi = best_i;
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, o);
            if (df_better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = wv; si[tid >> 5] = wi; }
        __syncthreads();
        if (tid < 32) {
            float cv = (tid < 8) ? sv[tid] : DF_TOPK_NEG;
            int ci = (tid < 8) ? si[tid] : 0x7FFFFFFF;
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, cv, o);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, ci, o);
                if (df_better(ov, oi, cv, ci)) { cv = ov; ci = oi; }
            }
            if (tid == 0) { chosen[r] = ci; oi_row[r] = ci; ov_row[r] = cv; }
        }
        __syncthreads();
    }
}
)KS";

struct DFlashKernels {
    Module* mod = nullptr;
    Fn tap_copy = nullptr;
    Fn tap_read_streams = nullptr;
    Fn quant_x_q8 = nullptr;
    Fn q4_gemm1 = nullptr, q4_gemm2 = nullptr, q4_gemm4 = nullptr, q4_gemm8 = nullptr;
    Fn rmsnorm = nullptr;
    Fn conv = nullptr;
    Fn conv_add = nullptr;
    Fn rope_neox = nullptr;
    Fn kv_append = nullptr;
    Fn gqa_attn = nullptr;
    Fn swiglu = nullptr;
    Fn add_inplace = nullptr;
    Fn topk_s1 = nullptr, topk_s2 = nullptr;

    void init() {
        if (mod) return;
        mod = compile("dflash2_gpu", DFLASH2_KSRC, {});
        tap_copy         = function(mod, "df_tap_copy");
        tap_read_streams = function(mod, "df_tap_read_streams");
        quant_x_q8       = function(mod, "df_quant_x_q8");
        q4_gemm1         = function(mod, "df_q4_gemm1");
        q4_gemm2         = function(mod, "df_q4_gemm2");
        q4_gemm4         = function(mod, "df_q4_gemm4");
        q4_gemm8         = function(mod, "df_q4_gemm8");
        rmsnorm          = function(mod, "df_rmsnorm");
        conv             = function(mod, "df_conv");
        conv_add         = function(mod, "df_conv_add");
        rope_neox        = function(mod, "df_rope_neox");
        kv_append        = function(mod, "df_kv_append");
        gqa_attn         = function(mod, "df_gqa_attn");
        swiglu           = function(mod, "df_swiglu");
        add_inplace      = function(mod, "df_add_inplace");
        topk_s1          = function(mod, "df_topk_s1");
        topk_s2          = function(mod, "df_topk_s2");
    }
};

DFlashKernels& dflash_kernels() {
    static DFlashKernels k;
    k.init();
    return k;
}

} // namespace

// =================================================================================================
// Public GPU helpers
// =================================================================================================

void dflash_tap_copy(dptr src, dptr dst_buf, int B, int H, int tap_idx) {
    DFlashKernels& k = dflash_kernels();
    u32 gx = (u32)((H + 255) / 256);
    void* args[] = {&src, &dst_buf, &B, &H, &tap_idx};
    launch(k.tap_copy, gx, (u32)B, 1, 256, 1, 1, 0, args);
}

void dflash_tap_read_streams(dptr S, dptr tap_buf, int B, int H, int tap_idx,
                             const f32* r, dptr gain, f32 eps, bool do_norm,
                             int stream_idx, dptr run_if_d) {
    DFlashKernels& k = dflash_kernels();
    f32 r0 = r ? r[0] : 0.0f, r1 = r ? r[1] : 0.0f, r2 = r ? r[2] : 0.0f;
    int dn = do_norm ? 1 : 0;
    u32 bx = (H <= 256) ? 256u : (H <= 512) ? 512u : 1024u;
    void* args[] = {&S, &tap_buf, &H, &tap_idx, &r0, &r1, &r2, &gain, &eps, &dn, &stream_idx, &run_if_d};
    launch(k.tap_read_streams, (u32)B, 1, 1, bx, 1, 1, 0, args);
}

void dflash_topk_rows(dptr logits_d, int n_pos, int vocab, int topk,
                      std::vector<int>& out_ids, std::vector<f32>& out_vals) {
    if (n_pos <= 0) { out_ids.clear(); out_vals.clear(); return; }
    if (topk < 1 || topk > 64) die("dflash_topk_rows: topk=%d (must be 1..64)", topk);
    DFlashKernels& k = dflash_kernels();
    const int n_blocks = (vocab + 2047) / 2048;
    const int n_cand = n_blocks * topk;
    static dptr s_part_id = 0, s_part_val = 0, s_out_id = 0, s_out_val = 0;
    static size_t s_part_cap = 0, s_out_cap = 0;
    const size_t need_part = (size_t)n_pos * (size_t)n_cand;
    const size_t need_out = (size_t)n_pos * (size_t)topk;
    if (need_part > s_part_cap) {
        if (s_part_id) release(s_part_id);
        if (s_part_val) release(s_part_val);
        s_part_cap = need_part;
        s_part_id = alloc(s_part_cap * sizeof(int));
        s_part_val = alloc(s_part_cap * sizeof(f32));
    }
    if (need_out > s_out_cap) {
        if (s_out_id) release(s_out_id);
        if (s_out_val) release(s_out_val);
        s_out_cap = need_out;
        s_out_id = alloc(s_out_cap * sizeof(int));
        s_out_val = alloc(s_out_cap * sizeof(f32));
    }
    int nb_i = n_blocks, nc_i = n_cand;
    void* a1[] = {&logits_d, &vocab, &topk, &s_part_id, &s_part_val, &nb_i};
    launch(k.topk_s1, (u32)n_blocks, (u32)n_pos, 1, 256, 1, 1, 0, a1);
    void* a2[] = {&s_part_id, &s_part_val, &nc_i, &topk, &s_out_id, &s_out_val};
    launch(k.topk_s2, (u32)n_pos, 1, 1, 256, 1, 1, 0, a2);
    out_ids.resize(need_out);
    out_vals.resize(need_out);
    download(out_ids.data(), s_out_id, need_out * sizeof(int));
    download(out_vals.data(), s_out_val, need_out * sizeof(f32));
}

// =================================================================================================
// DFlash2Gpu implementation
// =================================================================================================

DFlash2Gpu::~DFlash2Gpu() { release(); }

void DFlash2Gpu::release_weight(Weight& w) {
    if (w.mat.w) mat_release(w.mat);
    if (w.q4) gpu::release(w.q4);
    if (w.q4_scales) gpu::release(w.q4_scales);
    w = Weight{};
}

void DFlash2Gpu::release() {
    release_weight(fc_);
    if (pinned_taps_) { free_pinned(pinned_taps_); pinned_taps_ = nullptr; }
    if (pinned_noise_) { free_pinned(pinned_noise_); pinned_noise_ = nullptr; }
    for (dptr p : {hidden_norm_, final_norm_, rope_inv_freq_,
                   scr_taps_, scr_th_, scr_h_, scr_hn_, scr_conv_, scr_dyn_,
                   scr_q_, scr_kn_, scr_vn_, scr_kc_, scr_vc_, scr_attn_, scr_o_,
                   scr_gate_, scr_up_, scr_down_, scr_xq_}) {
        if (p) gpu::release(p);
    }
    hidden_norm_ = final_norm_ = rope_inv_freq_ = 0;
    scr_taps_ = scr_th_ = scr_h_ = scr_hn_ = scr_conv_ = scr_dyn_ = 0;
    scr_q_ = scr_kn_ = scr_vn_ = scr_kc_ = scr_vc_ = scr_attn_ = scr_o_ = 0;
    scr_gate_ = scr_up_ = scr_down_ = scr_xq_ = 0;
    scr_ctx_cap_ = scr_bd_cap_ = 0;
    scr_xq_bytes_ = 0;
    for (Layer& l : layers_) {
        for (dptr p : {l.input_ln, l.attn_conv_base, l.q_norm, l.k_norm,
                       l.post_attn_ln, l.mlp_conv_base, l.k_cache, l.v_cache}) {
            if (p) gpu::release(p);
        }
        release_weight(l.attn_conv_proj);
        release_weight(l.q_proj);
        release_weight(l.k_proj);
        release_weight(l.v_proj);
        release_weight(l.o_proj);
        release_weight(l.mlp_conv_proj);
        release_weight(l.gate_proj);
        release_weight(l.up_proj);
        release_weight(l.down_proj);
    }
    layers_.clear();
    vram_bytes_ = 0;
    cache_len_ = 0;
    loaded_ = false;
}

DFlash2Gpu::Weight DFlash2Gpu::upload_weight(const SafeTensorsFile& st, const std::string& name, int rows, int cols) {
    const SafeTensorInfo* ti = st.info(name);
    if (!ti) die("dflash2: missing tensor '%s'", name.c_str());
    if (ti->shape.size() != 2 || (int)ti->shape[0] != rows || (int)ti->shape[1] != cols)
        die("dflash2: shape mismatch for '%s' (expected %dx%d)", name.c_str(), rows, cols);
    std::vector<u16> bf16;
    st.read_bf16(name, bf16);
    Weight w;
    w.quant = quant_;
    w.rows = rows;
    w.cols = cols;
    if (quant_ == DFlashQuant::BF16) {
        HostMat hm;
        hm.kind = MatKind::BF16;
        hm.rows = rows;
        hm.cols = cols;
        hm.w.resize(bf16.size() * 2);
        memcpy(hm.w.data(), bf16.data(), hm.w.size());
        w.mat = mat_upload(hm);
        vram_bytes_ += mat_vram_bytes(w.mat);
    } else if (quant_ == DFlashQuant::FP8) {
        HostMat hm;
        quantize_fp8_mx(bf16.data(), rows, cols, hm);
        w.mat = mat_upload(hm);
        vram_bytes_ += mat_vram_bytes(w.mat);
    } else {
        std::vector<u8> q4;
        std::vector<u16> sc;
        quantize_q4_b32(bf16.data(), rows, cols, q4, sc);
        w.q4 = alloc(q4.size());
        w.q4_scales = alloc(sc.size() * 2);
        upload(w.q4, q4.data(), q4.size());
        upload(w.q4_scales, sc.data(), sc.size() * 2);
        vram_bytes_ += q4.size() + sc.size() * 2;
    }
    return w;
}

void DFlash2Gpu::ensure_scratch(int max_ctx_chunk, int max_B_d) {
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int n_q = cfg_.num_attention_heads;
    const int n_kv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;
    const int n_taps = (int)cfg_.target_layer_ids.size();
    const int dyn_dim = 2 * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);

    if (max_ctx_chunk > scr_ctx_cap_) {
        if (pinned_taps_) { free_pinned(pinned_taps_); pinned_taps_ = nullptr; }
        for (dptr p : {scr_taps_, scr_th_, scr_kc_, scr_vc_}) if (p) gpu::release(p);
        scr_ctx_cap_ = std::max(max_ctx_chunk, 32);
        pinned_taps_ = (f32*)alloc_pinned((size_t)scr_ctx_cap_ * (size_t)(n_taps * H) * sizeof(f32));
        scr_taps_ = alloc_n<f32>((size_t)scr_ctx_cap_ * (size_t)(n_taps * H));
        scr_th_   = alloc_n<f32>((size_t)scr_ctx_cap_ * (size_t)H);
        scr_kc_   = alloc_n<f32>((size_t)scr_ctx_cap_ * (size_t)(n_kv * hd));
        scr_vc_   = alloc_n<f32>((size_t)scr_ctx_cap_ * (size_t)(n_kv * hd));
    }
    if (max_B_d > scr_bd_cap_) {
        if (pinned_noise_) { free_pinned(pinned_noise_); pinned_noise_ = nullptr; }
        for (dptr p : {scr_h_, scr_hn_, scr_conv_, scr_dyn_, scr_q_, scr_kn_, scr_vn_,
                       scr_attn_, scr_o_, scr_gate_, scr_up_, scr_down_}) {
            if (p) gpu::release(p);
        }
        scr_bd_cap_ = std::max(max_B_d, cfg_.block_size);
        pinned_noise_ = (f32*)alloc_pinned((size_t)scr_bd_cap_ * (size_t)H * sizeof(f32));
        scr_h_    = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)H);
        scr_hn_   = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)H);
        scr_conv_ = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)H);
        scr_dyn_  = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)dyn_dim);
        scr_q_    = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)(n_q * hd));
        scr_kn_   = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)(n_kv * hd));
        scr_vn_   = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)(n_kv * hd));
        scr_attn_ = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)(n_q * hd));
        scr_o_    = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)H);
        scr_gate_ = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)I);
        scr_up_   = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)I);
        scr_down_ = alloc_n<f32>((size_t)scr_bd_cap_ * (size_t)H);
    }
    const int max_m = std::max(scr_ctx_cap_, scr_bd_cap_);
    const int max_cols = std::max(std::max(n_taps * H, I), n_q * hd);
    const size_t need_xq = (size_t)max_m * (size_t)(max_cols / 32) * 9 * sizeof(u32);
    if (need_xq > scr_xq_bytes_) {
        if (scr_xq_) gpu::release(scr_xq_);
        scr_xq_bytes_ = need_xq;
        scr_xq_ = alloc(scr_xq_bytes_);
    }
}

void DFlash2Gpu::load(const std::string& model_dir, DFlashQuant quant, int max_ctx_full, bool verbose) {
    release();
    Timer t0;
    cfg_ = DFlash2ModelCfg::load(model_dir + "/config.json");
    quant_ = quant;
    max_ctx_full_ = max_ctx_full;
    dflash_kernels(); // pre-compile NVRTC kernels once

    SafeTensorsFile st;
    std::string err;
    if (!st.open(model_dir + "/model.safetensors", &err)) die("dflash2: %s", err.c_str());

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int n_q = cfg_.num_attention_heads;
    const int n_kv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;
    const int n_taps = (int)cfg_.target_layer_ids.size();
    const int dyn_dim = 2 * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);

    auto up_f32 = [&](const std::string& name) -> dptr {
        std::vector<f32> v;
        st.read_f32(name, v);
        dptr p = upload_new(v);
        vram_bytes_ += v.size() * sizeof(f32);
        return p;
    };

    fc_ = upload_weight(st, "fc.weight", H, n_taps * H);
    hidden_norm_ = up_f32("hidden_norm.weight");
    final_norm_ = up_f32("norm.weight");

    // Precompute FP32 RoPE inv_freq
    std::vector<f32> inv_f((size_t)(hd / 2));
    for (int i = 0; i < hd / 2; i++) {
        inv_f[(size_t)i] = (f32)(1.0 / std::pow((double)cfg_.rope_theta, (double)(2 * i) / (double)hd));
    }
    rope_inv_freq_ = upload_new(inv_f);
    vram_bytes_ += inv_f.size() * sizeof(f32);

    layers_.resize((size_t)cfg_.num_hidden_layers);
    for (int l = 0; l < cfg_.num_hidden_layers; l++) {
        Layer& ly = layers_[(size_t)l];
        const std::string pfx = strf("layers.%d.", l);
        ly.input_ln = up_f32(pfx + "input_layernorm.weight");
        ly.attn_conv_base = up_f32(pfx + "attention_conv.base_kernel");
        ly.attn_conv_proj = upload_weight(st, pfx + "attention_conv.kernel_projection.weight", dyn_dim, H);
        ly.q_proj = upload_weight(st, pfx + "self_attn.q_proj.weight", n_q * hd, H);
        ly.k_proj = upload_weight(st, pfx + "self_attn.k_proj.weight", n_kv * hd, H);
        ly.v_proj = upload_weight(st, pfx + "self_attn.v_proj.weight", n_kv * hd, H);
        ly.o_proj = upload_weight(st, pfx + "self_attn.o_proj.weight", H, n_q * hd);
        ly.q_norm = up_f32(pfx + "self_attn.q_norm.weight");
        ly.k_norm = up_f32(pfx + "self_attn.k_norm.weight");
        ly.post_attn_ln = up_f32(pfx + "post_attention_layernorm.weight");
        ly.mlp_conv_base = up_f32(pfx + "mlp_conv.base_kernel");
        ly.mlp_conv_proj = upload_weight(st, pfx + "mlp_conv.kernel_projection.weight", dyn_dim, H);
        ly.gate_proj = upload_weight(st, pfx + "mlp.gate_proj.weight", I, H);
        ly.up_proj = upload_weight(st, pfx + "mlp.up_proj.weight", I, H);
        ly.down_proj = upload_weight(st, pfx + "mlp.down_proj.weight", H, I);
        ly.is_sliding = (cfg_.layer_is_sliding[(size_t)l] != 0);
        ly.no_rope = (cfg_.layer_no_rope[(size_t)l] != 0);
        ly.kv_cap = ly.is_sliding ? cfg_.sliding_window : max_ctx_full_;
        const size_t kv_bytes = (size_t)ly.kv_cap * (size_t)(n_kv * hd) * sizeof(u16);
        ly.k_cache = alloc(kv_bytes);
        ly.v_cache = alloc(kv_bytes);
        vram_bytes_ += 2 * kv_bytes;
    }

    ensure_scratch(256, std::max(cfg_.block_size, 16));
    cache_len_ = 0;
    loaded_ = true;
    if (verbose) {
        fprintf(stderr, "dflash2: loaded %d layers (%s, block=%d, ctx_full=%d, VRAM %.1f MB) in %.2f s\n",
                cfg_.num_hidden_layers, dflash_quant_name(quant_), cfg_.block_size, max_ctx_full_,
                (double)vram_bytes_ / 1048576.0, t0.sec());
    }
}

void DFlash2Gpu::quant_x_q8(dptr x, int M, int cols) {
    if (M <= 0 || quant_ != DFlashQuant::Q4) return;
    DFlashKernels& k = dflash_kernels();
    const u32 nb = (u32)(cols >> 5);
    void* args[] = {&x, &scr_xq_, &M, &cols};
    launch(k.quant_x_q8, nb, (u32)M, 1, 32, 1, 1, 0, args);
}

void DFlash2Gpu::linear_q8(const Weight& w, dptr y, int M) {
    if (M <= 0) return;
    DFlashKernels& k = dflash_kernels();
    const u32 gx = (u32)((w.rows + 3) / 4);
    Fn fn = k.q4_gemm4;
    int tm = 4;
    if (M == 1) { fn = k.q4_gemm1; tm = 1; }
    else if (M == 2) { fn = k.q4_gemm2; tm = 2; }
    else if (M >= 5) { fn = k.q4_gemm8; tm = 8; }
    const u32 gy = (u32)((M + tm - 1) / tm);
    int rows = w.rows, cols = w.cols;
    void* args[] = {(void*)&w.q4, (void*)&w.q4_scales, &scr_xq_, &y, &M, &rows, &cols};
    launch(fn, gx, gy, 1, 128, 1, 1, 0, args);
}

void DFlash2Gpu::linear(const Weight& w, dptr x, dptr y, int M) {
    if (M <= 0) return;
    if (w.quant == DFlashQuant::Q4) {
        quant_x_q8(x, M, w.cols);
        linear_q8(w, y, M);
    } else if (M <= 4) {
        mv(w.mat, x, y, M);
    } else {
        gemm(w.mat, x, y, M);
    }
}

void DFlash2Gpu::push_ctx_host(const f32* host_taps_5H, int n_ctx) {
    if (!loaded_ || n_ctx <= 0) return;
    DFlashKernels& k = dflash_kernels();
    const int H = cfg_.hidden_size;
    const int n_kv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;
    const int n_taps = (int)cfg_.target_layer_ids.size();
    const int tap_w = n_taps * H;
    const int chunk_max = 256;
    ensure_scratch(chunk_max, cfg_.block_size);

    for (int off = 0; off < n_ctx; off += chunk_max) {
        int nc = std::min(chunk_max, n_ctx - off);
        upload(scr_taps_, host_taps_5H + (size_t)off * (size_t)tap_w, (size_t)nc * (size_t)tap_w * sizeof(f32));
        linear(fc_, scr_taps_, scr_th_, nc);
        {
            float eps = cfg_.rms_norm_eps;
            int D = H;
            void* args[] = {&scr_th_, &hidden_norm_, &scr_th_, &nc, &D, &eps};
            launch(k.rmsnorm, (u32)nc, 1, 1, 512, 1, 1, 0, args);
        }
        for (int l = 0; l < cfg_.num_hidden_layers; l++) {
            Layer& ly = layers_[(size_t)l];
            linear(ly.k_proj, scr_th_, scr_kc_, nc);
            linear(ly.v_proj, scr_th_, scr_vc_, nc);
            {
                int N_rows = nc * n_kv;
                int D = hd;
                float eps = cfg_.rms_norm_eps;
                void* args[] = {&scr_kc_, &ly.k_norm, &scr_kc_, &N_rows, &D, &eps};
                launch(k.rmsnorm, (u32)N_rows, 1, 1, 128, 1, 1, 0, args);
            }
            if (!ly.no_rope) {
                int half = hd / 2;
                int total = nc * n_kv * half;
                int nkv_i = n_kv, hd_i = hd, pb = cache_len_;
                void* args[] = {&scr_kc_, &rope_inv_freq_, &nc, &nkv_i, &hd_i, &pb};
                launch(k.rope_neox, (u32)((total + 255) / 256), 1, 1, 256, 1, 1, 0, args);
            }
            {
                int row_dim = n_kv * hd;
                int nkv_i = n_kv, hd_i = hd, cl = cache_len_, cap = ly.kv_cap;
                void* args[] = {&scr_kc_, &scr_vc_, &ly.k_cache, &ly.v_cache, &nc, &nkv_i, &hd_i, &cl, &cap};
                launch(k.kv_append, (u32)((row_dim + 255) / 256), (u32)nc, 1, 256, 1, 1, 0, args);
            }
        }
        cache_len_ += nc;
    }
    sync();
}

dptr DFlash2Gpu::forward(dptr target_taps_d, int n_ctx, const f32* noise_emb_h, int B_d, int start_pos) {
    if (!loaded_) die("dflash2: forward() called before load()");
    if (B_d < 1) die("dflash2: invalid B_d=%d", B_d);
    DFlashKernels& k = dflash_kernels();
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int n_q = cfg_.num_attention_heads;
    const int n_kv = cfg_.num_key_value_heads;
    const int hd = cfg_.head_dim;
    const int klen = cfg_.conv_kernel_size;
    const int gs = cfg_.conv_group_size;
    const f32 eps = cfg_.rms_norm_eps;
    const f32 attn_scale = 1.0f / std::sqrt((f32)hd);

    ensure_scratch(std::max(n_ctx, 1), B_d);

    // 1. Project new target taps [n_ctx, 5*H] -> target_hidden [n_ctx, H]
    if (n_ctx > 0) {
        if (!target_taps_d) die("dflash2: target_taps_d is null with n_ctx=%d", n_ctx);
        linear(fc_, target_taps_d, scr_th_, n_ctx);
        int D = H;
        float eps_v = eps;
        void* args[] = {&scr_th_, &hidden_norm_, &scr_th_, &n_ctx, &D, &eps_v};
        launch(k.rmsnorm, (u32)n_ctx, 1, 1, 512, 1, 1, 0, args);
    }

    // 2. Async upload noise block embeddings [B_d, H] from pinned host staging (zero stream stall!)
    const size_t emb_bytes = (size_t)B_d * (size_t)H * sizeof(f32);
    memcpy(pinned_noise_, noise_emb_h, emb_bytes);
    upload_async(scr_h_, pinned_noise_, emb_bytes);

    const int old_cache_len = cache_len_;
    const int new_cache_len = cache_len_ + n_ctx;

    // Capture all 5 draft layers + final RMSNorm into ONE cached CUDA Graph (collapses ~85 launches -> 1 graph launch!)
    gpu::GraphScope gscope(true, 0xDF000000u | ((u32)std::min(n_ctx, 15) << 8) | (u32)std::min(B_d, 63));

    // 3. Run 5 draft layers
    for (int l = 0; l < cfg_.num_hidden_layers; l++) {
        Layer& ly = layers_[(size_t)l];

        // 3a. input_layernorm
        {
            int D = H;
            float eps_v = eps;
            void* args[] = {&scr_h_, &ly.input_ln, &scr_hn_, &B_d, &D, &eps_v};
            launch(k.rmsnorm, (u32)B_d, 1, 1, 512, 1, 1, 0, args);
        }
        // 3b. attention_conv.prepare (branch 0)
        linear(ly.attn_conv_proj, scr_hn_, scr_dyn_, B_d);
        {
            int H_i = H, kl_i = klen, gs_i = gs, br = 0;
            void* args[] = {&scr_hn_, &scr_dyn_, &ly.attn_conv_base, &scr_conv_, &B_d, &H_i, &kl_i, &gs_i, &br};
            launch(k.conv, (u32)((H + 255) / 256), (u32)B_d, 1, 256, 1, 1, 0, args);
        }
        // 3c. Q, K_noise, V_noise projections (share 1 Q8 quantization of scr_conv_ across all 3!) + Q/K norms
        if (quant_ == DFlashQuant::Q4) {
            quant_x_q8(scr_conv_, B_d, H);
            linear_q8(ly.q_proj, scr_q_, B_d);
            linear_q8(ly.k_proj, scr_kn_, B_d);
            linear_q8(ly.v_proj, scr_vn_, B_d);
        } else {
            linear(ly.q_proj, scr_conv_, scr_q_, B_d);
            linear(ly.k_proj, scr_conv_, scr_kn_, B_d);
            linear(ly.v_proj, scr_conv_, scr_vn_, B_d);
        }
        {
            int nq_rows = B_d * n_q, nkv_rows = B_d * n_kv, D = hd;
            float eps_v = eps;
            void* aq[] = {&scr_q_, &ly.q_norm, &scr_q_, &nq_rows, &D, &eps_v};
            launch(k.rmsnorm, (u32)nq_rows, 1, 1, 128, 1, 1, 0, aq);
            void* ak[] = {&scr_kn_, &ly.k_norm, &scr_kn_, &nkv_rows, &D, &eps_v};
            launch(k.rmsnorm, (u32)nkv_rows, 1, 1, 128, 1, 1, 0, ak);
        }
        // 3d. K_ctx, V_ctx projections (share 1 Q8 quantization of scr_th_ across K+V!) + K norm + RoPE + KV append
        if (n_ctx > 0) {
            if (quant_ == DFlashQuant::Q4) {
                quant_x_q8(scr_th_, n_ctx, H);
                linear_q8(ly.k_proj, scr_kc_, n_ctx);
                linear_q8(ly.v_proj, scr_vc_, n_ctx);
            } else {
                linear(ly.k_proj, scr_th_, scr_kc_, n_ctx);
                linear(ly.v_proj, scr_th_, scr_vc_, n_ctx);
            }
            {
                int nkv_rows = n_ctx * n_kv, D = hd;
                float eps_v = eps;
                void* ak[] = {&scr_kc_, &ly.k_norm, &scr_kc_, &nkv_rows, &D, &eps_v};
                launch(k.rmsnorm, (u32)nkv_rows, 1, 1, 128, 1, 1, 0, ak);
            }
            if (!ly.no_rope) {
                int half = hd / 2;
                int total = n_ctx * n_kv * half;
                int nkv_i = n_kv, hd_i = hd, pb = old_cache_len;
                void* ar[] = {&scr_kc_, &rope_inv_freq_, &n_ctx, &nkv_i, &hd_i, &pb};
                launch(k.rope_neox, (u32)((total + 255) / 256), 1, 1, 256, 1, 1, 0, ar);
            }
            {
                int row_dim = n_kv * hd;
                int nkv_i = n_kv, hd_i = hd, cl = old_cache_len, cap = ly.kv_cap;
                void* aa[] = {&scr_kc_, &scr_vc_, &ly.k_cache, &ly.v_cache, &n_ctx, &nkv_i, &hd_i, &cl, &cap};
                launch(k.kv_append, (u32)((row_dim + 255) / 256), (u32)n_ctx, 1, 256, 1, 1, 0, aa);
            }
        }
        // 3e. RoPE on Q, K_noise (skip layer 4!)
        if (!ly.no_rope) {
            int half = hd / 2;
            int nq_i = n_q, nkv_i = n_kv, hd_i = hd, pb = start_pos;
            int tq = B_d * n_q * half, tk = B_d * n_kv * half;
            void* arq[] = {&scr_q_, &rope_inv_freq_, &B_d, &nq_i, &hd_i, &pb};
            launch(k.rope_neox, (u32)((tq + 255) / 256), 1, 1, 256, 1, 1, 0, arq);
            void* ark[] = {&scr_kn_, &rope_inv_freq_, &B_d, &nkv_i, &hd_i, &pb};
            launch(k.rope_neox, (u32)((tk + 255) / 256), 1, 1, 256, 1, 1, 0, ark);
        }
        // 3f. Non-causal GQA attention over [valid cached ctx | noise]
        {
            int nq_i = n_q, nkv_i = n_kv, hd_i = hd, ncl = new_cache_len, cap = ly.kv_cap;
            int sw = ly.is_sliding ? cfg_.sliding_window : 0;
            float sc = attn_scale;
            void* aa[] = {&scr_q_, &ly.k_cache, &ly.v_cache, &scr_kn_, &scr_vn_, &scr_attn_,
                          &B_d, &nq_i, &nkv_i, &hd_i, &ncl, &cap, &start_pos, &sw, &sc};
            launch(k.gqa_attn, (u32)n_q, (u32)B_d, 1, 32, 1, 1, 0, aa);
        }
        // 3g. o_proj + fused attention_conv.finish (branch 1) + residual add
        linear(ly.o_proj, scr_attn_, scr_o_, B_d);
        {
            int H_i = H, kl_i = klen, gs_i = gs, br = 1;
            void* ac[] = {&scr_o_, &scr_dyn_, &ly.attn_conv_base, &scr_h_, &B_d, &H_i, &kl_i, &gs_i, &br};
            launch(k.conv_add, (u32)((H + 255) / 256), (u32)B_d, 1, 256, 1, 1, 0, ac);
        }
        // 3h. post_attention_layernorm + mlp_conv.prepare (branch 0)
        {
            int D = H;
            float eps_v = eps;
            void* args[] = {&scr_h_, &ly.post_attn_ln, &scr_hn_, &B_d, &D, &eps_v};
            launch(k.rmsnorm, (u32)B_d, 1, 1, 512, 1, 1, 0, args);
        }
        linear(ly.mlp_conv_proj, scr_hn_, scr_dyn_, B_d);
        {
            int H_i = H, kl_i = klen, gs_i = gs, br = 0;
            void* ac[] = {&scr_hn_, &scr_dyn_, &ly.mlp_conv_base, &scr_conv_, &B_d, &H_i, &kl_i, &gs_i, &br};
            launch(k.conv, (u32)((H + 255) / 256), (u32)B_d, 1, 256, 1, 1, 0, ac);
        }
        // 3i. SwiGLU MLP (share 1 Q8 quantization of scr_conv_ across gate+up!) + mlp_conv.finish + residual
        if (quant_ == DFlashQuant::Q4) {
            quant_x_q8(scr_conv_, B_d, H);
            linear_q8(ly.gate_proj, scr_gate_, B_d);
            linear_q8(ly.up_proj, scr_up_, B_d);
        } else {
            linear(ly.gate_proj, scr_conv_, scr_gate_, B_d);
            linear(ly.up_proj, scr_conv_, scr_up_, B_d);
        }
        {
            int n = B_d * I;
            void* as[] = {&scr_gate_, &scr_up_, &scr_gate_, &n};
            launch(k.swiglu, (u32)((n + 255) / 256), 1, 1, 256, 1, 1, 0, as);
        }
        linear(ly.down_proj, scr_gate_, scr_down_, B_d);
        {
            int H_i = H, kl_i = klen, gs_i = gs, br = 1;
            void* ac[] = {&scr_down_, &scr_dyn_, &ly.mlp_conv_base, &scr_h_, &B_d, &H_i, &kl_i, &gs_i, &br};
            launch(k.conv_add, (u32)((H + 255) / 256), (u32)B_d, 1, 256, 1, 1, 0, ac);
        }
    }

    cache_len_ = new_cache_len;

    // 4. Final RMSNorm
    {
        int D = H;
        float eps_v = eps;
        void* args[] = {&scr_h_, &final_norm_, &scr_h_, &B_d, &D, &eps_v};
        launch(k.rmsnorm, (u32)B_d, 1, 1, 512, 1, 1, 0, args);
    }
    return scr_h_;
}

int dflash_gpu_selftest(const std::string& model_dir) {
    printf("=== DFlash2 GPU Kernel Parity & Timing Self-Test (%s) ===\n", model_dir.c_str());
    gpu::init();
    DFlashKernels& k = dflash_kernels();
    SafeTensorsFile st;
    std::string err;
    if (!st.open(model_dir + "/model.safetensors", &err)) {
        fprintf(stderr, "FAIL: %s\n", err.c_str());
        return 1;
    }

    int failures = 0;
    const char* test_weights[] = {
        "fc.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.2.mlp.gate_proj.weight",
        "layers.4.mlp.down_proj.weight",
    };
    const int test_ms[] = {1, 2, 4, 8, 16};

    for (const char* name : test_weights) {
        const auto* ti = st.info(name);
        if (!ti) { failures++; continue; }
        const int rows = (int)ti->shape[0], cols = (int)ti->shape[1];
        std::vector<u16> bf16;
        st.read_bf16(name, bf16);
        std::vector<u8> q4;
        std::vector<u16> sc;
        quantize_q4_b32(bf16.data(), rows, cols, q4, sc);

        dptr w_d = alloc(q4.size());
        dptr s_d = alloc(sc.size() * 2);
        upload(w_d, q4.data(), q4.size());
        upload(s_d, sc.data(), sc.size() * 2);

        // Deterministic input X[16, cols]
        std::vector<f32> x_h((size_t)16 * (size_t)cols);
        for (size_t i = 0; i < x_h.size(); ++i) {
            x_h[i] = std::sin((f32)(i * 0.0137 + 0.3)) * 0.5f;
        }
        dptr x_d = upload_new(x_h);
        dptr xq_d = alloc((size_t)16 * (size_t)(cols / 32) * 9 * sizeof(u32));
        dptr y_d = alloc_n<f32>((size_t)16 * (size_t)rows);

        for (int M : test_ms) {
            const u32 nb_u = (u32)(cols >> 5);
            int m_i = M, c_i = cols, r_i = rows;
            void* qa[] = {&x_d, &xq_d, &m_i, &c_i};
            launch(k.quant_x_q8, nb_u, (u32)M, 1, 32, 1, 1, 0, qa);
            const u32 gx = (u32)((rows + 3) / 4);
            Fn fn = (M == 1) ? k.q4_gemm1 : (M == 2) ? k.q4_gemm2 : (M <= 4) ? k.q4_gemm4 : k.q4_gemm8;
            int tm = (M == 1) ? 1 : (M == 2) ? 2 : (M <= 4) ? 4 : 8;
            const u32 gy = (u32)((M + tm - 1) / tm);
            void* args[] = {&w_d, &s_d, &xq_d, &y_d, &m_i, &r_i, &c_i};
            launch(fn, gx, gy, 1, 128, 1, 1, 0, args);
            std::vector<f32> y_gpu = download_vec<f32>(y_d, (size_t)M * (size_t)rows);

            // Check against CPU Q4 reference on row 0 (and full for M<=4)
            std::vector<f32> y_q4_cpu((size_t)M * (size_t)rows);
            q4_gemm_cpu(q4.data(), sc.data(), x_h.data(), y_q4_cpu.data(), M, rows, cols);
            double cos_q4 = cosine_similarity(y_gpu.data(), y_q4_cpu.data(), y_gpu.size());

            // Check against BF16 FP32 reference on row 0
            std::vector<f32> y_bf16((size_t)rows, 0.0f);
            for (int r = 0; r < rows; ++r) {
                const u16* wr = bf16.data() + (size_t)r * (size_t)cols;
                f32 acc = 0.0f;
                for (int c = 0; c < cols; ++c) acc += bf16_to_f32(wr[c]) * x_h[(size_t)c];
                y_bf16[(size_t)r] = acc;
            }
            double cos_bf16 = cosine_similarity(y_gpu.data(), y_bf16.data(), (size_t)rows);
            bool ok = (cos_q4 > 0.9995 && cos_bf16 > 0.993);
            if (M == 1 || M == 4 || M == 16 || !ok) {
                printf("  %-36s M=%-2d: cos(gpu,q4_cpu)=%.7f  cos(gpu,bf16)=%.6f  [%s]\n",
                       name, M, cos_q4, cos_bf16, ok ? "PASS" : "FAIL");
            }
            if (!ok) failures++;
        }

        release(w_d);
        release(s_d);
        release(x_d);
        release(xq_d);
        release(y_d);
    }

    // Measure raw single-pass DFlash2Gpu::forward latency (Q4) for B_d = 4, 8, 16
    {
        DFlash2Gpu df;
        df.load(model_dir, DFlashQuant::Q4, 4096, true);
        const int H = df.cfg().hidden_size;
        std::vector<f32> fake_taps((size_t)4 * 5 * (size_t)H, 0.01f);
        dptr taps_d = upload_new(fake_taps);
        std::vector<f32> fake_emb((size_t)16 * (size_t)H, 0.02f);

        printf("\n[Timing] Raw DFlash2Gpu::forward() Q4 single-pass latency (after 5 warmup passes):\n");
        for (int bd : {4, 8, 16}) {
            df.reset();
            // Seed 64 context tokens
            std::vector<f32> ctx_taps((size_t)64 * 5 * (size_t)H, 0.01f);
            df.push_ctx_host(ctx_taps.data(), 64);
            // Warmup
            for (int i = 0; i < 5; ++i) {
                df.forward(taps_d, 2, fake_emb.data(), bd, df.cache_len() + 2);
                df.rewind(64);
            }
            sync();
            const int iters = 30;
            Timer t;
            for (int i = 0; i < iters; ++i) {
                df.forward(taps_d, 2, fake_emb.data(), bd, df.cache_len() + 2);
                df.rewind(64);
            }
            sync();
            double avg_ms = t.ms() / (double)iters;
            printf("  draft_block=%-2d (n_ctx=2, cache=64): %.3f ms/round\n", bd, avg_ms);
        }
        release(taps_d);
    }

    printf("=== GPU Self-Test %s (%d failures) ===\n", failures == 0 ? "PASSED" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}

} // namespace nc::gpu
