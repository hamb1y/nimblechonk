// vision_gpu.h — Opt-in/auto GPU-borrowed Pixtral vision encoder (zero cuBLAS dependency).
//
// Borrows transient VRAM from Engine::borrow_vram_begin()/end() via an RAII guard (with automatic
// slab restoration on normal exit, cancel/STOP, OOM, or exception), runs BF16 Tensor Core GEMMs
// through existing NVRTC gpu::gemm_ex (gemm_tc) + gpu::rmsnorm_batch + small NVRTC kernels
// (patch unfold, 2D RoPE, FlashAttention-style tiled bidirectional attention, SwiGLU, 2x2 merger,
// GELU), and falls back cleanly to CPU VisionEncoder if VRAM borrow fails or --vision-mode cpu is set.
#pragma once

#include <cstddef>
#include <functional>
#include <string>

#include "engine/engine.h"
#include "load/ckpt.h"
#include "vision/vision.h"

namespace nc::vision {

struct BorrowVisionLayout {
    int H = 0, W = 0;
    int gh = 0, gw = 0, N = 0;
    int mh = 0, mw = 0, M = 0;
    int D = 0, F = 0, TD = 0;
    int P = 0, S = 0, S2 = 0;
    int K_patch = 0, K_patch_pad = 0;
    int n_heads = 0, head_dim = 0;

    size_t max_w_bytes = 0;
    size_t o_w = 0;
    size_t o_norm = 0;
    size_t o_cos = 0;
    size_t o_sin = 0;
    size_t o_x = 0;
    size_t o_xn = 0;
    size_t o_work = 0;
    size_t work_bytes = 0;
    size_t total_bytes = 0;
};

// Computes 256-byte-aligned transient VRAM arena layout for a preprocessed image.
// Returns false if dimensions are invalid or unsupported.
bool compute_borrow_layout(const VisionConfig& cfg, int text_dim, const PreprocessedImage& img,
                           BorrowVisionLayout& out);

// Encodes `img` on the GPU by borrowing transient VRAM from `eng`.
// Returns true on success (populating `out` with exact [mh*mw, text_dim] fp32 embeddings).
// Returns false on VRAM borrow failure, cancellation, or error (populating `err` when non-null).
// Engine VRAM slab & provider state are ALWAYS restored before returning (RAII guard).
bool encode_gpu_borrowed(const Checkpoint& ck, const VisionConfig& cfg, const PreprocessedImage& img,
                         Engine& eng, EncodedImage& out, std::string* err = nullptr,
                         const std::function<bool()>& cancel = nullptr,
                         const std::function<void(int, int)>& on_layer = nullptr);

// Low-level GPU vision kernel self-test helper (compares NVRTC vision kernels + BF16 gemm_ex
// against CPU reference math on synthetic tensors; used by tests/t_radix_kv.cpp).
bool vision_gpu_selftest(std::string* err = nullptr);

} // namespace nc::vision
