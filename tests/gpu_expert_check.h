// A moving expert must use the same input quantization in RAM and VRAM.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "gpu/kernels/expert.h"
#include "kernels/cpu/canon.h"

inline void check_gpu_experts() {
    using namespace nc;
    constexpr int L = 768, F = 4096;
    constexpr float clamp = 16;
    std::mt19937 rng(73);
    std::uniform_real_distribution<float> sample(-0.95f, 0.95f);
    std::vector<float> x(2 * L), want(4 * L);
    // Different block maxima exercise rounding after a placement change.
    for (int i = 32; i < 2 * L; ++i) x[i] = sample(rng);
    x[32] = 1.0f;
    x[33] = 32640.0f / 4194304.0f;
    x[34] = -32896.0f / 4194304.0f;
    const auto X = gpu::upload_new(x);
    const auto Y = gpu::alloc_n<float>(want.size());
    const char* exact = std::getenv("NC_EXACT_W1");
    if (!exact || exact[0] != '1') {
        for (int b = 0; b < 2 * L; b += 32) {
            int8_t digits[3][32];
            float hs;
            canon::quant_block(x.data() + b, digits, &hs);
            for (int i = 0; i < 32; ++i) x[b + i] = digits[2][i] * 65536.0f * hs * 2;
        }
    }
    auto* slab = gpu::slab_create_dims(L, F, 8, 2);
    const int slots[] = {0, 1, 0, 1}, rows[] = {1, 0, 3, 2}, inputs[] = {0, 0, 1, 1};
    std::vector<u8> rec(gpu::expert_record_bytes(L, F));
    for (int e = 0; e < 2; ++e) {
        u8* p = rec.data();
        for (int matrix = 0; matrix < 2; ++matrix) {
            for (int i = 0; i < L * F / 2; ++i) *p++ = (u8)rng();
            for (int i = 0; i < L * F / 32; ++i) *p++ = 118 + rng() % 5;
        }
        gpu::slab_upload(slab, e, rec.data());
        for (int b = 0; b < 2; ++b)
            canon::eval_canonical(rec.data(), L, F, clamp, x.data() + b * L, want.data() + rows[2*b+e] * L);
    }
    auto clear = [&] { gpu::fill8(Y, 0xff, want.size() * sizeof(float)); };
    auto check = [&](const char* name, int n) {
        const auto got = gpu::download_vec<float>(Y, n);
        for (int i = 0; i < n; ++i)
            if (std::memcmp(&got[i], &want[i], sizeof(float)))
                die("%s[%d]: device %.9g, reference %.9g", name, i, got[i], want[i]);
        std::printf("[PASS] %s: %d values bit-identical\n", name, n);
    };
    for (bool cols : {false, true}) {
        gpu::slab_set_cols(slab, cols);
        clear();
        gpu::experts_run_y(slab, X, Y, 2, slots, rows, clamp);
        check(cols ? "expert columns" : "expert rows", 2 * L);
        clear();
        gpu::experts_run_y_pair(slab, X, L, Y, 4, slots, inputs, rows, clamp);
        check(cols ? "pair columns" : "pair rows", 4 * L);
    }
    clear();
    gpu::experts_run_y_batch(slab, X, L, Y, 2, 4, slots, inputs, rows, clamp);
    check("batch columns", 4 * L);
    gpu::slab_free(slab);
    gpu::release(Y);
    gpu::release(X);
}
