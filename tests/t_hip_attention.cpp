// Compare layer-major ingestion with one-token decode across the dense/sparse transition.
#include "gpu/kernels/attnb.h"

using namespace nc;
using namespace nc::gpu;

static constexpr AttDims dims{4096, 16, 256, 4, 128, 128, 1e-5f};
static constexpr int rows = dims.idx_topk + 97;

static dptr projections(int cols, u32 seed) {
    std::vector<float> values(rows * cols);
    for (float& x : values) {
        seed = seed * 1664525u + 1013904223u;
        x = (int(seed >> 16) - 32768) / 32768.0f;
    }
    return upload_new(values);
}

static void run(bool fp8) {
    AttOpts opts;
    opts.fp8 = opts.fp8_query = fp8;
    const auto& d = dims;
    AttCore* core = attn_create(d, std::vector<float>(d.dim, 1), std::vector<float>(d.dim),
                                std::vector<float>(d.idx_dim, 1), std::vector<float>(d.idx_dim), rows, opts);
    const auto layout = attn_cache_layout(core);
    const auto qkv = projections(d.qkv_cols(), 1), ikw = projections(d.ikw_cols(), 2), iq = projections(d.iq_cols(), 3);
    const size_t out_words = rows * d.out_cols(), sel_words = rows * d.idx_topk;
    const auto output = alloc_n<float>(out_words), selected = alloc_n<int>(sel_words);
    auto clear = [&] {
        attn_reset(core);
        // The FP8 layouts include padding in the bytes exported for sessions.
        for (int a = 0; a < layout.n_arrays; ++a) fill8(attn_array_ptr(core, a), 0, rows * layout.stride[a]);
        fill8(output, 0xff, out_words * sizeof(float));
        fill8(selected, 0xff, sel_words * sizeof(int));
    };
    auto cache = [&] {
        NC_ASSERT(attn_len(core) == rows);
        std::vector<u8> bytes(rows * layout.bytes_per_token);
        void* dst[3]{};
        size_t offset = 0;
        for (int a = 0; a < layout.n_arrays; ++a) {
            dst[a] = bytes.data() + offset;
            offset += rows * layout.stride[a];
        }
        attn_export(core, 0, rows, dst);
        return bytes;
    };

    clear();
    for (int r = 0; r < rows; ++r) {
        const size_t off = r * sizeof(float);
        attn_step(core, qkv + off * d.qkv_cols(), ikw + off * d.ikw_cols(), iq + off * d.iq_cols(),
                  output + off * d.out_cols(), 1, r);
        if (r >= d.idx_topk)
            copy(selected + r * d.idx_topk * sizeof(int), attn_dbg_sel(core), d.idx_topk * sizeof(int));
    }
    const auto ref = download_vec<float>(output, out_words);
    const auto positions = download_vec<int>(selected, sel_words);
    const auto bytes = cache();
    for (int r = 0; r < rows; ++r) {
        bool nonzero = false;
        for (int c = 0; c < d.out_cols(); ++c) {
            const float x = ref[r * d.out_cols() + c];
            NC_CHECK(std::isfinite(x), "nonfinite decode row %d column %d", r, c);
            nonzero |= x != 0;
        }
        NC_CHECK(nonzero, "empty decode row %d", r);
        if (r < d.idx_topk) continue;
        int prev = -1;
        for (int j = 0; j < d.idx_topk; ++j) {
            const int pos = positions[r * d.idx_topk + j];
            NC_CHECK(pos > prev && pos <= r, "invalid selection %d at row %d rank %d", pos, r, j);
            prev = pos;
        }
    }
    NC_ASSERT(positions.back() >= d.idx_topk);

    auto prefill = [&](bool coarse) {
        clear();
        AttbOpts batch;
        batch.part_rows = 16;
        batch.max_pass_rows = 32;
        batch.score_bytes = 1 << 20;
        batch.fused_from = batch.coarse_from = coarse ? 1 : -1;
        AttbProfile profile;
        attnb_set_profile(&profile);
        attnb_dbg_capture_sel(selected);
        attn_prefill(core, qkv, ikw, iq, output, rows, 0, batch);
        attnb_dbg_capture_sel(0);
        attnb_set_profile(nullptr);
        if (coarse) NC_ASSERT(profile.coarse_rows == rows - d.idx_topk);
        const auto actual = download_vec<float>(output, out_words);
        const auto indices = download_vec<int>(selected, sel_words);
        const auto stored = cache();
        for (size_t i = 0; i < bytes.size(); ++i)
            NC_CHECK(bytes[i] == stored[i], "fp8=%d coarse=%d cache byte %zu: %u vs decode %u", fp8, coarse, i, stored[i], bytes[i]);
        for (size_t i = d.idx_topk * d.idx_topk; i < sel_words; ++i)
            NC_CHECK(indices[i] == positions[i], "fp8=%d coarse=%d row %zu rank %zu: %d vs decode %d", fp8, coarse,
                     i / d.idx_topk, i % d.idx_topk, indices[i], positions[i]);
        for (size_t i = 0; i < out_words; ++i)
            NC_CHECK(f32_bits(actual[i]) == f32_bits(ref[i]), "fp8=%d coarse=%d row %zu column %zu: %a vs decode %a",
                     fp8, coarse, i / d.out_cols(), i % d.out_cols(), actual[i], ref[i]);
        printf("[PASS] %s %s: %d dense + %d sparse rows, exact caches, selections and outputs\n",
               fp8 ? "FP8 cache/query" : "FP32", coarse ? "coarse" : "plain", d.idx_topk, rows - d.idx_topk);
    };
    prefill(false);
    if (fp8) prefill(true);
    release(selected);
    release(output);
    release(iq);
    release(ikw);
    release(qkv);
    attn_destroy(core);
    attnb_release_scratch();
}

int main() {
    gpu::init();
    run(false);
    run(true);
    return 0;
}
