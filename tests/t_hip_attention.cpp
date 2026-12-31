// Compare layer-major ingestion with one-token decode across the dense/sparse transition.
#include "kernels/gpu/attnb.h"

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

static void progressive_cache(int max_ctx) {
    constexpr AttDims d{4096, 16, 256, 4, 128, 2048, 1e-6f};
    constexpr int split = 27182, prompt = 53106;
    const auto baseline = device_bytes();
    AttOpts opts;
    opts.grow = opts.fp8 = opts.fp8_query = true;
    AttCore* core = attn_create(d, std::vector<float>(d.dim, 1), std::vector<float>(d.dim),
                                std::vector<float>(d.idx_dim, 1), std::vector<float>(d.idx_dim), max_ctx, opts);
    NC_ASSERT(attn_progressive(core));
    const auto layout = attn_cache_layout(core);
    NC_ASSERT(layout.n_arrays == 2 && layout.stride[0] == 516 && layout.stride[1] == 132);
    const auto fixed = device_bytes() - attn_bytes_committed(core);
    auto check_size = [&](int len, size_t bytes) {
        const int cap = attn_capacity(core);
        NC_ASSERT(attn_len(core) == len && len <= cap && cap <= max_ctx);
        NC_ASSERT(attn_reserve_bytes(core, cap) == 0);
        if (cap < max_ctx) NC_ASSERT(attn_reserve_bytes(core, cap + 1) > 0);
        NC_ASSERT(bytes >= cap * layout.bytes_per_token);
        NC_ASSERT(attn_bytes_committed(core) == bytes && device_bytes() == fixed + bytes);
    };
    auto grow = [&](int len) {
        const int pos = attn_len(core);
        const size_t bytes = attn_bytes_committed(core) + attn_reserve_bytes(core, len);
        attn_begin_append(core, pos, len - pos);
        check_size(len, bytes);
    };

    // Exercise the actual append reservations, but touch only marked rows of each array.
    auto mark = [&](int row, u8 tag) {
        for (int a = 0; a < layout.n_arrays; ++a)
            fill8(attn_array_ptr(core, a) + row * layout.stride[a], tag + a, layout.stride[a]);
    };
    std::vector<u8> data(layout.bytes_per_token);
    auto check = [&](int row, u8 tag) {
        void* dst[] = {data.data(), data.data() + layout.stride[0]};
        attn_export(core, row, 1, dst);
        for (size_t i = 0; i < data.size(); ++i) {
            const int expected = tag + (i >= layout.stride[0]);
            NC_CHECK(data[i] == expected, "max_ctx=%d row %d cache byte %zu: got %d, expected %d",
                     max_ctx, row, i, data[i], expected);
        }
    };

    grow(split);
    const size_t split_bytes = attn_bytes_committed(core);
    const int edge = attn_capacity(core); // first row that needs more device memory
    NC_ASSERT(split < edge && edge < prompt - 1);
    mark(0, 10);
    mark(split - 1, 20);
    grow(prompt);
    const size_t prompt_bytes = attn_bytes_committed(core);
    NC_ASSERT(prompt_bytes > split_bytes);
    mark(split, 30);
    mark(edge, 40);
    mark(prompt - 1, 50);
    check(0, 10);
    check(split - 1, 20);
    check(split, 30);
    check(edge, 40);
    check(prompt - 1, 50);

    // Fresh tags make stale data from a previous allocation visible on every regrowth.
    constexpr int cycles = 16;
    for (int cycle = 0; cycle < cycles; ++cycle) {
        attn_truncate(core, split);
        attn_trim(core, split);
        check_size(split, split_bytes);
        NC_ASSERT(attn_capacity(core) == edge);
        check(0, 10);
        check(split - 1, 20);
        grow(prompt);
        NC_ASSERT(attn_bytes_committed(core) == prompt_bytes);
        const u8 tag = 60 + 4 * cycle;
        mark(edge, tag);
        mark(prompt - 1, tag + 2);
        check(0, 10);
        check(split - 1, 20);
        check(edge, tag);
        check(prompt - 1, tag + 2);
    }

    // One layer at 1M rows needs 648 MiB of cache; read back only one row at a time.
    grow(max_ctx);
    mark(max_ctx - 1, 200);
    check(max_ctx - 1, 200);
    check(0, 10);
    check(split - 1, 20);
    check(edge, 60 + 4 * (cycles - 1));
    check(prompt - 1, 62 + 4 * (cycles - 1));
    attn_destroy(core);
    NC_ASSERT(device_bytes() == baseline);
    printf("[PASS] progressive FP8 cache: max_ctx=%d, split growth, trim and regrowth\n", max_ctx);
}

int main() {
    gpu::init();
    run(false);
    run(true);
    progressive_cache(1048576);
    progressive_cache(57013); // last KV row lies in a partial final chunk
    return 0;
}
