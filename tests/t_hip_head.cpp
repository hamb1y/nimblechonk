#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "load/dense.h"
#include "kernels/gpu/dflash2_gpu.h"
#include "kernels/gpu/head2.h"
#include "kernels/gpu/small.h"

using namespace nc;

static void check_head() {
    // Nano's full three-warp width; leave a partial row tile at the end.
    constexpr int rows = 1027, cols = 3072;
    std::mt19937 rng(42);
    HostMat h;
    h.rows = rows;
    h.cols = cols;
    h.w.resize(rows * cols * 2);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const u32 bits = rng();
            u16 w = (bits & 0x807f) | ((119 + (bits >> 16) % 7) << 7);
            if (c == 0) w = r < 3 ? 0x4000 : 0x3f80;
            if (c == 1) w = r == 2 ? 0x3f00 : 0x3f80;
            if (c == 31 && r % 7 == 0) w = 0xb380; // exponent outlier for the exception table
            if (c >= 32 && r % 5 == 0) w = (c & 1) ? 0xbf80 : 0x3f80;
            const int offset = 2 * (r * cols + c);
            h.w[offset] = w & 255;
            h.w[offset + 1] = w >> 8;
        }
    }
    gpu::Head2Mat m;
    std::string why;
    if (!gpu::head2_upload(h, m, &why)) die("head2 upload: %s", why.c_str());
    std::vector<float> x(cols), z(rows), upper(rows);
    std::vector<u32> out(gpu::cand_out_bytes(rows) / sizeof(u32));
    const auto xd = gpu::alloc(cols * sizeof(float));
    const auto zd = gpu::alloc(rows * sizeof(float));
    const auto ud = gpu::alloc(rows * sizeof(float));
    const auto scratch = gpu::alloc(gpu::head2_scratch_bytes(rows, rows));
    const auto od = gpu::alloc(gpu::cand_out_bytes(rows));
    auto check = [&](const char* name, float delta) {
        gpu::upload(xd, x.data(), cols * sizeof(float));
        gpu::head2_full(m, xd, zd);
        gpu::head2_select(m, xd, delta, ud, scratch, rows, od, rows);
        gpu::download(z.data(), zd, rows * sizeof(float));
        gpu::download(upper.data(), ud, rows * sizeof(float));
        gpu::download(out.data(), od, gpu::cand_out_bytes(rows));
        const float peak = *std::max_element(z.begin(), z.end());
        if (out[2] || out[0] > rows || out[1] != std::bit_cast<u32>(peak))
            die("%s: status=%u count=%u peak=%g expected=%g", name, out[2], out[0], std::bit_cast<float>(out[1]), peak);
        std::vector<u8> seen(rows);
        for (u32 i = 0; i < out[0]; ++i) {
            const u32 r = out[4 + 2 * i];
            if (r >= rows || seen[r] || out[5 + 2 * i] != std::bit_cast<u32>(z[r]))
                die("%s: invalid, duplicate or inexact candidate %u at %u", name, r, i);
            seen[r] = 1;
        }
        const float cutoff = (peak + delta) - 1e-4f * (1.0f + std::abs(peak) + std::abs(delta));
        for (int r = 0; r < rows; ++r) {
            if (!std::isfinite(upper[r]) || !std::isfinite(z[r]) || upper[r] < z[r])
                die("%s row %d: upper=%a exact=%a", name, r, upper[r], z[r]);
            if (seen[r] != (z[r] >= cutoff))
                die("%s row %d: candidate=%d exact=%a cutoff=%a", name, r, seen[r], z[r], cutoff);
        }
    };
    // Rows 0 and 1 tie; row 2 trails by 2^-13, inside the candidate slack.
    x[0] = 1.0f;
    x[1] = 0x1p-12f;
    check("near tie", 0.0f);
    if (out[0] != 3 || z[0] != 2.0f + x[1] || z[1] != z[0] || z[2] != 2.0f + x[1] / 2)
        die("incorrect near-tie logits or candidate count");
    x[0] = -1.0f;
    check("negative peak", 0.0f);
    for (int c = 0; c < cols; c += 2)
        x[c] = x[c + 1] = (int(rng() % 20001) - 10000) / 10000.0f;
    check("cancelling pairs", -2.0f);
    for (int c = 1; c < cols; c += 2) x[c] = -x[c];
    check("mixed signs", -0.25f);
    for (float& v : x) v = -v;
    check("reversed signs", -1.0f);
    for (auto p : {xd, zd, ud, scratch, od}) gpu::release(p);
    gpu::head2_release(m);
}

static void check_topk() {
    constexpr int batch = 3, vocab = 4099;
    std::vector<float> logits(batch * vocab);
    for (int i = 0; i < vocab; ++i) {
        logits[i] = -1.0f - (i * 37 % 101);
        logits[vocab + i] = -7.0f;
        logits[2 * vocab + i] = float(i % 257) - 128.0f;
    }
    logits[2 * vocab + 2047] = logits[2 * vocab + 2048] = logits.back() = 200.0f;
    const auto d = gpu::alloc(logits.size() * sizeof(float));
    gpu::upload(d, logits.data(), logits.size() * sizeof(float));
    std::vector<int> ids, order(vocab);
    std::vector<float> values;
    for (int k : {1, 7, 64}) {
        gpu::dflash_topk_rows(d, batch, vocab, k, ids, values);
        if (ids.size() != batch * k || values.size() != batch * k) die("top-%d: invalid output size", k);
        for (int b = 0; b < batch; ++b) {
            const float* row = logits.data() + b * vocab;
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int i, int j) {
                return row[i] == row[j] ? i < j : row[i] > row[j];
            });
            for (int j = 0; j < k; ++j) {
                const int p = b * k + j;
                if (ids[p] != order[j] || values[p] != row[order[j]])
                    die("top-%d row %d rank %d: got %d:%g expected %d:%g", k, b, j, ids[p], values[p], order[j], row[order[j]]);
            }
        }
    }
    gpu::release(d);
}

int main() {
    gpu::init();
    check_head();
    check_topk();
    std::puts("HIP head2 and DFlash top-k passed");
    return 0;
}
