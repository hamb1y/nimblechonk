// Real-device parity for the staged GDP scan and the mapped MoE doorbell.
#include "gpu/kernels/gdp.h"
#include "gpu/kernels/small.h"

#include <atomic>

using namespace nc;
using namespace nc::gpu;

static std::vector<float> values(size_t n, u32 seed) {
    std::vector<float> v(n);
    for (float& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = (int(seed >> 16) - 32768) / 32768.0f;
    }
    return v;
}

static void test_gdp() {
    constexpr GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    constexpr int rows = 17;
    // Two four-token batches per scratch chunk, then a single-token tail.
    gdp_prefill_tune(2, 0, 4);
    auto* core = gdp_create(d, values(d.channels() * d.conv, 1), std::vector<float>(d.heads, -0.25f),
                            values(d.heads, 2), values(d.out_cols(), 3));
    NC_ASSERT(gdp_prefill_variant(core) == 2);
    const auto qkvg = upload_new(values(rows * d.qkvg_cols(), 4)), db = upload_new(values(rows * d.db_cols(), 5));
    const size_t outputs = rows * d.out_cols(), state = gdp_state_floats(core);
    const auto initial = upload_new(values(state, 6)); // nonzero recurrent state and all three history frames
    const auto result = alloc_n<float>(outputs + state);
    const size_t bytes = 8 * gdp_prefill_bytes_per_token(core);
    const auto scratch = alloc(bytes);
    auto run = [&](bool staged) {
        gdp_load(core, initial);
        fill8(result, 0xff, (outputs + state) * sizeof(float));
        if (staged) {
            gdp_prefill(core, qkvg, db, result, rows, scratch, bytes);
        } else {
            for (int r = 0; r < rows; ++r) {
                const size_t offset = r * sizeof(float);
                gdp_step(core, qkvg + offset * d.qkvg_cols(), db + offset * d.db_cols(),
                         result + offset * d.out_cols(), 1);
            }
        }
        gdp_save(core, result + outputs * sizeof(float));
        return download_vec<float>(result, outputs + state);
    };
    const auto decode = run(false), prefill = run(true);
    for (size_t i = 0; i < decode.size(); ++i)
        NC_CHECK(std::isfinite(decode[i]) && f32_bits(prefill[i]) == f32_bits(decode[i]),
                 "GDP %s[%zu]: staged %a vs decode %a", i < outputs ? "output" : "state",
                 i < outputs ? i : i - outputs, prefill[i], decode[i]);
    release(scratch);
    release(result);
    release(initial);
    release(db);
    release(qkvg);
    gdp_destroy(core);
    printf("[PASS] GDP staged prefill: exact Nano outputs, state and convolution history\n");
}

static void test_doorbell() {
    constexpr int n = 768;
    constexpr float w[] = {0.25f, 0.75f}, eps = 1e-5f;
    dptr yc, flags;
    auto* cpu = (float*)alloc_mapped(2 * n * sizeof(float), &yc);
    auto* host = (u32*)alloc_mapped(3 * sizeof(u32), &flags);
    const Bell bell{flags, alloc_n<u32>(3), flags + sizeof(u32), 100, 0};
    std::vector<float> device(2 * n), sum(n);
    float ss = 0;
    for (int i = 0; i < n; ++i) {
        cpu[i] = float(i % 7 - 3);
        cpu[n + i] = 0;
        device[n + i] = float(i % 5 - 2);
        sum[i] = w[0] * cpu[i] + w[1] * device[n + i];
        ss += sum[i] * sum[i]; // dyadic inputs: exact in any reduction order
    }
    const float scale = 1.0f / std::sqrt(ss / n + eps);
    const auto yg = upload_new(device), z = alloc_n<float>(2 * n), y = z + n * sizeof(float);
    std::atomic_ref<u32>(host[0]).store(17, std::memory_order_release);
    for (u32 want : {17u, 18u}) { // never publish 18
        const bool open = want == 17;
        host[1] = host[2] = ~0u;
        fill8(bell.run_d, 0xff, 3 * sizeof(u32));
        fill8(z, 0xff, 2 * n * sizeof(float));
        moe_sum_rmsnorm_gated(yg, yc, 2, w, 2, 0, z, y, n, eps, bell, want, flags + 2 * sizeof(u32));
        flush();
        spin_u32(host + 1, 2 * want + !open);
        NC_ASSERT(host[2] != ~0u && (open || host[2] >= bell.limit_us));
        u32 run;
        download(&run, bell.run_d, sizeof(run));
        NC_CHECK(run == u32(open), "doorbell %u: run=%u", want, run);
        const auto out = download_vec<float>(z, 2 * n);
        for (int i = 0; i < n; ++i) {
            if (open)
                NC_CHECK(out[i] == sum[i] && std::fabs(out[n + i] - sum[i] * scale) < 1e-6f,
                         "doorbell column %d: sum %g, normalized %g", i, out[i], out[n + i]);
            else
                NC_CHECK(f32_bits(out[i]) == ~0u && f32_bits(out[n + i]) == ~0u,
                         "timed-out gate wrote column %d", i);
        }
    }
    release(z);
    release(yg);
    release(bell.run_d);
    free_pinned(host);
    free_pinned(cpu);
    printf("[PASS] mapped MoE doorbell: prepublished rows and timeout without writes\n");
}

int main() {
    gpu::init();
    test_gdp();
    test_doorbell();
    return 0;
}
