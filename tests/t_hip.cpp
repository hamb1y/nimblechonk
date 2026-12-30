// t_hip.cpp — exercise the same runtime compiler, device prelude and queues as the engine.
#include "kernels/gpu/cuda.h"

#include <atomic>
#include <bit>
#include <iterator>
#include <thread>

using namespace nc;

static const char* const source = R"HIP(
#ifndef NC_HIP
#error HIP runtime compilation must define NC_HIP
#endif

extern "C" __global__ void primitives(const unsigned* src, unsigned* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = i & 31;
    const unsigned mask = 0xffffffffu, a = src[i], b = src[i ^ 1];
    dst += i * TEST_STRIDE;
    dst[0] = __dp4a((int)a, (int)b, i - 70);
    dst[1] = __byte_perm(a, b, a >> 8);

    const float x = 8.0f + ((int)(a & 127) - 64) / 256.0f;
    const float y = -4.0f + ((int)(b & 127) - 64) / 512.0f;
    const unsigned pair = nc_float2_half2(x, y);
    const unsigned mul = nc_float2_half2(7.9921875f, -1.25f);
    dst[2] = pair;
    dst[3] = __float_as_uint(nc_half_float((unsigned short)(pair >> 16)));
    dst[4] = nc_hadd2(pair, mul);
    dst[5] = nc_hfma2(pair, mul, nc_float2_half2(-64.0f, -1.5f));

    dst[6] = warpSize;
    dst[7] = __shfl_sync(mask, a, 13);
    dst[8] = __shfl_up_sync(mask, a, 3);
    dst[9] = __shfl_down_sync(mask, a, 5);
    const unsigned long long key = ((unsigned long long)a << 32) | b;
    const unsigned long long other = __shfl_xor_sync(mask, key, 19);
    dst[10] = (unsigned)other;
    dst[11] = (unsigned)(other >> 32);
    dst[12] = __ballot_sync(mask, a >> 31);
    dst[13] = __reduce_or_sync(mask, (a & 1u) << (lane ^ 7));
    __shared__ unsigned scratch[64];
    scratch[threadIdx.x] = a;
    __syncwarp();
    dst[14] = scratch[threadIdx.x ^ 15];
}

// Only the flags synchronize the two processors. Keep the four words on separate cache lines.
extern "C" __global__ void mailbox(unsigned* flags, float* data, unsigned rounds) {
    nc_store_release(flags + 16, 0u);
    for (unsigned seq = 1; seq <= rounds; ++seq) {
        const unsigned long long start = nc_time_ns();
        while (nc_load_acquire(flags) != seq) {
            if (nc_time_ns() - start > 10000000000ull) return; // don't strand a wave on failure
        }
        nc_store_relaxed(data + 16, nc_load_relaxed(data) * -2.0f + (float)seq);
        nc_store_release(flags + 16, seq);
    }
}

extern "C" __global__ void swap_boundary(unsigned* p) {
    const unsigned x = p[0];
    p[0] = p[1];
    p[1] = x;
}
)HIP";

static constexpr const char* fields[] = {
    "dp4a", "byte_perm", "half2", "half_float", "hadd2", "hfma2", "warpSize", "shfl",
    "shfl_up", "shfl_down", "shfl_xor.lo", "shfl_xor.hi", "ballot", "reduce_or", "syncwarp"
};

static u32 half2(float lo, float hi) {
    return std::bit_cast<u16>((_Float16)lo) | (u32(std::bit_cast<u16>((_Float16)hi)) << 16);
}

static void compare_lane(const u32* src, const u32* got, int i) {
    const int base = i & ~31, lane = i & 31;
    const u32 a = src[i], b = src[i ^ 1];
    const u32 s = a >> 8;
    int dot = i - 70;
    u32 perm = 0, ballot = 0, reduced = 0;
    for (int j = 0; j < 4; ++j) {
        dot += int(int8_t(a >> (8 * j))) * int(int8_t(b >> (8 * j)));
        const int index = (s >> (4 * j)) & 7; // __byte_perm ignores bit 3 of each selector nibble.
        const u32 byte = ((index < 4 ? a : b) >> (8 * (index % 4))) & 255;
        perm |= byte << (8 * j);
    }
    for (int j = 0; j < 32; ++j) {
        if (src[base + j] & 0x80000000u) ballot |= 1u << j;
        if (src[base + j] & 1) reduced |= 1u << (j ^ 7);
    }
    const float x = (_Float16)(8.0f + (int(a & 127) - 64) / 256.0f);
    const float y = (_Float16)(-4.0f + (int(b & 127) - 64) / 512.0f);
    const u32 expected[] = {
        u32(dot), perm, half2(x, y), f32_bits(y), half2(x + 7.9921875f, y - 1.25f),
        half2(x * 7.9921875f - 64.0f, y * -1.25f - 1.5f), 32, src[base + 13],
        src[lane >= 3 ? i - 3 : i], src[lane < 27 ? i + 5 : i], src[i ^ 19 ^ 1], src[i ^ 19],
        ballot, reduced, src[i ^ 15]
    };
    static_assert(std::size(expected) == std::size(fields));
    for (size_t j = 0; j < std::size(fields); ++j)
        NC_CHECK(got[j] == expected[j], "%s at thread %d: got %08x, expected %08x", fields[j], i, got[j], expected[j]);
}

static void test_streams(gpu::Module* module) {
    constexpr int n = 128;
    constexpr size_t in_bytes = n * sizeof(u32), words = n * std::size(fields) + 2, out_bytes = words * sizeof(u32);
    auto kernel = gpu::function(module, "primitives");
    auto* src = (u32*)gpu::alloc_pinned(in_bytes);
    auto* result = (u32*)gpu::alloc_pinned(out_bytes);
    for (u32 i = 0; i < n; ++i) src[i] = (i + 29) * 0x9e3779b9u;
    src[0] = 0x807fff42u; // (8 + 1/128) * (8 - 1/128) - 64 distinguishes fused from rounded multiply
    src[1] = 0x80ff7f41u;
    const u64 baseline = gpu::device_bytes();
    auto staging = gpu::try_alloc(in_bytes);
    NC_ASSERT(staging);
    auto input = gpu::alloc(in_bytes), output = gpu::alloc(out_bytes), body = output + sizeof(u32);
    NC_ASSERT(gpu::device_bytes() == baseline + 2 * in_bytes + out_bytes);
    auto transfer = gpu::stream_create(), compute = gpu::stream_create();
    auto ready = gpu::event_create(), calculated = gpu::event_create(), received = gpu::event_create(true);
    {
        gpu::StreamScope scope(transfer);
        gpu::fill8(output, 0xa5, out_bytes);
        gpu::upload_async(staging, src, in_bytes);
        gpu::copy(input, staging, in_bytes);
        gpu::record(ready);
        {
            gpu::StreamScope inner(compute);
            gpu::stream_wait(compute, ready);
            gpu::launch1(kernel, n / 64, 64, input, body);
            gpu::record(calculated);
        }
        NC_ASSERT(gpu::current_stream() == transfer);
        gpu::stream_wait(transfer, calculated);
        gpu::download_async(result, output, out_bytes);
        gpu::record(received);
    }
    NC_ASSERT(!gpu::current_stream());
    gpu::event_wait(received);
    NC_ASSERT(gpu::event_done(received) && gpu::event_done(calculated) && gpu::event_done(ready));
    NC_ASSERT(result[0] == 0xa5a5a5a5u && result[words - 1] == 0xa5a5a5a5u);
    for (int i = 0; i < n; ++i) compare_lane(src, result + 1 + i * std::size(fields), i);
    gpu::event_destroy(received);
    gpu::event_destroy(calculated);
    gpu::event_destroy(ready);
    gpu::stream_destroy(compute);
    gpu::stream_destroy(transfer);
    gpu::release(output);
    gpu::release(input);
    gpu::release(staging);
    gpu::free_pinned(result);
    gpu::free_pinned(src);
    NC_ASSERT(gpu::device_bytes() == baseline);
    printf("[PASS] HIPRTC primitives, wave32, stream dependencies and memory lifecycle\n");
}

static void test_mailbox(gpu::Module* module) {
    auto kernel = gpu::function(module, "mailbox");
    gpu::dptr flags;
    auto* host = (u32*)gpu::alloc_mapped(256, &flags);
    auto data = flags + 128;
    auto* payload = (float*)(host + 32);
    host[0] = 0;
    host[16] = ~0u;
    u32 rounds = 32;
    // Respond from another thread so that even a blocking launch can make progress. No stream
    // synchronization or copy between handshakes can hide a missing system-scope fence.
    std::thread responder([&] {
        gpu::spin_u32(host + 16, 0);
        for (u32 seq = 1; seq <= rounds; ++seq) {
            const float value = float(seq * seq) + 0.25f;
            std::atomic_ref<float>(payload[0]).store(value, std::memory_order_relaxed);
            std::atomic_ref<u32>(host[0]).store(seq, std::memory_order_release);
            gpu::spin_u32(host + 16, seq);
            const float reply = std::atomic_ref<float>(payload[16]).load(std::memory_order_relaxed);
            NC_CHECK(reply == value * -2.0f + seq, "mapped reply %u: got %g for input %g", seq, reply, value);
        }
    });
    gpu::launch1(kernel, 1, 1, flags, data, rounds);
    gpu::flush();
    responder.join();
    gpu::sync();
    gpu::free_pinned(host);
    printf("[PASS] mapped host/device publish and consume\n");
}

static void test_vmm(gpu::Module* module) {
    const size_t g = gpu::vmm_granularity();
    if (!gpu::vmm_available()) {
        NC_ASSERT(g == 0);
        printf("[SKIP] VMM unavailable on this device/driver\n");
        return;
    }
    NC_ASSERT(g >= sizeof(u32) && g % sizeof(u32) == 0);
    auto kernel = gpu::function(module, "swap_boundary");
    const u64 baseline = gpu::device_bytes();
    auto p = gpu::vmm_reserve(2 * g), edge = p + g - sizeof(u32);
    NC_ASSERT(p && p % g == 0 && gpu::device_bytes() == baseline);
    const u64 first = gpu::vmm_commit(p, g);
    NC_ASSERT(first && gpu::device_bytes() == baseline + g);
    const u32 a = 0x31415926u, b = 0xfedcba98u;
    gpu::upload(edge, &a, sizeof(a));
    const u64 second = gpu::vmm_commit(p + g, g);
    NC_ASSERT(second && gpu::device_bytes() == baseline + 2 * g);
    gpu::upload(p + g, &b, sizeof(b));
    gpu::launch1(kernel, 1, 1, edge);
    gpu::sync();
    u32 got;
    gpu::download(&got, p + g, sizeof(got));
    NC_ASSERT(got == a);
    gpu::vmm_decommit(p + g, g, second);
    NC_ASSERT(gpu::device_bytes() == baseline + g);
    gpu::download(&got, edge, sizeof(got));
    NC_ASSERT(got == b);
    gpu::vmm_decommit(p, g, first);
    gpu::vmm_unreserve(p, 2 * g);
    NC_ASSERT(gpu::device_bytes() == baseline);
    printf("[PASS] VMM growth, cross-mapping kernel access and decommit\n");
}

int main() {
    gpu::init();
    printf("HIP device: %s\n", gpu::device_name());
    auto* module = gpu::compile("t_hip", source, {strf("TEST_STRIDE=%zu", std::size(fields))});
    test_streams(module);
    test_mailbox(module);
    test_vmm(module);
    return 0;
}
