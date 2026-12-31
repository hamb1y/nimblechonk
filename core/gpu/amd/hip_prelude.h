#pragma once

namespace nc::gpu {

// HIPRTC supplies the device runtime, vector types and math intrinsics. No SDK headers are needed at JIT time.
inline constexpr char HIP_PRELUDE[] = R"HIP(
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error NimbleChonk requires wave32
#endif

// HIP's _sync overloads require 64-bit masks. On a lockstep wave32, a valid shuffle always reads a participating
// lane, and HIP's native shuffles implement the same subwarp widths and out-of-range rules as CUDA.
#define __shfl_sync(mask, ...)      ((void)(mask), __shfl(__VA_ARGS__))
#define __shfl_up_sync(mask, ...)   ((void)(mask), __shfl_up(__VA_ARGS__))
#define __shfl_down_sync(mask, ...) ((void)(mask), __shfl_down(__VA_ARGS__))
#define __shfl_xor_sync(mask, ...)  ((void)(mask), __shfl_xor(__VA_ARGS__))
#define __ballot_sync(mask, pred)   ((unsigned)__ballot(pred) & (unsigned)(mask))

__device__ __forceinline__ void nc_syncwarp(unsigned = ~0u) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#define __syncwarp nc_syncwarp

__device__ __forceinline__ unsigned nc_reduce_or(unsigned mask, unsigned value) {
    if (mask == ~0u) {
#pragma unroll
        for (int step = 16; step; step >>= 1) value |= __shfl_xor(value, step);
        return value;
    }
    unsigned bits = 0;
    for (; mask; mask &= mask - 1) bits |= __shfl(value, __ffs(mask) - 1);
    return bits;
}
#define __reduce_or_sync nc_reduce_or

// CUDA uses only the low three bits of each nibble. v_perm_b32 takes byte selectors
// and numbers bytes starting at its second operand.
__device__ __forceinline__ unsigned nc_byte_perm(unsigned x, unsigned y, unsigned s) {
    s = (s & 0xffu) | ((s & 0xff00u) << 8);
    s = (s & 0x00070007u) | ((s & 0x00700070u) << 4);
    return __builtin_amdgcn_perm(y, x, s);
}
#define __byte_perm nc_byte_perm
#if defined(__gfx1030__)
__device__ __forceinline__ int nc_dp4a(int a, int b, int c) { return __builtin_amdgcn_sdot4(a, b, c, false); }
#else
// Avoid the gfx10-specific signed dot intrinsic. Accumulate modulo 2^32
// like dp4a.s32.s32, including when the accumulator crosses INT_MAX.
__device__ __forceinline__ int nc_dp4a(unsigned a, unsigned b, unsigned c) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        c += (int)(signed char)(a >> (8*i)) * (int)(signed char)(b >> (8*i));
    return (int)c;
}
#endif
#define __dp4a nc_dp4a
#define __ldcg(ptr) (*(ptr))

// HIPRTC exposes the round-to-nearest operations. The upward-rounded head bounds need the directed OCML
// operations even when Clang omits their wrappers. OCML does not implement sqrt_rtp; a float square is exact
// in double, so only advance a result that rounded down. Use double division for a correctly rounded float quotient.
#define __fadd_ru __ocml_add_rtp_f32
#define __fmul_ru __ocml_mul_rtp_f32
#define __fmaf_ru __ocml_fma_rtp_f32
__device__ __forceinline__ float nc_sqrt_ru(float x) {
    const float r = (float)__builtin_sqrt((double)x);
    return (double)r * r < (double)x ? __uint_as_float(__float_as_uint(r) + 1u) : r;
}
#define __fsqrt_ru nc_sqrt_ru
__device__ __forceinline__ float nc_div_rn(float x, float y) { return (float)((double)x / (double)y); }
#define __fdiv_rn nc_div_rn

typedef _Float16 nc_half2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float nc_half_float(unsigned short bits) { return (float)__builtin_bit_cast(_Float16, bits); }
__device__ __forceinline__ unsigned nc_float2_half2(float lo, float hi) {
    const nc_half2 pair = {(_Float16)lo, (_Float16)hi};
    return __builtin_bit_cast(unsigned, pair);
}
__device__ __forceinline__ unsigned nc_hfma2(unsigned a, unsigned b, unsigned c) {
    const nc_half2 pair = __builtin_elementwise_fma(__builtin_bit_cast(nc_half2, a), __builtin_bit_cast(nc_half2, b),
                                                    __builtin_bit_cast(nc_half2, c));
    return __builtin_bit_cast(unsigned, pair);
}
__device__ __forceinline__ unsigned nc_hadd2(unsigned a, unsigned b) {
    const nc_half2 pair = __builtin_bit_cast(nc_half2, a) + __builtin_bit_cast(nc_half2, b);
    return __builtin_bit_cast(unsigned, pair);
}

// Doorbells and payloads can be shared with the CPU, not just other workgroups on this device.
template <class NcT> __device__ __forceinline__ NcT nc_load_acquire(const NcT* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
template <class NcT> __device__ __forceinline__ NcT nc_load_relaxed(const NcT* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
template <class NcT> __device__ __forceinline__ void nc_store_release(NcT* p, NcT v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
template <class NcT> __device__ __forceinline__ void nc_store_relaxed(NcT* p, NcT v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// wall_clock64 is independent of core frequency. Split whole milliseconds before scaling to avoid overflow.
__device__ __forceinline__ unsigned long long nc_time_ns() {
    constexpr unsigned long long khz = NC_WALL_CLOCK_KHZ;
    const unsigned long long ticks = wall_clock64();
    if constexpr (1000000 % khz == 0) return ticks * (1000000 / khz);
    return (ticks / khz) * 1000000 + (ticks % khz) * 1000000 / khz;
}
__device__ __forceinline__ void __nanosleep(unsigned ns) {
    const unsigned long long ticks = (ns * (unsigned long long)NC_WALL_CLOCK_KHZ + 999999) / 1000000;
    const unsigned long long start = wall_clock64();
    while ((unsigned long long)wall_clock64() - start < ticks) __builtin_amdgcn_s_sleep(1);
}
)HIP";

} // namespace nc::gpu
