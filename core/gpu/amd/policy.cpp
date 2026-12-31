#include "gpu/policy.h"
#include "engine/engine.h"
#include <algorithm>
#include "gpu/kernels/attn.h"

namespace nc::gpu {
bool supports_graphs() { return false; }

void configure_engine(EngineOptions& eo, int experts, bool graphs) {
    // An explicit count is still subject to the card's free memory, reserve and --vram-gb.
    if (experts >= 0) eo.vram_slots_max = std::min(eo.vram_slots_max, experts);
    eo.vram_headroom = std::max(eo.vram_headroom, eo.vram_floor);
    eo.expert_tail = 3;      // stream/event overlap; the two-row tail and chained gates require CUDA graphs
    eo.graphs = eo.chain_gates = false;
    (void)graphs;
}

double host_kv_reserve_gib(Engine& eng, const EngineOptions& eo) {
    // Each growing host cache is replaced before its old allocation can be freed. Leave room for
    // the remaining rows and one overlapping allocation. Fixed-size caches are already resident.
    size_t host_growth = 0, largest_cache = 0;
    if (eo.kv_host_kv && eo.kv_fp8 && eng.kv_progressive()) {
        const size_t rows = (size_t)std::max(0, eo.max_ctx - eng.kv_capacity());
        for (const auto* att : eng.attn_cores()) {
            const size_t stride = gpu::attn_kv8_stride(att);
            host_growth += rows * stride;
            largest_cache = std::max(largest_cache, (size_t)eo.max_ctx * stride);
        }
    }
    return (double)(host_growth + largest_cache) / 1073741824.0;
}

IngestLimits ingest_limits(double requested, double hard_floor) {
    // Pinned staging buffers cannot be reclaimed during ingest.
    return {std::max(requested, hard_floor), hard_floor, hard_floor};
}
}
