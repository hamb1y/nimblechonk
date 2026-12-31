#include "gpu/policy.h"
#include "engine/engine.h"
#include <algorithm>

namespace nc::gpu {
bool supports_graphs() { return true; }

void configure_engine(EngineOptions& eo, int experts, bool graphs) {
    if (experts >= 0) eo.vram_slots = experts;
    eo.expert_tail = 7;
    eo.graphs = graphs;
    eo.chain_gates = true;
    eo.gpu_ahead = 21;
    eo.gpu_ahead_mix_mb = 24;
    eo.gpu_ahead_min_cpu = 6;
    eo.gpu_reader_mb = 24;
}

double host_kv_reserve_gib(Engine&, const EngineOptions& eo) {
    return eo.kv_host_kv ? 0.75 : 0.0;
}

IngestLimits ingest_limits(double requested, double hard_floor) {
    return {std::min(requested, 0.75), std::min(0.75, hard_floor), 0.35};
}
}
