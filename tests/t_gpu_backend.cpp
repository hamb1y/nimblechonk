// Exercise the selected backend before any driver or model initialization.
#include "engine/engine.h"
#include "gpu/policy.h"
#include "gpu/graph.h"
#include <string_view>

int main(int argc, char** argv) {
    using namespace nc;
    if (argc != 2) return 1;
    const bool amd = std::string_view(argv[1]) == "amd";
    if (!amd && std::string_view(argv[1]) != "nvidia") return 1;
    NC_CHECK(gpu::supports_graphs() == !amd, "unexpected graph capability");
    EngineOptions eo;
    eo.vram_slots = -1;
    eo.vram_slots_max = 8;
    eo.vram_headroom = 10;
    eo.vram_floor = 20;
    gpu::configure_engine(eo, 12, true);
    NC_CHECK(eo.graphs == !amd && eo.chain_gates == !amd, "graph policy");
    NC_CHECK(eo.expert_tail == (amd ? 3 : 7), "expert tail");
    NC_CHECK(eo.vram_slots == (amd ? -1 : 12) && eo.vram_slots_max == 8, "explicit expert count");
    NC_CHECK(eo.vram_headroom == (amd ? 20 : 10), "VRAM floor");
    const auto limits = gpu::ingest_limits(1.0, 2.0);
    NC_CHECK(limits.initial == (amd ? 2.0 : 0.75), "initial RAM reserve");
    NC_CHECK(limits.minimum == (amd ? 2.0 : 0.75), "minimum RAM");
    NC_CHECK(limits.retry == (amd ? 2.0 : 0.35), "retry RAM reserve");
    if (amd) {
        gpu::configure_engine(eo, 4, false);
        NC_CHECK(eo.vram_slots_max == 4, "explicit expert cap");
        std::string why;
        NC_CHECK(!gpu::graphs_available(&why) && !why.empty(), "missing graph fallback");
        gpu::GraphScope scope(true, 0);
        NC_CHECK(!gpu::graph_open(), "unexpected capture on eager backend");
    }
    NC_CHECK(!gpu::is_init(), "policy must not initialize the GPU");
}
