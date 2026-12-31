// HIP launches eagerly. Scopes keep the same lifetime as the shared caller.
#include "gpu/graph.h"

namespace nc::gpu {
GraphTune graph_tune;
bool graphs_available(std::string* why) {
    if (why) *why = "graph replay is unavailable on HIP";
    return false;
}
GraphStats graph_stats() { return {}; }
void graphs_clear(bool) {}
bool graph_take(Fn, u32, u32, u32, u32, u32, u32, u32, void**) { return false; }
void graph_cut() {}
GraphScope::GraphScope(bool, u32) : mine(false) {}
GraphScope::~GraphScope() = default;
void graph_key(u32) {}
bool graph_open() { return false; }
GraphPause::GraphPause(bool) : was(false) {}
GraphPause::~GraphPause() = default;
void graph_fork() {}
void graph_join() {}
GraphSide::GraphSide(Side) {}
GraphSide::~GraphSide() = default;
GraphAside::GraphAside(bool) {}
GraphAside::~GraphAside() = default;
}
