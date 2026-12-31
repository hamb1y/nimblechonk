#pragma once

namespace nc {
class Engine;
struct EngineOptions;
namespace gpu {
bool supports_graphs();
void configure_engine(EngineOptions& options, int experts, bool graphs);
double host_kv_reserve_gib(Engine& engine, const EngineOptions& options);
struct IngestLimits { double initial, minimum, retry; };
IngestLimits ingest_limits(double requested, double hard_floor);
}
}
