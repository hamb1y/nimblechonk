#pragma once

namespace nc {
class Engine;
struct EngineOptions;
namespace gpu {
bool supports_graphs();
void configure_engine(EngineOptions& options, int experts, bool graphs);
double host_kv_reserve_gib(Engine& engine, const EngineOptions& options);
}
}
