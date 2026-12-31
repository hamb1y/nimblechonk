#pragma once
#include <string_view>

namespace nc::gpu::rdna4 {
constexpr bool matches(std::string_view id) { return id.starts_with("gfx12"); }
inline constexpr auto name = "rdna4";
inline constexpr auto define = "NC_GPU_ARCH_RDNA4=1";
}
