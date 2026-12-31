#pragma once
#include <string_view>

namespace nc::gpu::rdna3 {
constexpr bool matches(std::string_view id) { return id.starts_with("gfx11"); }
inline constexpr auto name = "rdna3";
inline constexpr auto define = "NC_GPU_ARCH_RDNA3=1";
}
