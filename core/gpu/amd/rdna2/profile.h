#pragma once
#include <string_view>

namespace nc::gpu::rdna2 {
constexpr bool matches(std::string_view id) { return id == "gfx1030"; }
inline constexpr auto name = "rdna2";
inline constexpr auto define = "NC_GPU_ARCH_RDNA2=1";
}
