#pragma once
#include <cstddef>

namespace nc::gpu::traits {
// Keep the decoded tile within 32 KiB LDS and avoid the 32-wave attention path.
inline constexpr int MH_GROUPS[] = {1};
inline constexpr int MX_BN = 64, MX_UJ = 8, SEL_THREADS = 256;
inline constexpr std::size_t MX_PAD = 0, PF_BUFFERS = 1;
inline constexpr bool wide_attention = false;
}
