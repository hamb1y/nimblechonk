#pragma once
#include <cstddef>

namespace nc::gpu::traits {
inline constexpr int MH_GROUPS[] = {4, 2};
inline constexpr int MX_BN = 128, MX_UJ = 32, SEL_THREADS = 1024;
// The last pass prefetches beyond the decoded matrix.
inline constexpr std::size_t MX_PAD = 65536, PF_BUFFERS = 2;
inline constexpr bool wide_attention = true;
}
