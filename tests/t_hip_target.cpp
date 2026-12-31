#include "kernels/gpu/hip_target.h"
#include <cstdio>

using namespace nc::gpu;
static_assert(hip_generation("gfx1100", 32) == 3);
static_assert(hip_generation("gfx1151:xnack-", 32) == 3);
static_assert(hip_generation("gfx1200", 32) == 4);
static_assert(hip_generation("gfx1201:sramecc-:xnack-", 32) == 4);
static_assert(hip_processor("gfx1201:sramecc-:xnack-") == "gfx1201");
static_assert(!hip_generation("gfx1100", 64));
static_assert(!hip_generation("gfx1201", 64));
static_assert(hip_generation("gfx1030", 32) == 2);
static_assert(hip_generation("gfx1030:xnack-", 32) == 2);
static_assert(!hip_generation("gfx1030", 64));
static_assert(!hip_generation("gfx1031", 32));
static_assert(!hip_generation("gfx942", 32));
static_assert(!hip_generation("gfx12", 32));
static_assert(!hip_generation("gfx1100x", 32));
static_assert(!hip_generation("gfx11-0", 32));

int main() { std::puts("HIP wave32 target tests passed"); }
