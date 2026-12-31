# GPU backends

CMake selects the operating system and GPU independently. Each executable links one GPU implementation through `cmake/Gpu.cmake`. The default is NVIDIA CUDA on Linux or [Windows](WINDOWS.md). Use a separate build directory and `-DNC_HIP=ON` for [experimental Linux HIP](hip.md).

| Path under `core/gpu/` | Responsibility |
| --- | --- |
| `backend.h` | Device discovery, runtime compilation, worker contexts, streams, allocation and launch queries |
| `dispatch.h` | Capabilities and tuning for the initialized device |
| `memory.h`, `driver.h` | Shared VRAM budgeting and the private driver hooks for physical readings |
| `policy.h` | Engine settings, graph support and reserves for ingest and KV growth |
| `kernels/` | Shared launch code and device sources. HIPRTC defines `NC_HIP` inside device programs. |
| `nvidia/` | CUDA driver, NVRTC, NVML, graph replay and Ampere through Blackwell profiles |
| `amd/` | HIP, HIPRTC, eager launches and wave32 profiles for gfx1030, gfx11 and gfx12 |

Keep vendor headers inside their respective backend. Shared launch code includes the selected private `kernel_traits.h` and consults the active profile for device capabilities. A new architecture needs a target check and a profile before enabling specialized kernels.

Run `ctest --test-dir build -LE network --output-on-failure` for offline checks. The gpu_backend test checks the selected policy without opening a device. Driver initialization, kernel launches and greedy token parity require separate hardware runs.
