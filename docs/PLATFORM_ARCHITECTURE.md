# NimbleChonk Platform Architecture & v1.3 Cleanup

This document describes the cross-platform OS abstraction layer (`core/platform/`) introduced on `feat/v1.3-cleanup` to replace the legacy Linux Win32-emulation shims (`windows.h`, `win_compat.cpp`, `bcrypt.h`, `psapi.h`, `shellapi.h`, `crt_compat.h`) and remove dead legacy subsystems (`dflash2`, `expfile` v1, and `npz`).

---

## 1. Design Principles

1. **Zero Win32 shims in `core/` or `handling/`.** Platform-specific headers (`<windows.h>`, `<bcrypt.h>`, `<psapi.h>`, `<shellapi.h>`, `<liburing.h>`, `<dlfcn.h>`, `<sys/mman.h>`) are strictly isolated inside `core/platform/win32/` and `core/platform/linux/`.
2. **Explicit OS backends compiled via CMake.** `CMakeLists.txt` builds a static library target `nc_platform` from either `core/platform/linux/*.cpp` (linking `pthread`, `dl`, `uring`) or `core/platform/win32/*.cpp` (linking `bcrypt`, `shell32`).
3. **Zero hot-path overhead on Linux.** Direct-I/O split reads (`core/tier/tier.cpp`, `core/prefill/pf_io.cpp`) submit all pieces in a **single `io_uring_submit` syscall** via `AsyncIoQueue::submit_batch()`, eliminating the per-piece `ReadFile` emulation overhead of the legacy shim.
4. **Minimal merge footprint in `handling/`.** `handling/api/http_server.cpp` changed by a single line (`#include <windows.h>` → `#include "platform/cpu.h"`) with an inline `nc_platform_unpin_thread()` forwarding shim in `core/platform/cpu.h` so parallel branches (`feat/v1.3-handling-libs`) merge cleanly.

---

## 2. `core/platform/` Module Map

All public symbols live in namespace `nc::plat` (`core/platform/platform.h` is the umbrella header).

| Header | Lines | Responsibility | Linux Backend (`core/platform/linux/`) | Win32 Backend (`core/platform/win32/`) |
| :--- | ---: | :--- | :--- | :--- |
| `platform.h` | 21 | Umbrella include + `last_error()` / `error_string()` | `cpu_linux.cpp` (`errno` + `strerror_r`) | `cpu_win32.cpp` (`GetLastError` + `FormatMessageA`) |
| `io.h` | 130 | Direct-I/O `FileHandle`, positional `pread_exact`/`pwrite_exact`, batched `AsyncIoQueue`, `set_rt_io_thread()` | `io_linux.cpp` (777 lines): `O_DIRECT` + buffered `fd_buf` fallback + `liburing` batched SQE submission + bounded CQE reaper pinned to core 0 (optional `SCHED_FIFO` prio 10) + 4-thread seccomp fallback pool | `io_win32.cpp` (425 lines): `CreateFileW` (`FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED`), `ReOpenFile`, `SetFileInformationByHandle` (`IoPriorityHintLow`), IOCP completion port |
| `mem.h` | 51 | Virtual/hugepage allocation (`vm_alloc`/`vm_free`/`vm_decommit`), RAM pinning (`vm_lock`/`vm_unlock`), aligned heap, working-set quota, system & process RAM queries | `mem_linux.cpp` (153 lines): `mmap` + `MADV_HUGEPAGE` ($\ge 2$ MiB), best-effort `mlock` + `MADV_WILLNEED`, `posix_memalign`, `/proc/meminfo` & `/proc/self/status` | `mem_win32.cpp` (105 lines): `VirtualAlloc`/`VirtualFree`, `VirtualLock`/`VirtualUnlock`, `_aligned_malloc`, `Get/SetProcessWorkingSetSize`, `GlobalMemoryStatusEx`, `K32GetProcessMemoryInfo` |
| `cpu.h` | 122 | Physical core & hybrid P/E-core enumeration, process/thread affinity, `unpin_current_thread()`, monotonic clock, `sleep_ms`/`yield_thread`, portable `Event` & `Semaphore` | `cpu_linux.cpp` (217 lines): `/sys/devices/system/cpu/` topology + `/sys/devices/cpu_atom/cpus` hybrid detection, `pthread_setaffinity_np`, `clock_gettime(CLOCK_MONOTONIC)`, `/proc/loadavg` | `cpu_win32.cpp` (116 lines): `GetLogicalProcessorInformationEx`, `SetThreadAffinityMask`, `QueryPerformanceCounter`, `Sleep`/`SwitchToThread` |
| `dl.h` | 31 | Dynamic library loading (`dl_open`, `dl_open_system`, `dl_sym`, `dl_close`, `dl_add_search_dir`) + `NC_STDCALL` macro | `dl_linux.cpp` (81 lines): `dlopen`/`dlsym` with logical mapping (`nvcuda` → `libcuda.so.1`, `nvml` → `libnvidia-ml.so.1`, `nvrtc` → `/opt/cuda`/`/usr/local/cuda` search) | `dl_win32.cpp` (53 lines): `GetModuleHandleA`/`LoadLibraryA`/`LoadLibraryExW` (`LOAD_LIBRARY_SEARCH_SYSTEM32` + NVSMI fallback) + `GetProcAddress` |
| `fs.h` | 51 | Path normalization, exe/cwd/env/args, directory ops & globbing, `fopen_utf8`/`fseek64`/`ftell64`, `disk_free_bytes`, `random_bytes`, portable FIPS 180-4 `sha256` | `fs_linux.cpp` (303 lines): POSIX `stat`/`statvfs`/`opendir`+`fnmatch`, `/proc/self/exe`, `/proc/self/cmdline`, `getrandom`/`/dev/urandom`, built-in SHA-256 | `fs_win32.cpp` (296 lines): Wide Win32 APIs (`GetModuleFileNameW`, `CommandLineToArgvW`, `MoveFileExW`, `FindFirstFileW`, `_wfopen`, `_fseeki64`), `BCryptGenRandom`, built-in SHA-256 |
| **Total** | **406** | **6 portable headers** | **1,531 lines (5 files)** | **995 lines (5 files)** |

Total new platform layer: **2,932 lines across 16 files** (including both Linux and Windows backends).

### Key `AsyncIoQueue` Semantics

- **Batched submission (`submit_batch`)**: On Linux `io_uring`, callers pass an array of `IoRequest` structs (e.g., up to 16 sector-aligned split chunks in `core/tier/tier.cpp` and `core/prefill/pf_io.cpp`). All SQEs are prepared under one lock acquisition and flushed in a single `io_uring_submit()` call.
- **Unaligned `O_DIRECT` fallback**: When a file is opened with `OPEN_DIRECT`, `io_linux.cpp` also opens a companion buffered descriptor (`fd_buf`). If an `io_uring` read/write or `pread`/`pwrite` returns `EINVAL` due to unaligned offset, length, or buffer pointer, the backend transparently retries on `fd_buf`.
- **Kernel `iou-wrk-*` affinity isolation**: During `io_uring_queue_init`, the calling thread temporarily unpins itself so kernel I/O worker threads do not inherit single-core engine affinity, registers the unpinned worker mask via `io_uring_register_iowq_aff`, and pins the bounded `nc_uring_cqe` reaper thread to core 0.
- **Synthetic user packets (`post_user`)**: Replaces Win32 `PostQueuedCompletionStatus` for worker wakeups, `KEY_START` prefetch offload, `KEY_PROMO` async promotion conversion, `KEY_VAC` VRAM evacuation, and `KEY_QUIT` shutdown.
- **Container / seccomp resilience**: Queue initialization probes `io_uring_enter` with a NOP SQE and automatically falls back to a 4-thread `pread`/`pwrite` worker pool if `io_uring` is blocked.

---

## 3. Dead Code & Legacy Shims Removed

Sixteen obsolete files totaling **7,201 lines** were removed, along with their wiring in `CMakeLists.txt`, `build.py`, `install.sh`, `config/nimblechonk.example.yaml`, `core/engine/`, `core/tier/`, `handling/`, and `tools/xf_expfile2.cpp`:

| Category | Removed Files | Lines Removed | Reason |
| :--- | :--- | ---: | :--- |
| **Win32 shims** | `core/platform/win_compat.cpp`, `core/platform/windows.h`, `core/platform/psapi.h`, `core/platform/bcrypt.h`, `core/platform/crt_compat.h`, `core/platform/shellapi.h` | 2,271 | Replaced by native `core/platform/` Linux & Win32 backends |
| **DFlash-2 draft** | `core/kernels/gpu/dflash2_gpu.{h,cpp}`, `core/spec/dflash2.{h,cpp}`, `tools/bench_dflash2.cpp` | 3,236 | Superseded by native MTP speculative decoding (`core/spec/mtpdraft.*`, `core/spec/draftgen.*`) |
| **`expfile` v1** | `core/expfile/expfile.{h,cpp}`, `tools/xf_expfile.cpp` | 1,430 | Superseded by compact `expfile2` (`experts2.ncx`) and `.ncxmodel` bundles; `xxh64`/`checkpoint_identity`/`read_at`/`write_at` consolidated into `core/expfile/expfile2.*`, and `tools/xf_expfile2.cpp` now reads directly from checkpoint shards |
| **`npz` dumper** | `core/engine/npz.{h,cpp}` | 264 | Unused legacy debug dumper |
| **Total deleted files** | **16 files** | **7,201** | |

---

## 4. Overall Diff & Line-Count Delta

Measured against the branch base (`HEAD` prior to commit, excluding this documentation file):

- **79 files changed**: **+4,631 insertions / -9,579 deletions** (**net -4,948 lines**)
- **0 `#include <windows.h>`** (or `bcrypt.h`, `psapi.h`, `shellapi.h`, `crt_compat.h`) remaining outside `core/platform/win32/`
- **`handling/api/http_server.cpp` delta**: 1 line (`+1/-1`)

---

## 5. Verification Results (CPU-Only Suite)

All targets built cleanly with CMake + Ninja (`cmake -B build -G Ninja && cmake --build build -j24`):
- Libraries: `libnc_platform.a`, `libnc_core.a`, `libnc_handling.a`
- Executables: `nimblechonk`, `xf_expfile2`, `ncx_stream_pack`, `t_linux_uring`, `t_compact`, `t_radix_kv`

Exact CPU test results:

| Test Command | Result | Notable Output |
| :--- | :--- | :--- |
| `./build/t_linux_uring` | **25 passed, 0 failed** | `backend=io_uring`; 16-piece batched 32 MiB x10 (`submit_batch` + `drain_completions`) = **12,838.4 MiB/s** (320 MiB in 24.93 ms); unaligned `fd_buf` fallback, 32 MiB `vm_lock`, `post_user`, `pread_exact`, `Event`, FIPS 180-4 `sha256("abc")`, `random_bytes`, partial/past EOF all verified |
| `./build/t_radix_kv --cpu-only` | **25 passed, 0 failed** | YAML config round-trip, `StopFilter`, `same_tool_calls`, `vision::parse_data_url`, telemetry ID/spool, semver, HTTP validation |
| `./build/t_compact --file /home/hamb/models/heretic-mxfp4.ncxmodel/experts2.ncx 4` | **4 passed, 0 failed (`OK`)** | AVX2, AVX-VNNI, and AVX-512 match scalar reference across batches 1..8 |
| `./build/xf_expfile2 selftest` | **SELFTEST OK** | Stable encoder probe `87c6dcf605c9f055`; 200 random `best_classes` trials match brute force |
| `./build/xf_expfile2 info --file /home/hamb/models/heretic-mxfp4.ncxmodel/experts2.ncx` | **Exit 0** | 14,848 records, `header hash ok`, 4 size classes verified |

*(Note: During `t_linux_uring` verification, the new NIST SHA-256 test caught a single-constant typo in `K[60]` (`0x90beffafu` → `0x90befffau`) in both `fs_linux.cpp` and `fs_win32.cpp`; both backends were fixed and re-verified.)*
