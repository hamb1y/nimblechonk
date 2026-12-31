# Preliminary Windows x64 support

Build from the repository root in an **x64 Native Tools Command Prompt** for Visual Studio 2022. Install the C++ desktop tools, Windows SDK, LLVM with `clang-cl`, CMake, Ninja and vcpkg. The CPU baseline is x86-64-v3 (including AVX2, BMI2 and FMA). Runtime dispatch selects AVX-VNNI or AVX-512 on supported CPUs.

## Build and run CPU checks

Set `VCPKG_ROOT` to your vcpkg installation. Use a fresh build directory if switching compilers.

```bat
"%VCPKG_ROOT%\vcpkg.exe" install libpng:x64-windows libjpeg-turbo:x64-windows libwebp:x64-windows
cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_TOOLCHAIN_FILE="%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build-win --parallel 4 --target nimblechonk t_linux_uring t_compact
build-win\t_linux_uring.exe
build-win\t_compact.exe
```

The Windows CI job uses clang-cl with the MSVC runtime. The CMake flags for Microsoft's `cl.exe` are experimental. The standalone POSIX packing tools, socket integration tests and radix test are excluded from the Windows build.

Despite its historical name, `t_linux_uring` exercises native overlapped I/O and completion ports on Windows. It writes a temporary 32 MiB file under `%TEMP%`. Place that directory on a local volume that supports unbuffered I/O. Unaligned reads use a buffered companion handle when the sharing mode permits it. The compact test runs synthetic records in both arithmetic modes, including a separate process for `NC_EXACT_W1=1`. Neither test needs model weights or a GPU.

## NVIDIA runtime

Install the NVIDIA driver and a CUDA toolkit with NVRTC support for your GPU. The loader checks the executable directory, then `%CUDA_PATH%\bin\x64` and `%CUDA_PATH%\bin`. Keep the matching `nvrtc-builtins64_*.dll` with NVRTC. To use a particular version, set `NC_NVRTC` to the full path of the desired `nvrtc64_*.dll` before launching `build-win\nimblechonk.exe`.

The Windows checks cover compilation and CPU behavior. GPU inference, performance and parity require separate validation on Windows hardware.
