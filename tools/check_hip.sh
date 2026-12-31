#!/usr/bin/env bash
# Build-only SDK check. No device initialization, model access or downloads.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=${1:-"$root/build-hip"}
cmake -S "$root" -B "$build" -G Ninja -DNC_HIP=ON
cmake --build "$build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}" --target \
    nimblechonk t_hip_target t_hip t_hip_kernels t_hip_attention t_hip_head t_hip_state
"$build/t_hip_target"
