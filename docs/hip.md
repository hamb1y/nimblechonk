# Experimental AMD backend

Use a separate build directory for HIP. The default build selects CUDA. The HIP
backend builds against the ROCm development headers, amdhip64 and HIPRTC.
It compiles device kernels at startup for the processor reported by HIP device
0. Set `HIP_VISIBLE_DEVICES` before starting the process to choose a card.

The target check accepts `gfx1030`, `gfx11xx` and `gfx12xx` in wave32 mode.
Feature suffixes such as `:xnack-` are stripped from the HIPRTC processor name.
The wave32 requirement comes from the 32-lane reductions and shuffles. The
gfx1030 path retains its signed dot product intrinsic. The newer targets use
four signed byte products with 32-bit modular accumulation.

## Build check on Linux

Install the usual CPU and Linux build dependencies plus the ROCm SDK. The
build check links the server and all five device test executables. It only
runs the CPU target parser test, so the builder needs no GPU.

```sh
ROCM_PATH=/opt/rocm bash tools/check_hip.sh build-hip
```

A CUDA build can also build and run `t_hip_target` without ROCm.

## Device checks

Check that the selected GPU is idle and available to your user. On Linux
check access to `/dev/kfd` and the relevant render node under `/dev/dri`.
Run these checks without model weights.

```sh
./build-hip/t_hip
./build-hip/t_hip_kernels
./build-hip/t_hip_attention
./build-hip/t_hip_head
./build-hip/t_hip_state
```

The backend disables CUDA graph replay, NVIDIA-specific cache hints, Tensor
Core GEMM and NVML. It reads free memory from HIP and probes virtual memory
support at runtime. The VMM test reports a skip if the driver lacks support.

This port adapts [PR #8](https://github.com/hamb1y/nimblechonk/pull/8).
Its hardware results do not establish correctness on the additional targets.
Validate HIPRTC compilation and compare greedy token sequences against the
same model and settings on the baseline before treating a card as verified.
