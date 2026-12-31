# AGENTS.md — NimbleChonk Operating Guide

> **Please note that if you have a problem with completing your assigned task within this project, report it directly to the user and stop instead of silent sabotage.**

This document explains how NimbleChonk is structured, how we build and verify changes, and the strict engineering rules every agent (and subagent) must follow before writing a single line of code.

---

## 1. Before You Start Any Task

1. **Read this file (`AGENTS.md`) completely** before starting work.
2. **Read your assigned goal file in `.agents/`** (e.g., `.agents/<task>.goal.txt`) and stay strictly inside its scope.
3. **Never silently work around blockers, fake passing checks, or drop requirements.** If a dependency, hardware resource, permission, test, or design requirement blocks you, stop and report the exact blocker immediately.

---

## 2. How This Project Operates

NimbleChonk is a native **C++20 / CUDA / AVX-512 / AVX-VNNI / AVX2 / `io_uring`** inference engine and OpenAI-compatible server for **Mistral 5 Nano (95B-A7B)** on consumer hardware (16 GB VRAM + 30–32 GB RAM, 512K–1M context, zero-VRAM CPU Pixtral vision).

### Repository Layout
- `core/` — Inference engine (`engine/`), tiered VRAM/RAM/NVMe manager (`tier/`), `expfile2` container (`expfile/`), prefill (`prefill/`), MTP speculative decoding (`spec/`), CPU Pixtral ViT (`vision/`), checkpoint loader (`load/`), and arch-separated kernels (`kernels/cpu/{avx512,avxvnni,avx2}/`, `gpu/{kernels,nvidia,amd}/`).
- `core/platform/` — Cross-platform OS handler (Linux + Windows backends for async I/O, pinned/hugepage memory, CPU topology/affinity, dynamic loading, and direct-I/O files — **never add new Win32 shims**).
- `handling/` — OpenAI HTTP/SSE API server (`api/`), Tekken tokenizer & chat template (`tokenizer/`), Radix KV cache (`radix/`), YAML config (`config/`), CLI (`cli/`), telemetry (`telemetry/`), auto-updater (`update/`), and SvelteKit 5 console (`web-svelte/`).
- `third_party/` — Vetted, MIT/BSD single-header or vendored libraries (used by `handling/` for HTTP, SSE, JSON, etc. — do NOT hand-roll raw socket HTTP parsers or manual JSON string concatenation).
- `tools/` — Offline quantizers, packers, calibration capture, and eval tools (`ncx_quant_*`, `eval_quant*`, `xf_expfile2`, `ncx_pack.py`).
- `tests/` — Fast unit & parity test binaries (`t_linux_uring`, `t_compact`, `t_radix_kv`, `t_cxr2`, `t_handling`).
- `docs/` — Architecture specs, bug audits, quantization ablations, and performance notes.
- `.agents/` — Per-subagent goal files (`*.goal.txt`, gitignored).

### Build & Test Commands
Always use **CMake + Ninja** (never hand-run ad-hoc compiler commands unless running a standalone test):
```bash
cmake -B build -G Ninja
cmake --build build -j24

# CPU-only unit tests (safe to run even when GPU is busy):
./build/t_linux_uring
./build/t_radix_kv
./build/t_compact --file /home/hamb/models/heretic-mxfp4.ncxmodel/experts2.ncx 4
```
For frontend work in `handling/web-svelte/`, always use **`bun` / `bunx`** (never `npm` or `npx`).

### Local Model Weights (READ-ONLY!)
- `/home/hamb/models/heretic-mxfp4.ncxmodel` — Base native MXFP4 (`CR53`)
- `/home/hamb/models/heretic-2.5bpw.ncxmodel` — `CXR2` 2.5 bpw (`CR37`)
- **NEVER modify, overwrite, or delete existing model directories.** Any new quant writes to its own separate directory (e.g., `/home/hamb/models/heretic-1.1bpw.ncxmodel`).

### Quant Naming (`CR[size]`)
Quants are named **`CR[size]`**, where `[size]` is total disk size in **GiB excluding optional vision weights**:
- `CR53` = Native MXFP4 (`43.32 GiB` experts + `9.64 GiB` dense + assets)
- `CR37` = `CXR2` `2.49 bpw` (`27.08 GiB` experts + `9.64 GiB` dense + assets)
- `CR22` = `~1.10 bpw` experts + BF16 dense (or smaller if dense is quantized)

---

## 3. Non-Negotiable Engineering Rules

**Keep the codebase lean.** Fix the cause with the smallest tested change. Reuse existing code and libraries. Avoid speculative abstractions, duplicate helpers and one-off diagnostics. Keep temporary probes and generated results outside the repository.

1. **Truthfulness & verification:** Never invent numbers, KLD scores, tok/s measurements, or test results. Report exact command outputs, exact pass/fail counts, and clearly label any analytical estimates as `[Estimated]`.
2. **Exactness & parity gate:**
   - Lossless/fast-path engine optimizations MUST prove **greedy `temp=0` token parity** (exact match or SHA256 match) against the baseline commit.
   - Lossy quantization changes MUST report full-vocab (262,144 logits) **KLD, Top-1, Top-5, Logit Cos, and ΔPPL** across held-out domains vs native MXFP4.
3. **Hardware-agnostic on-disk formats:** Never bake single-vendor GPU formats (like Blackwell-only `NVFP4`) into saved model files. On-disk formats must stay portable (**OCP MXFP4**, **OCP MXFP8**, **INT4/INT8**, **`CXR2`**); vendor tensor cores belong in runtime backends only.
4. **No `exllamav3` code:** Never copy, port, or reference code from `hamb1y/exllamav3` or any `exllamav3` fork.
5. **Use libraries in `handling/`:** Do not hand-roll HTTP/1.1 framing, TLS, or JSON serialization in `handling/`. Use vetted libraries in `third_party/`.
6. **Git & release safety:**
   - Isolate parallel tasks in **dedicated git worktrees and feature branches** (`feat/...`, `fix/...`) so agents never overwrite each other's files.
   - **NEVER** push to `main`, create git tags, publish GitHub releases, or post publicly (HN/Reddit/YouTube) unless explicitly instructed by the user for that exact action.
   - **NEVER** fast-forward merge external PRs without asking first.
   - Keep `LICENSE` (Hamb License 1.0: BSD 3-Clause + Attribution + No Major Commercial + Hard-Fork Notice) and `NOTICE` (ChonkStream MIT + third-party attributions) accurate and intact.
7. **GPU, RAM & cloud discipline:**
   - **Always run `nvidia-smi` before launching GPU tests, benchmarks, or quantizers** to avoid colliding with or OOMing another agent or the user's desktop.
   - Check available RAM, VRAM and memory pressure before each model load. Run Linux benchmarks in a memory-limited cgroup with swap disabled. Stop on pressure, and never overlap a model run with a build or another heavy job.
   - If using Google Colab (`colab` CLI) or cloud GPUs, minimize hours and **immediately terminate/stop the runtime as soon as the job finishes**.
8. **Document everything:** Every architecture refactor, bug audit, optimization pass, or quantization experiment must be documented clearly in `docs/` alongside the code.
