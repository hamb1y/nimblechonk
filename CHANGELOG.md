# Changelog

All notable changes to NimbleChonk are documented here.

## v1.4.0 (unreleased)

### Hardware preview

- Aligned GPU expert input rounding with the CPU top-digit path. Earlier builds could produce different greedy tokens as experts moved between RAM and VRAM. See [placement parity](docs/PERFORMANCE_VARIANCE.md) for the hardware check.

- CUDA now selects a PTX target supported by the loaded NVRTC compiler and the device. Architecture-specific targets require an exact hardware match. Run `python tools/check_nvrtc.py --library /path/to/libnvrtc.so` to compile two representative kernels without a GPU.
- [Linux HIP](docs/hip.md) supports building for wave32 gfx1030, gfx11 and gfx12. This adapts [Kris1225-hash’s RDNA 2 work in #8](https://github.com/hamb1y/nimblechonk/pull/8). The additional AMD families need hardware validation.
- [Windows x64](docs/WINDOWS.md) uses native IOCP, CUDA DLL discovery, vcpkg and per-file CPU flags. The WDDM VRAM fallback and CPU utilization accounting draw on [bexem’s Windows work in #5](https://github.com/hamb1y/nimblechonk/pull/5). Windows builds and GPU inference are experimental.

### Handling

- Chat and tokenization share history normalization for Pi compaction [#4](https://github.com/hamb1y/nimblechonk/issues/4). Chat accepts images in tool results, nested effort and disabled thinking. SSE buffers names, skips unnamed tools and preserves UTF-8 across stop boundaries.
- Generation failures before streaming return HTTP errors. Failures after the first event use an SSE error. The engine queue now handles disconnects and shutdown through shared request state.
- Text chat now associates the prompt with its checkpoint before streaming begins. After a disconnect, a matching retry replays the last prompt token. A follow-up also processes the partial reply and new messages supplied by the client. Window compaction prunes incompatible checkpoints. Vision sessions stay out of disk spillover.
- Added CLI overrides for GDP, head quantization, host KV and MTP. Help exits successfully. These changes include selected contributions from [carteakey’s #11](https://github.com/hamb1y/nimblechonk/pull/11) and [#12](https://github.com/hamb1y/nimblechonk/pull/12).
- Existing installer defaults for legacy expfile and disabled DFlash2 remain readable. Migrate explicit old-format paths to `tiering.expfile2` and disable DFlash2 before upgrading. The Windows updater requires a manual rebuild after closing the executable.

### Verification

Run `ctest --test-dir build --output-on-failure` after building. Use `-LE network` on hosts that prohibit localhost sockets. Hardware-specific validation is separate from these CPU checks.

## v1.2.5 (2026-12-30)

### Fixed
- **Engine & HTTP worker exception safety:** Wrapped engine-queue dispatch jobs (`run_http_server`) and HTTP worker `handle_client` calls in `try/catch` guards so an unexpected exception records a sanitized `runtime_error` and cleanly unblocks waiting clients instead of deadlocking or terminating the server.

### Added
- **`nimblechonk doctor` diagnostic command:** Prints version/commit, CPU ISA capabilities (AVX-512 / BF16 / AVX-VNNI), host RAM total/available, disk free space, model bundle & `experts2.ncx` / `vision.safetensors` checks, GPU/driver summary via `nvidia-smi`, and update/telemetry settings.
- **Automated stability & regression tooling:** Added `scripts/soak_test.py` (health, malformed 400 checks, underscored streaming `tool_calls`, abrupt mid-stream disconnects, concurrent `/api/stats` polling, and repeated CPU vision requests), expanded `tests/t_radix_kv.cpp` with `parse_messages_json` and 1-byte `StopFilter` boundary checks.

## v1.2.3 (2026-12-30)

### Fixed
- **OpenAI streaming `tool_calls` truncation (#3):** Buffer `OutputParser::TOOL_NAME` deltas until the tool name completes (`[ARGS]`, `{`, next tool call, or EOS) and emit the complete `function.name` in a single opening SSE chunk. Fixes multi-token underscored tool names (e.g. `ask_advisor` → `ask`, `search_files` → `search`, `read_file` → `file`) in Pi, Cline, Roo Code, and standard OpenAI streaming clients.
- **CPU Pixtral ViT worker race:** Added an `in_flight_` worker generation barrier to `CpuPool::run()` in `core/vision/vision.cpp` so late-waking workers can never dereference a destroyed stack lambda on consecutive image encodes.
- **Live telemetry 1-frame TPS spikes:** Guarded `live_decode_tps` and `best_decode_tps`/`best_prefill_tps` against sub-20 ms first-token deltas immediately after prefill.

### Added
- **AVX2 & AVX-VNNI compact `.ncxmodel` kernels (#2, closes #1 — by @CHC0815):** Evaluates `experts2.ncx` compact records directly on CPUs without AVX-512 (`NC_CPU_KERNEL=auto|avx512|avxvnni|avx2`), fixes Intel hybrid P-core/E-core engine thread placement, adds `t_compact` bit-exact verification across all three kernels, and adds `BENCHMARKS.md` + `tools/bench_api.py`.
- **Updater (`nimblechonk update`) & setup-consented auto-update:** Added `nimblechonk update [--check] [--yes]`, startup update checks, and interactive `"Auto update (this is recommended)? [Y/n]"` setup in `install.sh` (`updates.auto_update` in `config.yaml`, `--no-auto-update` / `--offline` overrides).
- **Daily UTC basic stats & opt-in extended telemetry:** Added `handling/telemetry/reporter.{h,cpp}` with CSPRNG 48-hex installation ID (`~/.config/nimblechonk/installation_id`), idempotent UTC-dated daily spool & missed-day catch-up (`~/.cache/nimblechonk/telemetry_spool.json`), opt-in extended telemetry prompt in `install.sh` (version, hardware specs/utilized, model, decode/prefill speeds, sanitized error counts, public-only GitHub fork check), `nimblechonk telemetry show|reset-id|extended on|off`, and `--offline` mode.
- **Documentation clarity:** Clarified in `README.md` that `experts2.ncx` NVMe access is 100% read-only (`O_DIRECT`) and optional `kv_host_kv` uses pinned host RAM over PCIe (zero NVMe writes).

## v1.2.1 (2026-12-29)
- Refactored HTTP server into `http_proto`, `runtime`, and `http_server`; replaced legacy UI with SvelteKit 5 console (`handling/web-svelte/`) and full JSON stats at `/api/stats`.
- Overhauled Radix prefix/state cache (`msg-continue`, `radix-turn-rewind`, semantic JSON tool-arg matching, NVMe ancestor superseding).
- Added native zero-VRAM CPU Pixtral ViT vision encoder (`AVX-512 BF16` + `AVX2` fallback).
