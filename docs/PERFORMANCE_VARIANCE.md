# Diagnosing throughput variance

Compare the same build, model, input IDs, sampler, generated IDs, context length and memory settings. Separate first pass, warmed expert placement and cached prompt reuse. A fast repeated math prompt is a poor predictor of long chat throughput.

## What the historical runs show

An exploratory scan of local archived benchmark and chat output found 414 distinct tuples of prompt length, generation length, decode rate, VRAM hit percentage and misses/token. Restricting this to at least 128 generated tokens left 332. The archive includes different builds, prompts and experimental draft methods. The same session may contribute several rows. These are descriptive medians, insufficient to attribute causality or predict v1.4 performance.

| Reported SSD misses per generated token | Rows | Median decode tok/s |
| --- | ---: | ---: |
| Under 1 | 145 | 127.58 |
| 1 to under 3 | 105 | 110.30 |
| 3 or more | 82 | 75.80 |

The historical tier summary counts demand misses plus reads still in flight when requested. At hundreds of expert accesses per step even a small miss percentage matters. In one 256-token code run, passes 1 and 3 went from 85.97 to 157.84 tok/s while VRAM hits rose from 57.8% to 67.9% and misses/token fell from 1.11 to 0.48. Other effects include graph construction and CPU scheduling.

Two math comparisons recorded third-pass MTP versus single-row rates of 202.23 versus 161.35 and 192.86 versus 161.30 tok/s. In the latter comparison the first pass was 128.32 versus 132.10. Those runs lack token parity hashes. The proposed +50 tok/s roadmap is [Estimated]. It assumes extra verification rows, draft accuracy and latency, alongside memory and kernel changes. Some proposed precision changes also require quality testing.

## Why rates climb

- The live prefill display estimates token equivalents from block progress. It divides by elapsed time since prefill started, including setup. Even constant processing speed produces a rising average when setup is expensive. Layer costs and the last segment can differ. Inspect completed time alongside prepare, pass, read wait and refill time. Wait counters overlap the pass.
- The runtime reserves the final prompt token for logits. The ingest threshold applies to the remaining uncached chunk, potentially split again at a system checkpoint. Short chunks run token by token. RAM pressure can force a smaller reader, retry or fallback.
- The expert placement history, available RAM, free VRAM, KV growth and usage file can differ between identical machines. During ingest the slab can shrink, then regrow. Capacity alone does not tell which experts are hot.
- MTP and the certified draft output head are separate. The adaptive MTP policy can pause guesses while weights remain allocated. The engine normally gives up trunk slots before dropping MTP under memory pressure. A rejected pair can incur second-row SSD loads. Separate this from draft-head replays and compare slots with MTP disabled.

## Reproduce on each machine

Check GPU availability and desktop headroom first. Use the same model files, config and prompt on both hosts. Record driver, CPU, memory channels and speed, storage, power limits, other GPU use and OS. Run short and long prompts separately.

```sh
python tools/compare_draft.py --out short.jsonl
python tools/compare_draft.py --prompt-file long.txt --out long.jsonl
python tools/compare_draft.py --read short.jsonl
```

On Linux the comparison runner requires systemd user scopes, cgroup v2 memory controls and /proc/pressure/memory. Before each load it checks for at least 16 GiB available and less than 1% memory stall time over the last ten seconds. Each process gets at most 16 GiB, leaving at least 8 GiB of the initial available RAM outside its budget, with swap disabled for that scope.

Direct `bench` and `sweep` runs cap the pageable expert cache at 8 GiB by default. Larger configured caches are limited to half the available RAM and must leave at least 10 GiB for other allocations and the desktop. The GPU reserve is at least 2 GiB. These cache limits alone do not cap total process memory. For direct Linux runs use a memory-limited scope with swap disabled too.

A previous run exhausted physical memory and the kernel logged zram write failures and filesystem stalls. Linux previously reported successful locks even when mlock failed. With locking enabled, the tier manager now shrinks the arena to what it actually locked or stops if a step cannot fit. Check `ulimit -l` when comparing cache sizes across machines.

The runner uses fresh temporary usage files, disables radix reuse and forces greedy sampling. It stops after the first batch with divergent output. One round is the default. Use `--rounds 2` to repeat in reverse order. Compiler and OS caches can persist. Passes 2 and 3 are warm-up. Summary speeds and slots are medians, pair counts and extra reads are totals. The runner stores hashes of input and output IDs. Direct `bench --bench-json` prints raw IDs to stdout, which can reveal text. Keep that output private.

Check parity first, including [issue 6](https://github.com/hamb1y/nimblechonk/issues/6). Compare plain versus head to isolate certified output speculation, then head versus MTP with 64 and 192 experts. Check that guesses ran. If the smaller bank recovers slots and decode rate while misses drop, test it on additional workloads. If both MTP modes lose with few misses, inspect rejection, replay and graph times. Use `tools/bench_api.py` separately for cached conversations. No production tuning defaults change as a result of this audit.

## Library audit

1. Replace shell-based HTTP in `handling/update/updater.cpp` and `handling/telemetry/reporter.cpp` with libcurl. Preserve offline behavior, TLS verification, redirects, deadlines, status handling and Windows packaging. Keep git operations separate.
2. Use a YAML library such as yaml-cpp for syntax in `handling/config/yaml_config.cpp`. Keep typed validation, CLI precedence and legacy aliases local. Test quoting, environment expansion, duplicate keys, nulls and rejection of unsupported features before switching.
3. Centralize CLI option definitions and help with CLI11. The current parser accepts unknown flags and the config layer only applies known ones. A mistyped benchmark flag can silently use a default.
4. HTTP and JSON handling already use cpp-httplib and nlohmann/json. Remove duplicate request parsing through the model loader where feasible. The separate model parser preserves ordering and rejects duplicate keys. Check those semantics and tokenizer startup cost before replacing it. Keep model-specific scheduling, KV rewind and expert routing in the engine.

## Placement parity regression

On an RTX 5070 Ti, the original W1 GPU fast path used a floating scale of block maximum divided by 127. The CPU fast path uses the most significant signed digit of the canonical 24-bit conversion. A change in routing placement could therefore change activations. On commit cee377e a synthetic expert returned -0.651103139 for the first output where the CPU reference returned -0.646080136. The previous HIP fixture had forced block maxima to 127/128 and masked this difference.

The GPU now uses the canonical exponent, rounding and signed-byte carries for single, paired and batch expert evaluation. Exact mode uses the full three digits, including a fallback to the single-row kernel for batches. This fixes a numerical inconsistency and can change outputs relative to prior GPU builds. Existing model files are unchanged.

Run the hardware checks with an idle GPU. Both modes compare 12,288 output values bit for bit against the scalar reference, across row and column storage and shared expert slots.

```sh
nvidia-smi
build/t_gpu_experts
NC_EXACT_W1=1 build/t_gpu_experts
```
