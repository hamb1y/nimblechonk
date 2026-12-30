#!/usr/bin/env bash
# vast_bench.sh — Standardized multi-GPU benchmark runner for Vast.ai / community BENCHMARKS.md submissions.
# Usage: ./scripts/vast_bench.sh [--ckpt DIR] [--tokens 256] [--repeat 5] [--out bench_result.json]
set -euo pipefail

BIN="${NC_BIN:-./build/nimblechonk}"
CKPT=""
TOKENS=256
REPEAT=5
OUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt)   CKPT="${2:-}"; shift 2 ;;
    --tokens) TOKENS="${2:-256}"; shift 2 ;;
    --repeat) REPEAT="${2:-5}"; shift 2 ;;
    --out)    OUT="${2:-}"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--ckpt DIR] [--tokens N] [--repeat R] [--out FILE.json]"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

ARGS=(--offline)
[[ -n "$CKPT" ]] && ARGS+=(--ckpt "$CKPT")

GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n1)"
CPU_LINE="$(lscpu 2>/dev/null | awk -F: '/Model name/ {gsub(/^ +/,"",$2); print $2; exit}')"
RAM_GIB="$(awk '/MemTotal/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)"
VER="$("$BIN" --version 2>/dev/null || echo unknown)"

echo "==> NimbleChonk Vast.ai Benchmark"
echo "    Version: $VER"
echo "    GPU:     $GPU_LINE"
echo "    CPU:     ${CPU_LINE:-unknown}"
echo "    RAM:     ${RAM_GIB} GiB"
echo ""

echo "==> Running sweep (code / prose / reasoning, ${TOKENS} tok)..."
SWEEP_OUT="$("$BIN" sweep "${ARGS[@]}" --tokens "$TOKENS" 2>&1)"
echo "$SWEEP_OUT"
echo ""

echo "==> Running warm bench (${TOKENS} tok x ${REPEAT})..."
BENCH_OUT="$("$BIN" bench "${ARGS[@]}" --tokens "$TOKENS" --repeat "$REPEAT" 2>&1)"
echo "$BENCH_OUT"

if [[ -n "$OUT" ]]; then
  python3 - "$OUT" "$VER" "$GPU_LINE" "$CPU_LINE" "$RAM_GIB" "$SWEEP_OUT" "$BENCH_OUT" <<'PY'
import json, re, sys
out_path, ver, gpu, cpu, ram, sweep, bench = sys.argv[1:8]
passes = re.findall(r"pass\s+(\d+)/(\d+):.*prompt\s+(\d+)\s+tok\s+in\s+[\d.]+s\s+\(([\d.]+)\s+tok/s\).*gen\s+(\d+)\s+tok\s+in\s+[\d.]+s\s+=\s+([\d.]+)\s+tok/s", bench)
warm_dec = [float(p[5]) for p in passes[1:]] if len(passes) > 1 else [float(p[5]) for p in passes]
payload = {
    "version": ver,
    "gpu": gpu,
    "cpu": cpu,
    "ram_gib": float(ram),
    "bench_passes": [
        {"pass": int(p[0]), "prompt_tok": int(p[2]), "pre_tps": float(p[3]), "gen_tok": int(p[4]), "dec_tps": float(p[5])}
        for p in passes
    ],
    "warm_decode_median_tps": sorted(warm_dec)[len(warm_dec)//2] if warm_dec else 0.0,
    "sweep_raw": sweep,
}
with open(out_path, "w") as f:
    json.dump(payload, f, indent=2)
print(f"\nSaved JSON benchmark to {out_path}")
PY
fi
