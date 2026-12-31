"""Compare isolated greedy bench runs. Only hashes of token sequences are saved."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

MODES = {"plain": ("off", "off", 192), "head": ("on", "off", 192),
         "mtp64": ("on", "on", 64), "mtp192": ("on", "on", 192)}


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def sample(line, mode, round_id):
    row = json.loads(line.removeprefix("NC_BENCH "))
    for name, count in (("prompt", "prompt"), ("output", "generated")):
        ids = row.pop(name + "_ids")
        if not ids or len(ids) != row[count]:
            raise ValueError(f"Incomplete {name} in {mode}")
        row[name + "_sha256"] = fingerprint(ids)
    row.update(mode=mode, round=round_id)
    row["decode_tps"] = row["generated"] / row["decode_s"]
    row["prefill_tps"] = row["prompt"] / row["prefill_s"]
    row["misses_per_token"] = (row["decode_misses"] + row["decode_inflight"]) / row["generated"]
    return row


def summarize(rows):
    if not rows:
        raise ValueError("No benchmark samples")
    if len({(r["model_id"], r["prompt_sha256"]) for r in rows}) != 1:
        raise ValueError("Different model identities or prompts")
    matches = len({r["output_sha256"] for r in rows}) == 1
    print("mode     phase     n    prefill    decode    misses/tok    VRAM slots   kept/dropped   extra reads (dropped)")
    for mode in MODES:
        for phase in ("first", "warm"):
            group = [r for r in rows if r["mode"] == mode and
                     (r["pass"] == 1 if phase == "first" else r["pass"] >= 4)]
            if not group:
                continue
            def mid(key):
                return median(r[key] for r in group)
            def total(key):
                return sum(r[key] for r in group)
            print(f"{mode:8} {phase:6} {len(group):4} {mid('prefill_tps'):10.1f} {mid('decode_tps'):9.1f}"
                  f" {mid('misses_per_token'):13.2f} {mid('vram_slots'):13.0f}"
                  f" {total('mtp_kept'):8}/{total('mtp_dropped'):<8} {total('mtp_dropped_extra_loads'):10}")
    if not matches:
        print("Greedy output differs. Timing is diagnostic only. Do not claim a speedup.")
    if any((r["mode"].startswith("mtp") and not r["mtp_ready"]) or
           (r["mode"] != "plain" and not r["draft_ready"]) for r in rows):
        print("Requested speculation unavailable. Check runtime settings.")
        return False
    return matches


def guarded_command(cmd):
    if sys.platform != "linux":
        return cmd
    # Each mode reloads the model. Recheck headroom between processes and keep
    # the expert arena out of swap, including RAM-backed swap devices.
    available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:")) >> 20
    pressure = Path("/proc/pressure/memory").read_text().splitlines()
    if available < 16 or any(float(line.split()[1].split("=")[1]) >= 1 for line in pressure):
        raise SystemExit("Not enough memory headroom or recent memory stalls. Stopping before load.")
    # Runtime subtracts the same reserve from host and cgroup availability.
    limit = available
    return ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={limit}G",
            "-p", "MemorySwapMax=0", "--", *cmd]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/nimblechonk"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("draft-results.jsonl"))
    parser.add_argument("--read", type=Path, help="Summarize an existing run without using a GPU")
    args = parser.parse_args()
    if args.read:
        return not summarize([json.loads(line) for line in args.read.read_text().splitlines()])
    if args.repeat < 4 or args.rounds < 1 or args.tokens < 2:
        parser.error("Need at least 4 passes, 1 round and 2 output tokens")
    base = [str(args.binary.resolve()), "bench", "--bench-json", "--offline", "--no-auto-update",
            "--no-update-check", "--no-radix", "--gpu-sample", "on", "--temp", "0", "--seed", "42",
            "--repeat", str(args.repeat), "--tokens", str(args.tokens)]
    if args.config:
        base.extend(["--config", str(args.config)])
    if args.prompt_file:
        base.extend(["--prompt-file", str(args.prompt_file)])
    rows = []
    with args.out.open("x", encoding="utf8") as out, tempfile.TemporaryDirectory() as directory:
        for i in range(args.rounds):
            for mode in (reversed(MODES) if i % 2 else MODES):
                head, mtp, experts = MODES[mode]
                cmd = base + ["--draft-head", head, "--mtp-spec", mtp, "--mtp-experts", str(experts),
                              "--usage", str(Path(directory).resolve() / f"{i}-{mode}.bin")]
                print(f"Round {i + 1} {mode}", flush=True)
                result = subprocess.run(guarded_command(cmd), stdout=subprocess.PIPE, check=True)
                run = [sample(line.decode(), mode, i + 1) for line in result.stdout.splitlines()
                       if line.startswith(b"NC_BENCH ")]
                if [r["pass"] for r in run] != list(range(1, args.repeat + 1)):
                    raise ValueError("Missing passes. Check build and interruption status.")
                for row in run:
                    out.write(json.dumps(row) + "\n")
                out.flush()
                rows.extend(run)
                if any(r["output_sha256"] != rows[0]["output_sha256"] for r in run):
                    return not summarize(rows)
    return not summarize(rows)


if __name__ == "__main__":
    raise SystemExit(main())
