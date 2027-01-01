#!/usr/bin/env python3
"""Fast parallel fallback builder for NimbleChonk (core/ + handling/)."""
import concurrent.futures
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
BUILD = ROOT / "build"
OBJ = BUILD / "pyobj"
OBJ.mkdir(parents=True, exist_ok=True)

INC_DIRS = [
    ROOT / "core" / "platform",
    ROOT / "core",
    ROOT / "handling",
    ROOT / "core" / "prefill",
]
CXX = os.environ.get("CXX", "g++")
BASE_FLAGS = [
    "-O3", "-std=c++20", "-ffp-contract=off",
    "-Wno-unused-function", "-Wno-unknown-pragmas", "-Wno-sign-compare",
    '-DNC_COMMIT="linux"',
    '-DNC_BUILD_TIME="2026-12-27"',
    "-I", str(ROOT / "core" / "platform"),
    "-I", str(ROOT / "core"),
    "-I", str(ROOT / "handling"),
    "-I", str(ROOT / "core" / "prefill"),
    "-include", str(ROOT / "core" / "platform" / "crt_compat.h"),
]

TARGETS = {
    "nimblechonk": "handling/cli/main.cpp",
    "xf_expfile": "tools/xf_expfile.cpp",
    "xf_expfile2": "tools/xf_expfile2.cpp",
    "bench_dflash2": "tools/bench_dflash2.cpp",
    "t_linux_uring": "tests/t_linux_uring.cpp",
}


def collect_sources(main_rel: str) -> list[pathlib.Path]:
    main_p = (ROOT / main_rel).resolve()
    seen = set()
    cpps = []
    stack = [main_p]
    while stack:
        p = stack.pop()
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        if p.suffix == ".cpp":
            cpps.append(p)
        txt = p.read_text(errors="replace")
        for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', txt, re.M):
            nm = m.group(1)
            for cand in [p.parent / nm] + [d / nm for d in INC_DIRS]:
                if cand.is_file():
                    cand = cand.resolve()
                    stack.append(cand)
                    cpp = cand.with_suffix(".cpp")
                    if cpp != cand and cpp.is_file():
                        stack.append(cpp)
                    break
    plat = (ROOT / "core/platform/win_compat.cpp").resolve()
    if plat not in cpps:
        cpps.append(plat)
    return sorted(set(cpps))


def obj_for(src: pathlib.Path) -> pathlib.Path:
    rel = str(src.relative_to(ROOT)).replace("/", "_").replace(".cpp", ".o")
    return OBJ / rel


def compile_one(src: pathlib.Path) -> tuple[pathlib.Path, int, str]:
    obj = obj_for(src)
    # Use NC_GENERIC_ARCH env var for generic sources, default to -march=native
    generic_arch = os.environ.get("NC_GENERIC_ARCH", "-march=native").split()
    
    # Dedicated SIMD flags for specific sources
    name = src.name
    if name.endswith("_avx2.cpp"):
        arch = ["-march=x86-64-v3"]
    elif name.endswith("_avxvnni.cpp"):
        arch = ["-march=x86-64-v3", "-mavxvnni"]
    elif name == "bf16_gemm_avx512.cpp":
        arch = ["-march=x86-64-v4", "-mavx512bf16"]
    elif name.endswith("_avx512.cpp"):
        arch = ["-march=x86-64-v4", "-mavx512vbmi", "-mavx512vnni"]
    else:
        arch = generic_arch

    # Cache invalidation: check if arch flags changed (stamp file)
    stamp = obj.with_suffix(".stamp")
    current_arch = " ".join(arch)
    if obj.exists() and stamp.exists():
        if stamp.read_text().strip() == current_arch:
            if obj.stat().st_mtime > src.stat().st_mtime:
                wh = ROOT / "core/platform/windows.h"
                bp = ROOT / "build.py"
                if obj.stat().st_mtime > max(wh.stat().st_mtime, bp.stat().st_mtime):
                    return (obj, 0, "")
    elif obj.exists() and obj.stat().st_mtime > src.stat().st_mtime:
        # Legacy object without stamp - check mtime only
        wh = ROOT / "core/platform/windows.h"
        bp = ROOT / "build.py"
        if obj.stat().st_mtime > max(wh.stat().st_mtime, bp.stat().st_mtime):
            return (obj, 0, "")

    cmd = [CXX, "-c", str(src), "-o", str(obj)] + arch + BASE_FLAGS
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        stamp.write_text(current_arch)
    return (obj, r.returncode, r.stderr)


def build_target(name: str):
    if name not in TARGETS:
        raise SystemExit(f"Unknown target: {name}")
    srcs = collect_sources(TARGETS[name])
    print(f"[{name}] compiling {len(srcs)} translation units...", flush=True)
    objs = []
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 6)) as ex:
        for obj, rc, err in ex.map(compile_one, srcs):
            if rc != 0:
                failed.append((obj.name, err))
            else:
                objs.append(obj)
    if failed:
        for nm, err in failed[:5]:
            print(f"=== FAIL {nm} ===\n{err[:2500]}", file=sys.stderr)
        raise SystemExit(f"{len(failed)} files failed to compile")
    out = BUILD / name
    cmd = [CXX, "-o", str(out)] + [str(o) for o in objs] + ["-lpthread", "-ldl", "-luring"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"=== LINK FAIL {name} ===\n{r.stderr[:4000]}", file=sys.stderr)
        raise SystemExit(1)
    print(f"[{name}] BUILT -> {out}", flush=True)


if __name__ == "__main__":
    want = sys.argv[1:] or list(TARGETS.keys())
    for t in want:
        build_target(t)
