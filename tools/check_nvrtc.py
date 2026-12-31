#!/usr/bin/env python3
"""Compile two engine kernels to PTX without opening a GPU context."""
import argparse
import ctypes as ct
import ctypes.util
import os
from pathlib import Path

TARGETS = ("80", "86", "87", "89", "90a", "100a", "103a", "120a", "121a")


def check(lib, source, target, kernel):
    code = source.split(f'{kernel}_SRC = R"KS(', 1)[1].split(')KS"', 1)[0].encode()
    prog = ct.c_void_p()
    if lib.nvrtcCreateProgram(ct.byref(prog), code, b"small.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    try:
        args = (ct.c_char_p * 4)(
            f"--gpu-architecture=compute_{target}".encode(), b"--std=c++17",
            b"-default-device", b"-DCOLS=4096",
        )
        size = ct.c_size_t()
        if lib.nvrtcCompileProgram(prog, len(args), args):
            lib.nvrtcGetProgramLogSize(prog, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"{kernel} compute_{target}: {log.value.decode(errors='replace')}")
        if lib.nvrtcGetPTXSize(prog, ct.byref(size)) or size.value <= 1:
            raise RuntimeError(f"{kernel} compute_{target} produced no PTX")
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=os.getenv("NC_NVRTC") or ctypes.util.find_library("nvrtc"))
    parser.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    args = parser.parse_args()
    if not args.library:
        parser.error("Specify the NVRTC shared library with --library or NC_NVRTC")
    lib = ct.CDLL(args.library)
    source = (Path(__file__).resolve().parents[1] / "core/kernels/gpu/small.cpp").read_text(encoding="utf8")
    for target in args.targets:
        for kernel in ("CAND", "HINT"):
            check(lib, source, target, kernel)
        print(f"compute_{target} passed")


if __name__ == "__main__":
    main()
