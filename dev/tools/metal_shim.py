#!/usr/bin/env python3
"""Fallback Metal compiler/linker shim when Xcode's `metal`/`metallib` tools are unavailable.

Produces a `SPLASH_MSL_BUNDLE_V1\n` bundle that `MetalBackend.mm` compiles on-device
with `MTLDevice newLibraryWithSource:options:error:` (`MTLLanguageVersion4_0`).
"""
from __future__ import annotations

import os
import re
import struct
import sys

MAGIC = b"SPLASH_MSL_BUNDLE_V1\n"
INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"')
PRAGMA_ONCE_RE = re.compile(r"^\s*#pragma\s+once\b")


def inline_metal(path: str, include_dirs: list[str], seen: set[str] | None = None) -> str:
    if seen is None:
        seen = set()
    real = os.path.realpath(path)
    if real in seen:
        return ""
    seen.add(real)
    out: list[str] = []
    cur_dir = os.path.dirname(real)
    with open(real, "r", encoding="utf-8") as fh:
        for line in fh:
            m = INCLUDE_RE.match(line)
            if m:
                inc = m.group(1)
                cand = os.path.join(cur_dir, inc)
                if not os.path.exists(cand):
                    for inc_dir in include_dirs:
                        probe = os.path.join(inc_dir, inc)
                        if os.path.exists(probe):
                            cand = probe
                            break
                if os.path.exists(cand):
                    out.append(inline_metal(cand, include_dirs, seen))
                else:
                    out.append(line)
            elif PRAGMA_ONCE_RE.match(line):
                continue
            else:
                out.append(line)
    return "".join(out)


def write_bundle(output_path: str, entries: list[tuple[str, bytes]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as out:
        out.write(MAGIC)
        out.write(struct.pack("<I", len(entries)))
        for name, src in entries:
            nb = name.encode("utf-8")
            out.write(struct.pack("<II", len(nb), len(src)))
            out.write(nb)
            out.write(src)


def read_bundle(path: str) -> list[tuple[str, bytes]]:
    with open(path, "rb") as fh:
        data = fh.read()
    if not data.startswith(MAGIC):
        raise ValueError(f"{path} is not a SPLASH_MSL_BUNDLE_V1 file")
    pos = len(MAGIC)
    (count,) = struct.unpack_from("<I", data, pos)
    pos += 4
    entries: list[tuple[str, bytes]] = []
    for _ in range(count):
        nlen, slen = struct.unpack_from("<II", data, pos)
        pos += 8
        name = data[pos : pos + nlen].decode("utf-8")
        pos += nlen
        src = data[pos : pos + slen]
        pos += slen
        entries.append((name, src))
    return entries


def cmd_compile(args: list[str]) -> int:
    include_dirs: list[str] = []
    defines: list[str] = []
    input_path: str | None = None
    output_path: str | None = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-o" and i + 1 < len(args):
            output_path = args[i + 1]
            i += 2
        elif a == "-I" and i + 1 < len(args):
            include_dirs.append(args[i + 1])
            i += 2
        elif a.startswith("-I"):
            include_dirs.append(a[2:])
            i += 1
        elif a.startswith("-D"):
            defines.append(a[2:])
            i += 1
        elif a == "-c" or a.startswith("-"):
            i += 1
        else:
            input_path = a
            i += 1
    if not input_path or not output_path:
        print("metal_shim compile: missing input or -o output", file=sys.stderr)
        return 1
    prefix = ""
    for d in defines:
        if "=" in d:
            k, v = d.split("=", 1)
            prefix += f"#define {k} {v}\n"
        else:
            prefix += f"#define {d} 1\n"
    src = (prefix + inline_metal(input_path, include_dirs)).encode("utf-8")
    write_bundle(output_path, [(os.path.basename(input_path), src)])
    return 0


def cmd_link(args: list[str]) -> int:
    inputs: list[str] = []
    output_path: str | None = None
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-o" and i + 1 < len(args):
            output_path = args[i + 1]
            i += 2
        elif a.startswith("-"):
            i += 1
        else:
            inputs.append(a)
            i += 1
    if not output_path:
        print("metal_shim link: missing -o output", file=sys.stderr)
        return 1
    entries: list[tuple[str, bytes]] = []
    for inp in inputs:
        entries.extend(read_bundle(inp))
    write_bundle(output_path, entries)
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: metal_shim.py compile|link ...", file=sys.stderr)
        return 1
    mode = sys.argv[1]
    if mode == "compile":
        return cmd_compile(sys.argv[2:])
    if mode == "link":
        return cmd_link(sys.argv[2:])
    print(f"unknown mode: {mode}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
