#!/usr/bin/env python3
"""Print the initial linear memory size of a WebAssembly file, in 64 KB pages (issue #203).

  python scripts/wasm_memory_pages.py FILE.wasm

Reads the memory section (id 5) of the module and prints the minimum page count of its first memory. Standard library
only. Written by an AI assistant (Claude Code).
"""
import sys


def leb(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


def pages(path):
    b = open(path, "rb").read()
    if b[:4] != b"\0asm":
        raise SystemExit(f"{path}: not a WebAssembly file")
    i = 8
    while i < len(b):
        sid = b[i]
        n, i = leb(b, i + 1)
        if sid == 5:
            count, j = leb(b, i)
            if count < 1:
                raise SystemExit(f"{path}: no memory")
            minimum, _ = leb(b, j + 1)  # skip the limits flag byte
            return minimum
        i += n
    raise SystemExit(f"{path}: no memory section (imported memory?)")


if __name__ == "__main__":
    print(pages(sys.argv[1]))
