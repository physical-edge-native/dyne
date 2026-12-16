#!/usr/bin/env python3
"""Print the initial linear memory size of a WebAssembly file, in 64 KB pages (issue #203).

  python scripts/wasm_memory_pages.py FILE.wasm
  python scripts/wasm_memory_pages.py --used FILE.wasm

Reads the memory section (id 5) of the module and prints the minimum page count of its first memory. With --used it
prints instead the bytes the stack and the static data take: the value of the exported global `__heap_base` (build with
`-C link-arg=--export=__heap_base`; issue #429). Standard library only. Written by an AI assistant (Claude Code).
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


def sleb(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            if x & 0x40:
                r -= 1 << s
            return r, i


def heap_base(path):
    b = open(path, "rb").read()
    i = 8
    globals_, exports = [], {}
    while i < len(b):
        sid = b[i]
        n, i = leb(b, i + 1)
        if sid == 6:  # globals: type, mutability, i32.const value, end
            count, j = leb(b, i)
            for _ in range(count):
                if b[j + 2] != 0x41:
                    raise SystemExit(f"{path}: a global without an i32.const initialiser")
                v, j = sleb(b, j + 3)
                j += 1
                globals_.append(v)
        elif sid == 7:  # exports: name, kind, index
            count, j = leb(b, i)
            for _ in range(count):
                ln, j = leb(b, j)
                name = b[j:j + ln].decode()
                kind = b[j + ln]
                idx, j = leb(b, j + ln + 1)
                if kind == 3:
                    exports[name] = idx
        i += n
    if "__heap_base" not in exports:
        raise SystemExit(f"{path}: __heap_base is not exported")
    return globals_[exports["__heap_base"]]


if __name__ == "__main__":
    if sys.argv[1] == "--used":
        print(heap_base(sys.argv[2]))
    else:
        print(pages(sys.argv[1]))
