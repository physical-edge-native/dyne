#!/usr/bin/env python3
"""Run the boards' solver split-actor.wasm under wasmtime on one board's configuration (issue #459).

  python scripts/runtime_compare_wasmtime.py CFG.json SPLIT_ACTOR.wasm

CFG.json is written by `cargo run --release -p dyne-split --example runtime_compare -- CFG.json`: the dyne_cfg pairs
of a one-board heat plan (values as their 64-bit patterns), the steps and the expected CRC-32. The board is set up as
dyne's simulated boards set it up (dyne_cfg for every pair, then dyne_init2d with a 1x1 block, as node-esp32 does),
stepped, and its values' CRC-32 (little-endian f64, as the firmware reports it) compared with the expected one.
Prints the time per step on this machine; exits 1 if the CRC-32 differs. Needs the wasmtime package.
Written by an AI assistant (Claude Code), 2026-12-17.
"""
import json
import struct
import sys
import time
import zlib

import wasmtime


def main():
    cfg = json.load(open(sys.argv[1]))
    engine = wasmtime.Engine()
    store = wasmtime.Store(engine)
    module = wasmtime.Module.from_file(engine, sys.argv[2])
    inst = wasmtime.Instance(store, module, [])
    ex = inst.exports(store)
    for k, bits in cfg["cfg"]:
        ex["dyne_cfg"](store, k, struct.unpack("<d", struct.pack("<Q", bits))[0])
    code = ex["dyne_init2d"](store, 1, 1, 0, 0, 1.0, 1.0, 1.0)
    if code != 0:
        print(f"dyne_init2d returned {code}")
        sys.exit(1)
    steps = cfg["steps"]
    t = time.perf_counter()
    for _ in range(steps):
        ex["dyne_step"](store)
    dt = time.perf_counter() - t
    n = ex["dyne_len"](store)
    data = b"".join(struct.pack("<d", ex["dyne_get"](store, k)) for k in range(n))
    crc = zlib.crc32(data) & 0xFFFFFFFF
    ok = crc == cfg["expected_crc32"]
    print(f"split-actor.wasm under wasmtime: {dt * 1e6 / steps:.1f} us per step, CRC-32 {crc:#010x}: "
          f"{'expected' if ok else 'DIFFERS from ' + hex(cfg['expected_crc32'])}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
