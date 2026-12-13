"""Writes the test network built into split-actor's `mlp` build (issue #340): erg's policy shape 67-48-48-8 in
mlp-core's .dynm format (version 1, f64 weights; tanh, ReLU, none), with deterministic weights.

Usage: python scripts/make_split_test_model.py [OUT]   (default crates/split-actor/models/test-67-48-48-8.dynm)
The weights come from a 64-bit linear congruential generator, the same as crates/dyne-split/tests/mlp_split.rs
(values(n, 7, 0.3)), so the file is the same on every platform. CI regenerates it and compares.
Written by an AI assistant (Claude Code), 2026-12-13.
"""
import os
import struct
import sys

WIDTHS = [67, 48, 48, 8]
ACTS = [1, 2, 0]  # tanh, ReLU, none (mlp-core ACT_*)
MASK = (1 << 64) - 1


def values(n, seed, scale):
    s, out = seed, []
    for _ in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & MASK
        out.append(((s >> 11) / float(1 << 53) * 2.0 - 1.0) * scale)
    return out


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "crates", "split-actor", "models", "test-67-48-48-8.dynm")
    n_params = sum(WIDTHS[l - 1] * WIDTHS[l] + WIDTHS[l] for l in range(1, len(WIDTHS)))
    b = bytearray(b"DYNM")
    b += struct.pack("<HH", 1, 0)
    b += struct.pack("<IIII", WIDTHS[0], len(WIDTHS) - 1, n_params, 0)
    for l in range(1, len(WIDTHS)):
        b += struct.pack("<IIII", 1, WIDTHS[l - 1], WIDTHS[l], ACTS[l - 1])
    for w in values(n_params, 7, 0.3):
        b += struct.pack("<d", w)
    with open(out, "wb") as f:
        f.write(bytes(b))
    print(f"{out}: {len(b)} bytes, {n_params} parameters")


if __name__ == "__main__":
    main()
