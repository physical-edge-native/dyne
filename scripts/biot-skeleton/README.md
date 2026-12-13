# biot

biot holds the digital-twin parts of [Dyne](https://github.com/physical-edge-native/dyne): the room-shape
solver that runs on microcontrollers, the simulator scenes that drive it, the room's exports (OpenFOAM, MJCF), and the
tools and records of the room experiments. It was moved out of Dyne at commit `@DYNE_REV@`
([dyne#331](https://github.com/physical-edge-native/dyne/issues/331)). `EXPORTED_FROM_DYNE.md` lists what moved and
how its history was kept. Dyne keeps the splitting library, the solvers and the firmware. biot uses Dyne's crates
pinned to one commit.

Status: just moved. The code is as it was in Dyne; names and documents will follow.

## Check without hardware

    bash scripts/ci-check.sh

Needs Rust stable with the `wasm32-unknown-unknown` target. The check builds the room-shape solver, runs the moved
unit tests, and compares a split room-shape run with its single-device run bit for bit, with pinned CRC-32 values.

## Licence

MIT OR Apache-2.0, as Dyne (`LICENSE-MIT`, `LICENSE-APACHE`).

*This README was written by an AI assistant (Claude Code) when the code moved.*
