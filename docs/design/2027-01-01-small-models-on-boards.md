# Small models on microcontrollers, the global model on a larger device

2027-01-01, issue #574. Written by an AI assistant (Claude Code).

## What was decided

- **A solver of its own, `crates/sn-actor`**, on the interface the boards' solvers already have. The firmware did not
  change: a small model is one more file with a part's configuration in it (docs/design/2027-01-01-parts-on-boards.md).
- **Weights are part of the configuration**, so the firmware leaves that text in flash. The solver copies them into its
  own memory as 4 or 8 bytes each, because WebAssembly cannot read flash directly.
- **The larger device speaks the boards' messages.** `dyne-split-boards --join global` runs the global model on a computer
  and takes part in the run like one more board, without the limit of four links. A small model that the plan puts on a
  larger device runs its file there in the same way.
- **One use of a model with one round is two exchanges**: border values and summaries first, corrections second. The first
  round is computed after the second exchange. Every further round is one more exchange.
- **The input is in the file**, like the initial values of a physics problem. Feeding sensor readings is a later step.

## Limits

- Four links per board. Beside the global model a small model can have three neighbours, so an inner part of a division in
  two dimensions is refused, with the reason. Lifting this changes the interface between firmware and solver, which is a
  contract between repositories and needs a proposal.
- 170 values per message, and 1 MiB for weights, lists and values.
- Not covered: models converted with their weights kept, and the small models of a body's parts.

## What it costs

`crates/dyne-split/examples/small_model_costs.txt`, for 64 places per board with up to four neighbours each:

| Format and width | Instructions per place (counted) | Time per place on an ESP32 (estimated) |
|---|---|---|
| `f32`, 4 | 9,400 | 3 ms |
| `f32`, 8 | 16,900 | 5 ms |
| `f32`, 16 | 32,900 | 10 ms |
| `f32`, 32 (the default) | 67,800 | 21 ms |
| `f64`, 32 | 66,800 | 21 ms |

**The times are an estimate, not a measurement.** They take 310 ns per instruction, from the wave run of 2026-11-17 on the
boards (interpreter, 348,000 instructions in about 108 ms). That run computed in `f64`; `f32` may be faster.

- Comparing the widths puts about three quarters of the instructions in `tanh`, some 330 each. Its formula is part of the
  promise of equal bits, so it was not changed.
- A controller with a period of 20 ms would have room for about one place per board at the default width and about four
  at width 8, before any time for the radio. An exchange took a median of 17 to 20 ms per step in that run, and one use
  needs two. **So a 20 ms period is out of reach with this radio path, whatever the model's size.**
- One use sends 568 bytes from the first part here, headers and envelopes included. Most of that is headers: every link
  carries a message in both exchanges. Values travel as 8 bytes also in `f32`, where a plan counts 4.

## What is checked, and what is not

Files and global model give the bits of the converted model on one device: `f32` and `f64`, networks and linear weights, a
part with a classical solver, a part the global model does not reach, several uses, and every activation. Through the
firmware's C code as well, with 30 % of the received datagrams dropped.

Not checked: anything on a real board.
