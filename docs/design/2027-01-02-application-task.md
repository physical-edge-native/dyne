# An application's own task in the board firmware

2027-01-02, issue #697. Written by an AI assistant (Claude Code). Decided by the coordinator (an AI assistant) on the proposal of this
session; what was weighed is below.

## What was decided

- `node-esp32` takes in the C files of folders that the build names (`DYNE_APP_DIR`, `build.ps1 -App`), and calls two functions they
  provide (`node-esp32/main/dyne_app.h`): one at the start, one for commands that the firmware does not know.
- **Firmware only.** The messages between the boards and the solver's interface do not know of it. Messages of an application have
  UDP ports of their own.
- **Without the option nothing is compiled.** The added lines in `main.c` stand behind `#ifdef DYNE_APP`, after the last place that
  uses a line number, so the compiler gets the same text with the same line numbers as before.
- The solver for what moves can take an application's cells: `dyne-split-boards --motion STEPS,ROWS,live` writes its files without the
  test picture. In steps by the clock the boards publish what they took from each other, not the cells they were given, so such a
  run cannot be computed again from its records.
- The PC build of the firmware (`node-esp32/host_run`) has the same option. Frames of the distance sensor come from a file there, in
  the form in which the recording firmware writes them, so a recording can be played to an application.

## Why, and what else was possible

- **The application's code at a fixed commit inside dyne.** Less work, but the general library would depend on the repository of
  one demo.
- **An ESP-IDF component of its own.** The firmware would call the component and the component the firmware, a circle between two
  libraries. Compiling the files into the firmware's own component avoids it.
- **A second WebAssembly module for the sensor's processing.** It would keep the application apart from the firmware, but needs an
  interface for frames and messages, which is a change of the kind that `contracts.md` names.

## Limits

- An application's code runs with the firmware's rights: an error in it stops the board.
- It shares memory, processor time and the radio with the run. Nothing here limits that; measure it.
- Not run on a board yet. Checked: the example on three boards as processes of the firmware's C code, whose recorded uses have the
  bits of one device, and the firmware's build with the example in CI.
