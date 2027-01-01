# host_run: the firmware's run loop on a PC

`board` is one board as a process: the firmware's own C code for the synchronous run (`main/node_v2.c` and the files it
uses without ESP-IDF), compiled by the PC's C compiler, with UDP sockets of the PC in place of Wi-Fi and the WebAssembly
runtime `wasmi` in place of WAMR. What is replaced is in `csrc/` and `stubs/`. Used by `tests/` (issue #573):

- `board PART.wasm MESSAGE.json PORT` loads a part's file as the firmware does, takes the message as if it had arrived on
  `dyne/cfg/<id>`, runs, and prints every message it would publish, one per line: the topic, a space, the JSON.

What this does not show: memory on a board, the time a step takes, Wi-Fi, flash, and WAMR itself. Those need a board.

Linux and macOS (the C code uses POSIX sockets). Written by an AI assistant (Claude Code), 2027-01-01.
