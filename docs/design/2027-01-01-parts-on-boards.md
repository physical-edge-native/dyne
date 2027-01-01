# A part of a plan on the firmware node-esp32

2027-01-01, issue #573. Written by an AI assistant (Claude Code).

## What was decided

`dyne partition` already wrote one file per part: the solver, with the part's configuration in a custom section. The
firmware now reads that section. Nothing of the file's form, of the message format or of the solver interface changed.

- **The configuration stays in the file.** It has a pair per initial value, so it does not fit the firmware's 4 KB
  message. The firmware maps the file from flash, copies only the solver to RAM and reads the pairs in place.
- **The message names the run**: the number of steps and the neighbours' addresses. It also carries the CRC-32 of the
  configuration, so a board with another part, or with a part of another plan, refuses it.
- **The reader takes one fixed form** of the JSON, the one `dyne partition` writes, and refuses anything else. It uses no
  memory of its own, and it is tested with every truncation and with changed bytes.
- **A failed step ends the run** of a part. Before, a code other than 0 was only counted.

## Other ways considered

- *Splitting the configuration over several messages*: more protocol, and the file would still hold the same data.
- *A binary section*: smaller, but it would change files that plans already name by their SHA-256.
- *Building WAMR on the PC for the test*: closer to a board, but a large download in every CI run. The test uses `wasmi`;
  the WebAssembly results do not depend on the runtime, and WAMR was compared with the PC bit for bit on earlier boards.

## What is checked, and what is not

The firmware's own `node_v2.c` runs on the PC, one process per board with UDP between them, and every board reports the
checksum of the run on one device: heat, waves, vibration, transport, and the airflow in three dimensions.

CI builds the firmware with ESP-IDF. Not checked: that the mapping of the flash works, memory on a board beside Wi-Fi, and
the time of a step. Those need a real board (#581).
