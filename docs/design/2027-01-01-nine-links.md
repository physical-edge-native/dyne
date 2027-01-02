# Up to nine links per board

2027-01-01, issue #594; decided in pena-meta (decisions/2027-01-01-solver-links.md). Written by an AI assistant (Claude Code).

## What was decided

- A solver may export `dyne_max_links() -> u32`. The firmware gives it that many faces, at most nine: eight neighbours and a
  global model. Without the export a solver has four, as before. Faces 4 and up have no direction.
- `split-actor`, `lbm-actor` and `sn-actor` export it. Their lists and received values are **one pool shared by all links**:
  680 values each way in `split-actor` and `sn-actor`, as many as four full links had. One link still carries at most 170.
- Configurations that name directions (`field2d`, written by `dyne-split-plan`) keep the limit of four.

The reasons for nine and not five or eight are in the issue.

## Memory

**Solvers** (the builds inside `dyne-split`, one compiler for both columns; measured):

| Solver | Pages of 64 KiB | Free before (bytes) | Free now (bytes) |
|---|---:|---:|---:|
| `lbm-actor`, largest | 4 | 7,056 | 3,104 |
| `lbm-actor`, middle | 2 | 3,984 | 800 |
| `lbm-actor`, smallest | 1 | 2,320 | 288 |
| `sn-actor`, largest | 16 | 2,288 | 1,968 |
| `sn-actor`, middle | 4 | 2,288 | 1,968 |
| `sn-actor`, smallest | 1 | 2,288 | 1,968 |
| `split-actor`, largest | 2 | 38,496 | 38,192 |
| `split-actor`, smallest | 1 | 5,728 | 5,424 |

No build needs another page. The proposal had said 0.3 KB for all of them; the airflow solver needs more, because its message
area grows with every link, and its smallest build is now nearly full.

**Firmware**: about 5.9 KB per link in use (computed from `v2link_t`), allocated for the run only.

| Links in use | Firmware memory for them |
|---:|---:|
| 4 | 24 KB |
| 6 | 36 KB |
| 9 | 54 KB |

On an ESP32-DevKitC-VE an allocation of this size goes to the external RAM, so all nine fit. On a board without external RAM
it must be one free piece of internal RAM. Measured there on 2026-11-11: at most about 108 KB in one piece with Wi-Fi running,
of which a solver's page takes 64 KB. So **at most about six links**
are left there, and perhaps fewer: the boot log in issue #82 shows less than 4 KB of internal RAM free once all services run.
If the piece is not there, the run ends with the error `v2 alloc`. None of this was tried on a board with more than four links.

## What is checked

- Bit for bit the run on one device: a box in three dimensions with six neighbours, a pillar of air with eight, a small model
  with four or eight neighbours and the global model. All on simulated boards; the six also through the firmware's C code.
- Solvers from before: one without the export runs parts with four links with the same bits, and a part with six is refused
  by the firmware with the reason. A plan and its files made before this change verify and run as before.
- All earlier checks of the solvers pass. `split-actor` needs about 4.5 % fewer instructions per step for heat and waves.

Not checked: a real board, and how a run slows down over Wi-Fi when every board sends to eight others.
