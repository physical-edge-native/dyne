# New input at every use of a small model on a board

2027-01-01, issue #608. Written by an AI assistant (Claude Code).

## What was decided

- **A board takes the newest values it has and does not wait for a sensor.** The boards already wait for each other in every
  exchange; waiting for sensors too would make the slowest sensor set the pace of all.
- **Two ways in, one store:** the board's own sensor code calls `dyne_input_put` (`node-esp32/main/dyne_input.h`), and other
  devices send a datagram. The store keeps the newest values per place and when they were sampled.
- **Only derived numbers.** A place has as many values as the model has inputs for it. Distances or other readings have no form here.
- **The file's input is the default** for a place until its first value. Without `"input"` in the start message nothing changes.
- **The model does not see the age**, and the board reports it. A model that should react to old values gets the age, or what
  follows from it, as one of its inputs.
- **Two optional exports of the solver**, `dyne_input_len` and `dyne_input`. Every other solver works as before; asking for live
  input with one is refused before the run.
- **No new kind of message.** The datagram is the boards' envelope with one `IFACE_BAND` message. It has a port of its own, the
  one after the boards', so that it can neither delay nor be taken for an exchange between boards.

- **A board knows where every part's board is** (`dyne_input_board`), not only its neighbours: a sensor sees places of boards with
  which the model has nothing to exchange. What such code sends, and on which port, is its own affair.

## Record and replay

Nobody knows before a run which values a use will take. So no checksum can be given in advance, and a board instead publishes for
every use its input, the ages and its output, as the numbers' bits. `dyne-split-boards out/ --replay records.txt` computes the same
uses on one device and compares. Every use gets a whole new input, so a use stands for itself and a lost record costs only that use,
which the command counts.

## A run

```text
dyne-split-boards out/ --addresses boards.txt --live 300 --period-ms 200 -o messages/
dyne-split-boards out/ --addresses boards.txt --live 300 --period-ms 200 --join global
dyne-split-boards out/ --addresses boards.txt --live 300 --period-ms 200 --feed 1      (made-up values, without sensors)
mosquitto_sub -h <PC> -v -t 'dyne/node/+/use' > records.txt
dyne-split-boards out/ --replay records.txt
```

## What it costs

| For 21 places with 3 inputs each | | |
|---|---:|---|
| Giving the solver its input | 2,852 instructions per use, about 1 ms | counted; the time is an estimate at 310 ns per instruction, without the cost of 63 calls into the solver |
| Memory on a board | about 1.2 KB, and 2.7 KB for a moment per record | computed |
| Solver's memory | 16 bytes; the file is 387 bytes longer | measured |

One use of a model of this size takes about 400,000 instructions.

## Limits

- Input without a place, which goes to the global model, stays as in the files.
- A datagram holds 170 values. lwIP keeps only a few datagrams that have not been read; the board reads them between exchanges, not
  while it computes, so a fast sender loses some. The next ones replace them.
- Each board takes its values at its own moment. The boards' moments differ by their offsets at the start and by waiting for each
  other. Nothing aligns them yet.
- A newer value replaces an older one. Combining what several boards see of one place is the work of the code that derives the values.
- The message needs the devices' common clock for the time of sampling. Without it the time of arrival counts, and the age comes
  out too small by the time on the way.
- A small model on a computer (`--join DEVICE`) takes no new input; the global model on one is fine.

## What is checked, and what is not

Three boards as processes of the firmware's C code, a tenth of the exchanges lost, values arriving while they run, for a model with 3
inputs and 2 outputs per place: every recorded use has the bits of one device. A changed bit in a record is found. Datagrams that do
not fit change nothing. Times of sampling are checked only in the test of the store, because those processes have no common clock.

Not checked: anything on a real board, above all the time a use takes beside Wi-Fi and a sensor task.
