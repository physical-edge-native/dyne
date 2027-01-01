# The parts of a split on several computers

2027-01-01, issue #625. Written by an AI assistant (Claude Code) before the code. That it is to be built is the maintainer's
decision; how, below, is the assistant's.

## The commands

On every other computer, once:

    dyne node --listen 192.168.1.20:4700        prints a key, and waits

On the computer that has the plan:

    dyne run out/ --on computers.txt [--verify-single] [--engine auto]

`computers.txt` has a line per device of the plan: its name, and `here` or `ip:port key`. The result and the report are on the
computer where `dyne run` was typed.

## What is reused

- **The runner in turns** (#570). Its devices are threads that share no numbers and exchange messages in a fixed order per
  pair. Here a device's messages to a device elsewhere go through a connection, and the rest of the runner does not know.
  So parts in turns and parts on a GPU (#600) need nothing of their own.
- **The messages of `dyne-wire`, unchanged**: the envelope with its CRC-32 around `IFACE_BAND` messages. An envelope holds
  at most 1436 bytes and is not split, so a longer exchange is several envelopes, each with a border number of its own (as
  the parts of the lattice Boltzmann method on boards already do).
- **The split, the plan's checks and the report** of `dyne run`. Every computer reads the plan's directory and checks it as
  `dyne run` does.

## Decisions

1. **TCP between computers.** Boards use UDP with one message per link and step, sent again after 100 ms. One step of a dense
   layer is hundreds of envelopes; sent at once they overflow a receiver's buffer, and every lost one costs 100 ms. TCP does
   that work. *Alternative:* UDP with a window of its own, which would be TCP written again. Boards keep UDP; a computer
   joins a run of boards with `dyne-split-boards`, as before. A mixed run of boards and this runner is not in the first
   version.
2. **The connection has a small protocol around the envelopes**: who it is, which run, how many envelopes have arrived, signs
   of life, and an error text. It is not part of `dyne-wire` and no board sees it.
3. **A broken connection is made again, and nothing is lost or counted twice.** The sender keeps what the other side has not
   confirmed; after a new connection each side says how much it has.
4. **Direct connections between the computers that exchange values**, no broker. The computer with the plan only connects
   and never listens, so the others need one open port each and it needs none.
5. **The plan's files go over the same connection**, into a folder of the run that is deleted at the end. Every file is
   checked by its SHA-256, and a name that could mean a place outside that folder is refused. In the first version every computer gets
   the whole model file and reads only its share of the weights from it. *Alternative:* a file per part, which needs less
   disk; later.
6. **Input values go only to the devices that own or read them**, as in the split.

## A computer that is lost

Each connection carries a sign of life every second. After three missed ones the connection is given up and made again; if
that does not succeed within 10 s, the computer is lost. The first version **ends the run on all computers, with an error
that names the lost one**. It does not hand its parts to another computer. Three missed signs is the rule of
the self-healing run (`heal`) too, which is where taking over belongs later; its signs come every 100 ms, for devices of
which others take over at once. Here a lost computer only ends a run, and a false alarm would cost more than a second.

For a later version that goes on without the lost computer, in step with the self-healing run: the times become settings
with the names of `runtime.yaml` (`heartbeat_interval_s`, `heartbeat_timeout_s`), "a computer is lost" and "the run ends because
of it" are kept apart (`on_loss`, issue #621), and every computer says which step it finished last and keeps the state it
can go back to.

## Who may connect

- **Nothing listens by default.** `dyne node` needs the address to listen on, and takes only addresses of a private network
  or of the computer itself. `--allow-any-address` lifts that and says what it means.
- **A key.** `dyne node` makes a random one at each start and prints it. Both sides prove that they know it without sending
  it (HMAC-SHA-256 over random numbers of both). The numbers are new for every connection. Without the key
  nothing is read beyond a hello of 256 bytes at most, a wrong proof has to wait a second for its answer, and 8 callers at a
  time can be without a proof. The size of every later frame is checked before memory is taken for it. Two nodes of a run get a
  key for that run, sent to them covered by their own.
- **Not encrypted.** Whoever can read the network's traffic can read the model and the values, and whoever can change it can
  change them. The page for users says so: a network of one's own, or a tunnel (SSH, VPN).
- A node computes plans and nothing else: it starts no program that comes over the network.

## Pass conditions, fixed before measuring

| | Condition |
|---|---|
| C1 | Two and three processes on one machine give the bits of one device, for a dense ONNX model and heat in 32 and 64 bits, in one turn and in several. |
| C2 | The same with connections that break at random moments and with delays: the same bits, and the same count of bytes sent for the first time. |
| C3 | A process that is killed ends the run on the others within 15 s, with an error that names it. |
| C4 | A wrong key, another version of `dyne`, a changed file and an address that is not private are refused, each with its reason. |
| C5 | Two real computers give the bits of one device. Time per inference or step and the time spent waiting are reported as measured, whatever they are. |

## What was checked (2027-01-01)

C1 to C4 hold, with processes on one Linux machine (`crates/dyne-split/tests/computers.rs`, and unit tests in
`computers.rs` for the version and for files that do not arrive whole). Every device of a model has a state of its own, and every
computer has its own files of a grid. Tests make each element or layer NaN that was neither computed there nor sent there: the bits stay those
of one device. A message that lacks its last element or layer then shows in every case tried (issue #636). In C2 the connections were broken 11 to 38 times per
run. **C5 is open**: nothing has run on two real computers yet. The steps are in
`docs/2027-01-01-two-computers-runbook.md`.

## Not in the first version

Going on after a computer is lost; training; models that were converted; problems with a global component; the realtime mode;
`--save`; finding computers by themselves; encryption.
