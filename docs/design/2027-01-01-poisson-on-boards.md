# A Poisson problem on microcontrollers

2027-01-01, issue #575. Written by an AI assistant (Claude Code).

## What was decided

- **The same solver file as for small models** (`crates/sn-actor`), with a third form: one part of a linear system solved by
  iteration. Both are parts beside one global component, with the same lists, links and messages.
- **The global component runs on a larger device** that takes part in the boards' run (`dyne-split-boards --join global`).
  It alone decides when the solve has ended, and it solves the coarse problem.
- **One iteration is three exchanges**: border values; summaries; orders with corrections. Two would need the boards to
  send their summary after they have received, within one exchange, which the firmware's loop does not do.
- **A board gets its own correction and its neighbours'**, not those of all parts as a plan counts. It needs no others.
- **The boards are told how many iterations to do**: as many as the solve on one device takes. If they are told more, they
  keep their values after the end.

## What is checked, and what is not

The values of the same iteration on one device, bit for bit: lines, planes and a room, `f64` and `f32`, a source so small or
large that the residuals must be scaled, and iterations beyond the end. The plane also runs through the firmware's C code,
with and without lost datagrams. A run that ends two iterations early fails the comparison, as it should.

Not checked: a real board. An iteration needs three exchanges; at the median of 17 to 20 ms per exchange measured on
2026-11-17, that is about 50 to 60 ms per iteration without the computation (an estimate).

## Still missing

- `dyne partition` writes no file for these parts and says so in the plan; `dyne-split-boards` writes them from the plan.
  Putting them into the plan changes what a plan counts as memory, which is the partitioner's side.
- A board has nine links (issue #594), so a part has at most eight neighbours here.
- The other equations of #575.
