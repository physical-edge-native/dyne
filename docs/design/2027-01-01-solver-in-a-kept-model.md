# A physics solver in place of one part of a model that keeps its weights

- Date: 2027-01-01. Issue #606. Written by an AI assistant (Claude Code). **Status: proposal; nothing is built.**
- Given: in a trained conversion a part can be replaced by a solver today (`dyne replace out/ --part N --solver problem.toml`), because its small models exchange
  the values of the places themselves. The task asks for the same in a model that keeps its weights (`--convert-mode inherit`, message passing).

## What is in the way

A message-passing model computes in rounds. Before the first one it turns the values of every vertex into a longer vector (the encoder), in every round each vertex
reads its neighbours' vectors, and after the last one the vector becomes the output (the decoder). **Neighbouring parts exchange these vectors, not physical values.** A solver has none. So
the question is not how the solver computes its part, which works as today, but what the neighbours get in its place, in every round.

## Options

| | What the neighbours get | Result of the other parts | Work of the part | Judgement |
|---|---|---|---|---|
| **A. Keep a strip** | the vectors of the original: the part goes on computing the network for its places within `R` rounds of the border, and the solver gives its outputs | **the original's, bit for bit** | the solver and a strip of `R` places; with many rounds or a small part that is the whole network besides the solver | **recommended** |
| B. The last vectors, or zeros | something the network never saw | changed without a bound | the solver only | rejected: nobody can say what comes out |
| C. A translator | vectors that a small trained map makes of the solver's values | changed; measured on data | the solver and the map | possible later: it needs training, and the error is an experiment of its own |
| D. The neighbours compute the strip | the part's input values, once | the original's, bit for bit | the solver only; the neighbours compute more | the same as A with the work on the other side; worth it only where the replaced part is on the weaker device |

`R` is the number of rounds: after `R` rounds a neighbour's output depends on vertices at most `R` edges inside the part.

**Why A.** Nothing else changes: the other parts, their files and their traffic stay as they are, and a test can ask for equal bits. What the part gains is what a solver is for
(a result with known properties inside its own area), not less work. For a model with 16 rounds, such as GraphCast, the strip is the whole part on any division we use; the command then says
so with the two amounts of work.

## What the user has to say

A solver knows physical units; a model has its own. A short file names, for each value of the solver, which input and which output number of a vertex it is, with a factor and an offset
(`value = factor x number + offset`), and whether the output is the next value or its change. Without it the replacement is refused. Vertices must be the solver's places: the same positions, each once.

## Pass conditions, before building

- The other parts' outputs have the bits they had, for every part replaced, one after the other.
- The replaced part's outputs are the solver's step, to rounding.
- `dyne verify` makes the plan again, and the plan says that the part has both solvers and how much work each is.
- Tried on a message-passing model that was trained on the same equation. If there is none of a real size whose equation Dyne has, the record says that this was shown on a small one only.

## To be decided

1. A (recommended), or another option.
2. Whether this is worth building now. Dyne has solvers for heat, waves, vibration, diffusion, transport and airflow. None of the public models we converted computes one of them, so the first user would be a model that we train ourselves.
