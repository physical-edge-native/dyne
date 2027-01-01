# A physics solver in place of one part of a model that keeps its weights

- Date: 2027-01-01. Issue #606. Written by an AI assistant (Claude Code). **Status: option A, decided by the coordinating session, is built** (`dyne_split::sn::strip`, `dyne replace out/ --part N --solver problem.toml --values FILE --data FILE`).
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

**Why A.** The other parts and their files stay as they are, and a test can ask for equal bits. What the part gains is what a solver is for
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

## What was built, and what the proposal had missed

- **One message more.** A solver reads the physical values next to its border, and the neighbours send only vectors. So they send these values too, once
  per use. The plan counts them (56 bytes more on 7168 in the trial below).
- **The strip** is found backwards from what the part sends: to its neighbours and, where the global model reads one of its vertices, to the global
  model. It is not a fixed width.
- **For which uses the other parts keep their bits:** for every use with the same inputs. `dyne run` runs one inference and feeds nothing back.
  Where a program makes the outputs the next inputs, the bits are equal in the first use only; from the second on the inputs differ,
  and the global model carries that to every part.
- **The plan** says `hybrid` for the part, with the rounds, the vertices of the strip, and the operations left and before. The claim of
  equality with the original goes away: the measure on the given data takes its place.
- Refused: airflow (no linear equation), conversions that exchange less than everything, models whose inputs and outputs are at different sets of
  vertices (GraphCast), and outputs that the solver does not give. Solvers on microcontrollers in such a model are not there either.

## Results (2027-01-01)

No public model we have computes an equation that Dyne has a solver for, and the model trained in the stokes repository is not a message-passing one.
So the model is a small one, trained for this (`scripts/kept_solver_trial.py`, about a minute): heat on 16 x 12 places, 12 coarse vertices for the global
model, 4 devices. **This is a limit: no real model was tried.** The measure is `1 - relative L2` of the change in one step over 8 fields that
were not in the training.

| Rounds | Part replaced | Accuracy before | After | Vertices in the strip | Operations of the network left |
|---:|---|---:|---:|---:|---:|
| 2 | 0 | 0.9643 | 0.9703 | 33 of 48 | 17 % |
| 2 | 1 | 0.9643 | 0.9683 | 30 of 48 | 17 % |
| 2 | 2 | 0.9643 | 0.9681 | 33 of 48 | 17 % |
| 2 | 3 | 0.9643 | 0.9696 | 30 of 48 | 17 % |
| 8 | 0 | 0.9646 | 0.9701 | all | 74 % |
| 8 | 1 | 0.9646 | 0.9683 | all | 73 % |
| 8 | 2 | 0.9646 | 0.9679 | all | 74 % |
| 8 | 3 | 0.9646 | 0.9713 | all | 73 % |

- In all eight the other three parts have the bits they had without the solver.
- **The accuracy had to go up.** The right answers are this solver's own step, so the replaced part has no error but rounding. It shows that the values
  are connected rightly, and not that a hybrid is better than the network on measured data.
- With 8 rounds a quarter of the operations is saved, all of it after the last exchanges that others need. The solver's own work is not in these
  numbers, and no time was measured.
