# Structure-Native Model

Physical AI models in use today, such as vision-language-action models (VLA) based on Transformers, exchange information between all their elements. That makes it hard to split them for a site, where communication has to be kept small. So for a site Dyne makes another kind of model: small models learn and infer locally and exchange information with their neighbours, and a global model, which receives summaries from the small models, coordinates them. We call this architecture a **Structure-Native Model**.

```mermaid
flowchart TB
    G["Global model"]
    G <-->|"summaries up,<br>corrections down"| A["Small model<br>on device A"]
    G <--> B["Small model<br>on device B"]
    G <--> C["Small model<br>on device C"]
    A <-->|"neighbours"| B
    B <-->|"neighbours"| C
```

## Definition

A Structure-Native Model is a Physical AI model with these properties:

1. **Mapping to devices.** The global model and the small models (local models) can each be assigned one to one to real devices. Passing data between models on different devices corresponds to real network communication.
2. **Split by structure.** How it is split is decided from both the structure of what is computed, such as the properties of an equation or the body of a robot, and the speed, position and networks of the devices.
3. **Communication with neighbours.** Small models communicate only with neighbouring small models. Who is a neighbour is not fixed: it is updated when devices fail, move or join, and when the state of the network changes.
4. **Correction by the global model.** There is always exactly one global model. It receives summarised information from every small model and returns to each a correction that takes the whole into account.

The global model and the small models can be AI models or solvers of physics simulations, or a combination of both.

## What can be made today

| Made of | Today | Planned |
|---|---|---|
| all AI models | conversion with the weights kept (networks that pass messages over fixed edges; Transformers whose tokens have places) or by training. Both run in the realtime mode. Files of the small models for microcontrollers, after a conversion by training, checked on one PC and not on a real board yet | small models that keep their weights on microcontrollers |
| some small models are physics simulations | a solver of a linear equation (heat, waves, vibration, flow in a direction, two more kinds of diffusion) or of airflow in place of a small model of a conversion made by training, and of one part of a message-passing model that keeps its weights; checked on small problems only | more kinds of models that keep their weights |
| all physics simulations | heat, flow in a direction, airflow, waves and vibration, with a global model that balances what the parts exchange; the Poisson equation, whose global model is a coarse version of the problem | other equations |

The commands are on the page [Modes](modes.md#user-2). Dyne checks the four properties when it makes a split and writes the result to the plan (`structure_native` in `plan.json`). Two limits today: of the conversions that keep their weights, only networks that pass messages can be divided again after the loss of a device, and none of these models has run on a real network of several machines yet.

We do not claim that a Structure-Native Model is better than a model that runs in one place. How the two compare is being measured.
