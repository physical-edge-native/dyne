# Autonomous sites

To have Physical AI take over human work and make a site run autonomously takes many steps. Building a digital twin, developing models for prediction, observation and control, bringing in a robot: each of them asks for GPUs, and over measurement and development as a whole the cost in computing resources, money and labour is enormous.

To cut this cost, we built Dyne, a library that lets cheaper GPUs, CPUs and microcontrollers run these in parallel:

1. training of Physical AI models
2. inference with Physical AI models
3. physics simulations

**Physical AI is expensive to bring in today. Dyne aims to lower the total cost by using comparatively cheap computing resources together, by having groups of small models cooperate, and by building classical physics simulation in.** Whether it does lower the cost is still to be measured; what runs today is on the page [Status and limits](status.md).

## Physical-Edge Native Architecture

This project pictures an autonomous site like this: small models, placed on the sensors in the space and on the nodes in the robot, form a network. They rely on a global model on a GPU in the cloud for support, and the robot enters the space and works there. We call this way of running things the **Physical-Edge Native Architecture**.

In 2026 many services call themselves "edge native architecture". We use a name of our own because the idea differs: in a time when computing resources such as microcontrollers are everywhere in the physical environment without being noticed, the physical space itself is made into AI, so that Physical AI runs at low cost. The architecture is meant to bring out what small models, each fitting on a microcontroller, can do as a group. Its assumptions, principles and limits are on the [architecture site](https://physical-edge-native.github.io/).

**As a use of Dyne, the goal is what this picture shows:** small models on the sensors in the space and on the nodes in the robot form a network, rely on a global model on a GPU in the cloud for support, and the robot enters the space and works there.

![The vision of an autonomous site: sensors in the space and nodes in the robot form a network](img/pena-vision.jpg)

_An illustration of the goal, not a photograph of a working system._

The robot is [erg](https://github.com/physical-edge-native/erg), an open-source four-legged robot in development, which is to be controlled by a [Structure-Native Model](structure-native-model.md).

![The simulation model of the four-legged robot erg](img/erg-model.png){ width="420" }

_erg's simulation model (simplified shapes). The robot itself is not finished._

## The way to an autonomous site, and where we are

Each step below says what it is for, what already runs or has been checked, what is missing, and the goal.

| Step | Where we are |
|---|---|
| 1. [Digital twin](#1-digital-twin) | the shape of a small room, measured with six microcontrollers |
| 2. [Prediction model](#2-prediction-model) | a public weather model is split and runs, on simulated devices; no model for indoor air yet |
| 3. [Observation model](#3-observation-model) | a public depth model is converted without training; no model that gives tokens to a control model yet |
| 4. [Control model](#4-control-model) | a public robot model is split and runs, on simulated devices, slowly |
| 5. [The robot](#5-the-robot) | designed; the first robot is being built |
| 6. [Safety, operation and maintenance](#6-safety-operation-and-maintenance) | a run goes on after the loss of a device, on simulated devices |

### 1. Digital twin

- **What for.** To copy the arrangement and shape of the things in a space into a digital twin at almost no cost, with the devices that are already there, and to keep it up to date in real time: also when people move things, when things move because of what people do, and when people are in the space. Where needed, also temperature, the flow of air, other gases or liquids, gas concentration, or vibration.
- **What already runs.** About six microcontrollers with distance sensors copy the rough shape of a room of about 10 m² within 5 minutes. (The code moved to its own repository, [biot](https://github.com/physical-edge-native/biot), so that Dyne can be used as a library.)
- **What is missing.** Walls are not seen over their full length, and parts of the shape are wrong; more nodes would probably solve this. We cannot yet claim that existing IoT devices alone are enough. For the shape alone, the LiDAR of a smartphone would do, and we expect that to be the better choice at many sites. What differs is that the twin can be updated in real time, and that its devices can form a sensor network with a robot that enters the space.
- **Goal.** Microcontrollers and other devices spread through a real space, if possible IoT products that exist already, make the digital twin. Reinforcement learning (RL) for robots runs inside it. When a robot enters the space, it forms a sensor network with the devices of the twin.

### 2. Prediction model

- **What for.** To predict the state of places the twin does not cover, and the state a little ahead: things moving or changing shape, temperature, airflow, how a gas spreads.
- **What already runs.** GraphCast, a public weather forecasting model, was split for four PCs with 16 GB of memory each, joined by cable. Inference and one training step run. The four PCs were simulated on one computer ([record](https://github.com/physical-edge-native/dyne/blob/main/docs/2026-12-28-public-model-operators.md)). The run counted what each device would hold and send; the parts did not yet compute with separate memories (in progress, [#636](https://github.com/physical-edge-native/dyne/issues/636)).
- **What is missing.** There is no trained model yet that predicts the airflow in a room.
- **Goal.** A trained model that is built into such a twin and predicts the arrangement and shape of things, the flow of gases and liquids, gas concentration, vibration and so on, running as a Structure-Native Model: a global model and local models spread over the devices.

### 3. Observation model

- **What for.** To turn what a robot's sensors (camera, LiDAR, depth camera) give into tokens that a control model can take. Also, to use the output of a digital twin or a prediction model in place of the robot's own observation, and turn that into such tokens.
- **What already runs.** Depth Anything 3, a public model that estimates depth from pictures, was converted into a Structure-Native Model without training it again, and its accuracy was checked on 100 photographs. Accuracy and traffic trade off: the less the parts send each other, the further the result is from the original ([record](https://github.com/physical-edge-native/dyne/blob/main/docs/2026-12-29-depth-anything-3-on-photographs.md)). The run on the photographs counted what each device would hold and send; the parts did not compute with separate memories in it. In a separate run of the exact split, without conversion, inference and one training step of Depth Anything 3 Small were computed part by part, each part with its own values and those it was sent, on one computer, and the results had the bits of one device ([#673](https://github.com/physical-edge-native/dyne/pull/673)). The converted model has not been run in that way yet ([#636](https://github.com/physical-edge-native/dyne/issues/636)).
- **What is missing.** There is no model yet that turns sensor values into tokens for a control model.
- **Goal.** Such a model for erg, should it get a camera, LiDAR or depth camera; and one that takes the twin and the prediction model built into it in place of erg's own observation.

### 4. Control model

- **What for.** To control the whole body of a robot: models that control each part of the body precisely, and a model that coordinates them over the whole body.
- **What already runs.** π0, a public model used for controlling robots, was split over six devices of 8 GB, and inference and one training step run. The devices were simulated on the CPU of one computer. The run counted what each device would hold and send; the parts did not yet compute with separate memories (in progress, [#636](https://github.com/physical-edge-native/dyne/issues/636)).
- **What is missing.** Speed: Dyne's runtime took about 9 to 20 times as long as ONNX Runtime for the parts of π0, on one thread of a CPU ([record](https://github.com/physical-edge-native/dyne/blob/main/docs/2026-12-31-pi0-by-roles.md)).
- **Goal.** A Structure-Native Model that controls erg together with the digital twin and the prediction and observation models built into it.

### 5. The robot

- **What for.** To design and build, for no more than several hundred thousand yen, a robot that can enter a real space where people live or work and do some work there.
- **What already runs.** erg, an open-source four-legged robot, is designed, and building the first one has begun. We are trying to make it walk in simulation with a Structure-Native Model. With a conventional central control model it already walks in simulation.
- **What is missing.** The robot is not finished, and walking has not been tested on the real robot.
- **Goal.** erg enters a real space, controlled by a Structure-Native Model that works together with the digital twin and its prediction and observation models. This is the vision in the picture above.

### 6. Safety, operation and maintenance

- **What for.** To keep the whole going when a node of the network fails; to find and repair the one node or local model that is at fault; and to get the same result in every environment, so that a fault on site can be reproduced and examined elsewhere.
- **What already runs.** Self-healing that follows the device map `device.yaml` ([commands](modes.md#when-a-device-is-lost)), on simulated devices. The failures are simulated: the lost device is marked as lost, but its values are not really taken away. That recovery works when the values are really gone is not shown yet ([#626](https://github.com/physical-edge-native/dyne/issues/626)).
- **What is missing.** A run can go on after the loss of a device only if the remaining devices have enough memory and network. (If not, Dyne says so when it makes the split.)
- **Goal.** Not settled yet. Ideas and comments are welcome in [GitHub Discussions](https://github.com/physical-edge-native/dyne/discussions).
