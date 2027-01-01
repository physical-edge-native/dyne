# Dyne

Dyne is a Rust library that provides the following:

- It takes a training or inference task of a Physical AI model, or a physics simulation, that needs a GPU, together with a map of the devices you have, and splits it into models or subdomain solvers (one solver per subdomain, as in the domain decomposition method, DDM) that run in parallel, or one after another from a queue *(planned)*, on **cheaper GPUs**.
- It takes a training or inference task of a Physical AI model, or a physics simulation, that needs a GPU, together with a map of the devices you have, and splits it into models or subdomain solvers that run in parallel, or one after another from a queue *(planned)*, on **CPUs**.
- It takes a training or inference task of a Physical AI model, or a physics simulation, that needs a CPU, together with a map of the devices you have, and splits it into models or subdomain solvers that run in parallel, or one after another from a queue *(planned)*, on **microcontrollers**.
- It provides the runtime for GPUs *(in progress)*, CPUs and microcontrollers *(in progress)* that runs these models and subdomain solvers.

!!! note "What works today"
    Everything on these pages that is not marked *planned* or *in progress* runs on one PC, where Dyne simulates the devices of your map. See [Status and limits](status.md).

## Which user are you?

1. **You want to train, run or compute, on the devices you have, a Physical AI model or a physics simulation that asks for an expensive GPU, and you want exact results:** go to the [Quickstart](quickstart.md).
2. **You want to split a Physical AI model into pieces small enough for the CPUs, microcontrollers and existing IoT devices on site, losing as little performance as possible; or you want to bring a Physical AI robot into the room you live in or the place you work in, and in the end have the site run autonomously:** go to [Autonomous sites](autonomous-sites.md). This is the core of the project's development now, and it is still on the way. The page explains the Physical-Edge Native Architecture, which we propose for bringing Physical AI on site and running the site autonomously at the lowest possible cost, and the Physical AI model architecture that goes with it ([Structure-Native Model](structure-native-model.md)), and says clearly which stage we have reached.

**Looking for the digital twin of a room?** It moved to its own repository, [biot](https://github.com/physical-edge-native/biot).

Source code: [github.com/physical-edge-native/dyne](https://github.com/physical-edge-native/dyne). Cite with the concept DOI [10.5281/zenodo.24241009](https://doi.org/10.5281/zenodo.24241009).
