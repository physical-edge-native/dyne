//! `dyne` with engines: every command of `dyne`, and `dyne-gpu run DIR --engine NAME` (issue #600).
//!
//! ```text
//! dyne-gpu partition model.onnx|problem.toml --devices device.yaml --parts auto -o out/
//! dyne-gpu run out/ --engine auto|cuda|directml|cpu [--verify-single]
//! ```
//!
//! The devices of the class `gpu` in the device map compute their parts with an engine, each in a process of its own; the
//! others with Dyne's own arithmetic. All devices are threads of this one computer: several of the class `gpu` share its GPU.
//!
//! | | an ONNX model (feature `onnxruntime`) | heat, wave, vibration (feature `cuda`) |
//! |---|---|---|
//! | `auto` | ONNX Runtime on the first GPU that works | the kernel on an NVIDIA GPU |
//! | `cuda` | ONNX Runtime with CUDA | the kernel on an NVIDIA GPU |
//! | `directml` | ONNX Runtime with DirectML | refused |
//! | `cpu` | ONNX Runtime without a GPU, to try the route | the kernel compiled by a C compiler, to try the route |
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::engine::{Engine, Engines, Grid, GridEngine};
use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;

struct Gpu;

#[allow(dead_code)]
fn without(feature: &str) -> SplitError {
    SplitError::bad_input("--engine", format!("this program was built without the feature {feature} (cargo build -p dyne-gpu --features onnxruntime,cuda)"))
}

impl Engines for Gpu {
    #[cfg(feature = "onnxruntime")]
    fn network(&mut self, wanted: &str, format: Format) -> SplitResult<Box<dyn Engine>> {
        use dyne_gpu::ort::{Choice, OrtBackend};
        Ok(Box::new(dyne_gpu::engine::PieceEngine::new(OrtBackend::start(Choice::parse(wanted)?, format)?)))
    }

    #[cfg(not(feature = "onnxruntime"))]
    fn network(&mut self, _wanted: &str, _format: Format) -> SplitResult<Box<dyn Engine>> {
        Err(without("onnxruntime"))
    }

    #[cfg(feature = "cuda")]
    fn grid(&mut self, wanted: &str, grid: &Grid) -> SplitResult<Box<dyn GridEngine>> {
        use dyne_gpu::kernels::{GridRunner, Target};
        let target = match wanted {
            "auto" | "cuda" => Target::Cuda,
            "cpu" => Target::CCompiler,
            "directml" => return Err(SplitError::mode_unsupported("--engine", "the kernels of the physics solvers are for CUDA, not for DirectML")),
            _ => return Err(SplitError::bad_input("--engine", format!("{wanted} is none of auto, cuda, directml, cpu"))),
        };
        Ok(Box::new(GridRunner::new(target, grid)?))
    }

    #[cfg(not(feature = "cuda"))]
    fn grid(&mut self, _wanted: &str, _grid: &Grid) -> SplitResult<Box<dyn GridEngine>> {
        Err(without("cuda"))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dyne_split::commands::main_with(&args, &mut Gpu) {
        Ok(text) => {
            print!("{text}");
            // as in `dyne`: a replay that found a difference, or cannot tell
            if args.first().is_some_and(|a| a == "replay") {
                std::process::exit(dyne_split::heal_cmd::replay_status(&text));
            }
        }
        Err(e) => e.exit(),
    }
}
