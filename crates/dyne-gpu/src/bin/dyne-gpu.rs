//! `dyne` with engines: every command of `dyne`, and `dyne-gpu run DIR --engine NAME` (issue #600).
//!
//! ```text
//! dyne-gpu partition model.onnx --devices device.yaml --parts auto -o out/
//! dyne-gpu run out/ --engine auto|cuda|directml|cpu [--verify-single]
//! ```
//!
//! The devices of the class `gpu` in the device map compute their parts with ONNX Runtime, each in a process of its own;
//! the others with Dyne's own arithmetic. `auto` is the first GPU that works. `cpu` is ONNX Runtime without a GPU, to try
//! the route. All devices are threads of this one computer: several of the class `gpu` share its GPU.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_gpu::engine::PieceEngine;
use dyne_gpu::ort::{Choice, OrtBackend};
use dyne_split::engine::Engine;
use dyne_split::error::SplitResult;
use dyne_split::num::Format;

fn make(name: &str, format: Format) -> SplitResult<Box<dyn Engine>> {
    Ok(Box::new(PieceEngine::new(OrtBackend::start(Choice::parse(name)?, format)?)))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dyne_split::commands::main_with(&args, &mut make) {
        Ok(text) => {
            print!("{text}");
            // as in `dyne`: a replay that found a difference
            if args.first().is_some_and(|a| a == "replay") && dyne_split::heal_cmd::differs(&text) {
                std::process::exit(1);
            }
        }
        Err(e) => e.exit(),
    }
}
