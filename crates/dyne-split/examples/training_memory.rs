//! What one training step of an ONNX model needs on one device, by count, for several values of `--recompute` (issue #561).
//! Nothing is trained and no split is made: seconds, where `dyne partition --task train` of a large model takes minutes.
//!
//!     cargo run --release -p dyne-split --example training_memory -- model.onnx [parameters.txt]
//!
//! With a list of parameters only those have gradients. Plain gradient descent; momentum adds the gradients' amount once,
//! Adam twice. A split needs more in all, for what the parts send each other.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use dyne_split::opgraph::OpGraph;
use dyne_split::optrain::{schedule, training_memory_in};
use dyne_split::train::Optimizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = args.next().ok_or("the model's file is missing")?;
    let mut g = OpGraph::from_onnx_file(&model, &[]).map_err(|e| e.message)?;
    if let Some(list) = args.next() {
        let names: Vec<String> = std::fs::read_to_string(list)?.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(str::to_string).collect();
        g.train_only(&names).map_err(|e| e.message)?;
    }
    println!("{} trained numbers in {} tensors, {} operators", g.params.iter().map(|&v| g.values[v].len()).sum::<usize>(), g.params.len(), g.nodes.len());
    println!("bytes: segments (--recompute), weights, gradients, values and error terms at the fullest moment, all together; operators computed twice");
    let mut best = (u64::MAX, 0);
    for n in [0usize, 2, 4, 8, 12, 16, 24, 32, 48, 64] {
        let (m, s) = (training_memory_in(&g, Optimizer::Sgd, n), schedule(&g, n));
        println!("{n:>3} {:>14} {:>14} {:>14} {:>14} {:>6}", m.weights, m.gradients, m.activations + m.backward_pass, m.total(), s.again.iter().filter(|&&a| a).count());
        best = best.min((m.total(), n));
    }
    println!("least: --recompute {} with {} bytes", best.1, best.0);
    Ok(())
}
