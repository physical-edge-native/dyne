//! Measures what each kind of operator costs in a run in turns, against the work `schedule::work` counts for it (issue
//! #571): `cargo run --release -p dyne-split --example turns_cost -- MODEL.onnx...`. The figures in `schedule.rs` were
//! fitted with this. The times are of the computer it runs on.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;

use dyne_split::model_inputs::drawn_inputs;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::turns::{run, Turn, Turns};
use dyne_split::schedule::work;

fn main() {
    for path in std::env::args().skip(1) {
        let g = OpGraph::from_onnx_file(&path, &[]).unwrap_or_else(|e| panic!("{}", e.message));
        let (inputs, _) = drawn_inputs(&g, 1, &[]).unwrap_or_else(|e| panic!("{}", e.message));
        // one operator per turn, so that its computing is timed by itself
        let turns = Turns { turns: (0..g.nodes.len()).map(|k| Turn { nodes: (k, k + 1), streamed: Vec::new() }).collect(), ahead: false, piece: 64 << 20, kept: 64 << 20 };
        let r = run(&g, None, &turns, &[inputs]).unwrap_or_else(|e| panic!("{}", e.message));
        let mut of: BTreeMap<&str, (usize, f64, f64)> = BTreeMap::new();
        for (k, node) in g.nodes.iter().enumerate() {
            let x = of.entry(&node.onnx_op).or_default();
            *x = (x.0 + 1, x.1 + work(&g, k, &[(0, g.values[node.out].len())]), x.2 + r.spent[k][0].computing);
        }
        println!("{path}\n{:<20}{:>6}{:>12}{:>12}{:>16}", "operator", "count", "work", "seconds", "work per second");
        for (name, (count, work, seconds)) in &of {
            println!("{name:<20}{count:>6}{work:>12.3e}{seconds:>12.4}{:>16.3e}", work / seconds);
        }
        let (w, s) = of.values().fold((0.0, 0.0), |a, x| (a.0 + x.1, a.1 + x.2));
        println!("{:<20}{:>6}{w:>12.3e}{s:>12.4}{:>16.3e}", "all", g.nodes.len(), w / s);
    }
}
