//! Classical or learned solver per region, inside the split decision (issue #474): a 1D heat chain of 65 points on
//! four devices, each region allowed the classical update or the learned solver (the time-discrete physics-informed
//! network of `crates/heat1d-pinn-actor`). Runs on a PC only.
//!
//!     cargo run --release -p dyne-split --example split_solver_choice
//!
//! **The accuracy figure is measured**, the others are placeholders. CI step 23 (`theory/guarantee/residual_bound.py`,
//! #159, #197) runs this chain in `dyne-sim` with the learned solver on devices 1 and 3 and the classical update on the
//! others, 39 steps at r = 0.041, and measures the sum of the one-step defects: 1.410e-4, which bounds the distance
//! from the classical solution. Here it enters as a per-step defect of 1.410e-4 / 39 for the learned solver, so that
//! 39 steps give that bound. The operations per point of both solvers, the devices and links are placeholders.
//!
//! The choice: an option is refused when `steps * defect > target` (the bound uses the largest defect of any learned
//! region, the maximum norm, so regions are tested one by one) or when the region's device is too slow for it; among
//! the rest the cost model takes the fastest. With these placeholders the learned solver costs more per point, so it
//! is allowed under a loose target but not chosen; the rows say so. Nothing here claims one solver is better.
//!
//! Written by an AI assistant (Claude Code), 2026-12-18.

use dyne_split::solver_choice::{choose, SolverOption};
use dyne_split::{Device, Devices, Link, Problem, Split, Vertex};

const POINTS: usize = 65;
const DEVICES: usize = 4;
const STEPS: u64 = 39;
/// Measured in CI step 23: the sum of the one-step defects of the mixed chain over 39 steps.
const MEASURED_DEFECT_SUM: f64 = 1.410e-4;

fn main() {
    let mut p = Problem::default();
    for _ in 0..POINTS {
        p.add(Vertex { ops: 5.0, memory: 16, out_bytes: 8, raw_owner: None });
    }
    for v in 1..POINTS {
        p.need(v, v - 1);
        p.need(v - 1, v);
    }
    let regions: Vec<usize> = (0..POINTS).map(|v| v * DEVICES / POINTS).collect();
    let split = Split { device: regions.clone() };
    let board = Device { ops_per_s: 1e7, memory: 130 << 10, joules_per_op: 1e-8, power_w: None, domain: 0, central: false };
    let mut d = Devices { devices: vec![board; DEVICES], links: Vec::new() };
    for a in 0..DEVICES - 1 {
        d.links.push(Link { a, b: a + 1, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
    }
    let options = vec![
        SolverOption { name: "classical".into(), ops_per_vertex: 5.0, memory_per_vertex: 16, defect_per_step: 0.0, needs_ops_per_s: None },
        SolverOption {
            name: "learned".into(),
            ops_per_vertex: 400.0,
            memory_per_vertex: 64,
            defect_per_step: MEASURED_DEFECT_SUM / STEPS as f64,
            needs_ops_per_s: None,
        },
    ];
    let all = vec![options.clone(); DEVICES];
    println!("1D heat chain, {POINTS} points on {DEVICES} devices, {STEPS} steps; per region: classical or learned");
    println!("learned solver's defect: {MEASURED_DEFECT_SUM:.3e} over {STEPS} steps (measured, CI step 23); other figures are placeholders");
    for target in [1e-5, 1e-3] {
        let c = choose(&p, &split, &d, &regions, &all, STEPS, target);
        let names: Vec<&str> = c.option.iter().map(|k| k.map_or("none", |k| options[k].name.as_str())).collect();
        let refused: Vec<String> = c
            .refused
            .iter()
            .enumerate()
            .flat_map(|(r, v)| v.iter().map(move |(k, why)| format!("region {r} {} ({why})", ["classical", "learned"][*k])))
            .collect();
        println!("  target {target:.0e}: chosen {names:?}; bound {:.3e}; step {:.3} ms by the cost model", c.bound, c.report.step_s * 1e3);
        println!("    refused: {}", if refused.is_empty() { "none (learned allowed in every region, not chosen: it costs more per point here)".to_string() } else { refused.join(", ") });
    }
    // the assignment CI step 23 measured, for comparison: learned on regions 1 and 3
    let measured_bound = MEASURED_DEFECT_SUM;
    println!("  measured in CI step 23 with learned on regions 1 and 3: bound {measured_bound:.3e} (the sum of defects; final error 5.065e-05)");
}
