//! A small control network split over devices and checked bit for bit against mlp-core's own inference: a
//! legged robot's per-leg policy (67 inputs, two hidden layers of 48 with ReLU, 8 outputs; the shape of erg's leg
//! policy). Runs on a PC only.
//!
//!     cargo run -p dyne-split --example split_leg_policy
//!
//! The weights are the deterministic test file `bench-c5/assets/erg_leg_f64.dynm`, not a trained policy. Issue #391.
//! Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::build::{mlp, mlp_rows};
use dyne_split::mlp_model::MlpVertices;
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{evaluate, Device, Devices, Link, Split};
use mlp_core::{new_mlp, LOAD_OK};

const MODEL: &[u8] = include_bytes!("../../../bench-c5/assets/erg_leg_f64.dynm");

/// A fixed observation vector (only the bits matter): values in (-1, 1) from a linear congruential generator.
fn observation(n: usize) -> Vec<f64> {
    let mut s = 12345u64;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|y| y.to_bits()).collect()
}

fn main() {
    // the network, loaded by mlp-core (the library mlp-actor runs on the devices)
    let load = || {
        let mut m = Box::new(new_mlp());
        m.load_buf_mut()[..MODEL.len()].copy_from_slice(MODEL);
        assert_eq!(m.model_load(MODEL.len()), LOAD_OK);
        m
    };
    let m = load();
    let x = observation(m.n_in());

    // the reference: mlp-core's own inference, not split
    let mut reference = vec![0.0; m.n_out()];
    assert_eq!(load().eval_point(&x, &mut reference), m.n_out() as i32);

    // the network as a graph: one vertex per input and per neuron, one step per layer
    let net = MlpVertices::new(&m, x);
    let widths = net.widths().to_vec();
    let problem = mlp(&widths);

    // the devices: two microcontrollers and one four times faster, all linked (placeholder figures)
    let slow = Device { ops_per_s: 1e7, memory: 256 << 10, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let fast = Device { ops_per_s: 4e7, ..slow };
    let link = |a, b| Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 };
    let devices = Devices { devices: vec![slow, slow, fast], links: vec![link(0, 1), link(0, 2), link(1, 2)] };

    // candidates: everything on the fast device, rows over 2 and over 3 devices, greedy regions
    let candidates = vec![
        Split { device: vec![2; problem.len()] },
        mlp_rows(&widths, 2, 0),
        mlp_rows(&widths, 3, 0),
        greedy(&problem, &devices, GreedyOptions::default()),
    ];
    let names = ["all on the fast device", "rows over 2 devices", "rows over 3 devices", "greedy regions"];
    println!("network {:?} ({} parameters), 3 devices (speeds 1, 1, 4), one inference = {} steps", widths, m.n_params(), net.steps());
    for (name, split) in names.iter().zip(&candidates) {
        let r = evaluate(&problem, &devices, split);
        println!("  candidate {name}: {:.3} ms per inference, {} bytes between devices", r.step_s * 1e3 * net.steps() as f64, r.bytes * net.steps());
    }

    // the best by the cost model, and a given split over all three devices
    for (label, choice) in [("best by the cost model", Choice::Best(candidates.clone())), ("given: rows over 3 devices", Choice::Given(candidates[2].clone()))] {
        let out = split_and_run(&problem, &devices, &net, net.steps(), &Options::new(choice)).expect("split and run");
        let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
        println!();
        println!("{label}: {}", names[chosen]);
        println!("{out}");
        let same = bits(net.output(&out.split_run.values)) == bits(&reference);
        println!("output equals mlp-core's unsplit inference bit for bit: {}", if same { "yes" } else { "no" });
    }
}
