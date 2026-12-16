//! A graph split by body structure: a quadruped's per-leg control, one controller per leg in a ring, run through
//! `split_and_run` and checked bit for bit. Runs on a PC only.
//!
//!     cargo run -p dyne-split --example split_by_body
//!
//! **The graph and its sizes** are those of erg's per-leg split (issue #367, `tests/erg_legs.rs`, which cites erg
//! `a8655b5` and gauss `72eb720`; nothing of erg or gauss is copied):
//! - the legs in a ring FL, FR, RR, RL; leg `i` exchanges a 5-value message with `i ^ 1` and `3 - i` every control
//!   step;
//! - a body source holds 9 values (angular velocity, gravity direction, command), which every leg reads;
//! - each leg's own 19 values stay on the leg;
//! - each leg's controller is a 38 → 32 → 32 → 7 network (its operations and memory are the cost model's).
//!
//! **The model is a stand-in**, not erg's learned policy: each leg's controller is a phase oscillator coupled to its
//! two ring neighbours, a classic central pattern generator for legged gaits. A value travels as the first of the
//! message's 5 values; the cost model counts all 5. The sine is `libm`'s, so the bits do not depend on the platform.
//!
//! Issue #401. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::exec::VertexModel;
use dyne_split::netrun::NetOptions;
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{evaluate, Device, Devices, Link, Problem, Split, Vertex};

const F64: u64 = 8;
const LEGS: usize = 4;
const NAMES: [&str; LEGS] = ["FL", "FR", "RR", "RL"];
const BODY_VALUES: u64 = 9;
const OWN_VALUES: u64 = 19;
const MESSAGE_VALUES: u64 = 5;
const LEG_NET: [u64; 4] = [38, 32, 32, 7];

/// A leg's two ring neighbours: the other leg at the same end, and the other leg on the same side.
fn neighbours(i: usize) -> [usize; 2] {
    [i ^ 1, 3 - i]
}

/// Vertex numbers: 0 the body source, 1..=4 each leg's own values, 5..=8 each leg's controller.
const BODY: usize = 0;
fn own(l: usize) -> usize {
    1 + l
}
fn ctrl(l: usize) -> usize {
    1 + LEGS + l
}

/// The graph of erg's per-leg split, and the per-leg split itself (legs on devices 0–3, the body on device 4).
fn per_leg() -> (Problem, Split) {
    let weights: u64 = LEG_NET.windows(2).map(|w| w[0] * w[1]).sum();
    let biases: u64 = LEG_NET[1..].iter().sum();
    let mut p = Problem::default();
    let mut device = Vec::new();
    p.add(Vertex { ops: 0.0, memory: F64 * BODY_VALUES, out_bytes: F64 * BODY_VALUES, raw_owner: None });
    device.push(LEGS);
    for l in 0..LEGS {
        p.add(Vertex { ops: 0.0, memory: F64 * OWN_VALUES, out_bytes: F64 * OWN_VALUES, raw_owner: None });
        device.push(l);
    }
    for l in 0..LEGS {
        p.add(Vertex {
            ops: 2.0 * weights as f64,
            memory: F64 * (weights + biases),
            out_bytes: F64 * MESSAGE_VALUES,
            raw_owner: None,
        });
        device.push(l);
    }
    for l in 0..LEGS {
        p.need(ctrl(l), own(l));
        p.need(ctrl(l), BODY);
        for n in neighbours(l) {
            p.need(ctrl(l), ctrl(n));
        }
    }
    (p, Split { device })
}

/// The stand-in: a trot from four coupled phase oscillators. Diagonal legs (FL–RR, FR–RL) are in phase, and the
/// ring neighbours half a cycle apart.
struct Gait {
    dt: f64,
    omega: f64,
    coupling: f64,
}

impl VertexModel for Gait {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        match v {
            BODY => 1.0,                          // the command: walk forward
            _ if v <= LEGS => 0.0,                // a leg's own sensor value
            _ => 0.3 * (v - 1 - LEGS) as f64,     // the controllers start out of step
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, step: u64, s: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        if v == BODY {
            return *s;
        }
        if v <= LEGS {
            // the leg's own sensor: its foot load, a stand-in signal
            return libm::sin(0.05 * step as f64 + v as f64);
        }
        let l = v - 1 - LEGS;
        let phase = *s;
        let speed = input(BODY);
        let mut pull = 0.0;
        for n in neighbours(l) {
            // a ring neighbour should be half a cycle (pi) away
            pull += libm::sin(input(ctrl(n)) - phase - core::f64::consts::PI);
        }
        phase + self.dt * (self.omega * speed + self.coupling * pull + 0.01 * input(own(l)))
    }
}

fn main() {
    let (problem, by_leg) = per_leg();

    // four leg microcontrollers and a body device twice as fast, all linked (placeholder figures)
    let leg = Device { ops_per_s: 2e7, memory: 64 << 10, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let body = Device { ops_per_s: 4e7, memory: 256 << 10, ..leg };
    let mut devices = Devices { devices: vec![leg, leg, leg, leg, body], links: Vec::new() };
    for a in 0..=LEGS {
        for b in a + 1..=LEGS {
            devices.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    // all four controllers on the body device; each leg keeps only its own values
    let mut central = by_leg.clone();
    for l in 0..LEGS {
        central.device[ctrl(l)] = LEGS;
    }
    let candidates = vec![by_leg.clone(), central, greedy(&problem, &devices, GreedyOptions::default())];
    let names = ["per leg (each controller on its leg)", "all controllers on the body device", "greedy regions"];

    println!("4 legs in a ring {:?}, a body source, controllers {:?}; 5 devices (4 legs, 1 body), 500 control steps", NAMES, LEG_NET);
    for (name, split) in names.iter().zip(&candidates) {
        let r = evaluate(&problem, &devices, split);
        println!("  candidate {name}: {:.3} ms per step, {} bytes between devices", r.step_s * 1e3, r.bytes);
    }
    let r = evaluate(&problem, &devices, &by_leg);
    for (l, name) in NAMES.iter().enumerate() {
        println!(
            "  per leg, leg {name}: sends {} B to {} and {}, receives {} B",
            r.devices[l].bytes_out,
            NAMES[neighbours(l)[0]],
            NAMES[neighbours(l)[1]],
            r.devices[l].bytes_in
        );
    }

    let gait = Gait { dt: 0.01, omega: 6.0, coupling: 2.0 };
    for (label, choice, network) in [
        ("best by the cost model", Choice::Best(candidates.clone()), None),
        ("given: per leg, over a network losing 10% (latency 1 ms, jitter up to 2 ms)", Choice::Given(by_leg.clone()), Some(NetOptions::new(0.1, 1000, 1000))),
    ] {
        let mut options = Options::new(choice);
        options.network = network;
        let out = split_and_run(&problem, &devices, &gait, 500, &options).expect("split and run");
        let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
        println!();
        println!("{label}: {}", names[chosen]);
        println!("{out}");
        let phases: Vec<String> = (0..LEGS).map(|l| format!("{:.3}", out.split_run.values[ctrl(l)] % core::f64::consts::TAU)).collect();
        println!("final phases (rad) {NAMES:?}: [{}]", phases.join(", "));
    }
}
