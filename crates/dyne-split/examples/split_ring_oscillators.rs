//! A problem that is not a grid, split over three devices and checked bit for bit: a ring of coupled oscillators
//! with chords across it. The code of the guide docs/en/split-your-own-model.md.
//!
//!     cargo run -p dyne-split --example split_ring_oscillators
//!     cargo run -p dyne-split --example split_ring_oscillators -- --broken
//!
//! With `--broken` the model breaks the rule that a vertex's update may depend only on its arguments, and the
//! check says so. Issue #383. Written by an AI assistant (Claude Code), 2026-12-16.

use std::cell::Cell;

use dyne_split::exec::VertexModel;
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{evaluate, Device, Devices, Link, Problem, Split, Vertex};

/// Masses on the ring.
const N: usize = 60;
/// Every `CHORD`-th mass is also tied to the mass opposite it on the ring.
const CHORD: usize = 6;

/// Step 1: the problem graph, by hand. One vertex per mass; an edge `u -> v` says that `v` needs `u`'s position
/// every step.
fn ring_with_chords() -> Problem {
    let mass = Vertex { ops: 12.0, memory: 16, out_bytes: 8, raw_owner: None };
    let mut p = Problem::default();
    for _ in 0..N {
        p.add(mass);
    }
    for v in 0..N {
        p.need(v, (v + N - 1) % N); // left neighbour on the ring
        p.need(v, (v + 1) % N); // right neighbour
        if v % CHORD == 0 {
            p.need(v, (v + N / 2) % N); // the mass across the ring
        }
    }
    p
}

/// The neighbours a mass is tied to, in a fixed order: left, right, and across if it has a chord.
fn ties(v: usize) -> Vec<usize> {
    let mut t = vec![(v + N - 1) % N, (v + 1) % N];
    if v % CHORD == 0 {
        t.push((v + N / 2) % N);
    }
    t
}

/// Step 2: the model, one mass at a time. The state is (position, velocity); the update is a semi-implicit Euler
/// step of a mass pulled towards each mass it is tied to.
struct Oscillators {
    k: f64,
    dt: f64,
    /// Break the rules on purpose (see `update`).
    broken: bool,
}

thread_local! {
    /// Only for the broken model: a running sum over the masses this thread has updated in the current step.
    static RUNNING: Cell<(u64, f64)> = const { Cell::new((u64::MAX, 0.0)) };
}

impl VertexModel for Oscillators {
    type State = (f64, f64);
    fn init(&self, v: usize) -> (f64, f64) {
        RUNNING.with(|r| r.set((u64::MAX, 0.0)));
        // one mass displaced, the rest at rest
        (if v == 7 { 1.0 } else { 0.0 }, 0.0)
    }
    fn value(&self, _v: usize, s: &(f64, f64)) -> f64 {
        s.0
    }
    fn update(&self, v: usize, step: u64, s: &(f64, f64), input: &dyn Fn(usize) -> f64) -> (f64, f64) {
        let (x, vel) = *s;
        // the force: always summed in the same order (the order of `ties`), on whichever device the mass is
        let mut force = 0.0;
        for u in ties(v) {
            force += self.k * (input(u) - x);
        }
        if self.broken {
            // Against the rules: a damping term from a running sum over the masses updated before this one in the
            // same step. That sum depends on which masses share a device and in what order they are visited, as a
            // sum over a whole block does.
            let sum = RUNNING.with(|r| {
                let (st, acc) = r.get();
                let acc = if st == step { acc } else { 0.0 };
                r.set((step, acc + x * x));
                acc
            });
            force -= 1e-3 * sum * vel;
        }
        let vel = vel + self.dt * force;
        (x + self.dt * vel, vel)
    }
}

fn main() {
    let broken = std::env::args().any(|a| a == "--broken");
    let problem = ring_with_chords();

    // Step 3: the devices at hand: two slow ones and one four times faster, all linked. Placeholder figures, not
    // measurements of real boards.
    let slow = Device { ops_per_s: 1e6, memory: 64 << 10, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let fast = Device { ops_per_s: 4e6, ..slow };
    let link = |a, b| Link { a, b, bytes_per_s: 1e5, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 };
    let devices = Devices { devices: vec![slow, slow, fast], links: vec![link(0, 1), link(0, 2), link(1, 2)] };

    // Step 4: candidate splits, and one call. Arcs of 20 masses each, and regions grown in proportion to speed.
    let arcs = Split { device: (0..N).map(|v| v / (N / 3)).collect() };
    let regions = greedy(&problem, &devices, GreedyOptions::default());
    let candidates = vec![arcs, regions];
    let names = ["equal arcs", "greedy regions"];
    let model = Oscillators { k: 1.0, dt: 0.05, broken };
    let out = split_and_run(&problem, &devices, &model, 400, &Options::new(Choice::Best(candidates.clone())))
        .expect("split and run");

    println!("ring of {N} masses, a chord at every {CHORD}th, 3 devices (speeds 1, 1, 4), 400 steps{}", if broken {
        ", broken model"
    } else {
        ""
    });
    for (name, split) in names.iter().zip(&candidates) {
        let r = evaluate(&problem, &devices, split);
        println!("  candidate {name}: {:.3} ms per step, {} bytes between devices", r.step_s * 1e3, r.bytes);
    }
    let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
    println!("chosen split: {}", names[chosen]);
    println!("{out}");
}
