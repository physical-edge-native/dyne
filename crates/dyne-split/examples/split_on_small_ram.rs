//! Splits that must fit in small memories: a 2D heat grid on three microcontroller-class devices and one larger
//! device, where some candidate splits do not fit and the outcome says why. Runs on a PC only.
//!
//!     cargo run -p dyne-split --example split_on_small_ram
//!
//! The memory budgets are placeholders for this example (what is left for the field on a small device, and on a
//! larger one), not the specification of any board. Issue #399. Written by an AI assistant (Claude Code),
//! 2026-12-16.

use dyne_split::build::{grid, rectangles, Stencil};
use dyne_split::exec::VertexModel;
use dyne_split::partition::{greedy, weighted_runs, GreedyOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{Device, Devices, Link, Split, Vertex};

const NX: usize = 64;
const NY: usize = 48;

struct Heat;

impl VertexModel for Heat {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        if (28..36).contains(&(v % NX)) && (20..28).contains(&(v / NX)) {
            100.0
        } else {
            20.0
        }
    }
    fn value(&self, _v: usize, u: &f64) -> f64 {
        *u
    }
    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let (i, j) = (v % NX, v / NX);
        if i == 0 || j == 0 || i == NX - 1 || j == NY - 1 {
            return *u;
        }
        *u + 0.2 * ((input(v - 1) - 2.0 * *u + input(v + 1)) + (input(v - NX) - 2.0 * *u + input(v + NX)))
    }
}

/// Rows of the grid in runs sized to the given weights, one run per device.
fn strips(weights: &[f64]) -> Split {
    let mut device = Vec::new();
    for (d, &(_, rows)) in weighted_runs(NY, weights).iter().enumerate() {
        device.extend(std::iter::repeat_n(d, rows * NX));
    }
    Split { device }
}

fn main() {
    // 16 bytes per point: the value and the next value, 48 KiB for the whole grid
    let problem = grid([NX, NY], Stencil::Axis, Vertex { ops: 55.0, memory: 16, out_bytes: 8, raw_owner: None });

    // three small devices with 10 KiB each for the field, one larger with 40 KiB and four times the speed
    // (placeholders)
    let small = Device { ops_per_s: 1e7, memory: 10 << 10, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let large = Device { ops_per_s: 4e7, memory: 40 << 10, ..small };
    let mut devices = Devices { devices: vec![small, small, small, large], links: Vec::new() };
    for a in 0..4 {
        for b in a + 1..4 {
            devices.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }

    let candidates = vec![
        Split { device: vec![3; problem.len()] },
        rectangles([NX, NY], [2, 2]),
        strips(&[1.0, 1.0, 1.0, 1.0]),
        strips(&[1.0, 1.0, 1.0, 4.0]),
        greedy(&problem, &devices, GreedyOptions::default()),
    ];
    let names = [
        "all on the larger device",
        "equal rectangles 2x2",
        "equal strips",
        "strips sized to speed",
        "greedy regions",
    ];
    println!("grid {NX}x{NY} (48 KiB of field), 3 small devices with 10 KiB each, 1 larger with 40 KiB and 4x the speed");
    for (i, name) in names.iter().enumerate() {
        println!("  candidate {i}: {name}");
    }
    let out = split_and_run(&problem, &devices, &Heat, 100, &Options::new(Choice::Best(candidates.clone())))
        .expect("at least one candidate fits");
    let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
    println!("chosen: candidate {chosen}, {}", names[chosen]);
    println!("{out}");
}
