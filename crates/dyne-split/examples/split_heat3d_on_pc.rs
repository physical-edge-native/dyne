//! Split a 3D heat problem over four devices of different speed, run it, and check it bit for bit against one
//! device. Runs on a PC only: no boards, no WebAssembly. The same calls as the 2D example (split_heat_on_pc); only
//! the grid has a third axis.
//!
//!     cargo run -p dyne-split --example split_heat3d_on_pc
//!
//! Issue #393. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::build::{grid, rectangles, Stencil};
use dyne_split::exec::VertexModel;
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{evaluate, Device, Devices, Link, Vertex};

const NX: usize = 24;
const NY: usize = 20;
const NZ: usize = 16;

/// (i, j, k) of point v: row-major with axis 0 fastest, as `build::grid` numbers them.
fn ijk(v: usize) -> (usize, usize, usize) {
    (v % NX, (v / NX) % NY, v / (NX * NY))
}

/// The explicit heat equation on a 7-point stencil with fixed faces and a hot cube inside.
struct Heat3d {
    r: f64,
}

impl VertexModel for Heat3d {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let (i, j, k) = ijk(v);
        if (8..14).contains(&i) && (6..12).contains(&j) && (5..10).contains(&k) {
            100.0
        } else {
            20.0
        }
    }
    fn value(&self, _v: usize, u: &f64) -> f64 {
        *u
    }
    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let (i, j, k) = ijk(v);
        if i == 0 || j == 0 || k == 0 || i == NX - 1 || j == NY - 1 || k == NZ - 1 {
            return *u;
        }
        let (sx, sz) = (1, NX * NY);
        let u = *u;
        // the same operations in the same order on every device: x, then y, then z
        u + self.r
            * ((input(v - sx) - 2.0 * u + input(v + sx))
                + (input(v - NX) - 2.0 * u + input(v + NX))
                + (input(v - sz) - 2.0 * u + input(v + sz)))
    }
}

fn main() {
    let problem = grid([NX, NY, NZ], Stencil::Axis, Vertex { ops: 70.0, memory: 16, out_bytes: 8, raw_owner: None });

    // two slow devices and two four times faster, all linked (placeholder figures, not measurements)
    let slow = Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let fast = Device { ops_per_s: 4e7, ..slow };
    let mut devices = Devices { devices: vec![slow, slow, fast, fast], links: Vec::new() };
    for a in 0..4 {
        for b in a + 1..4 {
            devices.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }

    let candidates = vec![
        rectangles([NX, NY, NZ], [4, 1, 1]),
        rectangles([NX, NY, NZ], [2, 2, 1]),
        rectangles([NX, NY, NZ], [1, 2, 2]),
        rectangles([NX, NY, NZ], [1, 1, 4]),
        greedy(&problem, &devices, GreedyOptions::default()),
    ];
    let names = ["slabs 4x1x1", "columns 2x2x1", "columns 1x2x2", "slabs 1x1x4 (cut along z)", "greedy regions"];
    println!("grid {NX}x{NY}x{NZ} ({} points), 4 devices (speeds 1, 1, 4, 4), 100 steps", NX * NY * NZ);
    for (name, split) in names.iter().zip(&candidates) {
        let r = evaluate(&problem, &devices, split);
        println!("  candidate {name}: {:.3} ms per step, {} bytes between devices", r.step_s * 1e3, r.bytes);
    }

    let model = Heat3d { r: 0.15 };
    for (label, choice) in [
        ("best by the cost model", Choice::Best(candidates.clone())),
        ("given: slabs cut along z", Choice::Given(candidates[3].clone())),
    ] {
        let out = split_and_run(&problem, &devices, &model, 100, &Options::new(choice)).expect("split and run");
        let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
        println!();
        println!("{label}: {}", names[chosen]);
        println!("{out}");
    }
}
