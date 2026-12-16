//! Split a 2D heat problem over four devices of different speed, run it, and check it bit for bit against one
//! device. Runs on a PC only: no boards, no WebAssembly.
//!
//!     cargo run -p dyne-split --example split_heat_on_pc
//!
//! Issue #381. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::build::{grid, rectangles, Stencil};
use dyne_split::exec::VertexModel;
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::netrun::NetOptions;
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{evaluate, Device, Devices, Link, Vertex};

const NX: usize = 48;
const NY: usize = 32;

/// 1. The model, one grid point at a time: the explicit heat equation with fixed edges and a hot square.
struct Heat {
    r: f64,
}

impl VertexModel for Heat {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let (i, j) = (v % NX, v / NX);
        if (20..28).contains(&i) && (12..20).contains(&j) {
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
        // the same operations in the same order on every device: the condition for a bit-exact split
        *u + self.r * ((input(v - 1) - 2.0 * *u + input(v + 1)) + (input(v - NX) - 2.0 * *u + input(v + NX)))
    }
}

fn main() {
    // 2. The problem graph: every point needs its four neighbours. About 55 instructions per point and step
    //    (measured for Dyne's heat solver), 8 bytes of state and 8 bytes sent per neighbour value.
    let problem = grid([NX, NY], Stencil::Axis, Vertex { ops: 55.0, memory: 16, out_bytes: 8, raw_owner: None });

    // 3. The devices at hand: two slow ones and two four times faster, all linked to each other. The figures are
    //    placeholders for this example, not measurements of real boards.
    let slow = Device { ops_per_s: 1e7, memory: 256 << 10, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let fast = Device { ops_per_s: 4e7, ..slow };
    let mut devices = Devices { devices: vec![slow, slow, fast, fast], links: Vec::new() };
    for a in 0..4 {
        for b in a + 1..4 {
            devices.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }

    // 4. Candidate splits: equal rectangles in three shapes, and regions grown in proportion to device speed.
    let candidates = vec![
        rectangles([NX, NY], [4, 1]),
        rectangles([NX, NY], [2, 2]),
        rectangles([NX, NY], [1, 4]),
        greedy(&problem, &devices, GreedyOptions::default()),
    ];
    let names = ["rectangles 4x1", "rectangles 2x2", "rectangles 1x4", "greedy regions"];

    // 5. One call: choose the best candidate by the cost model, check the constraints, run it with one thread per
    //    device, run it on one device, compare.
    let options = Options::new(Choice::Best(candidates.clone()));
    let out = split_and_run(&problem, &devices, &Heat { r: 0.2 }, 200, &options).expect("split and run");

    let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
    println!("grid {NX}x{NY}, 4 devices (speeds 1, 1, 4, 4), 200 steps");
    for (name, split) in names.iter().zip(&candidates) {
        let r = evaluate(&problem, &devices, split);
        println!("  candidate {name}: {:.3} ms per step, {} bytes between devices", r.step_s * 1e3, r.bytes);
    }
    println!("chosen split: {}", names[chosen]);
    println!("{out}");

    // 6. The same split over a virtual network that loses 20% of the messages (each lost one is sent again), with
    //    1 ms latency and up to 4 ms jitter, so messages arrive out of order. The result must not change a bit.
    let mut lossy = Options::new(Choice::Given(out.split.clone()));
    lossy.network = Some(NetOptions::new(0.2, 1000, 2000));
    let net = split_and_run(&problem, &devices, &Heat { r: 0.2 }, 200, &lossy).expect("split and run over the network");
    println!();
    println!("the same split over a lossy, delaying network (loss 0.2, latency 1 ms, jitter up to 4 ms):");
    println!("{net}");
}
