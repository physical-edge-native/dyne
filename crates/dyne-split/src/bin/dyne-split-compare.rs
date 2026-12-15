//! dyne-split-compare: the partitioners of `dyne-split` side by side on Dyne's own cases (issue #355).
//!
//! ```text
//! dyne-split-compare            # prints the table (Markdown) to standard output
//! ```
//!
//! For every case it splits the problem with each partitioner that applies and evaluates the split with
//! `dyne_split::evaluate`:
//!
//! - **structure-aware**: `rectangles` with the block counts of `best_rectangles` (equal devices only), strips of rows
//!   sized by `weighted_runs` to each device's speed, and for the network `mlp_rows` (every layer's rows in
//!   consecutive blocks, the inputs on device 0);
//! - **general**: `greedy` with its default options;
//! - **chosen by the cost model**: `best_grid_split` (issue #357), the structured grid shape with the shortest step;
//! - **worst case**: a scattered split (vertex `v` on device `(7919·v) mod n`), which no partitioner would choose.
//!
//! The columns are bytes sent between devices per step, the step time of the cost model (the slowest device's
//! compute plus its receive time), the busiest device's load over its ideal share, joules per step, and the largest
//! number of neighbouring devices a device exchanges with (the firmware allows at most 4).
//!
//! The device and link figures below are **placeholders**, the same for every partitioner, so only the comparison
//! between rows of one case means something: a device of 10^7 operations per second and 10^-9 J per operation, and
//! links of 10^6 bytes per second, 1 ms latency, no loss and 10^-7 J per bit. They are not measurements of the
//! ESP32 boards (issue #247 measures those). Every number is computed, deterministically, so CI pins the table.
//!
//! Written by an AI assistant (Claude Code), 2026-12-14.

use dyne_split::build::{grid, mlp, mlp_rows, rectangles, Stencil};
use dyne_split::partition::{best_grid_split, best_rectangles, greedy, weighted_runs, GreedyOptions, GridShape};
use dyne_split::{evaluate, Device, Devices, Link, Problem, Split, Vertex};

/// Devices of the given relative speeds (1.0 = 10^7 operations per second), every pair linked.
fn devices(speeds: &[f64]) -> Devices {
    let mut d = Devices::default();
    for &s in speeds {
        d.devices.push(Device { ops_per_s: 1e7 * s, memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
    }
    for a in 0..speeds.len() {
        for b in a + 1..speeds.len() {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

/// Strips of rows of an `nx × ny` grid, sized to the devices' speeds (`weighted_runs` over the rows).
fn strips(nx: usize, ny: usize, speeds: &[f64]) -> Split {
    let mut device = Vec::with_capacity(nx * ny);
    for (d, &(_, rows)) in weighted_runs(ny, speeds).iter().enumerate() {
        device.extend(core::iter::repeat_n(d, rows * nx));
    }
    Split { device }
}

fn scattered(n: usize, devices: usize) -> Split {
    Split { device: (0..n).map(|v| (7919 * v) % devices).collect() }
}

/// One row of the table.
fn row(case: &str, devs: &str, name: &str, p: &Problem, d: &Devices, s: &Split) -> String {
    let r = evaluate(p, d, s);
    let total_ops: f64 = r.devices.iter().map(|c| c.ops).sum();
    let total_speed: f64 = d.devices.iter().map(|x| x.ops_per_s).sum();
    let ideal = total_ops / total_speed;
    let load = r.devices.iter().map(|c| c.compute_s).fold(0.0, f64::max) / ideal;
    let n = d.devices.len();
    let mut nb = vec![vec![false; n]; n];
    for t in &r.traffic {
        nb[t.from][t.to] = true;
        nb[t.to][t.from] = true;
    }
    let max_nb = nb.iter().map(|x| x.iter().filter(|&&b| b).count()).max().unwrap_or(0);
    format!(
        "| {case} | {devs} | {name} | {} | {:.3} | {:.3} | {:.3e} | {max_nb} |",
        r.bytes,
        r.step_s * 1e3,
        load,
        r.joules
    )
}

fn speeds_label(s: &[f64]) -> String {
    if s.iter().all(|&x| x == s[0]) {
        format!("{} equal", s.len())
    } else {
        s.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(":")
    }
}

fn main() {
    println!("| case | devices | partitioner | bytes/step | step (ms) | max load / ideal | J/step | max neighbours |");
    println!("|---|---|---|---:|---:|---:|---:|---:|");
    // heat and waves share this graph (the 5-point stencil); only the operations per point differ
    let point = Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None };
    let speed_sets: [&[f64]; 5] = [&[1.0; 2], &[1.0; 4], &[1.0; 6], &[1.0; 9], &[3.0, 1.0, 1.0, 2.0]];
    for n in [41usize, 161] {
        let p = grid([n, n], Stencil::Axis, point);
        let case = format!("grid {n}x{n}");
        for speeds in speed_sets {
            let d = devices(speeds);
            let label = speeds_label(speeds);
            let equal = speeds.iter().all(|&x| x == speeds[0]);
            if equal {
                if let Some(parts) = best_rectangles([n, n], speeds.len(), 3) {
                    let name = format!("rectangles {}x{}", parts[0], parts[1]);
                    println!("{}", row(&case, &label, &name, &p, &d, &rectangles([n, n], parts)));
                }
            }
            println!("{}", row(&case, &label, "strips (weighted runs)", &p, &d, &strips(n, n, speeds)));
            let g = greedy(&p, &d, GreedyOptions::default());
            println!("{}", row(&case, &label, "greedy", &p, &d, &g));
            if let Some((s, shape)) = best_grid_split(&p, [n, n], &d, 3) {
                let name = match shape {
                    GridShape::Rectangles(q) if q[0] == 1 || q[1] == 1 => {
                        format!("best by cost model: strips (rectangles {}x{})", q[0], q[1])
                    }
                    GridShape::Rectangles(q) => format!("best by cost model: rectangles {}x{}", q[0], q[1]),
                    GridShape::Strips(a) => format!("best by cost model: strips by speed, across axis {a}"),
                };
                println!("{}", row(&case, &label, &name, &p, &d, &s));
            }
            println!("{}", row(&case, &label, "scattered", &p, &d, &scattered(p.len(), speeds.len())));
        }
    }
    // the 67-48-48-8 network of split-actor's mlp build
    let widths = [67usize, 48, 48, 8];
    let p = mlp(&widths);
    for k in [2usize, 3, 4] {
        let speeds = vec![1.0; k];
        let d = devices(&speeds);
        let label = speeds_label(&speeds);
        println!("{}", row("network 67-48-48-8", &label, "rows (mlp_rows)", &p, &d, &mlp_rows(&widths, k, 0)));
        let g = greedy(&p, &d, GreedyOptions::default());
        println!("{}", row("network 67-48-48-8", &label, "greedy", &p, &d, &g));
        println!("{}", row("network 67-48-48-8", &label, "scattered", &p, &d, &scattered(p.len(), k)));
    }
}
