//! dyne-split-compare: the partitioners of `dyne-split` side by side on Dyne's own cases (issue #355).
//!
//! ```text
//! dyne-split-compare            # prints the table (Markdown) to standard output
//! dyne-split-compare --ops-per-point heat2d   # the same with measured instructions per grid point
//! dyne-split-compare --predict --grid 41 --devices 4 --us-per-point 67 --rtt-ms 4 [--bytes-per-s 1e6]
//! ```
//!
//! `--predict` (issue #363) is for the boards' measured figures: for a `grid × grid` heat field on `devices` equal
//! boards it prints every shape of equal rectangles (strips included), and `greedy:N` and `multilevel:N` within the
//! boards' 4 neighbours as `dyne-split-plan` writes them (issue #455), with its predicted step time under both receive
//! models of `dyne_split::evaluate_with` (#361), and the shape each model puts first. A grid point costs
//! `us-per-point` microseconds of compute (10 operations, as below), a message waits half of `rtt-ms`, and the link
//! carries `bytes-per-s`. On the hardware day (#340) the measured order of the shapes tells which model the boards
//! follow. `--devices` also takes a `device.yaml` (issue #561), from which only the number of devices is used here;
//! without `--devices`, `--predict` stops with the structured error `E_NO_DEVICE_MAP`. The table without
//! `--predict` is a fixed study of built-in cases on built-in device sets and takes no device map.
//!
//! For every case it splits the problem with each partitioner that applies and evaluates the split with
//! `dyne_split::evaluate`:
//!
//! - **structure-aware**: `rectangles` with the block counts of `best_rectangles` (equal devices only), strips of rows
//!   sized by `weighted_runs` to each device's speed, and for the network `mlp_rows` (every layer's rows in
//!   consecutive blocks, the inputs on device 0);
//! - **general**: `greedy` with its default options, `multilevel` (issue #443), and both with at most 4 neighbours
//!   per device, `node-esp32`'s limit (issues #445, #449);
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
//! `--ops-per-point heat2d|wave2d|<number>` (issue #395) replaces the grid cases' placeholder of 10 operations per
//! point: `heat2d` and `wave2d` take the measured per-point instructions of Dyne's solvers
//! (`dyne_split::instructions`, 53.1 and 82; the per-block and per-face terms are left out because a vertex cannot
//! carry them). Device speed is then read as instructions per second, still a placeholder. CI pins the `heat2d`
//! table too (`crates/dyne-split/tests/compare-heat2d.md`); with it every case's best shape stays the same as with
//! the placeholder, and only the step times grow.
//!
//! Written by an AI assistant (Claude Code), 2026-12-14.

use dyne_split::board::{HeatGrid, MlpNet};
use dyne_split::build::{grid, mlp, mlp_rows, rectangles, Stencil};
use dyne_split::exec::{run, VertexModel};
use dyne_split::partition::{best_grid_split, best_rectangles, greedy, multilevel, weighted_runs, GreedyOptions, GridShape, MultilevelOptions};
use dyne_split::instructions::{HEAT2D, WAVE2D};
use dyne_split::{evaluate, evaluate_with, Device, Devices, Link, Problem, ReceiveModel, Split, Vertex};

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

/// The network built into split-actor's network build (the same bytes), for the bit check of the network rows.
const MODEL: &[u8] = include_bytes!("../../../split-actor/models/test-67-48-48-8.dynm");
/// Steps of the bit check on the grids.
const BIT_STEPS: u64 = 10;

/// Whether `model` split by `s` gives the same bits as on one device after `steps` steps (issue #443).
fn bits<M: VertexModel>(p: &Problem, model: &M, s: &Split, steps: u64, single: &[f64]) -> &'static str {
    let split = run(p, s, model, steps).expect("the split runs").values;
    assert_eq!(split.len(), single.len());
    if split.iter().zip(single).all(|(a, b)| a.to_bits() == b.to_bits()) {
        "yes"
    } else {
        "no"
    }
}

/// Slabs of z-planes of an `nx × ny × nz` grid, sized to the devices' speeds (issue #447).
fn slabs(nx: usize, ny: usize, nz: usize, speeds: &[f64]) -> Split {
    let mut device = Vec::with_capacity(nx * ny * nz);
    for (d, &(_, planes)) in weighted_runs(nz, speeds).iter().enumerate() {
        device.extend(core::iter::repeat_n(d, planes * nx * ny));
    }
    Split { device }
}

/// The explicit heat equation on a 7-point stencil (fixed faces, a hot box inside), for the 3D bit check (#447).
struct Heat3d {
    n: [usize; 3],
}

impl VertexModel for Heat3d {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let [nx, ny, nz] = self.n;
        let (i, j, k) = (v % nx, (v / nx) % ny, v / (nx * ny));
        if (nx / 3..nx / 2).contains(&i) && (ny / 3..ny / 2).contains(&j) && (nz / 3..nz / 2).contains(&k) {
            100.0
        } else {
            20.0
        }
    }
    fn value(&self, _v: usize, u: &f64) -> f64 {
        *u
    }
    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let [nx, ny, nz] = self.n;
        let (i, j, k) = (v % nx, (v / nx) % ny, v / (nx * ny));
        if i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1 {
            return *u;
        }
        let u = *u;
        let sz = nx * ny;
        u + 0.15
            * ((input(v - 1) - 2.0 * u + input(v + 1))
                + (input(v - nx) - 2.0 * u + input(v + nx))
                + (input(v - sz) - 2.0 * u + input(v + sz)))
    }
}

fn scattered(n: usize, devices: usize) -> Split {
    Split { device: (0..n).map(|v| (7919 * v) % devices).collect() }
}

/// One row of the table; `bit` is the bit check's answer.
fn row(case: &str, devs: &str, name: &str, p: &Problem, d: &Devices, s: &Split, bit: &str) -> String {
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
        "| {case} | {devs} | {name} | {} | {:.3} | {:.3} | {:.3e} | {max_nb} | {bit} |",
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

/// `--predict`: both receive models for every shape of equal rectangles, from the boards' figures.
fn predict(args: &[String]) {
    let get = |name: &str, default: Option<f64>| -> f64 {
        match args.iter().position(|a| a == name) {
            Some(i) => args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or_else(|| {
                dyne_split::error::SplitError::bad_input("command line", format!("{name} needs a number")).exit()
            }),
            None => default.unwrap_or_else(|| {
                dyne_split::error::SplitError::bad_input("command line", format!("--predict: {name} is required")).exit()
            }),
        }
    };
    let n = get("--grid", None) as usize;
    // the device map (issue #561): a device.yaml, or a whole number as the shorthand that generates one. Only the
    // number of devices is taken from it: the boards' figures come from the options, which hold what was measured.
    let devices_arg = args.iter().position(|a| a == "--devices").and_then(|i| args.get(i + 1));
    let map = dyne_split::device_map::DeviceMapInput::from_arg(devices_arg.map(String::as_str)).unwrap_or_else(|e| e.exit());
    let nd = map.map.devices.len();
    let us = get("--us-per-point", None);
    let rtt_ms = get("--rtt-ms", None);
    let bps = get("--bytes-per-s", Some(1e6));
    let point = Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None };
    let p = grid([n, n], Stencil::Axis, point);
    let mut d = Devices::default();
    for _ in 0..nd {
        d.devices.push(Device { ops_per_s: 10.0 / (us * 1e-6), memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
    }
    for a in 0..nd {
        for b in a + 1..nd {
            d.links.push(Link { a, b, bytes_per_s: bps, latency_s: rtt_ms * 1e-3 / 2.0, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    println!("{n}x{n} heat on {nd} equal boards, {us} us per point, {rtt_ms} ms round trip, {bps} bytes/s");
    println!("| shape | bytes/step | step, sequential (ms) | step, overlapped (ms) |");
    println!("|---|---:|---:|---:|");
    let mut best: [Option<(String, f64)>; 2] = [None, None];
    let mut shapes: Vec<(String, Split)> = Vec::new();
    for px in 1..=nd {
        if nd % px != 0 || n / px < 3 || n / (nd / px) < 3 {
            continue;
        }
        let parts = [px, nd / px];
        shapes.push((format!("rect:{}x{}", parts[0], parts[1]), rectangles([n, n], parts)));
    }
    // issue #455: the general partitioners within the boards' 4 neighbours, as dyne-split-plan writes them
    shapes.push((format!("greedy:{nd}"), greedy(&p, &d, GreedyOptions { max_neighbours: Some(4), ..GreedyOptions::default() })));
    shapes.push((format!("multilevel:{nd}"), multilevel(&p, &d, MultilevelOptions { max_neighbours: Some(4), ..MultilevelOptions::default() })));
    for (name, s) in shapes {
        let seq = evaluate_with(&p, &d, &s, ReceiveModel::Sequential);
        let ovl = evaluate_with(&p, &d, &s, ReceiveModel::Overlapped);
        println!("| {name} | {} | {:.2} | {:.2} |", seq.bytes, seq.step_s * 1e3, ovl.step_s * 1e3);
        for (slot, t) in best.iter_mut().zip([seq.step_s, ovl.step_s]) {
            if slot.as_ref().is_none_or(|(_, b)| t < *b) {
                *slot = Some((name.clone(), t));
            }
        }
    }
    for (label, b) in ["sequential", "overlapped"].iter().zip(&best) {
        match b {
            Some((name, t)) => println!("fastest, {label}: {name} ({:.2} ms)", t * 1e3),
            None => println!("fastest, {label}: no shape fits (at least 3 points per block and axis)"),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--predict") {
        return predict(&args);
    }
    println!("| case | devices | partitioner | bytes/step | step (ms) | max load / ideal | J/step | max neighbours | bit-exact |");
    println!("|---|---|---|---:|---:|---:|---:|---:|---|");
    // heat and waves share this graph (the 5-point stencil); only the operations per point differ
    let ops = match args.iter().position(|a| a == "--ops-per-point").map(|i| args.get(i + 1).map(String::as_str)) {
        None => 10.0,
        Some(Some("heat2d")) => HEAT2D.per_point,
        Some(Some("wave2d")) => WAVE2D.per_point,
        Some(v) => v.and_then(|v| v.parse().ok()).unwrap_or_else(|| {
            dyne_split::error::SplitError::bad_input("command line", "--ops-per-point needs heat2d, wave2d or a number").exit()
        }),
    };
    let point = Vertex { ops, memory: 16, out_bytes: 8, raw_owner: None };
    let speed_sets: [&[f64]; 5] = [&[1.0; 2], &[1.0; 4], &[1.0; 6], &[1.0; 9], &[3.0, 1.0, 1.0, 2.0]];
    for n in [41usize, 161] {
        let p = grid([n, n], Stencil::Axis, point);
        let case = format!("grid {n}x{n}");
        // the bit check runs split-actor's heat model on the same graph
        let heat = HeatGrid { nx: n, ny: n, r: 0.2, hot: [n / 3, n / 2, n / 3, n / 2], t_hot: 100.0, t_cold: 20.0 };
        let single = run(&heat.problem(), &Split { device: vec![0; p.len()] }, &heat, BIT_STEPS).expect("one device").values;
        let bit = |s: &Split| bits(&heat.problem(), &heat, s, BIT_STEPS, &single);
        for speeds in speed_sets {
            let d = devices(speeds);
            let label = speeds_label(speeds);
            let equal = speeds.iter().all(|&x| x == speeds[0]);
            if equal {
                if let Some(parts) = best_rectangles([n, n], speeds.len(), 3) {
                    let name = format!("rectangles {}x{}", parts[0], parts[1]);
                    let s = rectangles([n, n], parts);
                    println!("{}", row(&case, &label, &name, &p, &d, &s, bit(&s)));
                }
            }
            let st = strips(n, n, speeds);
            println!("{}", row(&case, &label, "strips (weighted runs)", &p, &d, &st, bit(&st)));
            let g = greedy(&p, &d, GreedyOptions::default());
            println!("{}", row(&case, &label, "greedy", &p, &d, &g, bit(&g)));
            let g4 = greedy(&p, &d, GreedyOptions { max_neighbours: Some(4), ..GreedyOptions::default() });
            println!("{}", row(&case, &label, "greedy, at most 4 neighbours", &p, &d, &g4, bit(&g4)));
            let ml = multilevel(&p, &d, MultilevelOptions::default());
            println!("{}", row(&case, &label, "multilevel", &p, &d, &ml, bit(&ml)));
            let ml4 = multilevel(&p, &d, MultilevelOptions { max_neighbours: Some(4), ..MultilevelOptions::default() });
            println!("{}", row(&case, &label, "multilevel, at most 4 neighbours", &p, &d, &ml4, bit(&ml4)));
            if let Some((s, shape)) = best_grid_split(&p, [n, n], &d, 3) {
                let name = match shape {
                    GridShape::Rectangles(q) if q[0] == 1 || q[1] == 1 => {
                        format!("best by cost model: strips (rectangles {}x{})", q[0], q[1])
                    }
                    GridShape::Rectangles(q) => format!("best by cost model: rectangles {}x{}", q[0], q[1]),
                    GridShape::Strips(a) => format!("best by cost model: strips by speed, across axis {a}"),
                };
                println!("{}", row(&case, &label, &name, &p, &d, &s, bit(&s)));
            }
            let sc = scattered(p.len(), speeds.len());
            println!("{}", row(&case, &label, "scattered", &p, &d, &sc, bit(&sc)));
        }
    }
    // a 3D grid (issue #447): the 7-point stencil, the same device sets, every partitioner that applies
    let n3 = [24usize, 20, 16];
    let p = grid(n3, Stencil::Axis, point);
    let case = format!("grid {}x{}x{}", n3[0], n3[1], n3[2]);
    let heat3 = Heat3d { n: n3 };
    let single = run(&p, &Split { device: vec![0; p.len()] }, &heat3, BIT_STEPS).expect("one device").values;
    let bit = |s: &Split| bits(&p, &heat3, s, BIT_STEPS, &single);
    for speeds in speed_sets {
        let d = devices(speeds);
        let label = speeds_label(speeds);
        if speeds.iter().all(|&x| x == speeds[0]) {
            if let Some(q) = best_rectangles(n3, speeds.len(), 3) {
                let s = rectangles(n3, q);
                println!("{}", row(&case, &label, &format!("blocks {}x{}x{}", q[0], q[1], q[2]), &p, &d, &s, bit(&s)));
            }
        }
        let sl = slabs(n3[0], n3[1], n3[2], speeds);
        println!("{}", row(&case, &label, "slabs (weighted runs)", &p, &d, &sl, bit(&sl)));
        let g = greedy(&p, &d, GreedyOptions::default());
        println!("{}", row(&case, &label, "greedy", &p, &d, &g, bit(&g)));
        let g4 = greedy(&p, &d, GreedyOptions { max_neighbours: Some(4), ..GreedyOptions::default() });
        println!("{}", row(&case, &label, "greedy, at most 4 neighbours", &p, &d, &g4, bit(&g4)));
        let ml = multilevel(&p, &d, MultilevelOptions::default());
        println!("{}", row(&case, &label, "multilevel", &p, &d, &ml, bit(&ml)));
        let ml4 = multilevel(&p, &d, MultilevelOptions { max_neighbours: Some(4), ..MultilevelOptions::default() });
        println!("{}", row(&case, &label, "multilevel, at most 4 neighbours", &p, &d, &ml4, bit(&ml4)));
        if let Some((s, shape)) = best_grid_split(&p, n3, &d, 3) {
            let name = match shape {
                GridShape::Rectangles(q) => format!("best by cost model: blocks {}x{}x{}", q[0], q[1], q[2]),
                GridShape::Strips(a) => format!("best by cost model: slabs by speed, across axis {a}"),
            };
            println!("{}", row(&case, &label, &name, &p, &d, &s, bit(&s)));
        }
        let sc = scattered(p.len(), speeds.len());
        println!("{}", row(&case, &label, "scattered", &p, &d, &sc, bit(&sc)));
    }
    // the 67-48-48-8 network of split-actor's mlp build
    let widths = [67usize, 48, 48, 8];
    let p = mlp(&widths);
    // the bit check runs the network itself (split-actor's model), one inference, against mlp-core on one device
    let x: Vec<f64> = (0..67).map(|i| ((i * 37 % 101) as f64 / 50.0) - 1.0).collect();
    let net = MlpNet::new(MODEL, x).expect("the model loads");
    let np = net.problem();
    assert_eq!(np.inputs, p.inputs, "the network's graph is the table's");
    let layers = (widths.len() - 1) as u64;
    let single = run(&np, &Split { device: vec![0; np.len()] }, &net, layers).expect("one device").values;
    let bit = |s: &Split| bits(&np, &net, s, layers, &single);
    for k in [2usize, 3, 4] {
        let speeds = vec![1.0; k];
        let d = devices(&speeds);
        let label = speeds_label(&speeds);
        let r = mlp_rows(&widths, k, 0);
        println!("{}", row("network 67-48-48-8", &label, "rows (mlp_rows)", &p, &d, &r, bit(&r)));
        let g = greedy(&p, &d, GreedyOptions::default());
        println!("{}", row("network 67-48-48-8", &label, "greedy", &p, &d, &g, bit(&g)));
        let g4 = greedy(&p, &d, GreedyOptions { max_neighbours: Some(4), ..GreedyOptions::default() });
        println!("{}", row("network 67-48-48-8", &label, "greedy, at most 4 neighbours", &p, &d, &g4, bit(&g4)));
        let ml = multilevel(&p, &d, MultilevelOptions::default());
        println!("{}", row("network 67-48-48-8", &label, "multilevel", &p, &d, &ml, bit(&ml)));
        let ml4 = multilevel(&p, &d, MultilevelOptions { max_neighbours: Some(4), ..MultilevelOptions::default() });
        println!("{}", row("network 67-48-48-8", &label, "multilevel, at most 4 neighbours", &p, &d, &ml4, bit(&ml4)));
        let sc = scattered(p.len(), k);
        println!("{}", row("network 67-48-48-8", &label, "scattered", &p, &d, &sc, bit(&sc)));
    }
}
