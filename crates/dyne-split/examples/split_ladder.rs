//! A network too big for one small device, split across smaller ones. The same dense network (a multilayer
//! perceptron, MLP) is given to four sets of devices: one large GPU-class device, a few cheap GPU-class devices,
//! the cores of a PC's CPU, and ESP32 boards. For each set the example takes the fewest devices whose memory holds
//! the network, lets the cost model choose the split ([`Choice::Auto`]), runs it on the PC with one thread per
//! device, and checks the output against mlp-core's own unsplit inference, bit for bit. Runs on a PC only.
//!
//!     cargo run --release -p dyne-split --example split_ladder
//!
//! **Why these widths.** On a board, a network runs in the device build of mlp-core (`--features small`, one 64 KiB
//! page of WebAssembly memory), which loads at most 2048 parameters: 16 KiB of f64 weights. On the PC, the unsplit
//! reference is mlp-core's full build, which loads at most 8192. The main network, 48-48-48-16, has 5488 parameters:
//! about 2.7 times one board's limit, so one board refuses it and the cost model needs three boards, which stay
//! within the boards' limit of 4 neighbours. A larger network could not be checked against mlp-core's full build.
//! The second network is erg's per-leg policy, 67-48-48-8 (6008 parameters, the sizes of `split_leg_policy`).
//!
//! **Every device figure is a placeholder.** Where a figure comes from a published specification, the comment
//! names it; speeds, energies and links are not measured. The GPU rows are estimates from the cost model: a GPU
//! executor is planned on a GTX 1060, and nothing here ran on a GPU. Kernel launch time is not modelled. The boards'
//! energy per bit is to be replaced by the measurement of #247. The rows show how a split is chosen and checked on
//! each kind of device; they do not say that one kind is better. On the boards, the split is run on the PC: the
//! boards' solver (`split-actor`) builds the whole network into every board today, so a network of this size is not
//! run on simulated boards here.
//!
//! Issue #469. Written by an AI assistant (Claude Code), 2026-12-18.

use dyne_split::board::{HeatGrid, MAX_LINKS, most_neighbours};
use dyne_split::build::{mlp, mlp_rows};
use dyne_split::mlp_model::MlpVertices;
use dyne_split::pipeline::{split_and_run, Choice, Error, Options, Outcome};
use dyne_split::{Device, Devices, Link, Problem, Split};
use mlp_core::{new_mlp, Mlp, LOAD_OK};

/// One board's limit for a network's weights: mlp-core's device build loads at most 2048 parameters (f64).
const BOARD_WEIGHTS: u64 = 2048 * 8;

/// A kind of device and how many of them may be used.
struct Set {
    name: &'static str,
    max: usize,
    device: Device,
    /// Bytes per second and latency between two of them.
    link: (f64, f64, f64),
    /// Whether the boards' rules apply (4 neighbours at most).
    boards: bool,
    note: &'static str,
}

fn sets() -> Vec<Set> {
    let device = |ops_per_s: f64, memory: u64, power_w: f64| Device {
        ops_per_s,
        memory,
        joules_per_op: power_w / ops_per_s,
        power_w: None,
        domain: 0,
        central: false,
    };
    vec![
        Set {
            name: "one large GPU-class device",
            max: 1,
            // modelled on NVIDIA's published RTX 4090 figures: 24 GB; f64 about 1.3 TFLOPS (1/64 of its 82.6 TFLOPS
            // f32, Ada architecture whitepaper); 450 W board power
            device: device(1.3e12, 24 << 30, 450.0),
            link: (0.0, 0.0, 0.0),
            boards: false,
            note: "estimate; a GPU executor is planned on a GTX 1060",
        },
        Set {
            name: "a few cheap GPU-class devices",
            max: 3,
            // modelled on the GTX 1060 6 GB: 6 GB; f64 about 0.14 TFLOPS (1/32 of 4.4 TFLOPS f32, from 1280 cores at
            // a 1.71 GHz boost clock); 120 W board power. Linked by gigabit Ethernet (placeholder)
            device: device(1.4e11, 6 << 30, 120.0),
            link: (1.25e8, 2e-4, 1e-8),
            boards: false,
            note: "estimate; a GPU executor is planned on a GTX 1060",
        },
        Set {
            name: "the cores of a PC's CPU",
            max: 4,
            // placeholders: 1e10 f64 operations per second and 15 W per core, 2 GiB each, shared memory between cores
            device: device(1e10, 2 << 30, 15.0),
            link: (1e10, 1e-6, 1e-11),
            boards: false,
            note: "placeholder figures",
        },
        Set {
            name: "ESP32 boards",
            max: 4,
            // the weight limit above; 1e7 operations per second and 0.1 W while computing, Wi-Fi at 1 MB/s with 1 ms
            // latency and 1e-7 J per bit sent (placeholders; the energy per bit is measured in #247)
            device: device(1e7, BOARD_WEIGHTS, 0.1),
            link: (1e6, 1e-3, 1e-7),
            boards: true,
            note: "placeholder figures; memory = mlp-core's device build (2048 parameters)",
        },
    ]
}

fn devices(set: &Set, n: usize) -> Devices {
    let mut d = Devices { devices: vec![set.device; n], links: Vec::new() };
    for a in 0..n {
        for b in a + 1..n {
            let (bytes_per_s, latency_s, joules_per_bit) = set.link;
            d.links.push(Link { a, b, bytes_per_s, latency_s, loss: 0.0, joules_per_bit });
        }
    }
    d
}

/// A .dynm file (format version 1, see mlp-core): dense layers, ReLU between them, no activation at the end, f64
/// weights in (-0.3, 0.3) from a fixed generator.
fn dynm(widths: &[usize]) -> Vec<u8> {
    let n_params: usize = (1..widths.len()).map(|l| widths[l - 1] * widths[l] + widths[l]).sum();
    let mut b = Vec::new();
    b.extend_from_slice(b"DYNM");
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    for v in [widths[0] as u32, (widths.len() - 1) as u32, n_params as u32, 0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for l in 1..widths.len() {
        let act = if l + 1 < widths.len() { 2u32 } else { 0 };
        for v in [1u32, widths[l - 1] as u32, widths[l] as u32, act] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    for w in values(n_params, 7) {
        b.extend_from_slice(&(w * 0.3).to_le_bytes());
    }
    b
}

/// Values in (-1, 1) from a linear congruential generator (only the bits matter).
fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

fn load(bytes: &[u8]) -> Box<Mlp> {
    let mut m = Box::new(new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(bytes);
    assert_eq!(m.model_load(bytes.len()), LOAD_OK);
    m
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|y| y.to_bits()).collect()
}

/// The fewest devices of `set` that hold the network, the split the cost model chose there, and the run.
fn fewest(set: &Set, problem: &Problem, widths: &[usize], net: &MlpVertices) -> Option<(usize, Outcome)> {
    for n in 1..=set.max {
        let d = devices(set, n);
        // the rows of each layer in n blocks, as a known shape; Auto adds the general partitioners (within the
        // boards' neighbour limit)
        let extra = if n > 1 { vec![mlp_rows(widths, n, 0)] } else { vec![Split { device: vec![0; problem.len()] }] };
        match split_and_run(problem, &d, net, net.steps(), &Options::new(Choice::Auto(extra))) {
            Ok(out) if !set.boards || most_neighbours(problem, &out.split) <= MAX_LINKS => return Some((n, out)),
            Ok(_) | Err(Error::Violations(..)) => continue,
            Err(e) => panic!("{}: {e:?}", set.name),
        }
    }
    None
}

fn ladder(title: &str, widths: &[usize]) {
    let bytes = dynm(widths);
    let m = load(&bytes);
    let x = values(m.n_in(), 12345);
    let mut reference = vec![0.0; m.n_out()];
    assert_eq!(load(&bytes).eval_point(&x, &mut reference), m.n_out() as i32);
    let net = MlpVertices::new(&m, x);
    let problem = mlp(widths);
    let weights: u64 = problem.vertices.iter().map(|v| v.memory).sum();
    let steps = net.steps();
    println!("{title}: network {widths:?}, {} parameters, {:.1} KiB of f64 weights and inputs; one inference = {steps} steps (one per layer)", m.n_params(), weights as f64 / 1024.0);
    println!("  one ESP32 board holds {} KiB (mlp-core's device build, 2048 parameters): {}", BOARD_WEIGHTS / 1024, if weights > BOARD_WEIGHTS { "too big for one board" } else { "fits one board" });
    for set in sets() {
        let Some((n, out)) = fewest(&set, &problem, widths, &net) else {
            println!("  {}: does not fit on {} devices", set.name, set.max);
            continue;
        };
        let used = (0..n).filter(|d| out.split.device.contains(d)).count();
        let most = out.report.devices.iter().map(|c| c.memory).max().unwrap_or(0);
        let same = bits(net.output(&out.split_run.values)) == bits(&reference);
        println!("  {} ({}):", set.name, set.note);
        println!("    devices: {n} needed, {used} used; memory per device at most {:.1} KiB of {}", most as f64 / 1024.0, kib(set.device.memory));
        if set.boards {
            let rows = (0..n).map(|d| out.split.device.iter().filter(|&&x| x == d).count()).max().unwrap_or(0);
            println!("    boards' rules: {} neighbours at most (limit {MAX_LINKS}); {rows} vertices on the fullest board", most_neighbours(&problem, &out.split));
        }
        println!(
            "    per inference (cost model): {} bytes between devices, {} time, {:.3e} J",
            out.report.bytes * steps,
            time(out.report.step_s * steps as f64),
            out.report.joules * steps as f64
        );
        println!("    output equals mlp-core's unsplit inference bit for bit: {}; split run equals the one-device run: {}", yes(same), yes(out.bit_exact));
    }
}

fn kib(b: u64) -> String {
    if b >= 1 << 30 { format!("{} GiB", b >> 30) } else { format!("{} KiB", b >> 10) }
}

fn time(s: f64) -> String {
    if s >= 1e-3 { format!("{:.3} ms", s * 1e3) } else { format!("{:.3} us", s * 1e6) }
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn main() {
    println!("Every device figure is a placeholder (cited specifications where named in the source); GPU rows are");
    println!("estimates from the cost model, without kernel launch time (microseconds per layer on a real GPU).");
    println!();
    ladder("main network", &[48, 48, 48, 16]);
    println!();
    ladder("erg's per-leg policy", &[67, 48, 48, 8]);
    println!();
    // a sanity line for the field solvers: heat on a 41x41 grid over four CPU cores
    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
    let cores = &sets()[2];
    let out = split_and_run(&heat.problem(), &devices(cores, 4), &heat, 60, &Options::new(Choice::Auto(Vec::new()))).expect("heat");
    println!("heat on a 41x41 grid, 60 steps, four CPU cores: split run equals the one-device run bit for bit: {}", yes(out.bit_exact));
}
