//! A network too big for one small device, split across smaller ones. The same dense network (a multilayer
//! perceptron, MLP) is given to four sets of devices: one large GPU-class device, a few cheap GPU-class devices,
//! the cores of a PC's CPU, and ESP32 boards. Each set uses the fewest devices that hold the network's
//! **structure-aware split**: the rows of each layer in consecutive blocks, read from the network's computation
//! graph. Where more than one device is needed, the general graph partitioners (greedy and multilevel) are shown
//! as the **baseline** on the same devices, including where they do better. A last set puts a central GPU PC next
//! to three boards: all on the PC, all on the boards, or shared. Every split is run on the PC with one thread per
//! device and checked against mlp-core's own unsplit inference, bit for bit. Runs on a PC only.
//!
//!     cargo run --release -p dyne-split --example split_ladder
//!
//! **Why these widths.** On a board, a network runs in the device build of mlp-core (`--features small`, one 64 KiB
//! page of WebAssembly memory), which loads at most 2048 parameters: 16 KiB of f64 weights. On the PC, the unsplit
//! reference is mlp-core's full build, which loads at most 8192. The main network, 48-48-48-16, has 5488 parameters:
//! about 2.7 times one board's limit, so one board refuses it and the layer-row split needs three boards, within
//! the boards' limit of 4 neighbours. A larger network could not be checked against mlp-core's full build.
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
use dyne_split::partition::{GreedyOptions, MultilevelOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options, Outcome};
use dyne_split::{Device, Devices, Link, Problem, Split, Violation};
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

/// A split run with the given choice on `d`; violations are reported, not refused, so that a baseline that breaks a
/// limit is shown with the reason.
fn run(problem: &Problem, d: &Devices, net: &MlpVertices, choice: Choice) -> Outcome {
    let mut o = Options::new(choice);
    o.allow_violations = true;
    split_and_run(problem, d, net, net.steps(), &o).expect("split and run")
}

/// The structure-aware split: the rows of each layer in `n` consecutive blocks, the inputs with the first block.
fn rows(widths: &[usize], n: usize) -> Split {
    mlp_rows(widths, n, 0)
}

/// The fewest devices of `set` whose memory holds the structure-aware split, and its run.
fn fewest(set: &Set, problem: &Problem, widths: &[usize], net: &MlpVertices) -> Option<(usize, Outcome)> {
    (1..=set.max).find_map(|n| {
        let out = run(problem, &devices(set, n), net, Choice::Given(rows(widths, n)));
        let fits = out.violations.is_empty() && (!set.boards || most_neighbours(problem, &out.split) <= MAX_LINKS);
        fits.then_some((n, out))
    })
}

/// One printed row: traffic, time and energy per inference by the cost model, the limits it breaks, and the bits.
fn row(label: &str, out: &Outcome, problem: &Problem, net: &MlpVertices, reference: &[f64], boards: bool) {
    let steps = net.steps();
    let most = out.report.devices.iter().map(|c| c.memory).max().unwrap_or(0);
    let same = bits(net.output(&out.split_run.values)) == bits(reference);
    let mut broken: Vec<String> = out
        .violations
        .iter()
        .map(|v| match v {
            Violation::Memory { device, need, have } => format!("device {device} needs {:.1} KiB of {}", *need as f64 / 1024.0, kib(*have)),
            other => format!("{other:?}"),
        })
        .collect();
    if boards && most_neighbours(problem, &out.split) > MAX_LINKS {
        broken.push(format!("{} neighbours (limit {MAX_LINKS})", most_neighbours(problem, &out.split)));
    }
    println!(
        "    {label}: {} B, {}, {:.3e} J per inference; memory per device at most {:.1} KiB; {}; bit-exact: {}",
        out.report.bytes * steps,
        time(out.report.step_s * steps as f64),
        out.report.joules * steps as f64,
        most as f64 / 1024.0,
        if broken.is_empty() { "within the limits".to_string() } else { format!("breaks: {}", broken.join(", ")) },
        yes(same && out.bit_exact)
    );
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
    println!("{title}: network {widths:?}, {} parameters, {:.1} KiB of f64 weights and inputs; one inference = {} steps (one per layer)", m.n_params(), weights as f64 / 1024.0, net.steps());
    println!("  one ESP32 board holds {} KiB (mlp-core's device build, 2048 parameters): {}", BOARD_WEIGHTS / 1024, if weights > BOARD_WEIGHTS { "too big for one board" } else { "fits one board" });
    for set in sets() {
        let Some((n, out)) = fewest(&set, &problem, widths, &net) else {
            println!("  {}: the layer-row split does not fit on {} devices", set.name, set.max);
            continue;
        };
        println!("  {} ({}): {n} device{} needed", set.name, set.note, if n == 1 { "" } else { "s" });
        row("structure-aware (layer rows)", &out, &problem, &net, &reference, set.boards);
        if n > 1 {
            // the general partitioners, as the baseline to compare with (within the boards' neighbour limit)
            let d = devices(&set, n);
            let lim = if set.boards { Some(MAX_LINKS) } else { None };
            let g = run(&problem, &d, &net, Choice::Greedy(GreedyOptions { max_neighbours: lim, ..GreedyOptions::default() }));
            row("baseline: greedy", &g, &problem, &net, &reference, set.boards);
            let ml = run(&problem, &d, &net, Choice::Multilevel(MultilevelOptions { max_neighbours: lim, ..MultilevelOptions::default() }));
            row("baseline: multilevel", &ml, &problem, &net, &reference, set.boards);
        }
    }
    central_and_edge(widths, &problem, &net, &reference);
}

/// A central GPU PC with three ESP32 boards; the inputs come from board 1's sensors. All on the PC, all on the
/// boards, or shared: the first layer on the boards and the rest on the PC. Estimates from the cost model.
fn central_and_edge(widths: &[usize], problem: &Problem, net: &MlpVertices, reference: &[f64]) {
    let all = sets();
    let (gpu, board) = (&all[1], &all[3]);
    let mut pc = gpu.device;
    pc.central = true;
    let mut d = Devices { devices: vec![pc, board.device, board.device, board.device], links: Vec::new() };
    for a in 0..4 {
        for b in a + 1..4 {
            // every link is the boards' Wi-Fi (placeholder): the PC is reached over the same radio
            let (bytes_per_s, latency_s, joules_per_bit) = board.link;
            d.links.push(Link { a, b, bytes_per_s, latency_s, loss: 0.0, joules_per_bit });
        }
    }
    let n_in = widths[0];
    let on_boards = rows(widths, 3).device.iter().map(|&x| x + 1).collect::<Vec<_>>();
    let first_layer_end = n_in + widths[1];
    let central: Vec<usize> = (0..problem.len()).map(|v| if v < n_in { 1 } else { 0 }).collect();
    let shared: Vec<usize> = (0..problem.len()).map(|v| if v < first_layer_end { on_boards[v] } else { 0 }).collect();
    println!("  a central GPU PC (as the cheap GPU-class device, estimate) and three ESP32 boards, inputs from board 1:");
    for (label, device) in [("all on the central PC", central), ("all on the boards (layer rows)", on_boards.clone()), ("shared: first layer on the boards, the rest on the PC", shared)] {
        let out = run(problem, &d, net, Choice::Given(Split { device }));
        row(label, &out, problem, net, reference, true);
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
