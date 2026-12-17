//! From a problem to simulated boards in one call, with the figures to look at: whether the boards give the same bits
//! as the PC, what each board holds against its memory, and how long a step takes on a shared radio channel.
//!
//! Build the boards' solver twice (heat and waves; the small network), then run this example:
//!
//!     (cd crates/split-actor && cargo build --release --target wasm32-unknown-unknown)
//!     (cd crates/split-actor && cargo build --release --target wasm32-unknown-unknown --features mlp --target-dir target-mlp)
//!     cargo run --release -p dyne-split --example boards_quickstart
//!
//! Every figure about the boards here is a **placeholder**: the free memory per board, the speeds and links, the
//! radio channel and the time per instruction. They show how the parts fit, not how fast real boards are.
//! Issue #439. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::board::{board_memory, BoardModel, Build, HeatGrid, MlpNet};
use dyne_split::boards_sim::{run_boards_on_channel, SharedChannel, Timing};
use dyne_split::exec::Schedule;
use dyne_split::netrun::NetOptions;
use dyne_split::pipeline::{split_and_run_on_boards, BoardsStop, Choice, Options};
use dyne_split::{Device, Devices, Link, Problem};

const WASM_FIELDS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm");
const WASM_NETWORK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target-mlp/wasm32-unknown-unknown/release/split_actor.wasm");
/// The network built into the network build (the same bytes).
const MODEL: &[u8] = include_bytes!("../../split-actor/models/test-67-48-48-8.dynm");
/// Free memory per board for the solver: a placeholder (a quarter of the ESP32's 520 KiB of SRAM).
const FREE_PER_BOARD: u64 = 520 * 1024 / 4;
/// Time per WebAssembly instruction on a board: a placeholder until the boards are measured (#340).
const NS_PER_INSTRUCTION: f64 = 100.0;

/// `n` boards, all linked, each with the memory `board_memory` gives for `build` and `problem` (placeholder speeds
/// and links).
fn boards(n: usize, build: Build, problem: &Problem) -> Devices {
    let memory = board_memory(FREE_PER_BOARD, build, problem);
    let b = Device { ops_per_s: 1e7, memory, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let mut d = Devices { devices: vec![b; n], links: Vec::new() };
    for a in 0..n {
        for c in a + 1..n {
            d.links.push(Link { a, b: c, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

/// Splits `model` over `n` boards, runs it on simulated boards, and prints the three things to look at.
fn show<M>(name: &str, problem: &Problem, model: &M, steps: u64, n: usize, build: Build, wasm_path: &str)
where
    M: BoardModel + Sync,
    M::State: Send,
{
    println!("{name}, {n} boards ({build:?} build):");
    let wasm = std::fs::read(wasm_path).unwrap_or_else(|_| panic!("build split-actor first (see the top of this file): {wasm_path}"));
    // the boards' solver keeps a board's share in fixed arrays (and the network's weights in its build), so a board's
    // limit is the build's memory and a vertex count: board_memory gives room for that many of the largest vertex
    let devices = boards(n, build, problem);
    // the cost model's best split for these boards (issue #457): the general partitioners within the boards' limit
    // of 4 neighbours; known shapes such as rectangles could be added as candidates
    let mut options = Options::new(Choice::Auto(Vec::new()));
    options.network = Some(NetOptions::new(0.1, 2000, 2000));
    // 1. one call: split on the PC, check against one device, write the boards' configurations, run them
    let on = match split_and_run_on_boards(problem, &devices, model, steps, &options, &wasm) {
        Ok(on) => on,
        Err(BoardsStop::Split(e)) => panic!("no split fits the boards: {e:?}"),
        Err(e) => panic!("the boards could not run the plan: {e:?}"),
    };
    let checksums = on.configs.iter().zip(&on.boards.crc32).all(|(c, crc)| *crc == c.expected_crc32);
    // (split_and_run_on_boards returns Ok only when the boards' field also equals the PC run bit for bit)
    println!("  bit check: every board's checksum as expected: {}; the boards' field equals the PC run: yes", if checksums { "yes" } else { "no" });
    // 2. memory: the build's fixed memory, and each board's vertices against the build's limit
    println!("  memory: {} KiB per board for the solver ({} KiB free, placeholder)", build.memory() / 1024, FREE_PER_BOARD / 1024);
    for c in &on.configs {
        println!("    board {}: {} of at most {} vertices", c.idx, c.own.len(), build.max_own());
    }
    // 3. steps on one shared radio channel, with the firmware's 100 ms resend (placeholder figures)
    let mut net = NetOptions::new(0.01, 2000, 0);
    net.resend_us = 100_000;
    let steps_run = model.steps(steps);
    let timing = Some(Timing { ns_per_instruction: NS_PER_INSTRUCTION });
    let r = run_boards_on_channel(&wasm, &on.configs, steps_run, &net, &Schedule::default(), timing, Some(SharedChannel::placeholder()))
        .expect("the boards run");
    let s = r.step_summary(100_000);
    println!(
        "  steps (shared channel, 1 % loss, placeholders): median {:.2} ms, {} of {} over 100 ms, {} resends",
        s.median_step_us as f64 / 1e3,
        s.slow_steps,
        steps_run,
        s.resends
    );
}

fn main() {
    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
    show("heat on a 41x41 grid, 60 steps", &heat.problem(), &heat, 60, 4, Build::Fields, WASM_FIELDS);
    println!();
    let x: Vec<f64> = (0..67).map(|i| ((i * 37 % 101) as f64 / 50.0) - 1.0).collect();
    let net = MlpNet::new(MODEL, x).expect("the model loads");
    show("the 67-48-48-8 network, one inference", &net.problem(), &net, 1, 3, Build::Network, WASM_NETWORK);
}
