//! From a split chosen on a PC to the boards' own solver, with no hardware: `split_and_run` chooses a split of a
//! heat grid, `board_configs` writes each board's configuration and expected checksum, and `run_boards` runs those
//! configurations as `split-actor.wasm` (the WebAssembly file the ESP32 boards run) on simulated boards, over a
//! network that loses and reorders messages.
//!
//!     (cd crates/split-actor && cargo build --release --target wasm32-unknown-unknown)
//!     cargo run -p dyne-split --example split_on_simulated_boards
//!
//! Device and link figures are placeholders. Issue #405. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::board::{board_configs, Floats, HeatGrid};
use dyne_split::boards_sim::run_boards;
use dyne_split::build::rectangles;
use dyne_split::netrun::NetOptions;
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{Device, Devices, Link};

const WASM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm");
const STEPS: u64 = 60;

fn main() {
    // split-actor's heat model: a 41x41 grid, r = 0.2, a hot box
    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
    let problem = heat.problem();

    // four boards, one twice as fast, all linked (placeholder figures)
    let board = Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let mut devices = Devices { devices: vec![board, board, board, Device { ops_per_s: 2e7, ..board }], links: Vec::new() };
    for a in 0..4 {
        for b in a + 1..4 {
            devices.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }

    // 1. on the PC: choose the split and check it bit for bit against one device
    let candidates = vec![rectangles([41, 41], [2, 2]), rectangles([41, 41], [4, 1]), greedy(&problem, &devices, GreedyOptions::default())];
    let names = ["rectangles 2x2", "rectangles 4x1", "greedy regions"];
    let out = split_and_run(&problem, &devices, &heat, STEPS, &Options::new(Choice::Best(candidates.clone()))).expect("split and run");
    let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
    println!("grid 41x41 heat, 4 boards (speeds 1, 1, 1, 2), {STEPS} steps");
    println!("on the PC: chosen split {}, bit-exact with one device: {}", names[chosen], if out.bit_exact { "yes" } else { "no" });

    // 2. each board's configuration and the checksum it must report
    let peers: Vec<String> = (0..4).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
    let configs = board_configs(&heat, &out.split, STEPS, &peers, 1, Floats::Exact).expect("the plan fits the firmware");
    for c in &configs {
        println!(
            "  board {}: {} points, {} neighbouring boards, configuration {} bytes, expected checksum {:#010x}",
            c.idx,
            c.own.len(),
            c.links.len(),
            c.json.len(),
            c.expected_crc32
        );
    }

    // 3. the same configurations on simulated boards running split-actor.wasm, over a lossy, reordering network
    let wasm = std::fs::read(WASM).expect("build split-actor for wasm32 first (see the top of this file)");
    let net = NetOptions::new(0.2, 2000, 3000);
    let r = run_boards(&wasm, &configs, STEPS, &net).expect("the boards run");
    println!("simulated boards (split-actor.wasm), network loss 0.2, latency 2 ms, jitter up to 6 ms:");
    for (c, crc) in configs.iter().zip(&r.crc32) {
        println!(
            "  board {}: reports {:#010x}, expected {:#010x}: {}",
            c.idx,
            crc,
            c.expected_crc32,
            if *crc == c.expected_crc32 { "match" } else { "MISMATCH" }
        );
    }
    println!(
        "  network: {} messages delivered, {} attempts lost and sent again, {} arrived out of order, last step done at {:.1} ms",
        r.stats.delivered,
        r.stats.lost,
        r.stats.reordered,
        r.stats.finish_us as f64 / 1e3
    );
    let field = r.field(&configs, problem.len());
    let same = field.iter().zip(&out.split_run.values).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("every board reports its expected checksum: {}", if r.all_expected { "yes" } else { "no" });
    println!("the boards' field equals the PC run bit for bit: {}", if same { "yes" } else { "no" });
}
