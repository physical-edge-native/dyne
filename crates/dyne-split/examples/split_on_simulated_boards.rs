//! From a split chosen on a PC to the boards' own solver, with no hardware: `split_and_run` chooses a split of a
//! heat grid, `board_configs` writes each board's configuration and expected checksum, and `run_boards` runs those
//! configurations as `split-actor.wasm` (the WebAssembly file the ESP32 boards run) on simulated boards, over a
//! network that loses and reorders messages.
//!
//!     (cd crates/split-actor && cargo build --release --target wasm32-unknown-unknown)
//!     (cd crates/split-actor && cargo build --release --target wasm32-unknown-unknown --features mlp --target-dir target-mlp)
//!     cargo run -p dyne-split --example split_on_simulated_boards
//!
//! Part 2 does the same for a 67-48-48-8 network on split-actor's `mlp` build (issue #407), the second of the two.
//!
//! Part 3 does the whole path in one call, `split_and_run_on_boards`, for split-actor's wave model (issue #413).
//!
//! Device and link figures are placeholders. Issue #405. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::board::{board_configs, mlp_board_configs, Floats, HeatGrid, MlpNet, WaveGrid};
use dyne_split::boards_sim::run_boards;
use dyne_split::build::{mlp_offsets, mlp_rows, rectangles};
use dyne_split::netrun::NetOptions;
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::pipeline::{split_and_run, split_and_run_on_boards, Choice, Options};
use dyne_split::{Device, Devices, Link};

const WASM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm");
const STEPS: u64 = 60;
const WASM_MLP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target-mlp/wasm32-unknown-unknown/release/split_actor.wasm");
/// The network built into split-actor's `mlp` build (the same bytes).
const MODEL: &[u8] = include_bytes!("../../split-actor/models/test-67-48-48-8.dynm");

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

    // part 2: a network on split-actor's mlp build, split by the cost model, run on simulated boards
    println!();
    let x: Vec<f64> = (0..67).map(|i| ((i * 37 % 101) as f64 / 50.0) - 1.0).collect();
    let net = MlpNet::new(MODEL, x.clone()).expect("the model loads");
    let problem = net.problem();
    let widths = net.widths.clone();
    let layers = (widths.len() - 1) as u64;
    let three = Devices { devices: devices.devices[..3].to_vec(), links: devices.links.iter().filter(|l| l.a < 3 && l.b < 3).copied().collect() };
    let candidates = vec![mlp_rows(&widths, 2, 0), mlp_rows(&widths, 3, 0), greedy(&problem, &three, GreedyOptions::default())];
    let names = ["rows over 2 boards", "rows over 3 boards", "greedy regions"];
    let out = split_and_run(&problem, &three, &net, layers, &Options::new(Choice::Best(candidates.clone()))).expect("split and run");
    let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
    println!("network {widths:?} (split-actor's mlp build), 3 boards");
    println!("on the PC: chosen split {}, bit-exact with one device: {}", names[chosen], if out.bit_exact { "yes" } else { "no" });
    let nb = out.split.device.iter().max().unwrap() + 1;
    let peers: Vec<String> = (0..nb).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
    let configs = mlp_board_configs(&net, &out.split, &peers, 1, Floats::Exact).expect("the plan fits the firmware");
    let wasm = std::fs::read(WASM_MLP).expect("build split-actor's mlp build first (see the top of this file)");
    let r = run_boards(&wasm, &configs, layers, &NetOptions::new(0.2, 2000, 3000)).expect("the boards run");
    for (c, crc) in configs.iter().zip(&r.crc32) {
        println!(
            "  board {}: {} neurons and inputs, reports {:#010x}, expected {:#010x}: {}",
            c.idx,
            c.own.len(),
            crc,
            c.expected_crc32,
            if *crc == c.expected_crc32 { "match" } else { "MISMATCH" }
        );
    }
    println!(
        "  network: {} messages delivered, {} attempts lost and sent again, {} arrived out of order",
        r.stats.delivered, r.stats.lost, r.stats.reordered
    );
    // mlp-core's own inference, not split
    let mut m = Box::new(mlp_core::new_mlp());
    m.load_buf_mut()[..MODEL.len()].copy_from_slice(MODEL);
    assert_eq!(m.model_load(MODEL.len()), mlp_core::LOAD_OK);
    let mut want = vec![0.0; widths[widths.len() - 1]];
    m.eval_point(&x, &mut want);
    let off = mlp_offsets(&widths);
    let field = r.field(&configs, problem.len());
    let same = field[off[widths.len() - 1]..].iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("every board reports its expected checksum: {}", if r.all_expected { "yes" } else { "no" });
    println!("the boards' output equals mlp-core's unsplit inference bit for bit: {}", if same { "yes" } else { "no" });

    // part 3: the whole path in one call, for split-actor's wave model
    println!();
    let wave = WaveGrid { nx: 41, ny: 41, nu2: 0.25, h: 0.025, gauss: [0.3, 0.6, 0.08, 1.0] };
    let problem = wave.problem();
    let candidates = vec![rectangles([41, 41], [2, 2]), rectangles([41, 41], [4, 1]), greedy(&problem, &devices, GreedyOptions::default())];
    let mut options = Options::new(Choice::Best(candidates));
    options.network = Some(NetOptions::new(0.2, 2000, 3000));
    let wasm = std::fs::read(WASM).expect("build split-actor for wasm32 first");
    match split_and_run_on_boards(&problem, &devices, &wave, STEPS, &options, &wasm) {
        Ok(on) => {
            println!("wave 41x41, {STEPS} steps, in one call (split_and_run_on_boards):");
            println!("  chosen split: vertices per device {:?}", on.outcome.vertices_per_device());
            for (c, crc) in on.configs.iter().zip(&on.boards.crc32) {
                println!("  board {}: reports {:#010x}, expected {:#010x}", c.idx, crc, c.expected_crc32);
            }
            println!(
                "  network: {} messages delivered, {} attempts lost and sent again, {} arrived out of order",
                on.boards.stats.delivered, on.boards.stats.lost, on.boards.stats.reordered
            );
            println!("the wave's boards report their expected checksums and equal the PC run: yes");
        }
        Err(e) => println!("the wave's boards differ from the PC run: {e:?}"),
    }
}
