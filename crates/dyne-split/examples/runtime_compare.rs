//! One heat plan on one board, run three ways on this PC: as native Rust (`exec::run`), and as the boards' solver
//! `split-actor.wasm` under wasmi (an interpreter, the one dyne's simulated boards use). The third way, under
//! wasmtime (a compiling runtime), is `scripts/runtime_compare_wasmtime.py` with the configuration this example
//! writes. All three must give the plan's expected CRC-32; the times are for this machine only and say nothing about
//! the boards (they run WAMR) or about which runtime is better in general. Issue #459.
//!
//!     (cd crates/split-actor && cargo build --release --target wasm32-unknown-unknown)
//!     cargo run --release -p dyne-split --example runtime_compare -- [CFG.json]
//!     python scripts/runtime_compare_wasmtime.py CFG.json crates/split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm
//!
//! Written by an AI assistant (Claude Code), 2026-12-17.

use std::time::Instant;

use dyne_split::board::{board_configs, crc32, Floats, HeatGrid};
use dyne_split::boards_sim::run_boards;
use dyne_split::exec::run;
use dyne_split::netrun::NetOptions;
use dyne_split::Split;

const WASM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm");
const STEPS: u64 = 200;

fn main() {
    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
    let p = heat.problem();
    let one = Split { device: vec![0; p.len()] };
    let configs = board_configs(&heat, &one, STEPS, &["<idx 0>".to_string()], 1, Floats::Exact).expect("the plan fits");
    let want = configs[0].expected_crc32;
    println!("41x41 heat, {STEPS} steps, one board; expected CRC-32 {want:#010x}");

    // native Rust: the model as dyne-split's executor runs it
    let t = Instant::now();
    let native = run(&p, &one, &heat, STEPS).expect("runs").values;
    let native_s = t.elapsed().as_secs_f64();
    let native_crc = crc32(&native);
    println!("native Rust (exec::run): {:.1} us per step, CRC-32 {native_crc:#010x}", native_s * 1e6 / STEPS as f64);

    // split-actor.wasm under wasmi
    let wasm = std::fs::read(WASM).expect("build split-actor for wasm32 first (see the top of this file)");
    let t = Instant::now();
    let r = run_boards(&wasm, &configs, STEPS, &NetOptions::new(0.0, 0, 0)).expect("the board runs");
    let wasmi_s = t.elapsed().as_secs_f64();
    println!("split-actor.wasm under wasmi: {:.1} us per step, CRC-32 {:#010x}", wasmi_s * 1e6 / STEPS as f64, r.crc32[0]);

    // the configuration for the wasmtime script: the dyne_cfg pairs, values as their 64-bit patterns
    if let Some(path) = std::env::args().nth(1) {
        let pairs: Vec<String> = configs[0].cfg.iter().map(|&(k, v)| format!("[{k},{}]", v.to_bits())).collect();
        let json = format!("{{\"steps\":{STEPS},\"expected_crc32\":{want},\"cfg\":[{}]}}\n", pairs.join(","));
        std::fs::write(&path, json).expect("write the configuration");
        println!("configuration for scripts/runtime_compare_wasmtime.py: {path}");
    }
    let same = native_crc == want && r.crc32[0] == want;
    println!("native and wasmi give the expected CRC-32: {}", if same { "yes" } else { "no" });
    assert!(same, "the runtimes disagree");
}
