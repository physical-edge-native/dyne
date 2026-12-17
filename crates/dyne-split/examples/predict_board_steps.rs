//! How long a step takes on the boards, predicted from instruction counts (issue #419): the boards' configurations
//! of a heat plan run as split-actor.wasm on simulated boards, wasmi counting every board's instructions per step,
//! and each step taking those instructions × a time per instruction.
//!
//!     cargo run -p dyne-split --example predict_board_steps [-- path/to/split_actor.wasm]
//!
//! The instruction counts are those of one compiled build (CI builds it with the pinned toolchain of issue #386).
//! The time per instruction is **a placeholder** until the boards are measured: on the hardware day (#340), a board's
//! measured time per step goes into `calibrate`, and the prediction uses the result. Each shape also runs on one
//! shared radio channel (issue #435, `SharedChannel::placeholder`: placeholder figures too) with 1 % loss and the
//! firmware's 100 ms resend, printing the median step, the steps over 100 ms and the resends, the figures the
//! hardware day records. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::board::{board_configs, Floats, HeatGrid};
use dyne_split::boards_sim::{calibrate, run_boards_on_channel, run_boards_timed, SharedChannel, Timing};
use dyne_split::build::rectangles;
use dyne_split::exec::Schedule;
use dyne_split::netrun::NetOptions;

const DEFAULT_WASM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm");
const STEPS: u64 = 20;
/// A placeholder time per instruction, not a measurement.
const PLACEHOLDER_NS: f64 = 100.0;
/// Steps of the shared-channel run (issue #435), as many as the hardware day runs per shape.
const STEPS_CHANNEL: u64 = 200;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| DEFAULT_WASM.to_string());
    let wasm = std::fs::read(&path).expect("build split-actor for wasm32 first");
    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
    println!("41x41 heat on 4 boards, {STEPS} steps; instructions counted by wasmi on split-actor.wasm");
    for parts in [[2usize, 2usize], [1, 4]] {
        let split = rectangles([41, 41], parts);
        let peers: Vec<String> = (0..4).map(|i| format!("<idx {i}>")).collect();
        let configs = board_configs(&heat, &split, STEPS, &peers, 1, Floats::Exact).expect("the plan fits");
        let r = run_boards_timed(
            &wasm,
            &configs,
            STEPS,
            &NetOptions::new(0.0, 2000, 0),
            &Schedule::default(),
            Some(Timing { ns_per_instruction: PLACEHOLDER_NS }),
        )
        .expect("the boards run");
        let per_step: Vec<u64> = r.instructions.iter().zip(&r.steps_computed).map(|(i, s)| i / s).collect();
        println!("rectangles {}x{}:", parts[0], parts[1]);
        println!("  instructions per step, by board: {per_step:?}");
        println!(
            "  at {PLACEHOLDER_NS} ns per instruction (placeholder) and 2 ms latency: {:.2} ms per step",
            r.stats.finish_us as f64 / 1e3 / STEPS as f64
        );
        // how a measurement goes in: a board measured at T seconds per step gives the time per instruction
        let busiest = *per_step.iter().max().unwrap() as f64;
        let t = calibrate(0.03, busiest);
        println!("  if the busiest board measured 30 ms per step: {:.1} ns per instruction", t.ns_per_instruction);
        assert!(r.all_expected, "the timing does not change the results");
        // issue #435: all boards on one shared channel (placeholder figures) with node-esp32's 100 ms resend, and
        // the figures the hardware day records: median step, slow steps, resends
        let configs = board_configs(&heat, &split, STEPS_CHANNEL, &peers, 1, Floats::Exact).expect("the plan fits");
        let mut net = NetOptions::new(0.01, 2000, 0);
        net.resend_us = 100_000;
        let ch = SharedChannel::placeholder();
        let r = run_boards_on_channel(&wasm, &configs, STEPS_CHANNEL, &net, &Schedule::default(), Some(Timing { ns_per_instruction: PLACEHOLDER_NS }), Some(ch))
            .expect("the boards run");
        let s = r.step_summary(100_000);
        println!(
            "  on one shared channel ({} hops, {} us per hop, {} MB/s, {} us per message received: placeholders), 1 % loss, 100 ms resend, {STEPS_CHANNEL} steps:",
            ch.hops, ch.per_hop_us, ch.bytes_per_s / 1e6, ch.handle_us
        );
        println!("    median step {:.2} ms, {} steps over 100 ms, {} resends", s.median_step_us as f64 / 1e3, s.slow_steps, s.resends);
        // issue #461: how far apart the boards ran, and how old a neighbour's value was when it was used
        let dl = r.delay_summary(&configs);
        println!(
            "    step skew: at most {} between neighbours, {} overall; value age: median {:.2} ms, largest {:.2} ms",
            dl.max_neighbour_skew,
            dl.max_skew,
            dl.median_value_age_us as f64 / 1e3,
            dl.max_value_age_us as f64 / 1e3
        );
        assert!(r.all_expected, "the channel does not change the results");
    }
}
