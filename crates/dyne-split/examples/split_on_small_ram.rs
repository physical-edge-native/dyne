//! Splits that must fit in a microcontroller's memory: a 2D heat grid on four ESP32 boards, where splits over fewer
//! boards do not fit and the outcome says why. Runs on a PC only.
//!
//!     cargo run -p dyne-split --example split_on_small_ram
//!
//! The memory figure is the ESP32's total on-chip SRAM, 520 KB (KiB), from Espressif's ESP32 Series Datasheet
//! (https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf, section "CPU and Memory").
//! That is not the memory free for a solver: the firmware, its stacks, the network stack and the solver's code
//! use part of it. `FREE_FOR_FIELD` is the share left for the field; its value here is a placeholder, not a
//! measurement. Issue #399. Written by an AI assistant (Claude Code), 2026-12-16.

use dyne_split::build::{grid, rectangles, Stencil};
use dyne_split::exec::VertexModel;
use dyne_split::partition::{greedy, weighted_runs, GreedyOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::{Device, Devices, Link, Split, Vertex};

const NX: usize = 160;
const NY: usize = 120;

/// The ESP32's total on-chip SRAM (datasheet): 520 KiB.
const ESP32_SRAM: u64 = 520 << 10;
/// The share of it left for the field after the firmware, stacks, network and code (a placeholder).
const FREE_FOR_FIELD: f64 = 0.25;

struct Heat;

impl VertexModel for Heat {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        if (70..90).contains(&(v % NX)) && (50..70).contains(&(v / NX)) {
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
        *u + 0.2 * ((input(v - 1) - 2.0 * *u + input(v + 1)) + (input(v - NX) - 2.0 * *u + input(v + NX)))
    }
}

/// Rows of the grid in runs sized to the given weights, one run per device.
fn strips(weights: &[f64]) -> Split {
    let mut device = Vec::new();
    for (d, &(_, rows)) in weighted_runs(NY, weights).iter().enumerate() {
        device.extend(std::iter::repeat_n(d, rows * NX));
    }
    Split { device }
}

fn main() {
    // 16 bytes per point (the value and the next value): 300 KiB for the whole grid
    let problem = grid([NX, NY], Stencil::Axis, Vertex { ops: 55.0, memory: 16, out_bytes: 8, raw_owner: None });

    // four ESP32 boards, each with FREE_FOR_FIELD of its SRAM for the field; speeds and links are placeholders
    let budget = (ESP32_SRAM as f64 * FREE_FOR_FIELD) as u64;
    let board = Device { ops_per_s: 1e7, memory: budget, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let mut devices = Devices { devices: vec![board; 4], links: Vec::new() };
    for a in 0..4 {
        for b in a + 1..4 {
            devices.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }

    let candidates = vec![
        Split { device: vec![0; problem.len()] },
        strips(&[1.0, 1.0]),
        strips(&[1.0, 1.0, 1.0]),
        rectangles([NX, NY], [2, 2]),
        greedy(&problem, &devices, GreedyOptions::default()),
    ];
    let names = ["all on one board", "strips over 2 boards", "strips over 3 boards", "rectangles 2x2 over 4 boards", "greedy regions"];
    println!(
        "grid {NX}x{NY} (300.0 KiB of field); 4 ESP32 boards, {} KiB SRAM each (datasheet), {:.0}% of it for the field: {:.1} KiB",
        ESP32_SRAM >> 10,
        FREE_FOR_FIELD * 100.0,
        budget as f64 / 1024.0
    );
    for (i, name) in names.iter().enumerate() {
        println!("  candidate {i}: {name}");
    }
    let out = split_and_run(&problem, &devices, &Heat, 30, &Options::new(Choice::Best(candidates.clone())))
        .expect("at least one candidate fits");
    let chosen = candidates.iter().position(|s| *s == out.split).expect("one of the candidates");
    println!("chosen: candidate {chosen}, {}", names[chosen]);
    println!("{out}");
}
