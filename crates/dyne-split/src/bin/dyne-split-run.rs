//! From a trained network to a split run, in one command (issue #531, goal G5 of #205).
//!
//!     dyne-split-run --dynm FILE --devices N [--split rows|layers|greedy|multilevel|all] [--device-kib 16]
//!                    [--input-seed 1]
//!
//! Loads a dense network from its `.dynm` file (written by `scripts/onnx_import.py` from ONNX, or by mlp-core's
//! tools) and builds its computation graph from the layer widths. It splits the network over N devices:
//! - **rows:** the rows of every layer in blocks, structure-aware;
//! - **layers:** whole layers in a pipeline, structure-aware;
//! - **greedy**, **multilevel:** the general partitioners, as the baseline, each with at most 4 neighbours (the
//!   boards' limit).
//!
//! Each split runs on the PC with one thread per device, through `dyne_split::pipeline::split_and_run`. For each it
//! prints, by the cost model, the bytes, time and energy of one inference, and the limits it breaks (memory per
//! device and neighbours). It also prints whether its output equals mlp-core's unsplit inference bit for bit. The
//! exit status is 1 if any split is not bit-exact.
//!
//! The devices are placeholders: `--device-kib` KiB for weights each (16 KiB, mlp-core's device build, by default),
//! 1e7 operations per second, 1e-8 J per operation, every pair linked at 1 MB/s with 1 ms latency and 1e-7 J per bit.
//! The input is deterministic from `--input-seed`. `scripts/dyne_split_onnx.py` runs this from an ONNX file.
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use dyne_split::board::{most_neighbours, MAX_LINKS};
use dyne_split::build::{mlp, mlp_rows};
use dyne_split::mlp_model::MlpVertices;
use dyne_split::partition::{GreedyOptions, MultilevelOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::structure::mlp_layers;
use dyne_split::{Device, Devices, Link};
use mlp_core::{new_mlp, LOAD_CAP, LOAD_OK};

fn die(msg: &str) -> ! {
    eprintln!("dyne-split-run: {msg}");
    eprintln!("usage: dyne-split-run --dynm FILE --devices N [--split rows|layers|greedy|multilevel|all] [--device-kib 16] [--input-seed 1]");
    std::process::exit(2);
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut dynm, mut devices, mut split, mut kib, mut seed) = (None, None, "all".to_string(), 16u64, 1u64);
    while let Some(k) = a.next() {
        if k == "--help" || k == "-h" {
            println!("dyne-split-run --dynm FILE --devices N [--split rows|layers|greedy|multilevel|all] [--device-kib 16] [--input-seed 1]");
            return;
        }
        let v = a.next().unwrap_or_else(|| die(&format!("{k} needs a value")));
        match k.as_str() {
            "--dynm" => dynm = Some(v),
            "--devices" => devices = Some(v.parse::<usize>().unwrap_or_else(|_| die("--devices: a whole number"))),
            "--split" => split = v,
            "--device-kib" => kib = v.parse().unwrap_or_else(|_| die("--device-kib: a whole number")),
            "--input-seed" => seed = v.parse().unwrap_or_else(|_| die("--input-seed: a whole number")),
            _ => die(&format!("unknown option {k}")),
        }
    }
    let path = dynm.unwrap_or_else(|| die("--dynm FILE is required"));
    let n = devices.unwrap_or_else(|| die("--devices N is required"));
    if n == 0 {
        die("--devices: at least 1");
    }
    let bytes = std::fs::read(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    if bytes.len() > LOAD_CAP {
        die(&format!("{path}: {} bytes, more than mlp-core loads ({LOAD_CAP})", bytes.len()));
    }
    let load = || {
        let mut m = Box::new(new_mlp());
        m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
        let r = m.model_load(bytes.len());
        if r != LOAD_OK {
            die(&format!("{path}: not a .dynm model mlp-core loads (code {r})"));
        }
        m
    };
    let m = load();
    let widths = MlpVertices::widths_of(&m);
    // a deterministic input in [-1, 1) from the seed (splitmix64)
    let mut s = seed;
    let x: Vec<f64> = (0..m.n_in())
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect();
    let mut reference = vec![0.0; m.n_out()];
    if load().eval_point(&x, &mut reference) != m.n_out() as i32 {
        die("mlp-core could not evaluate the network");
    }
    let net = MlpVertices::new(&m, x);
    let p = mlp(&widths);
    let steps = net.steps();
    let dev = Device { ops_per_s: 1e7, memory: kib * 1024, joules_per_op: 1e-8, power_w: None, domain: 0, central: false };
    let mut d = Devices { devices: vec![dev; n], links: Vec::new() };
    for i in 0..n {
        for j in i + 1..n {
            d.links.push(Link { a: i, b: j, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    let lim = Some(MAX_LINKS);
    let all: Vec<(&str, Choice)> = vec![
        ("rows of every layer (structure-aware)", Choice::Given(mlp_rows(&widths, n, 0))),
        ("whole layers, a pipeline (structure-aware)", Choice::Given(mlp_layers(&widths, n))),
        ("greedy (baseline)", Choice::Greedy(GreedyOptions { max_neighbours: lim, ..GreedyOptions::default() })),
        ("multilevel (baseline)", Choice::Multilevel(MultilevelOptions { max_neighbours: lim, ..MultilevelOptions::default() })),
    ];
    let keys = ["rows", "layers", "greedy", "multilevel"];
    if split != "all" && !keys.contains(&split.as_str()) {
        die(&format!("--split: one of rows, layers, greedy, multilevel, all (not {split})"));
    }
    println!(
        "network {path}: widths {widths:?}, {} parameters; {n} devices of {kib} KiB for weights (placeholder figures); per inference:",
        m.n_params()
    );
    let mut all_exact = true;
    for ((label, choice), key) in all.into_iter().zip(keys) {
        if split != "all" && split != key {
            continue;
        }
        let mut o = Options::new(choice);
        o.allow_violations = true;
        let out = split_and_run(&p, &d, &net, steps, &o).unwrap_or_else(|e| die(&format!("{label}: {e:?}")));
        let exact = out.bit_exact && net.output(&out.split_run.values).iter().map(|y| y.to_bits()).eq(reference.iter().map(|y| y.to_bits()));
        all_exact &= exact;
        let mut broken: Vec<String> = out.violations.iter().map(|v| format!("{v:?}")).collect();
        let nb = most_neighbours(&p, &out.split);
        if nb > MAX_LINKS {
            broken.push(format!("{nb} neighbours (limit {MAX_LINKS})"));
        }
        println!(
            "  {label}: {} B, {:.3} ms, {:.3e} J; {} neighbours at most; {}; equal to the unsplit network bit for bit: {}",
            out.report.bytes * steps,
            out.report.step_s * 1e3 * steps as f64,
            out.report.joules * steps as f64,
            nb,
            if broken.is_empty() { "within the limits".to_string() } else { format!("breaks: {}", broken.join("; ")) },
            if exact { "yes" } else { "NO" }
        );
    }
    if !all_exact {
        std::process::exit(1);
    }
}
