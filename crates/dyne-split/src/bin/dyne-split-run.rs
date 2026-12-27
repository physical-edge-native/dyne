//! From a trained network to a split run, in one command (issue #531, goal G5 of #205).
//!
//!     dyne-split-run --dynm FILE --devices N|device.yaml [--split rows|layers|greedy|multilevel|all|match]
//!                    [--device-kib 16] [--input-seed 1] [--out DIR]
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
//! **The devices** come from a device map (issue #561). `--devices device.yaml` reads one: its devices' speeds and
//! memories and its networks' bandwidths, latencies and energies feed the cost model (the map does not state an
//! energy per operation, so compute energy counts as 0). `--devices N` is a shorthand that generates the device
//! map of N identical devices on one wired network; for it the cost model keeps the placeholder figures this tool
//! always printed: `--device-kib` KiB for weights each (16 KiB, mlp-core's device build, by default), 1e7 operations
//! per second, 1e-8 J per operation, every pair linked at 1 MB/s with 1 ms latency and 1e-7 J per bit. Without
//! `--devices` the tool stops with the structured error `E_NO_DEVICE_MAP`.
//!
//! **`--split match`** (not part of `all`) lets the matcher of `dyne_split::matching` place the network's units on
//! the devices of the map (exact mode), runs that split like the others and checks it bit for bit.
//!
//! **`--out DIR`** writes `device.yaml` (the text given, or the generated one), the canonical `resource.yaml`, and
//! with `--split match` the partition plan `plan.json` and its parts' descriptions. The directory appears only if
//! everything succeeded.
//!
//! The input is deterministic from `--input-seed`. `scripts/dyne_split_onnx.py` runs this from an ONNX file.
//!
//! Written by an AI assistant (Claude Code), 2026-12-26; the device map on 2026-12-27.

use dyne_split::board::{most_neighbours, MAX_LINKS};
use dyne_split::build::{mlp, mlp_rows};
use dyne_split::coupling::{CouplingGraph, Declared};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::{SplitError, StagedDir};
use dyne_split::matching::{match_split, Demand, Settings, Supply};
use dyne_split::mlp_model::MlpVertices;
use dyne_split::partition::{GreedyOptions, MultilevelOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::structure::mlp_layers;
use dyne_split::plan::{build_plan, Analysis, PlanInput, PlanOptions};
use dyne_split::sha256::sha256_hex;
use dyne_split::{Device, Devices, Link, Split};
use mlp_core::{new_mlp, LOAD_CAP, LOAD_OK};

fn die(msg: &str) -> ! {
    eprintln!("dyne-split-run: {msg}");
    eprintln!("usage: dyne-split-run --dynm FILE --devices N|device.yaml [--split rows|layers|greedy|multilevel|all|match] [--device-kib 16] [--input-seed 1] [--out DIR]");
    std::process::exit(2);
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut dynm, mut devices, mut split, mut kib, mut seed) = (None, None::<String>, "all".to_string(), 16u64, 1u64);
    let mut out_dir = None::<String>;
    while let Some(k) = a.next() {
        if k == "--help" || k == "-h" {
            println!("dyne-split-run --dynm FILE --devices N|device.yaml [--split rows|layers|greedy|multilevel|all|match] [--device-kib 16] [--input-seed 1] [--out DIR]");
            return;
        }
        let v = a.next().unwrap_or_else(|| die(&format!("{k} needs a value")));
        match k.as_str() {
            "--dynm" => dynm = Some(v),
            "--devices" => devices = Some(v),
            "--out" => out_dir = Some(v),
            "--split" => split = v,
            "--device-kib" => kib = v.parse().unwrap_or_else(|_| die("--device-kib: a whole number")),
            "--input-seed" => seed = v.parse().unwrap_or_else(|_| die("--input-seed: a whole number")),
            _ => die(&format!("unknown option {k}")),
        }
    }
    let path = dynm.unwrap_or_else(|| die("--dynm FILE is required"));
    // the device map: a file, or the one a bare number stands for; without either nothing is split
    let map = DeviceMapInput::from_arg(devices.as_deref()).unwrap_or_else(|e| e.exit());
    let resource = map.resource().unwrap_or_else(|e| e.exit());
    let graph = resource.graph();
    let n = graph.len();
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
    let d = if map.generated_from_nodes.is_some() {
        // the shorthand: the placeholder figures this tool has always used for N equal devices
        let dev = Device { ops_per_s: 1e7, memory: kib * 1024, joules_per_op: 1e-8, power_w: None, domain: 0, central: false };
        let mut d = Devices { devices: vec![dev; n], links: Vec::new() };
        for i in 0..n {
            for j in i + 1..n {
                d.links.push(Link { a: i, b: j, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        d
    } else {
        graph.to_devices()
    };
    let lim = Some(MAX_LINKS);
    let all: Vec<(&str, Choice)> = vec![
        ("rows of every layer (structure-aware)", Choice::Given(mlp_rows(&widths, n, 0))),
        ("whole layers, a pipeline (structure-aware)", Choice::Given(mlp_layers(&widths, n))),
        ("greedy (baseline)", Choice::Greedy(GreedyOptions { max_neighbours: lim, ..GreedyOptions::default() })),
        ("multilevel (baseline)", Choice::Multilevel(MultilevelOptions { max_neighbours: lim, ..MultilevelOptions::default() })),
    ];
    let keys = ["rows", "layers", "greedy", "multilevel"];
    if split != "all" && split != "match" && !keys.contains(&split.as_str()) {
        die(&format!("--split: one of rows, layers, greedy, multilevel, all, match (not {split})"));
    }
    let staged = out_dir.as_ref().map(|dir| {
        let staged = StagedDir::begin(dir).unwrap_or_else(|e| e.exit());
        map.record(&staged, &resource).unwrap_or_else(|e| e.exit());
        staged
    });
    let mut all: Vec<(String, Choice, &str)> = all.into_iter().zip(keys).map(|((label, choice), key)| (label.to_string(), choice, key)).collect();
    if split == "match" {
        // the network's computation graph as a coupling graph, matched against the device map
        let matched = || -> Result<(String, Split), SplitError> {
            let cg = CouplingGraph::from_problem(&p, &Declared::new()).map_err(SplitError::from)?;
            let (demand, supply, settings) = (Demand::from_graph(&cg), Supply::from_device_graph(&graph), Settings::default());
            let matching = match_split(&demand, &supply, &settings)?;
            let options = PlanOptions {
                input: PlanInput {
                    graph_sha256: dyne_split::dcg::sha256_hex(&cg),
                    template_sha256: None,
                    instance_sha256: None,
                    device_yaml_sha256: Some(map.device_yaml_sha256.clone()),
                    devices_sha256: resource.sha256(),
                    config_sha256: sha256_hex(settings.canonical().as_bytes()),
                },
                analysis: Analysis {
                    method: "analytic".to_string(),
                    notes: vec!["dense network from a .dynm file: every unit of a layer reads every unit of the layer before; strengths not analysed (all 1)".to_string()],
                },
                solver: "neural".to_string(),
                ..PlanOptions::default()
            };
            let files = build_plan(&demand, &supply, &settings, &matching, &options)?;
            if let Some(staged) = &staged {
                staged.write("plan.json", files.plan.to_json().as_bytes())?;
                for (name, text) in &files.artifacts {
                    staged.write(name, text.as_bytes())?;
                }
            }
            Ok((matching.label.clone(), Split { device: matching.device }))
        };
        let (label, s) = matched().unwrap_or_else(|e| e.exit());
        all.push((format!("matched against the device map ({label})"), Choice::Given(s), "match"));
    }
    if map.generated_from_nodes.is_some() {
        println!(
            "network {path}: widths {widths:?}, {} parameters; {n} devices of {kib} KiB for weights (placeholder figures); per inference:",
            m.n_params()
        );
    } else {
        println!("network {path}: widths {widths:?}, {} parameters; {n} devices of the device map; per inference:", m.n_params());
    }
    let mut all_exact = true;
    for (label, choice, key) in all {
        if split != key && (split != "all" || key == "match") {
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
    if let Some(staged) = staged {
        staged.commit().unwrap_or_else(|e| e.exit());
    }
}
