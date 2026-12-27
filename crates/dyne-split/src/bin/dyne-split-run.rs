//! From a trained network to a split run, in one command (issue #531, goal G5 of #205).
//!
//!     dyne-split-run --dynm FILE --devices N|device.yaml [--split match|rows|layers|greedy|multilevel|all]
//!                    [--device-kib 16] [--input-seed 1] [--out DIR]
//!     dyne-split-run --problem FILE.toml --devices N|device.yaml [--out DIR] [--plan-only yes]
//!     dyne-split-run --from-graph FILE.dcg --devices N|device.yaml [--out DIR]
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
//! **`--split match`** lets the matcher of `dyne_split::matching` place the network's units on the devices of the
//! map (exact mode; the network's graph is `dyne_split::entries::mlp`, an edge's strength the absolute value of its
//! weight), runs that split like the others and checks it bit for bit. It is the default when `--devices` is a
//! `device.yaml`. The other names are the fixed forms and general partitioners, kept as baselines to compare with;
//! `all` runs those four. With the shorthand `--devices N` the default is still `all`, because the regression check
//! compares that output byte for byte (`crates/dyne-split/examples/dyne_split_run.txt`).
//!
//! **`--problem FILE.toml`** takes a built-in solver's problem (`dyne_split::problem_file`: kind, grid, spacing,
//! time step, steps, coefficients, boundary). Its coupling graph is built from the solver's template and the file's
//! values, matched against the device map and planned (`dyne_split::plan::partition_instance`). For `heat` and
//! `wave` with uniform coefficients and no solid cells the split is then run for the file's steps, one thread per
//! device, and compared bit for bit with a run on one device; the exit status is 1 if they differ, and then nothing
//! is written. The arithmetic is the explicit step of the template, in 1 to 3 dimensions: for heat
//! `u + r Σ (neighbour − u)` with `r = alpha dt / dx²`; for the wave equation the leapfrog step with
//! `(c dt / dx)²`. Outside the grid a neighbour is the point itself (`insulated`), 0 (`fixed`) or the far side
//! (`periodic`). The problem file gives no initial values, so the run starts from 1 in the central third of the
//! grid and 0 elsewhere (at rest, for the wave equation). `vibration`, `lbm`, coefficients per place and solid
//! cells have no arithmetic in this tool: they stop with `E_MODE_UNSUPPORTED` unless `--plan-only yes` is given,
//! which writes the plan without running.
//!
//! **`--from-graph FILE.dcg`** takes a coupling graph from a file (`dyne_split::dcg`) in place of a network. A device
//! map is still required. The graph is matched against the device map and the parts are printed; nothing is run,
//! because a graph file says what depends on what, not how a unit is computed. For the same reason `--out` gets
//! the plan without per-device descriptions, and the plan records stability as `not_applicable`.
//!
//! **`--out DIR`** writes `device.yaml` (the text given, or the generated one), the canonical `resource.yaml`, and
//! for a matched split (`--split match`, `--from-graph`) the partition plan `plan.json` and its parts' descriptions. The directory appears only if
//! everything succeeded.
//!
//! The input is deterministic from `--input-seed`. `scripts/dyne_split_onnx.py` runs this from an ONNX file.
//!
//! Written by an AI assistant (Claude Code), 2026-12-26; the device map on 2026-12-27.

use dyne_split::board::{most_neighbours, MAX_LINKS};
use dyne_split::build::{mlp, mlp_rows};
use dyne_split::coupling::CouplingGraph;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::exec::VertexModel;
use dyne_split::plan::{partition_graph, partition_instance, Partitioned, Provenance};
use dyne_split::problem_file::ProblemFile;
use dyne_split::rational::Rational;
use dyne_split::template::Boundary;
use dyne_split::error::{SplitError, StagedDir};
use dyne_split::matching::Settings;
use dyne_split::mlp_model::MlpVertices;
use dyne_split::partition::{GreedyOptions, MultilevelOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::structure::mlp_layers;
use dyne_split::plan::PlanOptions;
use dyne_split::sha256::sha256_hex;
use dyne_split::{Device, Devices, Link, Split};
use mlp_core::{new_mlp, LOAD_CAP, LOAD_OK};

fn die(msg: &str) -> ! {
    eprintln!("dyne-split-run: {msg}");
    eprintln!("usage: dyne-split-run (--dynm FILE | --problem FILE.toml | --from-graph FILE.dcg) --devices N|device.yaml [--split match|rows|layers|greedy|multilevel|all] [--device-kib 16] [--input-seed 1] [--out DIR] [--plan-only yes]");
    std::process::exit(2);
}

/// Writes a plan and its parts' descriptions into the staged output directory, if there is one.
fn write_plan(part: &Partitioned, staged: Option<&StagedDir>) -> Result<(), SplitError> {
    if let Some(staged) = staged {
        staged.write("plan.json", part.plan.to_json().as_bytes())?;
        for (name, text) in &part.artifacts {
            staged.write(name, text.as_bytes())?;
        }
    }
    Ok(())
}

/// Matches a coupling graph against the device map and builds the partition plan
/// (`dyne_split::plan::partition_graph`); with `staged`, writes `plan.json` and the parts' descriptions there.
fn matched_plan(cg: &CouplingGraph, map: &DeviceMapInput, solver: &str, notes: Vec<String>, staged: Option<&StagedDir>) -> Result<Partitioned, SplitError> {
    let provenance = Provenance { notes, ..Provenance::default() };
    let options = PlanOptions { solver: solver.to_string(), ..PlanOptions::default() };
    let part = partition_graph(cg, map, &Settings::default(), &provenance, &options)?;
    write_plan(&part, staged)?;
    Ok(part)
}

/// The explicit step of a built-in solver on a grid of 1 to 3 dimensions, for `--problem`: heat conduction or the
/// wave equation with a uniform coefficient. See the module's description for the arithmetic and the initial values.
struct GridModel {
    dims: [usize; 3],
    ndim: usize,
    wave: bool,
    /// `alpha dt / dx²` (heat) or `(c dt / dx)²` (wave).
    k: f64,
    boundary: Boundary,
}

impl GridModel {
    /// `E_MODE_UNSUPPORTED` for what this tool has no arithmetic for.
    fn new(pf: &ProblemFile) -> Result<GridModel, SplitError> {
        let no = |why: &str| SplitError::mode_unsupported("exact", format!("dyne-split-run cannot run this problem ({why}); --plan-only yes writes the plan without running"));
        let inst = &pf.instance;
        let wave = match pf.kind.as_str() {
            "heat" => false,
            "wave" => true,
            other => return Err(no(&format!("it has no arithmetic for the solver \"{other}\""))),
        };
        if inst.solid.is_some() {
            return Err(no("solid cells are not supported in its arithmetic"));
        }
        let name = if wave { "c" } else { "alpha" };
        let c = inst.coefficients.get(name).ok_or_else(|| SplitError::bad_input(format!("coefficients.{name}"), "this coefficient is required"))?;
        if c.values.is_some() {
            return Err(no("a coefficient given per place is not supported in its arithmetic"));
        }
        let too_large = || SplitError::bad_input("problem", "the step's coefficient does not fit an exact 128-bit fraction");
        // heat: alpha dt / dx²; wave: (c dt / dx)², exactly, then the nearest f64
        let per_dx = c.reference.checked_mul(inst.dt).and_then(|x| x.checked_div(inst.spacing)).ok_or_else(too_large)?;
        let k = if wave { per_dx.checked_mul(per_dx) } else { per_dx.checked_div(inst.spacing) }.ok_or_else(too_large)?;
        let g = |i: usize| inst.grid.get(i).copied().unwrap_or(1) as usize;
        Ok(GridModel { dims: [g(0), g(1), g(2)], ndim: inst.grid.len(), wave, k: k.to_f64(), boundary: inst.boundary })
    }

    fn coords(&self, v: usize) -> [usize; 3] {
        [v % self.dims[0], v / self.dims[0] % self.dims[1], v / (self.dims[0] * self.dims[1])]
    }
}

impl VertexModel for GridModel {
    type State = (f64, f64);
    fn init(&self, v: usize) -> (f64, f64) {
        let c = self.coords(v);
        let inside = (0..self.ndim).all(|a| {
            let (lo, hi) = (self.dims[a] / 3, (2 * self.dims[a] / 3).max(self.dims[a] / 3 + 1));
            c[a] >= lo && c[a] < hi
        });
        (if inside { 1.0 } else { 0.0 }, 0.0)
    }
    fn value(&self, _v: usize, s: &(f64, f64)) -> f64 {
        s.0
    }
    fn update(&self, v: usize, step: u64, own: &(f64, f64), input: &dyn Fn(usize) -> f64) -> (f64, f64) {
        let u = own.0;
        if self.k == 0.0 {
            return (u, u);
        }
        let c = self.coords(v);
        let stride = [1, self.dims[0], self.dims[0] * self.dims[1]];
        // the sum over the faces in a fixed order: axis by axis, the lower neighbour first
        let mut sum = 0.0;
        for a in 0..self.ndim {
            let n = self.dims[a];
            for up in [false, true] {
                let outside = if up { c[a] + 1 == n } else { c[a] == 0 };
                let neighbour = if !outside {
                    input(if up { v + stride[a] } else { v - stride[a] })
                } else {
                    match self.boundary {
                        Boundary::Insulated => u,
                        Boundary::Fixed => 0.0,
                        // the far side; on an axis of one point that is the point itself
                        Boundary::Periodic if n == 1 => u,
                        Boundary::Periodic => input(if up { v - (n - 1) * stride[a] } else { v + (n - 1) * stride[a] }),
                    }
                };
                sum += neighbour - u;
            }
        }
        let new = if !self.wave {
            u + self.k * sum
        } else if step == 0 {
            u + (0.5 * self.k) * sum
        } else {
            2.0 * u - own.1 + self.k * sum
        };
        (new, u)
    }
}

/// `--problem`: the problem file matched against the device map, planned, run and checked against one device.
fn run_problem(file: &str, map: &DeviceMapInput, out_dir: Option<&str>, plan_only: bool) -> Result<bool, SplitError> {
    let pf = dyne_split::problem_file::read_file(std::path::Path::new(file)).map_err(SplitError::from)?;
    let template = dyne_split::entries::builtin_template(&pf.kind)
        .ok_or_else(|| SplitError::bad_input("problem.kind", format!("\"{}\" is not a built-in solver", pf.kind)))?;
    let model = if plan_only { None } else { Some(GridModel::new(&pf)?) };
    let options = PlanOptions { solver: "classical".to_string(), ..PlanOptions::default() };
    let part = partition_instance(&template, &pf.instance, map, &Settings::default(), &options)?;
    let resource = map.resource()?;
    let graph = resource.graph();
    let grid: Vec<String> = pf.instance.grid.iter().map(|g| g.to_string()).collect();
    println!(
        "problem {file}: {}, grid {}, {} steps; {} devices of the device map; matched ({}):",
        pf.kind,
        grid.join("x"),
        pf.steps,
        graph.len(),
        part.matching.label
    );
    for (i, info) in part.matching.parts.iter().enumerate() {
        let units = part.matching.part.iter().filter(|&&p| p == i).count();
        println!("  part {i} on {}: {units} units", graph.devices[info.device].id);
    }
    println!("  {} interfaces; global component: {}", part.matching.interfaces.len(), if part.plan.global.is_some() { "yes" } else { "none" });
    let mut exact = true;
    match &model {
        None => println!("  not run (--plan-only)"),
        Some(model) => {
            let made = pf.graph().map_err(SplitError::from)?;
            let problem = made.graph.to_problem();
            // the matcher has checked the device map's limits; the older cost model's checks are not applied again
            let mut o = Options::new(Choice::Given(Split { device: part.matching.device.clone() }));
            o.allow_violations = true;
            let out = split_and_run(&problem, &graph.to_devices(), model, pf.steps, &o)
                .map_err(|e| SplitError::mode_unsupported("exact", format!("the split could not be run: {e:?}")))?;
            exact = out.bit_exact;
            let bytes: Vec<u8> = out.split_run.values.iter().flat_map(|x| x.to_le_bytes()).collect();
            println!("  initial values: 1 in the central third of the grid, 0 elsewhere (the problem file gives none)");
            println!(
                "  run for {} steps, one thread per device; sha256 of the final values {}; equal to one device bit for bit: {}",
                pf.steps,
                sha256_hex(&bytes),
                if exact { "yes" } else { "NO" }
            );
        }
    }
    if exact {
        if let Some(dir) = out_dir {
            let staged = StagedDir::begin(dir)?;
            map.record(&staged, &resource)?;
            write_plan(&part, Some(&staged))?;
            staged.commit()?;
        }
    }
    Ok(exact)
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut dynm, mut devices, mut split, mut kib, mut seed) = (None, None::<String>, None::<String>, 16u64, 1u64);
    let (mut out_dir, mut from_graph) = (None::<String>, None::<String>);
    let (mut problem, mut plan_only) = (None::<String>, false);
    while let Some(k) = a.next() {
        if k == "--help" || k == "-h" {
            println!("dyne-split-run (--dynm FILE | --problem FILE.toml | --from-graph FILE.dcg) --devices N|device.yaml [--split match|rows|layers|greedy|multilevel|all] [--device-kib 16] [--input-seed 1] [--out DIR] [--plan-only yes]");
            return;
        }
        let v = a.next().unwrap_or_else(|| die(&format!("{k} needs a value")));
        match k.as_str() {
            "--dynm" => dynm = Some(v),
            "--devices" => devices = Some(v),
            "--out" => out_dir = Some(v),
            "--from-graph" => from_graph = Some(v),
            "--problem" => problem = Some(v),
            "--plan-only" => plan_only = v == "yes" || die("--plan-only yes"),
            "--split" => split = Some(v),
            "--device-kib" => kib = v.parse().unwrap_or_else(|_| die("--device-kib: a whole number")),
            "--input-seed" => seed = v.parse().unwrap_or_else(|_| die("--input-seed: a whole number")),
            _ => die(&format!("unknown option {k}")),
        }
    }
    if [dynm.is_some(), from_graph.is_some(), problem.is_some()].iter().filter(|x| **x).count() > 1 {
        die("--dynm, --problem and --from-graph: give one of the three");
    }
    // the device map: a file, or the one a bare number stands for; without either nothing is split
    let map = DeviceMapInput::from_arg(devices.as_deref()).unwrap_or_else(|e| e.exit());
    let resource = map.resource().unwrap_or_else(|e| e.exit());
    let graph = resource.graph();
    let n = graph.len();
    if let Some(file) = problem {
        if split.as_deref().is_some_and(|s| s != "match") {
            die("--problem: the problem is matched against the device map; the other --split forms need a network");
        }
        match run_problem(&file, &map, out_dir.as_deref(), plan_only) {
            Ok(true) => return,
            Ok(false) => std::process::exit(1),
            Err(e) => e.exit(),
        }
    }
    if let Some(file) = from_graph {
        if split.as_deref().is_some_and(|s| s != "match") {
            die("--from-graph: the graph is matched against the device map; the other --split forms need a network");
        }
        // a coupling graph from a file: matched and planned, not run
        let planned = || -> Result<(), SplitError> {
            let cg = dyne_split::dcg::read_file(std::path::Path::new(&file)).map_err(SplitError::from)?;
            let staged = match &out_dir {
                Some(dir) => Some(StagedDir::begin(dir)?),
                None => None,
            };
            if let Some(staged) = &staged {
                map.record(staged, &resource)?;
            }
            let notes = vec![format!("coupling graph read from a file; its attributes are as the file declares them")];
            // A graph given directly has no update rule: the output is the plan alone, without per-device
            // descriptions, and stability does not apply to it.
            let stability = dyne_split::plan::Stability { status: "not_applicable".to_string(), method: "none".to_string(), evidence: Vec::new() };
            let provenance = Provenance { notes, stability, ..Provenance::default() };
            let part = partition_graph(&cg, &map, &Settings::default(), &provenance, &PlanOptions::default())?;
            if let Some(staged) = &staged {
                staged.write("plan.json", part.plan.to_json().as_bytes())?;
            }
            let m = part.matching;
            println!("graph {file}: {} units, {} couplings; {n} devices of the device map; matched ({}):", cg.len(), cg.couplings().len(), m.label);
            for (i, part) in m.parts.iter().enumerate() {
                let units = m.part.iter().filter(|&&p| p == i).count();
                println!("  part {i} on {}: {units} units", graph.devices[part.device].id);
            }
            println!("  {} interfaces; not run (a graph file carries no arithmetic)", m.interfaces.len());
            match staged {
                Some(staged) => staged.commit(),
                None => Ok(()),
            }
        };
        return planned().unwrap_or_else(|e| e.exit());
    }
    let path = dynm.unwrap_or_else(|| die("--dynm FILE, --problem FILE.toml or --from-graph FILE.dcg is required"));
    // the matched split is the default for a written device map; the shorthand keeps the four baselines
    let split = split.unwrap_or_else(|| if map.generated_from_nodes.is_some() { "all" } else { "match" }.to_string());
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
            let cg = dyne_split::entries::mlp(&*m, Rational::ONE).map_err(SplitError::from)?;
            if cg.len() != p.len() {
                return Err(SplitError::bad_input(path.clone(), "the network's coupling graph and its computation graph differ in size"));
            }
            let notes = vec!["dense network from a .dynm file: an edge's strength is the absolute value of its weight".to_string()];
            let matching = matched_plan(&cg, &map, "neural", notes, staged.as_ref())?.matching;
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
