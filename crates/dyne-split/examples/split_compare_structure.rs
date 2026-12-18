//! Structure-aware splits against the baseline partitioners, judged by the design record
//! `docs/design/2026-12-18-structure-aware-split-measures.md` (issue #472): five cases on microcontroller boards, the
//! counted measures of each split, and the hypotheses H1-H4 with the thresholds decided by the coordinator
//! (a = 3/4 of the cases, b = 0.25 of the outputs, c = 1.0). Runs on a PC only.
//!
//!     cargo run --release -p dyne-split --example split_compare_structure
//!
//! **In each case** the structure-aware split is the fastest by the cost model among the splits the model's structure
//! suggests (grid rectangles and strips; per limb; layer rows and whole layers) that fit the boards, and the baseline
//! is the faster of greedy and multilevel (within the boards' neighbour limit) that fits; when none of a kind fits,
//! the fastest of that kind. Every split runs through `split_and_run` on the PC
//! and is checked against the one-device run bit for bit (a validity condition: a split that is not bit-exact stops
//! the example). How H3 and H4, which the record states per case, add up over the cases is **this example's reading**:
//! "in at least a of the cases", as H2.
//!
//! **Measures** (all counted, from the graph, the split and the boards' configurations): D bytes per step, the step
//! time by the cost model (an estimate with placeholder devices), N neighbours per device, L delay in hops, K the share
//! of outputs the worst device's stopping reaches, F whether the split fits the boards (memory, 4 neighbours, and the
//! boards' configuration rules where a board configuration exists), S the total bytes of the boards' configurations
//! (none for the body, which has no board solver). R: the chosen split of each kind under 30 % message loss with
//! jitter, five seeds, judged by gal's rule (they differ only when the per-seed ranges do not overlap); the record has
//! no hypothesis for R, so it is reported. The network's behaviour depends on the graph and the split, not on the
//! values, so heat and waves give the same R. Leaving and rejoining are not run here.
//!
//! Written by an AI assistant (Claude Code), 2026-12-18.

use dyne_split::board::{
    board_configs, board_memory, mlp_board_configs, BoardModel, most_neighbours, wave_board_configs, BoardConfig, BoardError,
    Build, Floats, HeatGrid, MlpNet, WaveGrid, MAX_LINKS,
};
use dyne_split::build::{mlp_rows, rectangles};
use dyne_split::exec::VertexModel;
use dyne_split::measures::{delay_hops, reach};
use dyne_split::netrun::NetOptions;
use dyne_split::partition::{greedy, multilevel, GreedyOptions, MultilevelOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options, Outcome};
use dyne_split::structure::{mlp_layers, Body};
use dyne_split::{Device, Devices, Link, Problem, Split, Vertex};

/// Free memory per board for the solver: the placeholder of boards_quickstart (a quarter of the ESP32's 520 KiB).
const FREE_PER_BOARD: u64 = 520 * 1024 / 4;
/// A board's limit for a network's weights: mlp-core's device build (2048 parameters of f64), as in split_ladder.
const NET_WEIGHTS: u64 = 2048 * 8;

fn boards(n: usize, memory: u64) -> Devices {
    let b = Device { ops_per_s: 1e7, memory, joules_per_op: 1e-8, power_w: None, domain: 0, central: false };
    let mut d = Devices { devices: vec![b; n], links: Vec::new() };
    for a in 0..n {
        for c in a + 1..n {
            d.links.push(Link { a, b: c, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

/// The boards' configurations of a split, when the problem has a board solver (`None` for the body).
type Configs<'a> = &'a dyn Fn(&Split) -> Option<Result<Vec<BoardConfig>, BoardError>>;

/// The counted measures of one split.
struct Row {
    name: String,
    bytes: u64,
    step_ms: f64,
    n: usize,
    l: usize,
    k: f64,
    fits: bool,
    why: String,
    s: Option<usize>,
    split: Split,
}

fn measure<M>(name: &str, p: &Problem, d: &Devices, m: &M, steps: u64, split: Split, configs: Configs) -> Row
where
    M: VertexModel + Sync,
    M::State: Send,
{
    let mut o = Options::new(Choice::Given(split.clone()));
    o.allow_violations = true;
    let out: Outcome = split_and_run(p, d, m, steps, &o).expect("split and run");
    assert!(out.bit_exact, "{name}: not bit-exact (validity condition)");
    let n = most_neighbours(p, &split);
    let mut why = Vec::new();
    if !out.violations.is_empty() {
        why.push(format!("{} memory/other violations", out.violations.len()));
    }
    if n > MAX_LINKS {
        why.push(format!("{n} neighbours"));
    }
    let mut s = None;
    if let Some(r) = configs(&split) {
        match r {
            Ok(c) => s = Some(c.iter().map(|x| x.json.len()).sum()),
            Err(e) => why.push(format!("configuration refused: {e}")),
        }
    }
    Row {
        name: name.to_string(),
        bytes: out.report.bytes,
        step_ms: out.report.step_s * 1e3,
        n,
        l: delay_hops(p, &split),
        k: reach(p, &split).1,
        fits: why.is_empty(),
        why: why.join("; "),
        s,
        split,
    }
}

/// R (the record): the chosen split over a virtual network with 30 % loss, 1 ms latency and 0.5 ms jitter, five
/// seeds; per seed the virtual time to finish (µs) and the attempts sent again. Every run must stay bit-exact.
fn robust<M>(p: &Problem, d: &Devices, m: &M, steps: u64, split: &Split) -> Vec<(u64, u64)>
where
    M: VertexModel + Sync,
    M::State: Send,
{
    (1..=5u64)
        .map(|seed| {
            let mut o = Options::new(Choice::Given(split.clone()));
            o.allow_violations = true;
            let mut net = NetOptions::new(0.3, 1000, 500);
            net.seed = seed;
            o.network = Some(net);
            let out = split_and_run(p, d, m, steps, &o).expect("split and run");
            assert!(out.bit_exact, "not bit-exact under loss (validity condition)");
            let n = out.network.expect("network stats");
            (n.finish_us, n.resent)
        })
        .collect()
}

/// gal's rule: two set-ups differ only when each has at least 5 seeds and their per-seed ranges do not overlap.
fn differ(a: &[u64], b: &[u64]) -> &'static str {
    let (lo_a, hi_a) = (a.iter().min().unwrap(), a.iter().max().unwrap());
    let (lo_b, hi_b) = (b.iter().min().unwrap(), b.iter().max().unwrap());
    if a.len() < 5 || b.len() < 5 {
        "no difference shown (fewer than 5 seeds)"
    } else if hi_a < lo_b {
        "differ: structure lower"
    } else if hi_b < lo_a {
        "differ: baseline lower"
    } else {
        "no difference shown"
    }
}

fn median(v: &[u64]) -> u64 {
    let mut s = v.to_vec();
    s.sort();
    s[s.len() / 2]
}

fn print(r: &Row, tag: &str) {
    println!(
        "    {tag:<9} {:<34} D {:>6} B/step, {:>7.3} ms/step, N {}, L {}, K {:>3.0}%, S {:>6}, fits: {}",
        r.name,
        r.bytes,
        r.step_ms,
        r.n,
        r.l,
        r.k * 100.0,
        r.s.map_or("-".to_string(), |s| s.to_string()),
        if r.fits { "yes".to_string() } else { format!("no ({})", r.why) }
    );
}

/// The fastest of `rows` that fits the boards by the cost model, or the fastest of all when none fits (the first on
/// a tie).
fn fastest(rows: Vec<Row>) -> Row {
    let any_fits = rows.iter().any(|r| r.fits);
    rows.into_iter()
        .filter(|r| r.fits || !any_fits)
        .reduce(|a, b| if b.step_ms < a.step_ms { b } else { a })
        .unwrap()
}

struct Case {
    name: &'static str,
    structural: Row,
    baseline: Row,
    /// R per seed: (finish µs, resends), for the structural split and the baseline
    r: (Vec<(u64, u64)>, Vec<(u64, u64)>),
}

fn baselines<M>(p: &Problem, d: &Devices, m: &M, steps: u64, configs: Configs) -> Vec<Row>
where
    M: VertexModel + Sync,
    M::State: Send,
{
    let g = greedy(p, d, GreedyOptions { max_neighbours: Some(MAX_LINKS), ..GreedyOptions::default() });
    let ml = multilevel(p, d, MultilevelOptions { max_neighbours: Some(MAX_LINKS), ..MultilevelOptions::default() });
    vec![measure("greedy", p, d, m, steps, g, configs), measure("multilevel", p, d, m, steps, ml, configs)]
}

fn case<M>(name: &'static str, p: &Problem, d: &Devices, m: &M, steps: u64, structural: Vec<(&str, Split)>, configs: Configs) -> Case
where
    M: VertexModel + Sync,
    M::State: Send,
{
    println!("  {name}:");
    let s: Vec<Row> = structural.into_iter().map(|(n, sp)| measure(n, p, d, m, steps, sp, configs)).collect();
    for r in &s {
        print(r, "structure");
    }
    let b = baselines(p, d, m, steps, configs);
    for r in &b {
        print(r, "baseline");
    }
    let (structural, baseline) = (fastest(s), fastest(b));
    let r = (robust(p, d, m, steps, &structural.split), robust(p, d, m, steps, &baseline.split));
    Case { name, structural, baseline, r }
}

fn peers(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("<idx {i}>")).collect()
}

/// A dense network's .dynm: ReLU between layers, deterministic weights (split_ladder's generator).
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
    let mut s = 7u64;
    for _ in 0..n_params {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let w = (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        b.extend_from_slice(&(w * 0.3).to_le_bytes());
    }
    b
}

fn network_case(name: &'static str, bytes: &[u8], n: usize) -> Case {
    // the input width, from the .dynm header (bytes 8..12)
    let n_in = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let x: Vec<f64> = (0..n_in).map(|i| ((i * 37 % 101) as f64 / 50.0) - 1.0).collect();
    let net = MlpNet::new(bytes, x).expect("model");
    let p = net.problem();
    let widths = dynm_widths(bytes);
    assert_eq!(widths.iter().sum::<usize>(), p.len(), "the graph has one vertex per input and per neuron");
    let d = boards(n, NET_WEIGHTS);
    let cfg = |s: &Split| Some(mlp_board_configs(&net, s, &peers(used(s)), 1, Floats::Exact));
    let layers = mlp_layers(&widths, n.min(widths.len() - 1));
    case(name, &p, &d, &net, net.steps(1), vec![("layer rows", mlp_rows(&widths, n, 0)), ("whole layers", layers)], &cfg)
}

/// The layer widths of a `.dynm` file, inputs first: the input width (bytes 8..12), then each layer's output width
/// from its 16-byte description (operation, inputs, outputs, activation) after the 24-byte header.
fn dynm_widths(bytes: &[u8]) -> Vec<usize> {
    let u = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let layers = u(12);
    let mut w = vec![u(8)];
    for l in 0..layers {
        w.push(u(24 + 16 * l + 8));
    }
    w
}

/// The number of devices a split uses (its largest device index + 1).
fn used(s: &Split) -> usize {
    s.device.iter().max().map_or(0, |&d| d + 1)
}

/// The quadruped's stand-in model, as in split_from_structure.
struct GaitOn<'a> {
    p: &'a Problem,
}

impl VertexModel for GaitOn<'_> {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        if v == Body::ROOT { 1.0 } else { 0.1 * v as f64 }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, _step: u64, s: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let mut pull = 0.0;
        for &u in &self.p.inputs[v] {
            pull += libm::sin(input(u) - *s);
        }
        let n = self.p.inputs[v].len().max(1) as f64;
        *s + 0.01 * (if v == Body::ROOT { 0.0 } else { 1.0 }) + 0.05 * pull / n
    }
}

fn main() {
    println!("Placeholder devices; counted measures; every split bit-exact (checked). Thresholds a = 3/4, b = 0.25, c = 1.0.");
    let mut cases = Vec::new();

    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
    let hp = heat.problem();
    let hd = boards(4, board_memory(FREE_PER_BOARD, Build::Fields, &hp));
    let hcfg = |s: &Split| Some(board_configs(&heat, s, 60, &peers(used(s)), 1, Floats::Exact));
    cases.push(case("heat 41x41, 4 boards", &hp, &hd, &heat, 60, vec![("rectangles 2x2", rectangles([41, 41], [2, 2])), ("strips 1x4", rectangles([41, 41], [1, 4]))], &hcfg));

    let wave = WaveGrid { nx: 41, ny: 41, nu2: 0.25, h: 0.025, gauss: [0.3, 0.6, 0.08, 1.0] };
    let wp = wave.problem();
    let wd = boards(4, board_memory(FREE_PER_BOARD, Build::Fields, &wp));
    let wcfg = |s: &Split| Some(wave_board_configs(&wave, s, 60, &peers(used(s)), 1, Floats::Exact));
    cases.push(case("waves 41x41, 4 boards", &wp, &wd, &wave, 60, vec![("rectangles 2x2", rectangles([41, 41], [2, 2])), ("strips 1x4", rectangles([41, 41], [1, 4]))], &wcfg));

    let body = Body::from_mjcf(include_str!("data/quadruped.xml")).expect("MJCF");
    let joint = Vertex { ops: 2000.0, memory: 2 << 10, out_bytes: 16, raw_owner: None };
    let root = Vertex { ops: 500.0, memory: 1 << 10, out_bytes: 72, raw_owner: None };
    let bp = body.problem(root, joint);
    let bd = boards(body.limbs.len() + 1, 64 << 10);
    let limbs: Vec<usize> = (0..body.limbs.len()).collect();
    let none = |_: &Split| None;
    cases.push(case("quadruped from MJCF, 5 boards", &bp, &bd, &GaitOn { p: &bp }, 200, vec![("per limb", body.per_limb(&limbs, body.limbs.len()))], &none));

    cases.push(network_case("erg's leg network 67-48-48-8, 4 boards", include_bytes!("../../../bench-c5/assets/erg_leg_f64.dynm"), 4));
    cases.push(network_case("network 48-48-48-16, 3 boards", &dynm(&[48, 48, 48, 16]), 3));

    // H1-H4 (the record), on the structure-aware split and the baseline chosen in each case
    println!();
    println!("chosen per case (the fastest of each kind):");
    for c in &cases {
        println!(
            "  {}: structure {} (fits {}, L {}, K {:.0}%, S {}) | baseline {} (fits {}, L {}, K {:.0}%, S {})",
            c.name,
            c.structural.name,
            c.structural.fits,
            c.structural.l,
            c.structural.k * 100.0,
            c.structural.s.map_or("-".into(), |s| s.to_string()),
            c.baseline.name,
            c.baseline.fits,
            c.baseline.l,
            c.baseline.k * 100.0,
            c.baseline.s.map_or("-".into(), |s| s.to_string())
        );
    }
    let n = cases.len();
    let need = |m: usize| if m < 4 { m } else { (3 * m).div_ceil(4) };
    let fit_s = cases.iter().filter(|c| c.structural.fits).count();
    let fit_b = cases.iter().filter(|c| c.baseline.fits).count();
    println!();
    println!("H1 fit: structure fits in {fit_s} of {n} cases, baseline in {fit_b}: {}", if fit_s >= fit_b { "held" } else { "refuted" });
    let h2 = cases.iter().filter(|c| c.structural.l <= c.baseline.l).count();
    println!("H2 delay: structure's L at most the baseline's in {h2} of {n} cases (needs {}): {}", need(n), if h2 >= need(n) { "held" } else { "refuted" });
    let h3 = cases.iter().filter(|c| c.baseline.k - c.structural.k >= 0.25).count();
    println!("H3 reach: structure's K smaller by at least 0.25 in {h3} of {n} cases (needs {}, this example's reading): {}", need(n), if h3 >= need(n) { "held" } else { "refuted" });
    let with_s: Vec<&Case> = cases.iter().filter(|c| c.structural.s.is_some() && c.baseline.s.is_some()).collect();
    let h4 = with_s.iter().filter(|c| c.structural.s.unwrap() as f64 <= 1.0 * c.baseline.s.unwrap() as f64).count();
    println!("H4 configuration: structure's S at most the baseline's in {h4} of {} cases with board configurations (needs {}, this example's reading): {}", with_s.len(), need(with_s.len()), if h4 >= need(with_s.len()) { "held" } else { "refuted" });
    println!("bytes (no hypothesis): structure sends fewer bytes per step in {} of {n} cases", cases.iter().filter(|c| c.structural.bytes < c.baseline.bytes).count());
    println!();
    println!("R (no hypothesis in the record): 30 % loss, 1 ms latency, 0.5 ms jitter, seeds 1-5; median [lowest, highest]; every run bit-exact");
    for c in &cases {
        let fin = |v: &[(u64, u64)]| v.iter().map(|x| x.0).collect::<Vec<_>>();
        let res = |v: &[(u64, u64)]| v.iter().map(|x| x.1).collect::<Vec<_>>();
        let show = |v: &[u64]| format!("{} [{}, {}]", median(v), v.iter().min().unwrap(), v.iter().max().unwrap());
        let (fs, fb) = (fin(&c.r.0), fin(&c.r.1));
        let (rs, rb) = (res(&c.r.0), res(&c.r.1));
        println!("  {}: finish us structure {} | baseline {}: {}", c.name, show(&fs), show(&fb), differ(&fs, &fb));
        println!("  {}: resends   structure {} | baseline {}: {}", c.name, show(&rs), show(&rb), differ(&rs, &rb));
    }
}
