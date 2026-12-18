//! Splits read from a model's own structure (issue #472): the user brings a model file, its structure is read, and
//! it becomes split candidates. Each candidate is run through `split_and_run` on the PC and checked bit for bit; the
//! general partitioners (greedy, multilevel) are the baseline on the same devices. Runs on a PC only.
//!
//!     cargo run --release -p dyne-split --example split_from_structure
//!
//! 1. **A body from MJCF** (`examples/data/quadruped.xml`, a small quadruped written for this example): the joint
//!    tree under `<worldbody>` becomes the problem graph (the trunk and one vertex per joint, each joint exchanging
//!    with its parent and children), and its limbs give the per-limb split.
//! 2. **A network from its `.dynm` file** (`bench-c5/assets/erg_leg_f64.dynm`, erg's leg-policy shape 67-48-48-8
//!    with deterministic test weights): the layer widths are read from the file, and the computation graph gives
//!    two splits, the rows of every layer in blocks and whole layers in a pipeline.
//!
//! Each row also gives the counted measures of the design record `docs/design/2026-12-18-structure-aware-split-measures.md`:
//! neighbours per device (N), the delay of one step in message hops (L) and the share of outputs the worst device's
//! stopping reaches (K).
//!
//! **Everything about the devices is a placeholder**, and so are the body's vertex costs; the body's model is a
//! stand-in (coupled phase oscillators along the joint tree), not a controller. The rows compare traffic, time and
//! energy by the cost model, and report the limits a split breaks; they do not say that one split is better.
//!
//! Written by an AI assistant (Claude Code), 2026-12-18.

use dyne_split::board::{most_neighbours, MAX_LINKS};
use dyne_split::build::{mlp, mlp_rows};
use dyne_split::exec::VertexModel;
use dyne_split::measures::{delay_hops, reach};
use dyne_split::mlp_model::MlpVertices;
use dyne_split::partition::{GreedyOptions, MultilevelOptions};
use dyne_split::pipeline::{split_and_run, Choice, Options, Outcome};
use dyne_split::structure::{mlp_layers, Body};
use dyne_split::{Device, Devices, Link, Problem, Split, Vertex};
use mlp_core::{new_mlp, LOAD_OK};

const BODY_FILE: &str = include_str!("data/quadruped.xml");
const NET_FILE: &[u8] = include_bytes!("../../../bench-c5/assets/erg_leg_f64.dynm");

/// `n` microcontroller boards, all linked by Wi-Fi (placeholder figures, as in split_ladder).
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

fn run<M: dyne_split::exec::VertexModel + Sync>(p: &Problem, d: &Devices, m: &M, steps: u64, c: Choice) -> Outcome
where
    M::State: Send,
{
    let mut o = Options::new(c);
    o.allow_violations = true;
    split_and_run(p, d, m, steps, &o).expect("split and run")
}

fn row(label: &str, out: &Outcome, p: &Problem, steps: u64, extra: bool) {
    let mut broken: Vec<String> = out.violations.iter().map(|v| format!("{v:?}")).collect();
    let nb = most_neighbours(p, &out.split);
    if nb > MAX_LINKS {
        broken.push(format!("{nb} neighbours (limit {MAX_LINKS})"));
    }
    println!(
        "  {label}: {} B, {:.3} ms, {:.3e} J per {}; {} neighbours at most; delay {} hops; one device stopping reaches {:.0}% of the outputs; {}; bit-exact: {}",
        out.report.bytes * steps,
        out.report.step_s * 1e3 * steps as f64,
        out.report.joules * steps as f64,
        if steps == 1 { "step" } else { "inference" },
        nb,
        delay_hops(p, &out.split),
        reach(p, &out.split).1 * 100.0,
        if broken.is_empty() { "within the limits".to_string() } else { format!("breaks: {}", broken.join("; ")) },
        if out.bit_exact && extra { "yes" } else { "no" }
    );
}

/// The stand-in model of the body: each joint is a phase oscillator that advances at a fixed rate and is pulled
/// towards the joints it exchanges with (its parent and children); the trunk follows the first joints of its limbs.
/// The pull is summed in the graph's order of inputs, which the split does not change; `libm`'s sine keeps the bits
/// independent of the platform.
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

fn body() {
    let b = Body::from_mjcf(BODY_FILE).expect("the MJCF file");
    println!(
        "body from MJCF: root {:?}, limbs {:?}, {} joints (first: {:?})",
        b.root,
        b.limbs,
        b.joints.len(),
        &b.joints[..3]
    );
    // placeholder costs: each joint runs a small controller; the trunk holds the body's state
    let joint = Vertex { ops: 2000.0, memory: 2 << 10, out_bytes: 16, raw_owner: None };
    let root = Vertex { ops: 500.0, memory: 1 << 10, out_bytes: 72, raw_owner: None };
    let p = b.problem(root, joint);
    let model = GaitOn { p: &p };
    let steps = 200;
    let n = b.limbs.len() + 1;
    let d = boards(n, 64 << 10);
    let limbs: Vec<usize> = (0..b.limbs.len()).collect();
    println!("{n} boards (one per limb, one for the trunk), {steps} control steps; per step:");
    let per_limb = run(&p, &d, &model, steps, Choice::Given(b.per_limb(&limbs, b.limbs.len())));
    row("structure-aware (per limb)", &per_limb, &p, 1, true);
    let one = run(&p, &d, &model, steps, Choice::Given(Split { device: vec![b.limbs.len(); p.len()] }));
    row("all on the trunk's board", &one, &p, 1, true);
    let lim = Some(MAX_LINKS);
    let g = run(&p, &d, &model, steps, Choice::Greedy(GreedyOptions { max_neighbours: lim, ..GreedyOptions::default() }));
    row("baseline: greedy", &g, &p, 1, true);
    let m = run(&p, &d, &model, steps, Choice::Multilevel(MultilevelOptions { max_neighbours: lim, ..MultilevelOptions::default() }));
    row("baseline: multilevel", &m, &p, 1, true);
}

fn network() {
    let load = || {
        let mut m = Box::new(new_mlp());
        m.load_buf_mut()[..NET_FILE.len()].copy_from_slice(NET_FILE);
        assert_eq!(m.model_load(NET_FILE.len()), LOAD_OK);
        m
    };
    let m = load();
    let widths = MlpVertices::widths_of(&m);
    let x: Vec<f64> = (0..m.n_in()).map(|i| ((i * 37 % 101) as f64 / 50.0) - 1.0).collect();
    let mut reference = vec![0.0; m.n_out()];
    assert_eq!(load().eval_point(&x, &mut reference), m.n_out() as i32);
    let net = MlpVertices::new(&m, x);
    let p = mlp(&widths);
    let steps = net.steps();
    let n = 3;
    // the board's limit for weights as in split_ladder: mlp-core's device build, 2048 parameters of f64
    let d = boards(n, 2048 * 8);
    println!("network from .dynm: widths {widths:?} read from the file, {} parameters; {n} boards of 16 KiB for weights; per inference:", m.n_params());
    let same = |o: &Outcome| net.output(&o.split_run.values).iter().map(|y| y.to_bits()).eq(reference.iter().map(|y| y.to_bits()));
    let rows = run(&p, &d, &net, steps, Choice::Given(mlp_rows(&widths, n, 0)));
    row("structure-aware (rows of every layer)", &rows, &p, steps, same(&rows));
    let layers = run(&p, &d, &net, steps, Choice::Given(mlp_layers(&widths, n)));
    row("structure-aware (whole layers, a pipeline)", &layers, &p, steps, same(&layers));
    let lim = Some(MAX_LINKS);
    let g = run(&p, &d, &net, steps, Choice::Greedy(GreedyOptions { max_neighbours: lim, ..GreedyOptions::default() }));
    row("baseline: greedy", &g, &p, steps, same(&g));
    let ml = run(&p, &d, &net, steps, Choice::Multilevel(MultilevelOptions { max_neighbours: lim, ..MultilevelOptions::default() }));
    row("baseline: multilevel", &ml, &p, steps, same(&ml));
}

fn main() {
    println!("Every device figure and the body's vertex costs are placeholders; the body's model is a stand-in.");
    println!();
    body();
    println!();
    network();
}
