//! Sharing with a central machine in the split decision (issue #473): all on the central machine, all on the edge
//! devices, or shared, for a network and a field, next to a home PC and next to a cloud GPU. The sensor readings
//! belong to the household (an owner domain): they may go to a home PC in that domain, never to the cloud. Each
//! candidate runs through `split_and_run` on the PC and is checked bit for bit; then the cost model chooses among the
//! three under the constraints (`Choice::Best`). Runs on a PC only.
//!
//!     cargo run --release -p dyne-split --example split_central_edge
//!
//! **Every figure is a placeholder** (the boards as in split_ladder; the home PC with the GTX 1060's published
//! figures; the cloud GPU with the RTX 4090's, behind an internet link of 30 ms each way). They are estimates from the
//! cost model, not measurements; the GPU rows say "estimate". The choice is among these three candidates only, not a
//! search over all placements, and no option is claimed better: the rows show the trade-off and the constraint that
//! decides. Background: the central-load design record `docs/design/2026-12-02-central-load.md` (#246).
//!
//! Written by an AI assistant (Claude Code), 2026-12-18.

use dyne_split::board::HeatGrid;
use dyne_split::build::{mlp, mlp_offsets, mlp_rows};
use dyne_split::central::CentralEdge;
use dyne_split::exec::VertexModel;
use dyne_split::mlp_model::MlpVertices;
use dyne_split::pipeline::{split_and_run, Choice, Options, Outcome};
use dyne_split::{Device, Devices, Link, Problem, Split, Violation};
use mlp_core::{new_mlp, LOAD_OK};

const HOUSEHOLD: u32 = 1;
const BOARDS: usize = 3;

/// Three boards in the household and a central device (index 3): a home PC in the household's domain, or a cloud GPU
/// outside it.
fn devices(cloud: bool, board_memory: u64) -> Devices {
    let board = Device { ops_per_s: 1e7, memory: board_memory, joules_per_op: 1e-8, power_w: None, domain: HOUSEHOLD, central: false };
    // home: GTX 1060 6 GB figures (f64 about 0.14 TFLOPS, 120 W); cloud: RTX 4090 figures (about 1.3 TFLOPS, 450 W)
    let (ops, watts, domain) = if cloud { (1.3e12, 450.0, 2) } else { (1.4e11, 120.0, HOUSEHOLD) };
    let pc = Device { ops_per_s: ops, memory: 6 << 30, joules_per_op: watts / ops, power_w: None, domain, central: true };
    let mut d = Devices { devices: vec![board, board, board, pc], links: Vec::new() };
    for a in 0..=BOARDS {
        for b in a + 1..=BOARDS {
            // the boards' Wi-Fi; to the cloud add an internet link of 30 ms each way
            let latency_s = if b == BOARDS && cloud { 0.031 } else { 1e-3 };
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

fn run<M>(p: &Problem, d: &Devices, m: &M, steps: u64, s: &Split) -> Outcome
where
    M: VertexModel + Sync,
    M::State: Send,
{
    let mut o = Options::new(Choice::Given(s.clone()));
    o.allow_violations = true;
    split_and_run(p, d, m, steps, &o).expect("split and run")
}

fn row(name: &str, out: &Outcome, per: u64, unit: &str, extra_ok: bool) {
    // the constraints broken, counted by kind
    let raw = out.violations.iter().filter(|v| matches!(v, Violation::RawSent { .. } | Violation::RawPlacement { .. })).count();
    let mem = out.violations.iter().filter(|v| matches!(v, Violation::Memory { .. })).count();
    let other = out.violations.len() - raw - mem;
    let mut broken = Vec::new();
    if raw > 0 {
        broken.push(format!("{raw} readings would leave the household's domain"));
    }
    if mem > 0 {
        broken.push(format!("{mem} devices over their memory"));
    }
    if other > 0 {
        broken.push(format!("{other} other constraints"));
    }
    println!(
        "    {name}: {} B, {:.3} ms, {:.3e} J per {unit}; {}; bit-exact: {}",
        out.report.bytes * per,
        out.report.step_s * 1e3 * per as f64,
        out.report.joules * per as f64,
        if broken.is_empty() { "allowed".to_string() } else { format!("refused: {}", broken.join("; ")) },
        if out.bit_exact && extra_ok { "yes" } else { "no" }
    );
}

/// Runs the three candidates on both central devices and prints the cost model's choice.
#[allow(clippy::too_many_arguments)]
fn compare<M>(title: &str, p: &Problem, model: &M, steps: u64, per: u64, unit: &str, c: &CentralEdge, mem: u64, ok: &dyn Fn(&Outcome) -> bool)
where
    M: VertexModel + Sync,
    M::State: Send,
{
    println!("{title}");
    for cloud in [false, true] {
        let d = devices(cloud, mem);
        println!("  next to {} (estimate):", if cloud { "a cloud GPU outside the household" } else { "a home PC in the household" });
        for (name, s) in CentralEdge::NAMES.iter().zip(c.candidates()) {
            let out = run(p, &d, model, steps, &s);
            row(name, &out, per, unit, ok(&out));
        }
        let best = split_and_run(p, &d, model, steps, &Options::new(Choice::Best(c.candidates()))).expect("a candidate is allowed");
        let k = c.candidates().iter().position(|s| *s == best.split).unwrap();
        println!("    chosen by the cost model among the allowed: {}", CentralEdge::NAMES[k]);
    }
}

fn network() {
    let widths = [48usize, 48, 48, 16];
    let n_params: usize = (1..widths.len()).map(|l| widths[l - 1] * widths[l] + widths[l]).sum();
    // the same network and weights as split_ladder's main network (a deterministic test file built here)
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
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    for _ in 0..n_params {
        b.extend_from_slice(&(next() * 0.3).to_le_bytes());
    }
    let load = || {
        let mut m = Box::new(new_mlp());
        m.load_buf_mut()[..b.len()].copy_from_slice(&b);
        assert_eq!(m.model_load(b.len()), LOAD_OK);
        m
    };
    let m = load();
    let x: Vec<f64> = (0..widths[0]).map(|_| next()).collect();
    let mut reference = vec![0.0; m.n_out()];
    assert_eq!(load().eval_point(&x, &mut reference), m.n_out() as i32);
    let net = MlpVertices::new(&m, x);
    let mut p = mlp(&widths);
    // the inputs are the household's sensor readings
    for v in 0..widths[0] {
        p.vertices[v].raw_owner = Some(HOUSEHOLD);
    }
    let off = mlp_offsets(&widths);
    // shared: the first layer on the boards (rows), so only its outputs leave the boards
    let c = CentralEdge::new(&p, BOARDS, mlp_rows(&widths, BOARDS, 0), |v| v < off[2]);
    let same = |o: &Outcome| net.output(&o.split_run.values).iter().map(|y| y.to_bits()).eq(reference.iter().map(|y| y.to_bits()));
    compare(
        "network 48-48-48-16, inputs = the household's sensor readings; boards hold 16 KiB of weights (split_ladder):",
        &p,
        &net,
        net.steps(),
        net.steps(),
        "inference",
        &c,
        2048 * 8,
        &same,
    );
}

fn field() {
    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
    let mut p = heat.problem();
    // five thermometers of the household, at grid points
    let sensors = [(5usize, 5usize), (35, 5), (20, 20), (5, 35), (35, 35)];
    for &(i, j) in &sensors {
        p.vertices[j * 41 + i].raw_owner = Some(HOUSEHOLD);
    }
    // the edge split: three strips of rows; shared: each board keeps the points within 3 of a thermometer
    let edge = Split { device: (0..p.len()).map(|v| (v / 41) * BOARDS / 41).collect() };
    let near = |v: usize| sensors.iter().any(|&(i, j)| (v % 41).abs_diff(i) <= 3 && (v / 41).abs_diff(j) <= 3);
    let c = CentralEdge::new(&p, BOARDS, edge, near);
    compare(
        "heat on a 41x41 grid, five points are the household's thermometers; 60 steps:",
        &p,
        &heat,
        60,
        1,
        "step",
        &c,
        130 << 10,
        &|_| true,
    );
}

fn main() {
    println!("Every figure is a placeholder; the central rows are estimates from the cost model (no GPU ran).");
    println!();
    network();
    println!();
    field();
}
