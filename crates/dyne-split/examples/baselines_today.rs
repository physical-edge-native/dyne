//! Dyne's splits against the set-ups used today (issue #475; the maintainer's priority 4 in #332): a network and a
//! field, each in four set-ups, three boards and one central device:
//! - **all to a cloud GPU**: the readings are taken on the boards and sent to a cloud GPU outside the owner's domain,
//!   which does every other computation;
//! - **all on the robot's GPU**: the same, with the GPU inside the robot (the owner's domain);
//! - **Dyne, boards only**: the structure-aware split over the boards (rows of every layer; strips of the field);
//! - **Dyne, shared with the robot's GPU**: the structure-aware split, with what is not next to the readings on the
//!   robot's GPU (the first layer, or the points near the thermometers, stay on the boards).
//!
//! The measures follow the design record `docs/design/2026-12-18-structure-aware-split-measures.md` (gal's
//! definitions): bytes per step (D), the time of one step by the cost model (the delay), the energy, the share of the
//! operations done on a GPU, whether readings leave their owner's domain (reported, not refused: sending the readings
//! out is today's practice), and accuracy as bit-exactness against the unsplit run.
//!
//! **Every device figure is a placeholder** (cited specifications only where named): the boards as in split_ladder;
//! the cloud GPU with the RTX 4090's published f64 figures behind an internet link of 30 ms each way; the robot's GPU
//! as an embedded module of about 2e10 f64 operations per second at 15 W (a placeholder, no product named). Energy per
//! bit is the placeholder of #247's design. Nothing here ran on a GPU: a GPU's own order of reductions is not
//! modelled, so "bit-exact" is the simulation's. No set-up is claimed better; the rows show the trade-offs.
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use dyne_split::board::HeatGrid;
use dyne_split::build::{mlp, mlp_offsets, mlp_rows};
use dyne_split::central::CentralEdge;
use dyne_split::exec::VertexModel;
use dyne_split::mlp_model::MlpVertices;
use dyne_split::pipeline::{split_and_run, Choice, Options, Outcome};
use dyne_split::{Device, Devices, Link, Problem, Split, Violation};
use mlp_core::{new_mlp, LOAD_OK};

const OWNER: u32 = 1;
const BOARDS: usize = 3;

/// Three boards in the owner's domain and a central device (index 3): a cloud GPU outside it, or the robot's GPU in it.
fn devices(cloud: bool, board_memory: u64) -> Devices {
    let board = Device {
        ops_per_s: 1e7,
        memory: board_memory,
        joules_per_op: 1e-8,
        power_w: None,
        domain: OWNER,
        central: false,
    };
    let (ops, watts, domain) = if cloud {
        (1.3e12, 450.0, 2)
    } else {
        (2e10, 15.0, OWNER)
    };
    let gpu = Device {
        ops_per_s: ops,
        memory: 4 << 30,
        joules_per_op: watts / ops,
        power_w: None,
        domain,
        central: true,
    };
    let mut d = Devices {
        devices: vec![board, board, board, gpu],
        links: Vec::new(),
    };
    for a in 0..=BOARDS {
        for b in a + 1..=BOARDS {
            let latency_s = if b == BOARDS && cloud { 0.031 } else { 1e-3 };
            d.links.push(Link {
                a,
                b,
                bytes_per_s: 1e6,
                latency_s,
                loss: 0.0,
                joules_per_bit: 1e-7,
            });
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

/// The share of the problem's operations placed on the GPU (device `BOARDS`).
fn gpu_share(p: &Problem, s: &Split) -> f64 {
    let all: f64 = p.vertices.iter().map(|v| v.ops).sum();
    let gpu: f64 = p
        .vertices
        .iter()
        .zip(&s.device)
        .filter(|(_, &d)| d == BOARDS)
        .map(|(v, _)| v.ops)
        .sum();
    gpu / all + 0.0 // + 0.0: an empty float sum is -0.0
}

#[allow(clippy::too_many_arguments)]
fn table<M>(
    title: &str,
    p: &Problem,
    m: &M,
    steps: u64,
    per: u64,
    unit: &str,
    c: &CentralEdge,
    mem: u64,
    ok: &dyn Fn(&Outcome) -> bool,
) where
    M: VertexModel + Sync,
    M::State: Send,
{
    println!("{title}");
    // today's practice: the readings are taken where they are (on the boards) and sent to the GPU, which does the rest
    let all_gpu = Split {
        device: (0..p.len())
            .map(|v| {
                if p.vertices[v].raw_owner.is_some() {
                    c.all_edge.device[v]
                } else {
                    BOARDS
                }
            })
            .collect(),
    };
    let rows: [(&str, bool, Split); 4] = [
        ("all to a cloud GPU", true, all_gpu.clone()),
        ("all on the robot's GPU", false, all_gpu),
        (
            "Dyne, boards only (structure-aware)",
            false,
            c.all_edge.clone(),
        ),
        ("Dyne, shared with the robot's GPU", false, c.shared.clone()),
    ];
    for (name, cloud, s) in rows {
        let d = devices(cloud, mem);
        let out = run(p, &d, m, steps, &s);
        let raw = out
            .violations
            .iter()
            .filter(|v| {
                matches!(
                    v,
                    Violation::RawSent { .. } | Violation::RawPlacement { .. }
                )
            })
            .count();
        let memv = out
            .violations
            .iter()
            .filter(|v| matches!(v, Violation::Memory { .. }))
            .count();
        println!(
            "  {name}: {} B, {:.3} ms, {:.3e} J per {unit}; {:.0}% of the operations on a GPU; readings leaving the owner's domain: {}; {}; bit-exact: {}",
            out.report.bytes * per,
            out.report.step_s * 1e3 * per as f64,
            out.report.joules * per as f64,
            gpu_share(p, &s) * 100.0,
            if raw == 0 { "none".to_string() } else { format!("{raw}") },
            if memv == 0 { "within memory".to_string() } else { format!("{memv} devices over their memory") },
            if out.bit_exact && ok(&out) { "yes" } else { "no" }
        );
    }
}

fn network() {
    // erg's per-leg policy shape (split_leg_policy): 67-48-48-8, deterministic test weights built here
    let widths = [67usize, 48, 48, 8];
    let n_params: usize = (1..widths.len())
        .map(|l| widths[l - 1] * widths[l] + widths[l])
        .sum();
    let mut b = Vec::new();
    b.extend_from_slice(b"DYNM");
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    for v in [
        widths[0] as u32,
        (widths.len() - 1) as u32,
        n_params as u32,
        0,
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for l in 1..widths.len() {
        let act = if l + 1 < widths.len() { 2u32 } else { 0 };
        for v in [1u32, widths[l - 1] as u32, widths[l] as u32, act] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut s = 11u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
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
    // the inputs are the robot's own sensor readings
    for v in 0..widths[0] {
        p.vertices[v].raw_owner = Some(OWNER);
    }
    let off = mlp_offsets(&widths);
    let c = CentralEdge::new(&p, BOARDS, mlp_rows(&widths, BOARDS, 0), |v| v < off[2]);
    let same = |o: &Outcome| {
        net.output(&o.split_run.values)
            .iter()
            .map(|y| y.to_bits())
            .eq(reference.iter().map(|y| y.to_bits()))
    };
    table(
        "network: erg's per-leg policy shape 67-48-48-8, inputs = the robot's sensor readings; boards hold 16 KiB of weights:",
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
    let heat = HeatGrid {
        nx: 41,
        ny: 41,
        r: 0.2,
        hot: [15, 26, 12, 20],
        t_hot: 100.0,
        t_cold: 20.0,
    };
    let mut p = heat.problem();
    let sensors = [(5usize, 5usize), (35, 5), (20, 20), (5, 35), (35, 35)];
    for &(i, j) in &sensors {
        p.vertices[j * 41 + i].raw_owner = Some(OWNER);
    }
    let edge = Split {
        device: (0..p.len()).map(|v| (v / 41) * BOARDS / 41).collect(),
    };
    let near = |v: usize| {
        sensors
            .iter()
            .any(|&(i, j)| (v % 41).abs_diff(i) <= 3 && (v / 41).abs_diff(j) <= 3)
    };
    let c = CentralEdge::new(&p, BOARDS, edge, near);
    table(
        "field: heat on a 41x41 grid, five points are the owner's thermometers; 60 steps:",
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
    println!("Every device figure is a placeholder; the GPU rows are estimates from the cost model (no GPU ran).");
    println!();
    network();
    println!();
    field();
}
