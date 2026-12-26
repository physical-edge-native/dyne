//! G2 (#528): stokes's A2 heat model (`[10, 39, 39, 1]` on each point's 3×3 neighbourhood and its source, the same
//! weights everywhere) split into regions that exchange only with their neighbours. Hypotheses from the design record
//! `docs/design/2026-12-25-g2-local-learned-models.md`, written before measuring:
//! - L-H1: for 1×1, 2×1, 2×2 and 4×4 regions on that many threads, the split field after 1 and 20 steps equals the
//!   one-machine field bit for bit, with the direct and the relayed schedule;
//! - L-H2: the relayed schedule never needs more than 4 neighbours, and gives the same bits as the direct one;
//! - L-H3 (reported): values, messages and neighbours per step for each schedule;
//! - L-H4 (reported): memory per device against the ESP32 device build.
//!
//! The weights are from a fixed seed until stokes's trained A2 model arrives (relayed by the coordinator). Which
//! model fits the heat equation better is stokes's comparison, not a condition here.
//!
//! Written by an AI assistant (Claude Code), 2026-12-25.

use dyne_native::a2::{run_single, run_split, Edge, Schedule, A2};
use dyne_native::split_train::{regions, HeatData};

/// Points one region of the device build may hold (`split-actor`, `dyne_split::board::MAX_OWN`).
const MAX_OWN: usize = 2048;
/// Parameters mlp-core's device build loads (`--features small`).
const DEVICE_PARAMS: usize = 2048;

fn main() {
    let n = [34usize, 34];
    let m = A2::seeded(2026, 0.05);
    let u0 = HeatData::generate(n, 0.2, 0).snapshots[0].clone();
    let src: Vec<f64> = (0..n[0] * n[1]).map(|c| if (c % n[0]) * 3 / n[0] == 1 && (c / n[0]) * 2 / n[1] == 1 { 0.1 } else { 0.0 }).collect();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    println!(
        "G2 (#528): stokes's A2 heat model {:?} ({} parameters, fixed-seed weights), 34x34 points with a Dirichlet border",
        dyne_native::a2::LAYERS,
        m.parameters()
    );
    let (mut h1, mut h2) = (true, true);
    for parts in [[1usize, 1], [2, 1], [2, 2], [4, 4]] {
        let rs = regions(n, parts);
        for steps in [1usize, 20] {
            let one = run_single(&m, n, &u0, &src, Edge::Fixed, steps);
            let (d, sd) = run_split(&m, n, &u0, &src, &rs, Edge::Fixed, steps, Schedule::Direct);
            let (r, sr) = run_split(&m, n, &u0, &src, &rs, Edge::Fixed, steps, Schedule::Relayed);
            let (ed, er) = (bits(&d) == bits(&one), bits(&r) == bits(&one));
            h1 &= ed && er;
            h2 &= sr.most_neighbours <= 4 && bits(&r) == bits(&d);
            if steps == 20 {
                println!(
                    "  {}x{} regions: direct {} values, {} messages, at most {} neighbours; relayed {} values, {} messages, at most {} neighbours; equal to one machine after 1 and 20 steps: direct {}, relayed {}",
                    parts[0],
                    parts[1],
                    sd.values,
                    sd.messages,
                    sd.most_neighbours,
                    sr.values,
                    sr.messages,
                    sr.most_neighbours,
                    if ed { "yes" } else { "NO" },
                    if er { "yes" } else { "NO" }
                );
            }
        }
        // L-H4: memory per device
        let (_, st) = run_split(&m, n, &u0, &src, &rs, Edge::Fixed, 1, Schedule::Relayed);
        let bytes = m.parameters() * 8 + st.most_held * 8 * 2;
        println!(
            "    memory per device: {} weights ({} B) and at most {} points held (field and source, {} B): {} B; within the device build's {} parameters and {} points: {}",
            m.parameters(),
            m.parameters() * 8,
            st.most_held,
            st.most_held * 16,
            bytes,
            DEVICE_PARAMS,
            MAX_OWN,
            if m.parameters() <= DEVICE_PARAMS && st.most_held <= MAX_OWN { "yes" } else { "no" }
        );
    }
    let field = run_single(&m, n, &u0, &src, Edge::Fixed, 20);
    let total: f64 = field.iter().sum();
    println!("one-machine field after 20 steps: sum {total:.6e} (reported; the weights are not trained)");
    println!("L-H1 split equals one machine bit for bit, both schedules, 1 and 20 steps: {}", if h1 { "held" } else { "refuted" });
    println!("L-H2 the relayed schedule needs at most 4 neighbours and equals the direct one: {}", if h2 { "held" } else { "refuted" });
    if !(h1 && h2) {
        std::process::exit(1);
    }
}
