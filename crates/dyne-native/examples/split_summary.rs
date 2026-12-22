//! #473's split set-up: the site devices run the explicit heat steps unchanged and send one summary per region to the
//! central device every k steps (its mean and its total heat, plain and exact). Hypotheses SU-H1 to SU-H4, written on
//! #473 before coding:
//! - SU-H1: for a given partitioning, the summaries the devices compute from their own cells equal those computed on
//!   one machine for the same regions, bit for bit (1x1, 2x1, 2x2, 4x4; k = 1, 4, 8);
//! - SU-H2: the room's exact total is bit-identical across the four partitionings at every summary step;
//! - SU-H3 (reported): the plain fixed-order total differs across partitionings at some step;
//! - SU-H4: with the slower exchange (per-face intervals, #511), the exact total's drift measured from the summaries
//!   stays below 1e-12 in the conservative mode; the naive mode's drift is reported against its error bound estimate.

use dyne_native::heat2d_k::{rects, room_total, summaries, HeatK, Interval, SlowMode};

fn main() {
    let n = [32, 16];
    let p = HeatK::room(n, 0.2, 16, 0.01);
    let parts = [[1, 1], [2, 1], [2, 2], [4, 4]];
    println!("split set-up summaries (#473): 32x16 heat cells, r = 0.2, wall r = 0.01 between columns 15 and 16, 40 steps");
    let (mut h1, mut h2, mut h3_max) = (true, true, 0.0f64);
    for k in [1usize, 4, 8] {
        let mut per_part_bytes = Vec::new();
        for step in (k..=40).step_by(k) {
            let single = p.run_single(step);
            let mut exacts = Vec::new();
            let mut plains = Vec::new();
            for part in parts {
                let rs = rects(n, part);
                let (split, _) = p.run_split(&rs, step);
                let dev = summaries(&split, n[0], &rs);
                let one = summaries(&single, n[0], &rs);
                h1 &= dev.iter().zip(&one).all(|(a, b)| {
                    a.plain_total.to_bits() == b.plain_total.to_bits() && a.mean.to_bits() == b.mean.to_bits() && a.exact == b.exact
                });
                let (plain, exact) = room_total(&dev);
                plains.push(plain);
                exacts.push(exact);
                if step == k {
                    let bytes: usize = dev.iter().map(|r| 8 + r.exact.wire_bytes()).sum();
                    per_part_bytes.push((part, rs.len(), bytes));
                }
            }
            h2 &= exacts.iter().all(|e| e.to_bits() == exacts[0].to_bits());
            for pl in &plains {
                h3_max = h3_max.max(((pl - plains[0]) / plains[0]).abs());
            }
        }
        for (part, regions, bytes) in per_part_bytes {
            println!(
                "k = {k}, {}x{} ({regions} regions): summary bytes {bytes} every {k} steps = {:.1} bytes per step",
                part[0],
                part[1],
                bytes as f64 / k as f64
            );
        }
    }
    println!("SU-H1 devices' summaries equal one machine's for the same regions, bit for bit: {}", if h1 { "held" } else { "refuted" });
    println!("SU-H2 the exact room total is bit-identical across 1x1, 2x1, 2x2 and 4x4 at every summary step: {}", if h2 { "held" } else { "refuted" });
    println!(
        "SU-H3 the plain fixed-order total differs across partitionings: {} (largest relative difference {:.3e})",
        if h3_max > 0.0 { "yes" } else { "no" },
        h3_max
    );
    // SU-H4: drift of the exact total from the summaries under the slower exchange, 1000 steps, summaries every 100
    let rs = rects(n, [2, 1]);
    let t0 = room_total(&summaries(&p.u0, n[0], &rs)).1;
    let traj: Vec<Vec<f64>> = (0..1000).map(|s| p.run_single(s)).collect();
    let mut h4 = true;
    for mode in [SlowMode::Conservative, SlowMode::Naive] {
        let mut worst = 0.0f64;
        for step in (100..=1000).step_by(100) {
            let (f, _) = p.run_slow_split(&rs, 0.01, Interval::PerFace(4), mode, step).expect("per-face interval");
            let t = room_total(&summaries(&f, n[0], &rs)).1;
            worst = worst.max(((t - t0) / t0).abs());
        }
        match mode {
            SlowMode::Conservative => {
                h4 &= worst < 1e-12;
                println!("slower exchange, per face (k = 4 on the wall), conservative: largest drift of the exact total from the summaries {worst:.3e} (below 1e-12: {})", if worst < 1e-12 { "yes" } else { "no" });
            }
            SlowMode::Naive => {
                let mut bound = 0.0;
                for s in 0..1000 {
                    let (u, old) = (&traj[s], &traj[s - s % 4]);
                    let mut w: f64 = 0.0;
                    for y in 0..n[1] {
                        for b in [16usize, 15] {
                            w = w.max(0.01 * (u[b + n[0] * y] - old[b + n[0] * y]).abs());
                        }
                    }
                    bound += w;
                }
                println!("slower exchange, per face (k = 4 on the wall), naive: largest drift of the exact total from the summaries {worst:.3e}, against the run's error bound estimate {bound:.3e} (reported)");
            }
        }
    }
    println!("SU-H4 the conservative mode's drift measured from the summaries stays below 1e-12: {}", if h4 { "held" } else { "refuted" });
}
