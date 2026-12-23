//! #474 step 2: 2D heat with classical and learned regions mixed. The learned solver is G7's stencil
//! (5 -> 8 tanh -> 1), trained on one machine as in `g7_split_train` (300 updates, rate 0.5). Hypotheses written on
//! #474 before coding:
//! - MX-H1: for every assignment tried, the mixed run stays within the sum of its measured one-step defects of the
//!   classical run, at every step (r = 0.2 <= 1/4);
//! - MX-H2: the mixed run split into regions equals the one-machine mixed run bit for bit (2x2 and 4x4);
//! - MX-H3 (reported): with each region's defect measured while it alone is learned, every assignment the per-region
//!   test allows at a target eps (the median of n * delta_r) has a measured bound of at most eps.
//!
//! Written by an AI assistant (Claude Code), 2026-12-24.

use dyne_native::mixed2d::{run, run_split};
use dyne_native::split_train::{regions, train_split, HeatData, Stencil};

fn main() {
    let r = 0.2;
    let steps = 20;
    let data = HeatData::generate([34, 34], r, steps);
    let n = data.n;
    let (model, _) = train_split(&Stencil::new(8, 2026), &data, &regions(n, [2, 4]), 1, 300, 0.5);
    let u0 = &data.snapshots[0];
    println!("mixed classical and learned regions in 2D (#474 step 2): 34x34 cells, r = {r}, {steps} steps, G7's trained stencil");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (mut h1, mut h2) = (true, true);
    for parts in [[2usize, 2], [4, 4]] {
        let rs = regions(n, parts);
        let m = rs.len();
        let mut tries: Vec<(String, Vec<bool>)> = vec![("none".into(), vec![false; m]), ("all".into(), vec![true; m])];
        for k in 0..m {
            let mut v = vec![false; m];
            v[k] = true;
            tries.push((format!("region {k}"), v));
        }
        let checker: Vec<bool> = (0..m).map(|k| (k % parts[0] + k / parts[0]) % 2 == 0).collect();
        tries.push(("checkerboard".into(), checker));
        let mut alone = vec![0.0f64; m];
        let mut worst_ratio = 0.0f64;
        for (name, learned) in &tries {
            // MX-H1 at every step: run n steps for each n
            let mut ok = true;
            let mut last = (0.0, 0.0);
            for s in 1..=steps {
                let mixed = run(n, r, u0, &rs, learned, &model, s);
                let err = mixed.field.iter().zip(&data.snapshots[s]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                let bound: f64 = mixed.defects.iter().sum();
                ok &= err <= bound;
                if bound > 0.0 {
                    worst_ratio = worst_ratio.max(err / bound);
                }
                last = (err, bound);
            }
            h1 &= ok;
            let full = run(n, r, u0, &rs, learned, &model, steps);
            let (split, values) = run_split(n, r, u0, &rs, learned, &model, steps);
            let same = bits(&split) == bits(&full.field);
            h2 &= same;
            if let Some(k) = name.strip_prefix("region ") {
                let k: usize = k.parse().unwrap();
                alone[k] = full.region_defects[k];
            }
            if !name.starts_with("region ") || m <= 4 {
                println!(
                    "  {}x{} {name}: error {:.3e}, bound {:.3e}, bound holds at every step: {}; split equals one machine: {} ({values} values per step)",
                    parts[0],
                    parts[1],
                    last.0,
                    last.1,
                    if ok { "yes" } else { "NO" },
                    if same { "yes" } else { "NO" }
                );
            }
        }
        println!("  {}x{}: largest error / bound over all steps and assignments {:.3}", parts[0], parts[1], worst_ratio);
        // MX-H3: the per-region test at eps = median of n * delta_r
        let mut planned: Vec<f64> = alone.iter().map(|d| steps as f64 * d).collect();
        planned.sort_by(f64::total_cmp);
        let eps = planned[m / 2];
        let allowed: Vec<bool> = alone.iter().map(|d| steps as f64 * d <= eps).collect();
        let chosen = run(n, r, u0, &rs, &allowed, &model, steps);
        let measured: f64 = chosen.defects.iter().sum();
        let largest = allowed.iter().zip(&chosen.region_defects).filter(|(a, _)| **a).map(|(_, d)| *d).fold(0.0, f64::max);
        let alone_largest = allowed.iter().zip(&alone).filter(|(a, _)| **a).map(|(_, d)| *d).fold(0.0, f64::max);
        println!(
            "  {}x{} MX-H3: eps {:.3e}; {} of {m} regions allowed learned; measured bound {:.3e} (largest region defect {:.3e} together, {:.3e} alone): {}",
            parts[0],
            parts[1],
            eps,
            allowed.iter().filter(|a| **a).count(),
            measured,
            largest,
            alone_largest,
            if measured <= eps { "held" } else { "refuted" }
        );
    }
    println!("MX-H1 the mixed run stays within the sum of its defects at every step: {}", if h1 { "held" } else { "refuted" });
    println!("MX-H2 the split mixed run equals the one-machine mixed run bit for bit: {}", if h2 { "held" } else { "refuted" });
    if !(h1 && h2) {
        std::process::exit(1);
    }
}
