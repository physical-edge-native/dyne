//! The slower exchange across weak cut faces (issue #486; design record
//! `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`, hypotheses CT-H2 and CT-H3).
//!
//! A 32 × 16 room of heat cells (r = 0.2), a wall between columns 15 and 16, a warm square on the left, split in two
//! along the wall, 1000 steps. The faces across the cut are exchanged once every k steps (k = 4, 8), naively or
//! conservatively; every run equals the one-machine run with the same schedule bit for bit (checked here). Printed:
//! the total heat's relative drift (CT-H2), the largest error against the every-step run, and an estimate of the
//! bound of section 2: the sum over steps of the largest stale inflow into one cell along the every-step run
//! (CT-H3), for a weak wall (r = 0.01) and a strong one (r = 0.2).

use dyne_native::heat2d_k::{rects, total, HeatK, SlowMode};

fn main() {
    let steps = 1000;
    let n = [32, 16];
    println!("slower exchange across the cut (#486): 32x16 heat cells, r = 0.2, wall between columns 15 and 16, split in two along it, {steps} steps");
    let mut h2 = true;
    let mut errors: Vec<(f64, usize, SlowMode, f64, f64)> = Vec::new();
    for wall in [0.01, 0.2] {
        let p = HeatK::room(n, 0.2, 16, wall);
        let rs = rects(n, [2, 1]);
        let exact = p.run_single(steps);
        let t0 = total(&p.u0);
        // the every-step trajectory, for the bound estimate
        let traj: Vec<Vec<f64>> = (0..steps).map(|s| p.run_single(s)).collect();
        for k in [4usize, 8] {
            // estimate of the bound: sum over steps of the largest stale inflow into a cell across the cut
            let mut bound = 0.0;
            for s in 0..steps {
                let refresh = s - s % k;
                let (u, old) = (&traj[s], &traj[refresh]);
                let mut worst: f64 = 0.0;
                for y in 0..n[1] {
                    // the stale value each side of the cut uses: the cell on the other side, at the last exchange
                    for b in [16usize, 15] {
                        worst = worst.max(wall * (u[b + n[0] * y] - old[b + n[0] * y]).abs());
                    }
                }
                bound += worst;
            }
            for mode in [SlowMode::Naive, SlowMode::Conservative] {
                let (split, per_step) = p.run_slow_split(&rs, wall, k, mode, steps);
                let single = p.run_slow_single(&rs, wall, k, mode, steps);
                let same = split.iter().zip(&single).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "split must equal the same-schedule single run");
                let drift = ((total(&split) - t0) / t0).abs();
                let err = split.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                println!(
                    "wall r = {wall}, k = {k}, k*r = {:.2}, {mode:?}: values received per step {per_step:.2} (every step: 32); total heat drift {drift:.3e}; largest error {err:.3e}; bound estimate {bound:.3e}; finite and bounded: {}; split = same-schedule single: yes",
                    k as f64 * wall,
                    if split.iter().all(|v| v.is_finite() && v.abs() < 10.0) { "yes" } else { "NO (diverged)" }
                );
                if k == 4 || k == 8 {
                    match mode {
                        SlowMode::Conservative => h2 &= drift < 1e-12,
                        SlowMode::Naive => h2 &= drift > 1e-12,
                    }
                }
                errors.push((wall, k, mode, err, bound));
            }
        }
    }
    println!("CT-H2 conservative drift below 1e-12 and naive drift above it, k = 4 and 8, both walls: {}", if h2 { "held" } else { "refuted" });
    let mut h3 = true;
    for k in [4usize, 8] {
        for mode in [SlowMode::Naive, SlowMode::Conservative] {
            let pick = |w: f64| errors.iter().find(|e| e.0 == w && e.1 == k && e.2 == mode).copied().expect("run");
            let (weak, strong) = (pick(0.01), pick(0.2));
            let ok = weak.3 < strong.3 && weak.3 <= weak.4 && strong.3 <= strong.4;
            println!(
                "  CT-H3 part, k = {k}, {mode:?}: weak error {:.3e} {} strong error {:.3e}; within bound estimates: {}",
                weak.3,
                if weak.3 < strong.3 { "<" } else { ">=" },
                strong.3,
                if weak.3 <= weak.4 && strong.3 <= strong.4 { "yes" } else { "no" }
            );
            h3 &= ok;
        }
    }
    println!("CT-H3 weak slow faces err less than strong ones at the same k, each within its bound estimate: {}", if h3 { "held" } else { "refuted" });
    println!("finding: holding a face's flux for k steps acts like an explicit step k times longer on that face; with k*r = 1.6 (r = 0.2, k = 8) the conservative run diverges. A coupling's time scale limits k (roughly k*r <= 1/2).");
}
