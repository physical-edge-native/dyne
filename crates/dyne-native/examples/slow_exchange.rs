//! The slower exchange across weak cut faces (issue #486; design record
//! `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`, CT-H2 to CT-H4).
//!
//! A 32 × 16 room of heat cells (r = 0.2), a wall between columns 15 and 16, a warm square on the left, split in two
//! along the wall, 1000 steps. The faces across the cut are exchanged at a requested interval k = 4 or 8, naively
//! or conservatively:
//! - **uniform**: every slow face every k steps, refused when a slow face has `k·r > 1/2` (the reason CT-H2 and
//!   CT-H3 were refuted in #510: a held face behaves like a k times longer explicit step);
//! - **per face**: each slow face every `min(k, ⌊1/(2r)⌋)` steps (the coordinator's rule on #486), checked by CT-H4.
//!
//! Every run that is not refused equals its same-schedule single run bit for bit (checked here). Printed: values
//! received per step, the total heat's relative drift, the largest error against the every-step run, and an
//! estimate of the bound of section 2.

use dyne_native::heat2d_k::{rects, total, HeatK, Interval, SlowMode};

fn main() {
    let steps = 1000;
    let n = [32, 16];
    println!("slower exchange across the cut (#486): 32x16 heat cells, r = 0.2, wall between columns 15 and 16, split in two along it, {steps} steps");
    println!("CT-H2 and CT-H3: refuted in #510 and kept as refuted (a held face behaves like a k times longer explicit step; with k*r = 1.6 the conservative run diverged)");
    let mut h4 = true;
    for wall in [0.01, 0.2] {
        let p = HeatK::room(n, 0.2, 16, wall);
        let rs = rects(n, [2, 1]);
        let exact = p.run_single(steps);
        let t0 = total(&p.u0);
        let traj: Vec<Vec<f64>> = (0..steps).map(|s| p.run_single(s)).collect();
        for k in [4usize, 8] {
            for (label, iv) in [("uniform", Interval::Uniform(k)), ("per face", Interval::PerFace(k))] {
                // the interval actually used on the cut's faces (all have the wall's coefficient)
                let used = match iv {
                    Interval::Uniform(k) => k,
                    Interval::PerFace(k) => k.min((0.5 / wall).floor() as usize).max(1),
                };
                // estimate of the bound: sum over steps of the largest stale value change across the cut times r
                let mut bound = 0.0;
                for s in 0..steps {
                    let refresh = s - s % used;
                    let (u, old) = (&traj[s], &traj[refresh]);
                    let mut worst: f64 = 0.0;
                    for y in 0..n[1] {
                        for b in [16usize, 15] {
                            worst = worst.max(wall * (u[b + n[0] * y] - old[b + n[0] * y]).abs());
                        }
                    }
                    bound += worst;
                }
                for mode in [SlowMode::Naive, SlowMode::Conservative] {
                    match p.run_slow_split(&rs, wall, iv, mode, steps) {
                        Err(e) => {
                            println!("wall r = {wall}, k = {k}, {label}, {mode:?}: {e}");
                            if matches!(iv, Interval::PerFace(_)) {
                                h4 = false;
                            }
                        }
                        Ok((split, per_step)) => {
                            let single = p.run_slow_single(&rs, wall, iv, mode, steps).expect("same schedule");
                            let same = split.iter().zip(&single).all(|(a, b)| a.to_bits() == b.to_bits());
                            let drift = ((total(&split) - t0) / t0).abs();
                            let err = split.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                            let bounded = split.iter().all(|v| v.is_finite() && v.abs() < 10.0);
                            println!(
                                "wall r = {wall}, k = {k}, {label} (used {used}, k*r = {:.2}), {mode:?}: values received per step {per_step:.2} (every step: 32); total heat drift {drift:.3e}; largest error {err:.3e}; bound estimate {bound:.3e}; finite and bounded: {}; split = same-schedule single: {}",
                                used as f64 * wall,
                                if bounded { "yes" } else { "NO" },
                                if same { "yes" } else { "NO" }
                            );
                            if matches!(iv, Interval::PerFace(_)) {
                                h4 &= bounded && same && err <= bound;
                                if mode == SlowMode::Conservative {
                                    h4 &= drift < 1e-12;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "CT-H4 with the per-face interval every run is finite and bounded, the conservative drift is below 1e-12, every error is within its bound estimate and every split equals its same-schedule single run: {}",
        if h4 { "held" } else { "refuted" }
    );
}
