//! 2D heat with classical and learned regions mixed (issue #474, step 2). Each interior cell is updated either by
//! Dyne's explicit stencil `u' = u + r·(W + E + S + N − 4u)` or by a learned stencil (G7's
//! [`crate::split_train::Stencil`], trained on that stencil), chosen per region; borders stay at zero.
//!
//! The run records the **defect** of each step, `ρ_k = learned(v_k) − classical(v_k)` on the learned cells (zero on
//! the classical ones), along the mixed trajectory `v`. For `r ≤ 1/4` the classical map has `‖Φ‖∞ ≤ 1`, and the
//! mixed run stays within `Σ_{k<n} ‖ρ_k‖∞` of the classical run (`theory/guarantee/heat_nd.py`, #197): MX-H1 on #474.
//! [`run_split`] runs the same mixture with each region holding only its own cells and receiving its neighbours'
//! edge values every step; it must equal [`run`] bit for bit (MX-H2).
//!
//! Written by an AI assistant (Claude Code), 2026-12-24.

use crate::split_train::{Rect, Stencil};

/// One cell's two updates from its value and its neighbours' (cell, west, east, south, north).
fn updates(x: &[f64; 5], r: f64, model: &Stencil) -> (f64, f64) {
    let lap = (((x[1] + x[2]) + x[3]) + x[4]) - 4.0 * x[0];
    (x[0] + r * lap, model.predict(x))
}

/// The result of a mixed run.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedRun {
    /// The field after the run.
    pub field: Vec<f64>,
    /// `‖ρ_k‖∞` for each step `k`.
    pub defects: Vec<f64>,
    /// The largest `|ρ|` of each region over the run.
    pub region_defects: Vec<f64>,
}

/// The region of each interior cell (`usize::MAX` on the border).
fn owners(n: [usize; 2], regions: &[Rect]) -> Vec<usize> {
    let mut o = vec![usize::MAX; n[0] * n[1]];
    for (k, r) in regions.iter().enumerate() {
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                o[x + n[0] * y] = k;
            }
        }
    }
    o
}

/// The mixed run on one machine: `learned[k]` says whether region `k` uses the learned stencil.
pub fn run(n: [usize; 2], r: f64, u0: &[f64], regions: &[Rect], learned: &[bool], model: &Stencil, steps: usize) -> MixedRun {
    let nx = n[0];
    let owner = owners(n, regions);
    let mut u = u0.to_vec();
    let mut defects = Vec::with_capacity(steps);
    let mut region_defects = vec![0.0f64; regions.len()];
    for _ in 0..steps {
        let mut v = u.clone();
        let mut worst = 0.0f64;
        for y in 1..n[1] - 1 {
            for x in 1..nx - 1 {
                let c = x + nx * y;
                let k = owner[c];
                let (classical, learn) = updates(&[u[c], u[c - 1], u[c + 1], u[c - nx], u[c + nx]], r, model);
                if learned[k] {
                    let d = (learn - classical).abs();
                    worst = worst.max(d);
                    region_defects[k] = region_defects[k].max(d);
                    v[c] = learn;
                } else {
                    v[c] = classical;
                }
            }
        }
        defects.push(worst);
        u = v;
    }
    MixedRun { field: u, defects, region_defects }
}

/// The same mixture split into `regions`: each region keeps its own cells (everything else NaN, so a read of a value
/// it was not sent poisons the result) and receives, every step, the previous values of the cells next to it.
/// Returns the whole field and the values received per step, summed over the regions.
pub fn run_split(n: [usize; 2], r: f64, u0: &[f64], regions: &[Rect], learned: &[bool], model: &Stencil, steps: usize) -> (Vec<f64>, usize) {
    let nx = n[0];
    let owner = owners(n, regions);
    // the outside interior cells each region reads (border cells are zero on every copy)
    let reads: Vec<Vec<usize>> = regions
        .iter()
        .enumerate()
        .map(|(k, rc)| {
            let mut v = Vec::new();
            for y in rc.y0..rc.y1 {
                for x in rc.x0..rc.x1 {
                    let c = x + nx * y;
                    for o in [c - 1, c + 1, c - nx, c + nx] {
                        if owner[o] != usize::MAX && owner[o] != k && !v.contains(&o) {
                            v.push(o);
                        }
                    }
                }
            }
            v
        })
        .collect();
    let mut own: Vec<Vec<f64>> = (0..regions.len())
        .map(|k| (0..u0.len()).map(|c| if owner[c] == k { u0[c] } else if owner[c] == usize::MAX { 0.0 } else { f64::NAN }).collect())
        .collect();
    for _ in 0..steps {
        for k in 0..regions.len() {
            for &c in &reads[k] {
                own[k][c] = own[owner[c]][c];
            }
        }
        for (k, rc) in regions.iter().enumerate() {
            let u = own[k].clone();
            for y in rc.y0..rc.y1 {
                for x in rc.x0..rc.x1 {
                    let c = x + nx * y;
                    let (classical, learn) = updates(&[u[c], u[c - 1], u[c + 1], u[c - nx], u[c + nx]], r, model);
                    own[k][c] = if learned[k] { learn } else { classical };
                }
            }
        }
    }
    let field = (0..u0.len()).map(|c| if owner[c] == usize::MAX { 0.0 } else { own[owner[c]][c] }).collect();
    (field, reads.iter().map(|v| v.len()).sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split_train::{regions, HeatData};

    #[test]
    fn split_equals_one_machine_and_the_bound_holds() {
        let data = HeatData::generate([18, 18], 0.2, 10);
        let model = Stencil::new(4, 7);
        let rs = regions(data.n, [2, 2]);
        for learned in [[false; 4], [true, false, false, true], [true; 4]] {
            let one = run(data.n, 0.2, &data.snapshots[0], &rs, &learned, &model, 10);
            let (split, _) = run_split(data.n, 0.2, &data.snapshots[0], &rs, &learned, &model, 10);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&one.field), bits(&split), "{learned:?}");
            let classical = run(data.n, 0.2, &data.snapshots[0], &rs, &[false; 4], &model, 10);
            let err = one.field.iter().zip(&classical.field).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(err <= one.defects.iter().sum::<f64>(), "{learned:?}");
        }
    }
}
