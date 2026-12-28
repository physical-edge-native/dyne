//! The equilibrium and the collision of a fluid cell without a body force in 32-bit floating point (issue #561):
//! the operations of [`crate::equilibrium`] and [`crate::post_collision`] in the same order, on `f32`. The
//! weights are the nearest `f32` of 1/3, 1/18 and 1/36.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use crate::{C, Q};

fn weight(i: usize) -> f32 {
    match i {
        0 => 1.0 / 3.0,
        1..=6 => 1.0 / 18.0,
        _ => 1.0 / 36.0,
    }
}

/// [`crate::equilibrium`] in `f32`.
pub fn equilibrium(rho: f32, u: [f32; 3]) -> [f32; Q] {
    let usq = (u[0] * u[0] + u[1] * u[1]) + u[2] * u[2];
    let mut out = [0.0; Q];
    for (i, o) in out.iter_mut().enumerate() {
        let c = C[i];
        let cu = (c[0] as f32 * u[0] + c[1] as f32 * u[1]) + c[2] as f32 * u[2];
        *o = (weight(i) * rho) * (((1.0 + 3.0 * cu) + (4.5 * cu) * cu) - 1.5 * usq);
    }
    out
}

/// [`crate::post_collision`] of a fluid cell without a force, in `f32`.
pub fn post_collision(f: &[f32; Q], omega: f32) -> [f32; Q] {
    let mut rho = f[0];
    let mut j = [f[0] * C[0][0] as f32, f[0] * C[0][1] as f32, f[0] * C[0][2] as f32];
    for i in 1..Q {
        rho += f[i];
        for a in 0..3 {
            j[a] += f[i] * C[i][a] as f32;
        }
    }
    let feq = equilibrium(rho, [j[0] / rho, j[1] / rho, j[2] / rho]);
    let mut out = [0.0; Q];
    for i in 0..Q {
        out[i] = f[i] - omega * (f[i] - feq[i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rounding every operation of the `f64` code would give the same bits; here the two formats are compared by
    /// size: the `f32` collision is the `f64` one up to a few units of the last `f32` digit, and is not it.
    #[test]
    fn the_collision_is_the_double_one_to_single_precision() {
        let mut f = [0.0f32; Q];
        for (i, x) in f.iter_mut().enumerate() {
            *x = weight(i) * (1.0 + 0.01 * i as f32);
        }
        let wide = f.map(f64::from);
        let (single, mut double) = (post_collision(&f, 1.25), [0.0; Q]);
        crate::post_collision(crate::Cell::Fluid, &wide, 1.25, [0.0; 3], &mut double);
        let largest = single.iter().zip(&double).map(|(&a, &b)| (f64::from(a) - b).abs()).fold(0.0, f64::max);
        assert!(largest > 0.0 && largest < 4.0 * f64::from(f32::EPSILON), "{largest:e}");
    }
}
