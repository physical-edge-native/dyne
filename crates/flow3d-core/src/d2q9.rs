//! The lattice Boltzmann method on a 2D grid: nine directions (D2Q9), BGK, no force, in a fixed order of operations, for
//! `f64` and `f32` ([`single`]) from one text (issue #561).
//!
//! ```text
//! rho = ((f0 + f1) + f2) + … + f8 ; jx, jy likewise ; u = j / rho ; usq = ux·ux + uy·uy
//! cu  = cx_i·ux + cy_i·uy
//! feq_i = (w_i · rho) · (((1.0 + 3.0·cu) + (4.5·cu)·cu) − 1.5·usq)
//! f*_i  = f_i − omega · (f_i − feq_i)
//! ```
//!
//! The weights are the nearest numbers of the format to 4/9, 1/9 and 1/36. Velocities have three components, the third
//! 0, as in the 3D scheme. Moved from `dyne_split::transport_run` unchanged; the `f32` form is new.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

/// Number of lattice velocities.
pub const Q: usize = 9;
/// The velocities: rest, then pairs that point in opposite directions.
pub const C: [[i32; 3]; Q] = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]];

pub use crate::opp;
pub use double::{equilibrium, moments, post_collision, weights};

macro_rules! arithmetic {
    ($name:ident, $t:ty, $doc:literal) => {
        #[doc = $doc]
        pub mod $name {
            use super::{C, Q};

            pub fn weights() -> [$t; Q] {
                let mut w = [1.0 / 36.0; Q];
                w[0] = 4.0 / 9.0;
                for wi in w.iter_mut().take(5).skip(1) {
                    *wi = 1.0 / 9.0;
                }
                w
            }

            /// The equilibrium populations for density `rho` and velocity `u`.
            pub fn equilibrium(rho: $t, u: [$t; 3], out: &mut [$t]) {
                let w = weights();
                let usq = u[0] * u[0] + u[1] * u[1];
                for i in 0..Q {
                    let cu = C[i][0] as $t * u[0] + C[i][1] as $t * u[1];
                    out[i] = (w[i] * rho) * (((1.0 + 3.0 * cu) + (4.5 * cu) * cu) - 1.5 * usq);
                }
            }

            /// Density and velocity of a cell's populations.
            pub fn moments(f: &[$t]) -> ($t, [$t; 3]) {
                let mut rho = f[0];
                for v in &f[1..Q] {
                    rho += *v;
                }
                let mut j = [f[0] * C[0][0] as $t, f[0] * C[0][1] as $t];
                for i in 1..Q {
                    for a in 0..2 {
                        j[a] += f[i] * C[i][a] as $t;
                    }
                }
                (rho, [j[0] / rho, j[1] / rho, 0.0])
            }

            /// The populations of a fluid cell after the collision.
            pub fn post_collision(f: &[$t], omega: $t, out: &mut [$t]) {
                let (rho, u) = moments(f);
                let mut feq = [0.0; Q];
                equilibrium(rho, u, &mut feq);
                for i in 0..Q {
                    out[i] = f[i] - omega * (f[i] - feq[i]);
                }
            }
        }
    };
}

arithmetic!(double, f64, "The arithmetic in `f64`.");
arithmetic!(single, f32, "The arithmetic in `f32`.");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_collision_keeps_mass_and_momentum_and_the_formats_agree() {
        assert!((0..Q).all(|i| (0..3).all(|a| C[opp(i)][a] == -C[i][a])));
        assert!((weights().iter().sum::<f64>() - 1.0).abs() < 1e-15);
        let f: [f64; Q] = core::array::from_fn(|i| weights()[i] * (1.0 + 0.01 * i as f64));
        let mut out = [0.0; Q];
        post_collision(&f, 1.25, &mut out);
        let ((rho, u), (after, v)) = (moments(&f), moments(&out));
        assert!((rho - after).abs() < 1e-15 && (0..2).all(|a| (u[a] - v[a]).abs() < 1e-15) && u[0] != 0.0);
        // rounding every operation of the f64 code to f32 would give the same bits; here only the size is compared
        let mut small = [0.0f32; Q];
        single::post_collision(&f.map(|x| x as f32), 1.25, &mut small);
        let largest = out.iter().zip(&small).map(|(&a, &b)| (a - f64::from(b)).abs()).fold(0.0, f64::max);
        assert!(largest > 0.0 && largest < 4.0 * f64::from(f32::EPSILON), "{largest:e}");
    }
}
