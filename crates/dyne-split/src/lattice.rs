//! The lattice of a lattice Boltzmann run: nineteen directions on a 3D grid, nine on a 2D one, in `f64` or `f32` (issue
//! #561). The arithmetic is `flow3d-core`'s; this is the one place where a run chooses between the two schemes.
//!
//! Populations are handed around in arrays of nineteen, of which a 2D run uses the first nine; a state and a message hold
//! [`Lattice::q`] per cell.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use flow3d_core::{d2q9, Cell};

use crate::builtin_run::Arithmetic;
use crate::error::SplitError;
use crate::template::{Boundary, ProblemInstance};

/// The most populations of a cell.
pub(crate) const MOST: usize = flow3d_core::Q;

/// A cell's populations; the first [`Lattice::q`] count, the others are 0.
pub(crate) type Populations = [f64; MOST];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lattice {
    /// Directions, and populations of a cell.
    pub(crate) q: usize,
    pub(crate) ndim: usize,
}

impl Lattice {
    /// The lattice for a grid of `ndim` axes; `None` for one.
    pub(crate) fn for_axes(ndim: usize) -> Option<Lattice> {
        match ndim {
            2 => Some(Lattice { q: d2q9::Q, ndim }),
            3 => Some(Lattice { q: MOST, ndim }),
            _ => None,
        }
    }

    /// The lattice and `tau` of `instance`. What there is no arithmetic for goes through `no`, which makes the run's
    /// error of the reason: another number of axes, a fixed boundary, a `tau` per place.
    pub(crate) fn of(instance: &ProblemInstance, no: &dyn Fn(&str) -> SplitError) -> Result<(Lattice, f64), SplitError> {
        let lattice = Lattice::for_axes(instance.grid.len()).ok_or_else(|| no("the lattice Boltzmann arithmetic is for 2D grids (nine directions) and 3D ones (nineteen)"))?;
        if instance.boundary == Boundary::Fixed {
            return Err(no("a fixed boundary for the lattice Boltzmann method"));
        }
        let tau = instance.coefficients.get("tau").ok_or_else(|| SplitError::bad_input("[coefficients] tau", "this coefficient is required"))?;
        if tau.values.is_some() {
            return Err(no("a coefficient given per place"));
        }
        Ok((lattice, tau.reference.to_f64()))
    }

    /// The velocity of direction `i`.
    pub(crate) fn c(&self, i: usize) -> [i32; 3] {
        if self.ndim == 2 { d2q9::C[i] } else { flow3d_core::C[i] }
    }

    /// Where population `i` comes from: the offset `-c_i`.
    pub(crate) fn from(&self, i: usize) -> [i32; 3] {
        self.c(i).map(|x| -x)
    }

    /// The direction opposite to `i` (rest, then pairs, in both schemes).
    pub(crate) fn opp(&self, i: usize) -> usize {
        flow3d_core::opp(i)
    }

    /// The populations at rest of the density `rho`.
    pub(crate) fn at_rest(&self, arithmetic: Arithmetic, rho: f64) -> Populations {
        let mut e = [0.0; MOST];
        match (self.ndim, arithmetic) {
            (2, Arithmetic::F64) => d2q9::equilibrium(rho, [0.0; 3], &mut e),
            (2, Arithmetic::F32) => {
                let mut s = [0.0f32; d2q9::Q];
                d2q9::single::equilibrium(rho as f32, [0.0; 3], &mut s);
                widen(&s, &mut e);
            }
            (_, Arithmetic::F64) => flow3d_core::equilibrium(rho, [0.0; 3], &mut e),
            (_, Arithmetic::F32) => e = flow3d_core::single::equilibrium(rho as f32, [0.0; 3]).map(f64::from),
        }
        e
    }

    /// The velocity of a cell's populations.
    pub(crate) fn velocity(&self, f: &[f64]) -> [f64; 3] {
        if self.ndim == 2 { d2q9::moments(f).1 } else { flow3d_core::moments(f).1 }
    }

    /// The collision of a fluid cell without a force. `pop`: its [`Lattice::q`] populations, or more.
    pub(crate) fn collide(&self, arithmetic: Arithmetic, pop: &[f64], omega: f64) -> Populations {
        let mut out = [0.0; MOST];
        match (self.ndim, arithmetic) {
            (2, Arithmetic::F64) => d2q9::post_collision(pop, omega, &mut out),
            (2, Arithmetic::F32) => {
                let mut s = [0.0f32; d2q9::Q];
                d2q9::single::post_collision(&narrow::<{ d2q9::Q }>(pop), omega as f32, &mut s);
                widen(&s, &mut out);
            }
            (_, Arithmetic::F64) => flow3d_core::post_collision(Cell::Fluid, pop, omega, [0.0; 3], &mut out),
            (_, Arithmetic::F32) => out = flow3d_core::single::post_collision(&narrow(pop), omega as f32).map(f64::from),
        }
        out
    }

    /// The populations of cell `v` of a state.
    pub(crate) fn of_cell(&self, state: &[f64], v: usize) -> Populations {
        let mut out = [0.0; MOST];
        out[..self.q].copy_from_slice(&state[v * self.q..(v + 1) * self.q]);
        out
    }

    /// The state of all cells: `q` numbers each.
    pub(crate) fn state(&self, cells: &[Populations]) -> alloc::vec::Vec<f64> {
        cells.iter().flat_map(|f| f[..self.q].iter().copied()).collect()
    }
}

fn widen(from: &[f32], to: &mut [f64]) {
    to.iter_mut().zip(from).for_each(|(a, &b)| *a = f64::from(b));
}

fn narrow<const N: usize>(pop: &[f64]) -> [f32; N] {
    let mut f = [0.0f32; N];
    f.iter_mut().zip(pop).for_each(|(a, &b)| *a = b as f32);
    f
}
