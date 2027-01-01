//! The built-in lattice Boltzmann run for grids too large to keep every step's state: only a digest of the state
//! comes back (issue #561).
//!
//! The arithmetic is that of [`crate::builtin_run`]'s `lbm` (`flow3d-core`'s D3Q19 collision, or its D2Q9 one on a 2D
//! grid, whose boxes are one cell high, `omega = 1 / tau`,
//! every cell starting at the equilibrium of a given density at rest, bounce-back at the grid's edge with
//! `insulated`, wrap-around with `periodic`), on a grid without solid cells. The digest is the SHA-256 of the
//! state: the 19 (2D: 9) populations of every cell in grid order (x fastest), each as a little-endian `f64`; that is the
//! SHA-256 of the bytes of `BuiltinRun::states[step - 1]`, and the two are checked against each other in the
//! tests.
//!
//! - [`run_lbm_digest_single`]: one device, a plain loop: collide a cell, move its populations to the neighbours
//!   (or back, at a wall). Two copies of the state.
//! - [`run_lbm_digest`]: the grid in boxes ([`Box3`]), one per part. Each part keeps its own cells. Every step it
//!   receives the previous step's populations of the cells next to its box (152 bytes per cell, 72 in 2D), collides its own
//!   cells and the received ones, and each of its cells takes population `i` from the collided cell at `-c_i`.
//!   The parts are computed one after another on the calling thread, each from the previous step's state only, so
//!   the result does not depend on their order. Two copies of the state and one part's work area.
//!
//! Moving values copies them, so both give the same bits; the tests compare the digests with each other and with
//! `run_builtin`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::builtin_run::Arithmetic;
use crate::error::SplitError;
use crate::lattice::{Lattice, MOST};
use crate::sha256::Sha256;
use crate::template::{Boundary, ProblemInstance};

/// A box of grid cells: `lo` inclusive, `hi` exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Box3 {
    pub lo: [usize; 3],
    pub hi: [usize; 3],
}

impl Box3 {
    pub(crate) fn n(&self) -> [usize; 3] {
        [self.hi[0] - self.lo[0], self.hi[1] - self.lo[1], self.hi[2] - self.lo[2]]
    }

    pub(crate) fn cells(&self) -> usize {
        let n = self.n();
        n[0] * n[1] * n[2]
    }

    /// `parts[0] x parts[1] x parts[2]` boxes that tile a grid of `grid` cells, as evenly as the sizes allow (the
    /// first boxes along an axis one cell longer), numbered with x fastest.
    pub fn tiling(grid: [usize; 3], parts: [usize; 3]) -> Vec<Box3> {
        let cuts = |n: usize, p: usize| -> Vec<usize> {
            let mut c = vec![0];
            for k in 0..p {
                c.push(c[k] + n / p + usize::from(k < n % p));
            }
            c
        };
        let (cx, cy, cz) = (cuts(grid[0], parts[0]), cuts(grid[1], parts[1]), cuts(grid[2], parts[2]));
        let mut out = Vec::new();
        for z in 0..parts[2] {
            for y in 0..parts[1] {
                for x in 0..parts[0] {
                    out.push(Box3 { lo: [cx[x], cy[y], cz[z]], hi: [cx[x + 1], cy[y + 1], cz[z + 1]] });
                }
            }
        }
        out
    }
}

/// The result of a digest run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LbmDigest {
    /// The SHA-256 of the state after the last step.
    pub sha256: String,
    /// `(step, sha256)` of the state after every `every`-th step, when asked for.
    pub every: Vec<(u64, String)>,
    /// `(from part, to part, bytes per step)` for every ordered pair of parts that exchange, by `(from, to)`.
    /// Empty for one device.
    pub traffic: Vec<(usize, usize, u64)>,
}

fn unsupported(why: &str) -> SplitError {
    SplitError::mode_unsupported("exact", format!("the lattice Boltzmann digest run has no arithmetic for this problem ({why})"))
}

/// The grid (one cell high in 2D), the lattice, `omega` and whether it wraps, after the checks (no solids, no fixed
/// boundary, a stable `tau`).
fn setup(instance: &ProblemInstance) -> Result<([usize; 3], Lattice, f64, bool), SplitError> {
    if instance.solid.is_some() {
        return Err(unsupported("solid cells; builtin_run::run_builtin runs them at sizes it can hold"));
    }
    let (lat, tau) = Lattice::of(instance, &unsupported)?;
    crate::template::check_stability(&template(instance), instance, false)?;
    Ok((grid3(instance), lat, 1.0 / tau, instance.boundary == Boundary::Periodic))
}

/// The grid with three axes: a 2D one is one cell high.
pub(crate) fn grid3(instance: &ProblemInstance) -> [usize; 3] {
    core::array::from_fn(|a| instance.grid.get(a).map_or(1, |&n| n as usize))
}

/// The built-in lattice Boltzmann template for the instance's number of axes.
pub(crate) fn template(instance: &ProblemInstance) -> crate::template::Template {
    crate::entries::template_on("lbm", instance.grid.len()).expect("a built-in equation")
}

/// Whether the digest runs compute `instance`.
pub(crate) fn check(instance: &ProblemInstance) -> Result<(), SplitError> {
    setup(instance).map(|_| ())
}

fn hash_cells(h: &mut Sha256, q: usize, pops: &[f64]) {
    let mut bytes = [0u8; MOST * 8];
    for cell in pops.chunks_exact(q) {
        for (i, x) in cell.iter().enumerate() {
            bytes[8 * i..8 * i + 8].copy_from_slice(&x.to_le_bytes());
        }
        h.update(&bytes[..q * 8]);
    }
}

/// The run on one device. `density(cell)` is the initial density of grid cell `cell` (x fastest). `every`: also
/// give the digest after every `every`-th step (0: only the last).
pub fn run_lbm_digest_single(instance: &ProblemInstance, density: &dyn Fn(usize) -> f64, steps: u64, every: u64) -> Result<LbmDigest, SplitError> {
    let (g, lat, omega, periodic) = setup(instance)?;
    let nq = lat.q;
    let n = g[0] * g[1] * g[2];
    let mut f = vec![0.0f64; n * nq];
    for c in 0..n {
        f[c * nq..(c + 1) * nq].copy_from_slice(&lat.at_rest(Arithmetic::F64, density(c))[..nq]);
    }
    let mut next = vec![0.0f64; n * nq];
    let digest = |state: &[f64]| {
        let mut h = Sha256::new();
        hash_cells(&mut h, nq, state);
        h.finish_hex()
    };
    let mut marks = Vec::new();
    for step in 0..steps {
        for z in 0..g[2] {
            for y in 0..g[1] {
                for x in 0..g[0] {
                    let c = x + g[0] * (y + g[1] * z);
                    let post = lat.collide(Arithmetic::F64, &f[c * nq..(c + 1) * nq], omega);
                    next[c * nq] = post[0];
                    for i in 1..nq {
                        // population i moves to the cell at +c_i, or comes back from the wall as its opposite
                        let to = lat.c(i);
                        let mut q = [x as i64 + to[0] as i64, y as i64 + to[1] as i64, z as i64 + to[2] as i64];
                        let mut inside = true;
                        for a in 0..3 {
                            if q[a] < 0 || q[a] >= g[a] as i64 {
                                if periodic {
                                    q[a] = q[a].rem_euclid(g[a] as i64);
                                } else {
                                    inside = false;
                                }
                            }
                        }
                        if inside {
                            let t = q[0] as usize + g[0] * (q[1] as usize + g[1] * q[2] as usize);
                            next[t * nq + i] = post[i];
                        } else {
                            next[c * nq + lat.opp(i)] = post[i];
                        }
                    }
                }
            }
        }
        core::mem::swap(&mut f, &mut next);
        if every > 0 && (step + 1) % every == 0 && step + 1 < steps {
            marks.push((step + 1, digest(&f)));
        }
    }
    Ok(LbmDigest { sha256: digest(&f), every: marks, traffic: Vec::new() })
}

/// The run split into the boxes `parts`, which must tile the grid ([`Box3::tiling`] makes such boxes). See the
/// module's description; `density` and `every` as in [`run_lbm_digest_single`].
pub fn run_lbm_digest(instance: &ProblemInstance, density: &dyn Fn(usize) -> f64, parts: &[Box3], steps: u64, every: u64) -> Result<LbmDigest, SplitError> {
    run_boxes(instance, density, parts, &(0..parts.len()).collect::<Vec<_>>(), steps, every)
}

/// [`run_lbm_digest`] for parts of several boxes: `part[i]` is the part that computes box `i`. The boxes come part by
/// part (`part` never decreases) and tile the grid. What the boxes of one part read from each other is not traffic.
pub(crate) fn run_boxes(instance: &ProblemInstance, density: &dyn Fn(usize) -> f64, parts: &[Box3], part: &[usize], steps: u64, every: u64) -> Result<LbmDigest, SplitError> {
    let (g, lat, omega, periodic) = setup(instance)?;
    let nq = lat.q;
    let n = g[0] * g[1] * g[2];
    if part.len() != parts.len() || part.windows(2).any(|w| w[0] > w[1]) || part.last().is_some_and(|&p| p >= u16::MAX as usize) {
        return Err(SplitError::bad_input("parts", "one part per box, in increasing order"));
    }
    if parts.is_empty() || parts.len() > u16::MAX as usize {
        return Err(SplitError::bad_input("parts", "1 to 65535 boxes"));
    }
    // which part every cell is on; the boxes must tile the grid
    let mut owner = vec![u16::MAX; n];
    for (p, b) in parts.iter().enumerate() {
        if (0..3).any(|a| b.lo[a] >= b.hi[a] || b.hi[a] > g[a]) {
            return Err(SplitError::bad_input(format!("parts[{p}]"), "the box is empty or leaves the grid"));
        }
        for z in b.lo[2]..b.hi[2] {
            for y in b.lo[1]..b.hi[1] {
                for x in b.lo[0]..b.hi[0] {
                    let c = x + g[0] * (y + g[1] * z);
                    if owner[c] != u16::MAX {
                        return Err(SplitError::bad_input(format!("parts[{p}]"), "the boxes overlap"));
                    }
                    owner[c] = p as u16;
                }
            }
        }
    }
    if owner.contains(&u16::MAX) {
        return Err(SplitError::bad_input("parts", "the boxes do not cover the grid"));
    }
    // every part's own cells, in its box's order (x fastest)
    let local = |b: &Box3, x: usize, y: usize, z: usize| {
        let m = b.n();
        (x - b.lo[0]) + m[0] * ((y - b.lo[1]) + m[1] * (z - b.lo[2]))
    };
    let mut f: Vec<Vec<f64>> = parts.iter().map(|b| vec![0.0f64; b.cells() * nq]).collect();
    for (p, b) in parts.iter().enumerate() {
        for z in b.lo[2]..b.hi[2] {
            for y in b.lo[1]..b.hi[1] {
                for x in b.lo[0]..b.hi[0] {
                    let l = local(b, x, y, z);
                    let start = lat.at_rest(Arithmetic::F64, density(x + g[0] * (y + g[1] * z)));
                    f[p][l * nq..(l + 1) * nq].copy_from_slice(&start[..nq]);
                }
            }
        }
    }
    let mut next: Vec<Vec<f64>> = parts.iter().map(|b| vec![0.0f64; b.cells() * nq]).collect();
    let digest = |state: &[Vec<f64>]| {
        // in grid order: row by row, each run of cells of one part at a time
        let mut h = Sha256::new();
        for z in 0..g[2] {
            for y in 0..g[1] {
                let mut x = 0;
                while x < g[0] {
                    let p = owner[x + g[0] * (y + g[1] * z)] as usize;
                    let b = &parts[p];
                    let l = local(b, x, y, z);
                    let run = b.hi[0] - x;
                    hash_cells(&mut h, nq, &state[p][l * nq..(l + run) * nq]);
                    x += run;
                }
            }
        }
        h.finish_hex()
    };
    let np = part.last().map_or(0, |p| p + 1);
    let mut traffic = vec![0u64; np * np];
    let mut marks = Vec::new();
    // the work area reaches one cell further along every axis that a direction has
    let pad: [usize; 3] = [1, 1, usize::from(lat.ndim == 3)];
    // the part that last counted a cell as received (for the traffic figures, first step only)
    let mut received = vec![u16::MAX; n];
    for step in 0..steps {
        for (p, b) in parts.iter().enumerate() {
            // the work area: the collided populations of the box and of one cell around it
            let m = b.n();
            let e = [m[0] + 2 * pad[0], m[1] + 2 * pad[1], m[2] + 2 * pad[2]];
            let mut post = vec![0.0f64; e[0] * e[1] * e[2] * nq];
            // 0: a wall (outside the grid), 1: a cell
            let mut is_cell = vec![false; e[0] * e[1] * e[2]];
            for ez in 0..e[2] {
                for ey in 0..e[1] {
                    for ex in 0..e[0] {
                        let mut q = [b.lo[0] as i64 + ex as i64 - pad[0] as i64, b.lo[1] as i64 + ey as i64 - pad[1] as i64, b.lo[2] as i64 + ez as i64 - pad[2] as i64];
                        let mut inside = true;
                        for a in 0..3 {
                            if q[a] < 0 || q[a] >= g[a] as i64 {
                                if periodic {
                                    q[a] = q[a].rem_euclid(g[a] as i64);
                                } else {
                                    inside = false;
                                }
                            }
                        }
                        if !inside {
                            continue;
                        }
                        let (x, y, z) = (q[0] as usize, q[1] as usize, q[2] as usize);
                        let o = owner[x + g[0] * (y + g[1] * z)] as usize;
                        // a corner of the shell is not read by any of the nineteen directions (a 2D grid has none: its
                        // shell has two axes)
                        let at = [ex, ey, ez];
                        if (0..3).all(|a| pad[a] == 1 && (at[a] == 0 || at[a] == e[a] - 1)) {
                            continue;
                        }
                        let l = local(&parts[o], x, y, z);
                        let k = ex + e[0] * (ey + e[1] * ez);
                        // a cell of another part: its previous populations are received, 8 bytes each
                        // (counted once per cell: on a periodic grid the same cell can appear twice around a box)
                        if part[o] != part[p] && step == 0 && received[x + g[0] * (y + g[1] * z)] != part[p] as u16 {
                            received[x + g[0] * (y + g[1] * z)] = part[p] as u16;
                            traffic[part[o] * np + part[p]] += (nq * 8) as u64;
                        }
                        let collided = lat.collide(Arithmetic::F64, &f[o][l * nq..(l + 1) * nq], omega);
                        post[k * nq..(k + 1) * nq].copy_from_slice(&collided[..nq]);
                        is_cell[k] = true;
                    }
                }
            }
            for z in 0..m[2] {
                for y in 0..m[1] {
                    for x in 0..m[0] {
                        let l = x + m[0] * (y + m[1] * z);
                        let k = (x + pad[0]) + e[0] * ((y + pad[1]) + e[1] * (z + pad[2]));
                        for i in 0..nq {
                            let from = lat.from(i);
                            let s = (x + pad[0]).wrapping_add_signed(from[0] as isize)
                                + e[0] * ((y + pad[1]).wrapping_add_signed(from[1] as isize) + e[1] * (z + pad[2]).wrapping_add_signed(from[2] as isize));
                            next[p][l * nq + i] = if is_cell[s] { post[s * nq + i] } else { post[k * nq + lat.opp(i)] };
                        }
                    }
                }
            }
        }
        core::mem::swap(&mut f, &mut next);
        if every > 0 && (step + 1) % every == 0 && step + 1 < steps {
            marks.push((step + 1, digest(&f)));
        }
    }
    let mut pairs = Vec::new();
    for from in 0..np {
        for to in 0..np {
            if traffic[from * np + to] > 0 {
                pairs.push((from, to, traffic[from * np + to]));
            }
        }
    }
    Ok(LbmDigest { sha256: digest(&f), every: marks, traffic: pairs })
}
