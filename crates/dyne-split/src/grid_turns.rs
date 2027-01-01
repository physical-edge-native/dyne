//! A built-in physics problem in turns: the grid's state is kept in files, a device loads one slab of it at a time with a
//! border, computes several steps and stores the slab (issue #570; `docs/design/2027-01-01-parts-in-turns.md`).
//!
//! # How it runs
//!
//! The grid is cut along its last axis into **slabs**, consecutive layers of points. The state is kept twice, and a
//! **round** of `block` steps reads one copy and writes the other. For a slab, a device loads its layers and `block` more on
//! each side. After the first step the outermost loaded layer is no longer right, because its own neighbour is not there,
//! after the second step the next one, and after `block` steps exactly the slab is. So the border is computed more than
//! once, and the state is read and written once for `block` steps. Every slab reads only what the round before wrote:
//! in which order, and on how many devices, the slabs are computed changes nothing.
//!
//! What a point's step is, is that of [`crate::builtin_run::run_builtin_single`], operation for operation: the face below
//! before the face above, axis by axis, and the collision and streaming of `flow3d-core`. The result has its bits.
//!
//! If one device holds the whole grid, it does: one slab without a border, and no file but the result.
//!
//! Several devices have consecutive slabs each and are threads here. The layers of a border that belong to another device
//! are what devices would send each other, `block` layers each way per round, and are counted as messages.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::boxed::Box;
use std::format;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::string::ToString;
use std::time::Instant;
use std::vec;
use std::vec::Vec;

use crate::builtin_run::{coefficient, unsupported, Arithmetic};
use crate::computers::{gather, Computers};
use crate::engine::{Grid, GridEngine, Slab};
use crate::error::{SplitError, SplitResult};
use crate::lattice::{Lattice, MOST};
use crate::oprun::turns::Spent;
use crate::problem_file::ProblemFile;
use crate::saves::{Found, Saves};
use crate::template::{Boundary, ProblemInstance};

/// The problems that can be computed in turns.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    /// `u + k * (sum of the faces' fluxes)`; with `leapfrog` `2u - before + ...`
    Flux { k: f64, leapfrog: bool },
    Lattice { lattice: Lattice, omega: f64 },
}

/// A problem ready to be stepped slab by slab.
#[derive(Clone, Debug)]
pub struct GridProblem<'a> {
    inst: &'a ProblemInstance,
    arithmetic: Arithmetic,
    rule: Rule,
    /// points along x, y and z; 1 along an axis the grid does not have
    dims: [usize; 3],
    /// the last axis of the grid, along which it is cut, its points, and the points of one layer
    axis: usize,
    pub layers: usize,
    pub layer: usize,
}

/// The layers of one slab that are in memory, one layer after another.
struct Loaded {
    /// the layer of the grid the first one is, counted on below 0 and beyond the end in a periodic grid
    first: isize,
    count: usize,
    now: Vec<f64>,
    before: Vec<f64>,
    /// room for the next step's values, used again from step to step
    room: Vec<f64>,
}

impl<'a> GridProblem<'a> {
    /// `E_MODE_UNSUPPORTED` for a problem that is not computed in turns, `E_UNSTABLE` for an unstable one.
    pub fn new(pf: &'a ProblemFile, arithmetic: Arithmetic) -> SplitResult<GridProblem<'a>> {
        let (kind, inst) = (pf.kind.as_str(), &pf.instance);
        let no = |why: &str| SplitError::mode_unsupported("parts in turns", format!("a problem computed in turns is heat, wave, vibration or lbm with one value per coefficient: {why}"));
        if !["heat", "wave", "vibration", "lbm"].contains(&kind) {
            return Err(no(&format!("this is {kind:?}")));
        }
        if inst.coefficients.values().any(|c| c.values.is_some()) {
            return Err(no("a coefficient differs from place to place"));
        }
        let template = crate::entries::template_on(kind, inst.grid.len()).ok_or_else(|| no("the grid has another number of axes"))?;
        crate::template::check_stability(&template, inst, false)?;
        crate::template::whole_steps_only(&template, inst)?;
        let rule = if kind == "lbm" {
            let (lattice, tau) = Lattice::of(inst, &unsupported)?;
            Rule::Lattice { lattice, omega: arithmetic.omega(tau) }
        } else {
            Rule::Flux { k: arithmetic.round(coefficient(kind, inst)?), leapfrog: kind != "heat" }
        };
        let g = |a: usize| inst.grid.get(a).copied().unwrap_or(1) as usize;
        let axis = inst.grid.len() - 1;
        let dims = [g(0), g(1), g(2)];
        Ok(GridProblem { inst, arithmetic, rule, dims, axis, layers: dims[axis], layer: dims[..axis].iter().product() })
    }

    /// The problem as an engine needs it; `None` for the lattice Boltzmann method, which engines have no form of.
    #[cold]
    pub fn for_engine(&self) -> Option<Grid> {
        let Rule::Flux { k, leapfrog } = self.rule else { return None };
        let format = match self.arithmetic {
            Arithmetic::F32 => crate::num::Format::F32,
            Arithmetic::F64 => crate::num::Format::F64,
        };
        let beside = |a: usize| if a < self.axis { self.dims[a] } else { 1 };
        Some(Grid { format, axes: self.axis + 1, dims: (beside(0), beside(1)), layers: self.layers, boundary: self.inst.boundary, k, leapfrog })
    }

    /// Values kept per point: 1 for heat, 2 (now and a step before) for wave and vibration, the populations for lbm.
    pub fn kept(&self) -> usize {
        match self.rule {
            Rule::Flux { leapfrog, .. } => 1 + usize::from(leapfrog),
            Rule::Lattice { lattice, .. } => lattice.q,
        }
    }

    /// Values of a point's state in the result.
    pub fn shown(&self) -> usize {
        match self.rule {
            Rule::Flux { .. } => 1,
            Rule::Lattice { lattice, .. } => lattice.q,
        }
    }

    /// Bytes of one layer in a file.
    pub fn layer_bytes(&self) -> u64 {
        (self.layer * self.kept() * 8) as u64
    }

    /// Bytes of memory for computing with `count` layers.
    pub fn memory(&self, count: usize) -> u64 {
        let arrays = match self.rule {
            Rule::Flux { leapfrog, .. } => 2 + usize::from(leapfrog),
            // the populations before, after the collision and after the step
            Rule::Lattice { lattice, .. } => 2 * lattice.q + MOST,
        };
        (arrays * count * self.layer * 8) as u64
    }

    fn periodic(&self) -> bool {
        self.inst.boundary == Boundary::Periodic
    }

    /// The layers loaded for the slab `from..end` with a border of `border`; `whole`: the slab is the grid and has none.
    pub fn loaded(&self, (from, end): (usize, usize), border: usize, whole: bool) -> (isize, usize) {
        let border = if whole { 0 } else { border as isize };
        let (mut a, mut b) = (from as isize - border, end as isize + border);
        if !self.periodic() {
            (a, b) = (a.max(0), b.min(self.layers as isize));
        }
        (a, (b - a) as usize)
    }

    fn is_solid(&self, layer: usize, p: usize) -> bool {
        self.inst.solid.as_ref().is_some_and(|s| s[layer * self.layer + p])
    }

    /// The point next to point `p` of layer `l` (a number in `x`) at the offset `off`: its layer and place in `x`. `None`:
    /// the grid's edge or a solid cell. `whole`: `x` is the whole grid, and a periodic one goes on at its other end.
    #[inline]
    fn beside(&self, x: &Loaded, whole: bool, l: usize, p: usize, off: [i32; 3]) -> Option<(usize, usize)> {
        let mut at = [p % self.dims[0], if self.axis == 2 { p / self.dims[0] } else { 0 }, 0];
        for a in 0..self.axis {
            let (n, to) = (self.dims[a] as isize, at[a] as isize + off[a] as isize);
            if to < 0 || to >= n {
                if !self.periodic() {
                    return None;
                }
            }
            at[a] = to.rem_euclid(n) as usize;
        }
        let q = at[0] + if self.axis == 2 { at[1] * self.dims[0] } else { 0 };
        let mut layer = x.first + l as isize + off[self.axis] as isize;
        let mut there = l as isize + off[self.axis] as isize;
        if layer < 0 || layer >= self.layers as isize {
            if !self.periodic() {
                return None;
            }
            layer = layer.rem_euclid(self.layers as isize);
            if whole {
                there = layer;
            }
        }
        if self.is_solid(layer as usize, q) {
            return None;
        }
        Some((there as usize, q))
    }

    /// One step of the layers `from..end` of `x` (numbers in `x`). `first`: the first step of the run.
    fn step(&self, x: &mut Loaded, (from, end): (usize, usize), whole: bool, first: bool) {
        match self.rule {
            Rule::Flux { k, leapfrog } => self.step_flux(x, (from, end), whole, first, k, leapfrog),
            Rule::Lattice { lattice, omega } => self.step_lattice(x, (from, end), whole, lattice, omega),
        }
    }

    fn step_flux(&self, x: &mut Loaded, (from, end): (usize, usize), whole: bool, first: bool, k: f64, leapfrog: bool) {
        let f = self.arithmetic;
        // the first step of a leapfrog scheme takes half the coefficient
        let k = if leapfrog && first { f.mul(0.5, k) } else { k };
        let fixed = self.inst.boundary == Boundary::Fixed;
        let mut next = std::mem::take(&mut x.room);
        next.clear();
        next.resize(x.now.len(), 0.0);
        for l in from..end {
            let layer = (x.first + l as isize).rem_euclid(self.layers as isize) as usize;
            // away from edges and walls every neighbour is at a fixed distance: whole rows at a time
            let inside = self.inst.solid.is_none() && l > 0 && l + 1 < x.count && layer > 0 && layer + 1 < self.layers;
            let mut p = 0;
            while p < self.layer {
                let nx = self.dims[0];
                let row_inside = self.axis == 1 || self.axis == 2 && p / nx > 0 && p / nx + 1 < self.dims[1];
                if inside && row_inside && p % nx == 1 && nx > 2 {
                    let v = l * self.layer + p;
                    let before = (leapfrog && !first).then(|| &x.before[..]);
                    let strides = [1, nx, self.layer];
                    let strides = if self.axis == 1 { &strides[..2] } else { &strides[..] };
                    match f {
                        Arithmetic::F64 => row(|x| x, k, &x.now, before, strides, v, &mut next[v..v + nx - 2]),
                        Arithmetic::F32 => row(|x| x as f32 as f64, k, &x.now, before, strides, v, &mut next[v..v + nx - 2]),
                    }
                    p += nx - 2;
                    continue;
                }
                let here = p;
                p += 1;
                let p = here;
                if self.is_solid(layer, p) {
                    continue;
                }
                let v = l * self.layer + p;
                let u = x.now[v];
                let mut acc = 0.0;
                for a in 0..=self.axis {
                    // the face to the neighbour below, then the one above
                    let value = |to: i32| -> Option<f64> {
                        let mut off = [0i32; 3];
                        off[a] = to;
                        // (along a periodic axis of one point the neighbour is the point itself: no face)
                        match self.beside(x, whole, l, p, off) {
                            Some(_) if self.dims[a] == 1 => None,
                            Some((m, q)) => Some(x.now[m * self.layer + q]),
                            None => fixed.then_some(0.0),
                        }
                    };
                    let low = value(-1).map_or(0.0, |w| -f.flux(k, w, u));
                    let high = value(1).map_or(0.0, |w| f.flux(k, u, w));
                    acc = f.add(if a == 0 { low } else { f.add(acc, low) }, high);
                }
                next[v] = f.advance(u, (leapfrog && !first).then(|| x.before[v]), acc);
            }
        }
        let now = std::mem::replace(&mut x.now, next);
        x.room = if leapfrog { std::mem::replace(&mut x.before, now) } else { now };
    }

    fn step_lattice(&self, x: &mut Loaded, (from, end): (usize, usize), whole: bool, lat: Lattice, omega: f64) {
        // the collision of every layer that is read, then the streaming
        let (a, b) = if whole { (0, x.count) } else { (from.saturating_sub(1), (end + 1).min(x.count)) };
        let mut after = vec![[0.0; MOST]; (b - a) * self.layer];
        for (i, out) in after.iter_mut().enumerate() {
            let v = a * self.layer + i;
            *out = lat.collide(self.arithmetic, &x.now[v * lat.q..(v + 1) * lat.q], omega);
        }
        let mut next = std::mem::take(&mut x.room);
        next.clear();
        next.resize(x.now.len(), 0.0);
        for l in from..end {
            let layer = (x.first + l as isize).rem_euclid(self.layers as isize) as usize;
            for p in 0..self.layer {
                if self.is_solid(layer, p) {
                    continue;
                }
                let v = l * self.layer + p;
                let own = &after[v - a * self.layer];
                next[v * lat.q] = own[0];
                for i in 1..lat.q {
                    next[v * lat.q + i] = match self.beside(x, whole, l, p, lat.from(i)) {
                        Some((m, q)) => after[(m - a) * self.layer + q][i],
                        None => own[lat.opp(i)],
                    };
                }
            }
        }
        x.room = std::mem::replace(&mut x.now, next);
    }

    /// The state before the first step of the layers `from..end`, as a file holds it.
    #[cold]
    fn start(&self, pf: &ProblemFile, from: usize, end: usize) -> Vec<f64> {
        let grid = &self.inst.grid;
        let mut out = Vec::with_capacity((end - from) * self.layer * self.kept());
        for layer in from..end {
            let first = out.len();
            for p in 0..self.layer {
                let q = layer * self.layer + p;
                let value = match &pf.initial_values {
                    Some(values) => values[q],
                    None => pf.initial.value(grid, [q % self.dims[0], q / self.dims[0] % self.dims[1], q / (self.dims[0] * self.dims[1])]),
                };
                let solid = self.is_solid(layer, p);
                match self.rule {
                    Rule::Flux { .. } => out.push(if solid { 0.0 } else { self.arithmetic.round(value) }),
                    Rule::Lattice { lattice, .. } => {
                        let rho = self.arithmetic.round(1.0 + 0.01 * value);
                        let f = if solid { [0.0; MOST] } else { lattice.at_rest(self.arithmetic, rho) };
                        out.extend_from_slice(&f[..lattice.q]);
                    }
                }
            }
            if let Rule::Flux { leapfrog: true, .. } = self.rule {
                // at rest: the values a step before are the same
                out.extend_from_within(first..);
            }
        }
        out
    }

    /// The layers of a file as they are computed with, and the other way round.
    #[cold]
    fn unpack(&self, first: isize, count: usize, file: Vec<f64>) -> Loaded {
        if !matches!(self.rule, Rule::Flux { leapfrog: true, .. }) {
            return Loaded { first, count, now: file, before: Vec::new(), room: Vec::new() };
        }
        let (mut now, mut before) = (Vec::with_capacity(count * self.layer), Vec::with_capacity(count * self.layer));
        for both in file.chunks(2 * self.layer) {
            now.extend_from_slice(&both[..self.layer]);
            before.extend_from_slice(&both[self.layer..]);
        }
        Loaded { first, count, now, before, room: Vec::new() }
    }

    #[cold]
    fn pack(&self, x: &Loaded, from: usize, end: usize) -> Vec<f64> {
        if !matches!(self.rule, Rule::Flux { leapfrog: true, .. }) {
            let per = self.layer * self.shown();
            return x.now[from * per..end * per].to_vec();
        }
        (from..end).flat_map(|l| [&x.now, &x.before].map(|of| &of[l * self.layer..(l + 1) * self.layer])).flatten().copied().collect()
    }

    /// The steps `step..step + count` of the slab `slab`, whose layers and border are in `x`. Its layers as a file holds them.
    #[cold]
    fn advance(&self, mut x: Loaded, slab: (usize, usize), whole: bool, step: u64, count: u64, engine: Option<&mut Box<dyn GridEngine>>) -> SplitResult<Vec<f64>> {
        let inside = (slab.0 as isize - x.first) as usize;
        let inside = (inside, inside + slab.1 - slab.0);
        if let Some(engine) = engine {
            let layer_of = |l: usize| (x.first + l as isize).rem_euclid(self.layers as isize) as usize;
            let solid: Vec<bool> = if self.inst.solid.is_none() { Vec::new() } else { (0..x.count).flat_map(|l| (0..self.layer).map(move |p| (l, p))).map(|(l, p)| self.is_solid(layer_of(l), p)).collect() };
            let (now, before) = engine.advance(&Slab { first: x.first, count: x.count, whole, keep: inside, now: &x.now, before: &x.before, solid: &solid, step, steps: count })?;
            let kept = (inside.1 - inside.0) * self.layer;
            if now.len() != kept || before.len() != if x.before.is_empty() { 0 } else { kept } {
                return Err(SplitError::bad_input("an engine", "it gave another number of values than it was asked for"));
            }
            let kept = Loaded { first: 0, count: inside.1 - inside.0, now, before, room: Vec::new() };
            return Ok(self.pack(&kept, 0, kept.count));
        }
        for s in 0..count {
            // (at an edge of the grid nothing is missing, so the range does not shrink there)
            let left = (count - 1 - s) as usize;
            let range = if whole { inside } else { (inside.0.saturating_sub(left), (inside.1 + left).min(x.count)) };
            self.step(&mut x, range, whole, step + s == 0);
        }
        Ok(self.pack(&x, inside.0, inside.1))
    }
}

/// The points `first..first + out.len()` of a row, all of whose neighbours are there, `strides` away along each axis: the
/// operations of [`GridProblem::step`] for one point, `r` rounding every result to the number format.
#[inline(always)]
fn row(r: impl Fn(f64) -> f64 + Copy, k: f64, now: &[f64], before: Option<&[f64]>, strides: &[usize], first: usize, out: &mut [f64]) {
    let n = out.len();
    let u = &now[first..first + n];
    let flux = |lo: f64, hi: f64| r(k * r(hi - lo));
    // one axis after another, each a loop over the row that the compiler can do several points of at a time
    for (a, &stride) in strides.iter().enumerate() {
        let (below, above) = (&now[first - stride..first - stride + n], &now[first + stride..first + stride + n]);
        for (((acc, &u), &w), &e) in out.iter_mut().zip(u).zip(below).zip(above) {
            let low = -flux(w, u);
            *acc = r(if a == 0 { low } else { r(*acc + low) } + flux(u, e));
        }
    }
    match before {
        None => out.iter_mut().zip(u).for_each(|(acc, &u)| *acc = r(u + *acc)),
        Some(before) => out.iter_mut().zip(u).zip(&before[first..first + n]).for_each(|((acc, &u), &b)| *acc = r(r(r(2.0 * u) - b) + *acc)),
    }
}

/// The state's file for `parity` in the folder of a run.
fn state_file(dir: &Path, parity: u64) -> PathBuf {
    dir.join(format!("state-{parity}.bin"))
}

#[cold]
fn read_layers(p: &GridProblem<'_>, file: &mut File, path: &Path, (first, count): (isize, usize)) -> SplitResult<Vec<f64>> {
    let io = |e: std::io::Error| SplitError::io(path, &e);
    let per = p.layer_bytes() as usize;
    let mut out = Vec::with_capacity(count * per / 8);
    let mut bytes = vec![0u8; per.clamp(8, 1 << 20) / 8 * 8];
    let mut l = 0;
    while l < count {
        // layers that follow each other in the file are read together
        let layer = (first + l as isize).rem_euclid(p.layers as isize) as usize;
        let together = (count - l).min(p.layers - layer);
        file.seek(SeekFrom::Start((layer * per) as u64)).map_err(io)?;
        let mut left = together * per;
        while left > 0 {
            let n = left.min(bytes.len());
            file.read_exact(&mut bytes[..n]).map_err(io)?;
            out.extend(bytes[..n].chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes"))));
            left -= n;
        }
        l += together;
    }
    Ok(out)
}

#[cold]
fn write_layers(p: &GridProblem<'_>, file: &mut File, path: &Path, layer: usize, x: &[f64]) -> SplitResult<()> {
    let io = |e: std::io::Error| SplitError::io(path, &e);
    file.seek(SeekFrom::Start(layer as u64 * p.layer_bytes())).map_err(io)?;
    let mut bytes = Vec::with_capacity(1 << 20);
    for piece in x.chunks(1 << 17) {
        bytes.clear();
        piece.iter().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
        file.write_all(&bytes).map_err(io)?;
    }
    Ok(())
}

/// How a problem is computed in turns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slabs {
    /// `[device][turn]`: the layers `from..end`. All together are the grid's layers in order.
    pub slabs: Vec<Vec<(usize, usize)>>,
    /// The steps per load.
    pub block: u64,
    /// Load the next slab while the present one is computed.
    pub ahead: bool,
}

impl Slabs {
    /// One device that holds the whole grid.
    pub fn whole(&self) -> bool {
        self.slabs.len() == 1 && self.slabs[0].len() == 1
    }

    pub fn turns(&self) -> usize {
        self.slabs.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// Bytes device `from` sends to device `to` for a round of `count` steps.
    #[cold]
    pub fn sent(&self, p: &GridProblem<'_>, from: usize, to: usize, count: u64) -> u64 {
        self.border(p, from, to, count).len() as u64 * p.layer_bytes()
    }

    /// The layers of device `to`'s borders in a round of `count` steps that are device `from`'s, in order.
    #[cold]
    pub fn border(&self, p: &GridProblem<'_>, from: usize, to: usize, count: u64) -> Vec<usize> {
        let (Some(a), Some(b)) = (self.slabs[from].first().zip(self.slabs[from].last()), self.slabs[to].first().zip(self.slabs[to].last())) else { return Vec::new() };
        let (mine, other) = ((a.0 .0, a.1 .1), (b.0 .0, b.1 .1));
        let (first, n) = p.loaded(other, count as usize, self.whole());
        let border = (first..first + n as isize).filter(|l| *l < other.0 as isize || *l >= other.1 as isize).map(|l| l.rem_euclid(p.layers as isize) as usize);
        let needed: std::collections::BTreeSet<usize> = border.filter(|l| (mine.0..mine.1).contains(l)).collect();
        needed.into_iter().collect()
    }
}

/// What [`run`] gives.
#[derive(Clone, Debug, PartialEq)]
pub struct GridRun {
    /// SHA-256 of the final values, each as its eight bytes, in the order of the units: the hash every run of the problem
    /// prints.
    pub values_sha256: std::string::String,
    /// The final values, if they are few enough to be kept (`most` of [`run`]).
    pub values: Option<Vec<f64>>,
    pub largest: f64,
    pub finite: bool,
    /// `[turn][device]`, over all rounds
    pub spent: Vec<Vec<Spent>>,
    /// bytes sent, `[from * devices + to]`
    pub bytes: Vec<u64>,
    pub rounds: u64,
}

/// Runs the first `steps` steps of the problem, with the state's files in `dir`, which exists and is the run's own.
/// `most`: up to how many final values are given back. `saves`: where the state is saved from time to time (one file,
/// `state`, as the run's own files have it), and the save to go on from. The slabs may be others than those of the run that
/// made the save.
#[cold]
pub fn run(pf: &ProblemFile, arithmetic: Arithmetic, slabs: &Slabs, steps: u64, dir: &Path, most: usize, saves: Option<(&mut Saves, Option<Found>)>) -> SplitResult<GridRun> {
    run_with(pf, arithmetic, slabs, steps, dir, most, saves, &mut [], None)
}

/// [`run`] with `engines`: per device what computes its slabs in place of Dyne's own arithmetic; empty for none.
///
/// With `computers` only the devices that are here are computed. Each computer has the state's files for itself; after a round
/// it sends the layers that the others' borders need in the next one, and writes those it gets into the file that the next
/// round reads. At the end process 0 asks for the slabs of the others; what this gives elsewhere than there is only the times.
#[cold]
#[allow(clippy::too_many_arguments)]
pub fn run_with(pf: &ProblemFile, arithmetic: Arithmetic, slabs: &Slabs, steps: u64, dir: &Path, most: usize, saves: Option<(&mut Saves, Option<Found>)>, engines: &mut [Option<Box<dyn GridEngine>>], mut computers: Option<&mut Computers>) -> SplitResult<GridRun> {
    let p = GridProblem::new(pf, arithmetic)?;
    let nd = slabs.slabs.len();
    let follow = slabs.slabs.iter().flatten().try_fold(0, |at, s| (s.0 == at && s.1 > at).then_some(s.1));
    if follow != Some(p.layers) || slabs.block == 0 || slabs.slabs.iter().any(Vec::is_empty) {
        return Err(SplitError::bad_input("slabs", format!("{:?} are not the grid's {} layers in order", slabs.slabs, p.layers)));
    }
    if !engines.is_empty() && engines.len() != nd {
        return Err(SplitError::bad_input("engines", format!("{} for {nd} devices", engines.len())));
    }
    if computers.is_some() && saves.is_some() {
        return Err(SplitError::mode_unsupported("--save", "a run on several computers is not saved yet"));
    }
    let here: Vec<usize> = computers.as_ref().map_or_else(|| (0..nd).collect(), |c| c.here().to_vec());
    let whole = slabs.whole();
    let (mut saves, found) = saves.map_or((None, None), |(s, f)| (Some(s), f));
    let mut done = found.as_ref().map_or(0, |f| f.done);
    if done > steps {
        return Err(SplitError::bad_input("--resume", format!("the save is after step {done}, and the run has {steps} steps")));
    }
    let mut spent = vec![vec![Spent::default(); nd]; slabs.turns()];
    let create = |parity: u64| -> SplitResult<File> {
        let path = state_file(dir, parity);
        File::create(&path).map_err(|e| SplitError::io(&path, &e))
    };
    if whole && !here.is_empty() {
        let mut last = match &found {
            Some(f) => f.numbers("state")?,
            None => p.start(pf, 0, p.layers),
        };
        if last.len() != p.layers * p.layer * p.kept() {
            return Err(SplitError::bad_input("--resume", "the save's state is of another grid"));
        }
        let mut count = if saves.is_some() { 1 } else { steps - done };
        while done < steps {
            count = count.min(steps - done);
            let started = Instant::now();
            last = p.advance(p.unpack(0, p.layers, last), (0, p.layers), true, done, count, engines.first_mut().and_then(Option::as_mut))?;
            let took = started.elapsed();
            spent[0][0].computing += took.as_secs_f64();
            done += count;
            if let Some(s) = &mut saves {
                if s.due(done) {
                    s.save(done, |file| file("state", &mut |part| part.numbers(last.iter().copied())))?;
                }
                count = s.until_due(done, count, took);
            }
        }
        if let Some(c) = computers.filter(|c| !c.leads()) {
            write_layers(&p, &mut create(0)?, &state_file(dir, 0), 0, &last)?;
            give_slabs(&p, c, &state_file(dir, 0))?;
            return Ok(Result_::new(&p, 0).done(spent, vec![0], 0));
        }
        let mut result = Result_::new(&p, most);
        result.take(&last, 0);
        return Ok(result.done(spent, vec![0], 0));
    }
    let mut file = create(0)?;
    match &found {
        Some(f) => {
            let (from, to) = (f.checked("state")?, state_file(dir, 0));
            if std::fs::metadata(&from).map_err(|e| SplitError::io(&from, &e))?.len() != p.layers as u64 * p.layer_bytes() {
                return Err(SplitError::bad_input("--resume", "the save's state is of another grid"));
            }
            std::fs::copy(&from, &to).map_err(|e| SplitError::io(&to, &e))?;
        }
        None => {
            // (elsewhere only the layers that are read there)
            let near = |d: &usize| {
                let (from, end) = (slabs.slabs[*d][0].0, slabs.slabs[*d].last().map_or(0, |s| s.1));
                let (first, n) = p.loaded((from, end), slabs.block.min(steps) as usize, false);
                (first..first + n as isize).map(|l| l.rem_euclid(p.layers as isize) as usize).collect::<Vec<_>>()
            };
            let needed: std::collections::BTreeSet<usize> = here.iter().flat_map(near).collect();
            for &l in &needed {
                write_layers(&p, &mut file, &state_file(dir, 0), l, &p.start(pf, l, l + 1))?;
            }
            #[cfg(test)]
            if MARK_MISSING.get() > 0 {
                mark_missing(&p, &state_file(dir, 0), |l| needed.contains(&l))?;
            }
        }
    }
    drop((file, create(1)?));
    let mut bytes = vec![0u64; nd * nd];
    let mut round = 0u64;
    while done < steps && !whole {
        let count = slabs.block.min(steps - done);
        let (from, to) = (state_file(dir, round % 2), state_file(dir, 1 - round % 2));
        let results: Vec<SplitResult<Vec<Spent>>> = std::thread::scope(|scope| {
            let (p, from, to) = (&p, &from, &to);
            let threads: Vec<_> = slabs.slabs.iter().zip(engines.iter_mut().map(Option::as_mut).chain(std::iter::repeat_with(|| None))).enumerate().filter(|(d, _)| here.contains(d)).map(|(_, (mine, engine))| scope.spawn(move || round_of(p, mine, slabs.ahead, (from, to), done, count, engine))).collect();
            threads.into_iter().map(|t| t.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
        });
        for (&d, r) in here.iter().zip(results) {
            for (t, s) in r?.into_iter().enumerate() {
                let all = &mut spent[t][d];
                all.loading += s.loading;
                all.exchanging += s.exchanging;
                all.computing += s.computing;
                all.loaded_bytes += s.loaded_bytes;
            }
        }
        for a in 0..nd {
            for b in (0..nd).filter(|&b| b != a) {
                bytes[a * nd + b] += slabs.sent(&p, a, b, count);
            }
        }
        done += count;
        round += 1;
        if let Some(c) = computers.as_deref_mut().filter(|_| done < steps) {
            let started = Instant::now();
            exchange(&p, slabs, c, &state_file(dir, round % 2), slabs.block.min(steps - done))?;
            here.iter().for_each(|&d| spent[slabs.slabs[d].len() - 1][d].waiting += started.elapsed().as_secs_f64());
        }
        if let Some(s) = saves.as_mut().filter(|s| s.due(done)) {
            let state = state_file(dir, round % 2);
            s.save(done, |file| file("state", &mut |part| part.copy(&state)))?;
        }
    }
    let path = state_file(dir, round % 2);
    if let Some(c) = computers {
        if !c.leads() {
            give_slabs(&p, c, &path)?;
            return Ok(Result_::new(&p, 0).done(spent, bytes, round));
        }
        take_slabs(&p, slabs, c, &path)?;
    }
    let mut file = File::open(&path).map_err(|e| SplitError::io(&path, &e))?;
    let mut result = Result_::new(&p, most);
    for l in 0..p.layers {
        result.take(&read_layers(&p, &mut file, &path, (l as isize, 1))?, l);
    }
    Ok(result.done(spent, bytes, round))
}

#[cfg(test)]
std::thread_local! {
    /// For the tests of what a computer may read (issue #636): with 1 or 2, every layer that the devices of this thread's run neither
    /// computed nor were sent is NaN; with 2 the last layer of every message is not taken in either.
    pub(crate) static MARK_MISSING: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Every layer in the file that is not in `have` is NaN ([`MARK_MISSING`]).
#[cfg(test)]
fn mark_missing(p: &GridProblem<'_>, path: &Path, have: impl Fn(usize) -> bool) -> SplitResult<()> {
    let mut file = std::fs::OpenOptions::new().write(true).open(path).map_err(|e| SplitError::io(path, &e))?;
    (0..p.layers).filter(|&l| !have(l)).try_for_each(|l| write_layers(p, &mut file, path, l, &vec![f64::NAN; p.layer * p.kept()]))
}

/// Between two rounds: the layers in the file `path` that the borders of devices on other computers need for the next `count`
/// steps go there, and theirs come. Every computer knows from the slabs which these are.
#[cold]
fn exchange(p: &GridProblem<'_>, slabs: &Slabs, c: &mut Computers, path: &Path, count: u64) -> SplitResult<()> {
    let mut file = std::fs::OpenOptions::new().read(true).write(true).open(path).map_err(|e| SplitError::io(path, &e))?;
    let there: Vec<usize> = (0..slabs.slabs.len()).filter(|d| !c.here().contains(d)).collect();
    let away = c.away();
    for &a in &away.here {
        for &b in &there {
            let mut x = Vec::new();
            for l in slabs.border(p, a, b, count) {
                x.extend(read_layers(p, &mut file, path, (l as isize, 1))?);
            }
            if !x.is_empty() {
                (away.send)(a, b, &x)?;
            }
        }
    }
    let per = p.layer * p.kept();
    #[cfg(test)]
    if MARK_MISSING.get() > 0 {
        mark_missing(p, path, |l| away.here.iter().any(|&d| slabs.slabs[d].iter().any(|s| (s.0..s.1).contains(&l))))?;
    }
    for &b in &there {
        for &a in &away.here {
            let layers = slabs.border(p, b, a, count);
            if layers.is_empty() {
                continue;
            }
            let x = away.receive.get(&(b, a)).and_then(|r| gather(r, layers.len() * per)).filter(|x| x.len() == layers.len() * per);
            let x = x.ok_or_else(|| SplitError::bad_input("computers", "the layers of a border did not come"))?;
            #[cfg(test)]
            let layers = if MARK_MISSING.get() == 2 { layers[..layers.len() - 1].to_vec() } else { layers };
            for (l, x) in layers.into_iter().zip(x.chunks(per)) {
                write_layers(p, &mut file, path, l, x)?;
            }
        }
    }
    Ok(())
}

/// Process 0 asks every other one for its slabs, a few layers at a time, so that no more than these are in memory.
#[cold]
fn take_slabs(p: &GridProblem<'_>, slabs: &Slabs, c: &Computers, path: &Path) -> SplitResult<()> {
    let mut file = std::fs::OpenOptions::new().write(true).open(path).map_err(|e| SplitError::io(path, &e))?;
    let (per, at_once) = (p.layer * p.kept(), ((1usize << 25) as u64 / p.layer_bytes().max(1)).max(1) as usize);
    for (process, _) in c.others() {
        for d in c.devices_of(process) {
            let (mut from, end) = (slabs.slabs[d][0].0, slabs.slabs[d].last().map_or(0, |s| s.1));
            while from < end {
                let n = at_once.min(end - from);
                c.tell(process, &format!("layers {from} {n}"), &[]);
                let x = c.take_values(process, "state")?;
                if x.len() != n * per {
                    return Err(SplitError::bad_input("computers", "another number of layers came than was asked for"));
                }
                write_layers(p, &mut file, path, from, &x)?;
                from += n;
            }
        }
        c.tell(process, "enough", &[]);
    }
    Ok(())
}

#[cold]
fn give_slabs(p: &GridProblem<'_>, c: &Computers, path: &Path) -> SplitResult<()> {
    let mut file = File::open(path).map_err(|e| SplitError::io(path, &e))?;
    loop {
        let (text, _) = c.hear(0)?;
        match text.split(' ').collect::<Vec<_>>()[..] {
            ["enough"] => return Ok(()),
            ["layers", from, n] => {
                let (from, n) = from.parse::<usize>().ok().zip(n.parse::<usize>().ok()).filter(|(a, n)| a.checked_add(*n).is_some_and(|e| e <= p.layers)).ok_or_else(|| SplitError::bad_input("computers", "layers that are not the grid's"))?;
                c.tell_values(0, "state", &read_layers(p, &mut file, path, (from as isize, n))?);
            }
            _ => return Err(SplitError::bad_input("computers", format!("{text:?} came instead of layers"))),
        }
    }
}

/// The slabs of one device in one round of `count` steps from step `step` on.
#[cold]
fn round_of(p: &GridProblem<'_>, mine: &[(usize, usize)], ahead: bool, (from, to): (&Path, &Path), step: u64, count: u64, mut engine: Option<&mut Box<dyn GridEngine>>) -> SplitResult<Vec<Spent>> {
    let load = |slab: (usize, usize)| -> SplitResult<(Loaded, u64, f64)> {
        let started = Instant::now();
        let mut file = File::open(from).map_err(|e| SplitError::io(from, &e))?;
        let (first, n) = p.loaded(slab, count as usize, false);
        let x = p.unpack(first, n, read_layers(p, &mut file, from, (first, n))?);
        Ok((x, n as u64 * p.layer_bytes(), started.elapsed().as_secs_f64()))
    };
    let mut file = std::fs::OpenOptions::new().write(true).open(to).map_err(|e| SplitError::io(to, &e))?;
    let mut out = Vec::new();
    let mut coming: Option<(Loaded, u64, f64)> = None;
    for (t, &slab) in mine.iter().enumerate() {
        let mut spent = Spent::default();
        let started = Instant::now();
        let (x, bytes, seconds) = match coming.take() {
            Some(c) => c,
            None => load(slab)?,
        };
        (spent.loaded_bytes, spent.loading) = (bytes, seconds);
        spent.exchanging = started.elapsed().as_secs_f64();
        let next = mine.get(t + 1).copied().filter(|_| ahead);
        let (result, seconds, arrived) = std::thread::scope(|scope| -> SplitResult<_> {
            let loader = next.map(|slab| scope.spawn(move || load(slab)));
            let started = Instant::now();
            let result = p.advance(x, slab, false, step, count, engine.as_deref_mut())?;
            let seconds = started.elapsed().as_secs_f64();
            let started = Instant::now();
            let arrived = loader.map(|l| l.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).transpose()?;
            Ok((result, seconds, (arrived, started.elapsed().as_secs_f64())))
        })?;
        spent.computing = seconds;
        coming = arrived.0;
        let started = Instant::now();
        write_layers(p, &mut file, to, slab.0, &result)?;
        spent.exchanging += arrived.1 + started.elapsed().as_secs_f64();
        out.push(spent);
    }
    Ok(out)
}

/// The final values as they come, layer by layer.
struct Result_<'a> {
    p: &'a GridProblem<'a>,
    hash: crate::sha256::Sha256,
    values: Option<Vec<f64>>,
    largest: f64,
    finite: bool,
}

impl<'a> Result_<'a> {
    fn new(p: &'a GridProblem<'a>, most: usize) -> Result_<'a> {
        // (more than are given back are not kept until that shows)
        let all = (0..p.layers).map(|l| (0..p.layer).filter(|&q| !p.is_solid(l, q)).count() * p.shown()).sum::<usize>();
        Result_ { p, hash: crate::sha256::Sha256::new(), values: (all <= most).then(|| Vec::with_capacity(all)), largest: 0.0, finite: true }
    }

    /// The layers from `first` on, as a file holds them.
    #[cold]
    fn take(&mut self, file: &[f64], first: usize) {
        let (p, shown) = (self.p, self.p.shown());
        for (l, layer) in file.chunks(p.layer * p.kept()).enumerate() {
            let values: Vec<f64> = layer[..p.layer * shown].chunks(shown).enumerate().filter(|(q, _)| !p.is_solid(first + l, *q)).flat_map(|(_, x)| x).copied().collect();
            self.hash.update(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            for v in &values {
                self.largest = self.largest.max(v.abs());
                self.finite &= v.is_finite();
            }
            if let Some(all) = &mut self.values {
                all.extend(values);
            }
        }
    }

    fn done(self, spent: Vec<Vec<Spent>>, bytes: Vec<u64>, rounds: u64) -> GridRun {
        GridRun { values_sha256: self.hash.finish_hex().to_string(), values: self.values, largest: self.largest, finite: self.finite, spent, bytes, rounds }
    }
}
