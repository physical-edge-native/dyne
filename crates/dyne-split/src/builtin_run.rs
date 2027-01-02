//! Running a built-in solver from an exchange table, with the shared flux of every cut face counted (issue #561).
//!
//! [`run_builtin`] runs `heat`, `wave`, `vibration` or `lbm` for a problem instance from given initial values,
//! either on one device (`table = None`: no splitter is involved) or split as an [`ExchangeTable`] says (a
//! partition plan's: `PartitionPlan::exchange_table`). It returns the state after every step, what went over
//! every directed exchange, and for heat, wave and vibration every shared flux.
//!
//! # The flux form (heat, wave, vibration)
//!
//! Between two neighbouring units there is a **face**, written `(lo, hi)`: `hi` is the neighbour of `lo` in the
//! positive direction of an axis. Its flux is one number,
//!
//! ```text
//! F(lo, hi) = k * (u_hi - u_lo)
//! ```
//!
//! with `k = alpha dt / dx²` (heat), `(c dt / dx)²` (wave) or `k dt² / m` (vibration); in the first step of wave
//! and vibration, from rest, `k / 2`. A unit adds the fluxes of its faces, each with the sign seen from the unit,
//! in a fixed order, axis by axis, the lower face first: `((west + east) + south) + north` in 2D, with
//! `west = -F(lower, v)`, `east = F(v, upper)` and 0.0 for a face that is not there; then `u + acc` (heat) or
//! `(2u - u_prev) + acc` (wave, vibration; `u + acc` in the first step). For heat in 2D with insulated edges this
//! is, operation for operation, the step of `dyne_native::heat2d_k`, Dyne's flux-form heat solver. What one side gains the other loses, to
//! the bit. At the grid's edge: no face (`insulated`), a face to the value 0 (`fixed`), or the face to the far
//! side (`periodic`).
//!
//! When the two units of a face are on different parts, the face's flux is computed **once**, by the owner: the
//! part with the lower number. The other part sends the owner its unit's value (the table's exchange towards the
//! owner); the owner computes `F` and sends it; the other part applies the value it received. It does not compute
//! a flux of its own, and it does not need the owner's values, so the exchange from the owner carries the fluxes
//! (8 bytes per cut face) in place of the values the table lists that way. For a straight cut that is the same
//! number of values; where a unit has two cut faces to the same part it is one more. [`BuiltinRun::measured`] is
//! what was sent. [`BuiltinRun::flux`] records each shared flux as the owner computed it and as the other side
//! applied it.
//!
//! The run on one device ([`run_builtin_single`]) is a plain loop over the grid that computes every face the same
//! way and adds in the same order, without any exchange code; a split run gives its bits.
//!
//! # The lattice Boltzmann method
//!
//! `lbm` is the D3Q19 scheme of `flow3d-core` (BGK, no force) on a 3D grid, and its D2Q9 scheme on a 2D one: a unit
//! holds 19 populations, or 9, starting at the equilibrium of the given density at rest. One step: population `i` of a unit becomes the collided
//! population `i` of its neighbour at `-c_i`; where there is no unit there (the grid's edge with `insulated`, or a
//! solid cell) it becomes the unit's own collided opposite population (bounce-back). Collision is
//! `flow3d_core::post_collision` (2D: `flow3d_core::d2q9`) with `omega = 1 / tau`. A part receives its neighbours'
//! populations of the previous step (152 bytes per unit in 3D and 72 in 2D, half of that in `f32`) and collides them
//! itself. A state is the 19 (9) populations of every unit.
//!
//! # The number format
//!
//! The arithmetic is 64-bit floating point, or 32-bit when all devices of a plan compute in `f32`
//! ([`Arithmetic`], the functions ending in `_in`; [`run_builtin_plan`] takes the format from the plan). The run
//! compared with is then the one on one device in `f32`. What is sent stays 8 bytes per value: the messages carry
//! `f64`, and an `f32` is exactly an `f64`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::SplitError;
use crate::exec::{ExchangeTable, Measured};
use crate::lattice::{Lattice, Populations, MOST};
use crate::rational::Rational;
use crate::template::{Boundary, ProblemInstance};

/// One shared flux at one step: the flux of the cut face `(lo, hi)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FluxRecord {
    /// The step, from 0.
    pub step: u64,
    /// The interface of the partition plan the face belongs to.
    pub interface: usize,
    pub lo: u64,
    pub hi: u64,
    /// The part that computed the flux: the lower-numbered of the two.
    pub owner: usize,
    /// The bits of the flux as the owner computed and sent it.
    pub owner_bits: u64,
    /// The bits of the flux as the other part received and applied it.
    pub receiver_bits: u64,
}

/// The result of [`run_builtin`].
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltinRun {
    /// `states[s]`: the state after step `s + 1`: one value per unit, in unit order (for `lbm`, 19 per unit, on a 2D grid 9).
    pub states: Vec<Vec<f64>>,
    /// Every shared flux of every step (empty for `lbm` and for a run on one device).
    pub flux: Vec<FluxRecord>,
    /// What was sent, one entry per flow of the table, in the table's order.
    pub measured: Vec<Measured>,
}

/// The floating-point format a built-in run computes in (REQ-MAP-3). States, messages and flux records hold `f64`
/// in either case: an `f32` is exactly an `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Arithmetic {
    #[default]
    F64,
    /// Every initial value, coefficient and operation is rounded to the nearest `f32`. For one `+`, `-` or `*` of
    /// two `f32` values, the `f64` operation followed by this rounding gives the bits of the `f32` operation (`f64`
    /// has more than twice the digits), so these are the bits of a device that computes in `f32`.
    F32,
}

impl Arithmetic {
    pub fn name(self) -> &'static str {
        match self {
            Arithmetic::F64 => "f64",
            Arithmetic::F32 => "f32",
        }
    }
    /// Bytes of one value sent between two parts that both compute in this format.
    pub const fn value_bytes(self) -> u64 {
        match self {
            Arithmetic::F64 => 8,
            Arithmetic::F32 => 4,
        }
    }
    /// `x` as the nearest value of the format.
    #[inline]
    pub fn round(self, x: f64) -> f64 {
        match self {
            Arithmetic::F64 => x,
            Arithmetic::F32 => x as f32 as f64,
        }
    }
    #[inline]
    pub(crate) fn add(self, a: f64, b: f64) -> f64 {
        self.round(a + b)
    }
    #[inline]
    pub(crate) fn sub(self, a: f64, b: f64) -> f64 {
        self.round(a - b)
    }
    #[inline]
    pub(crate) fn mul(self, a: f64, b: f64) -> f64 {
        self.round(a * b)
    }
    pub(crate) fn all(self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&v| self.round(v)).collect()
    }
    /// The flux of a face: `k * (hi - lo)`.
    #[inline]
    pub(crate) fn flux(self, k: f64, lo: f64, hi: f64) -> f64 {
        self.mul(k, self.sub(hi, lo))
    }
    /// A unit's new value from the sum of its faces' fluxes; `before`: the value one step earlier of a leapfrog
    /// scheme, `None` for heat and for a leapfrog scheme's first step.
    #[inline]
    pub(crate) fn advance(self, u: f64, before: Option<f64>, acc: f64) -> f64 {
        match before {
            None => self.add(u, acc),
            Some(p) => self.add(self.sub(self.mul(2.0, u), p), acc),
        }
    }
    /// The coefficients rounded to the format.
    pub(crate) fn coefficients(self, mut k: FaceK) -> FaceK {
        for x in k.up.iter_mut().flatten().chain(k.own.iter_mut()) {
            *x = self.round(*x);
        }
        k
    }
    /// `1 / tau`.
    pub(crate) fn omega(self, tau: f64) -> f64 {
        self.round(1.0 / self.round(tau))
    }
}

/// How a flux-form run computes: the flux of a face, and a unit's step from its faces' fluxes. `first`: the first
/// step of the run (a leapfrog scheme takes half its coefficient there).
pub(crate) trait FluxRule {
    /// Bytes of one value or flux sent between two parts.
    fn value_bytes(&self) -> u64 {
        8
    }
    /// The initial value `x` as unit `v` holds it.
    fn start(&self, v: usize, x: f64) -> f64;
    /// The flux of the face above `lo` along `axis`, to `hi`.
    fn face(&self, lo: usize, axis: usize, hi: usize, u_lo: f64, u_hi: f64, first: bool) -> f64;
    /// The flux of a face of `v` on a fixed edge, from the value on its lower side to the one on its upper side.
    fn edge(&self, v: usize, u_lo: f64, u_hi: f64, first: bool) -> f64;
    /// Unit `v` after the step, from its value `u`, the one before (`None`: not used, [`Arithmetic::advance`]) and what
    /// it gains through its faces, axis by axis, the lower one first.
    fn step(&self, v: usize, u: f64, before: Option<f64>, gained: &[f64]) -> f64;
}

/// Every unit in one floating-point format.
struct FloatRule<'a> {
    arithmetic: Arithmetic,
    k: &'a FaceK,
    leapfrog: bool,
}

impl FloatRule<'_> {
    fn of_step(&self, k: f64, first: bool) -> f64 {
        if self.leapfrog && first { self.arithmetic.mul(0.5, k) } else { k }
    }
}

impl FluxRule for FloatRule<'_> {
    fn value_bytes(&self) -> u64 {
        self.arithmetic.value_bytes()
    }
    fn start(&self, _v: usize, x: f64) -> f64 {
        self.arithmetic.round(x)
    }
    fn face(&self, lo: usize, axis: usize, _hi: usize, u_lo: f64, u_hi: f64, first: bool) -> f64 {
        self.arithmetic.flux(self.of_step(self.k.up[lo][axis], first), u_lo, u_hi)
    }
    fn edge(&self, v: usize, u_lo: f64, u_hi: f64, first: bool) -> f64 {
        self.arithmetic.flux(self.of_step(self.k.own[v], first), u_lo, u_hi)
    }
    fn step(&self, _v: usize, u: f64, before: Option<f64>, gained: &[f64]) -> f64 {
        let acc = gained[1..].iter().fold(gained[0], |acc, &g| self.arithmetic.add(acc, g));
        self.arithmetic.advance(u, before, acc)
    }
}

/// What is at a relative position of a grid point.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Nb {
    Unit(usize),
    /// Outside the grid, or a solid cell.
    None,
    /// The unit itself (a periodic axis of one point).
    Itself,
}

pub(crate) struct Grid<'a> {
    pub(crate) inst: &'a ProblemInstance,
    pub(crate) dims: [usize; 3],
    pub(crate) unit_of: &'a [Option<u64>],
    pub(crate) point_of: Vec<usize>,
}

impl Grid<'_> {
    pub(crate) fn nb(&self, v: usize, off: [i32; 3]) -> Nb {
        let p = self.point_of[v];
        let c = [p % self.dims[0], p / self.dims[0] % self.dims[1], p / (self.dims[0] * self.dims[1])];
        let mut q = [0usize; 3];
        for a in 0..3 {
            let n = self.dims[a] as i64;
            let mut x = c[a] as i64 + off[a] as i64;
            if x < 0 || x >= n {
                if self.inst.boundary != Boundary::Periodic {
                    return Nb::None;
                }
                x = x.rem_euclid(n);
            }
            q[a] = x as usize;
        }
        match self.unit_of[q[0] + self.dims[0] * (q[1] + self.dims[1] * q[2])] {
            Some(u) if u as usize == v => Nb::Itself,
            Some(u) => Nb::Unit(u as usize),
            None => Nb::None,
        }
    }
}

pub(crate) fn unsupported(why: &str) -> SplitError {
    SplitError::mode_unsupported("exact", format!("the built-in run has no arithmetic for this problem ({why})"))
}

pub(crate) fn invalid(place: impl Into<String>, reason: impl Into<String>) -> SplitError {
    SplitError::plan_invalid("REQ-EXC-2", place, reason)
}

/// The step's coefficient `k` of a flux-form solver, exactly, then as the nearest `f64`.
pub(crate) fn coefficient(kind: &str, inst: &ProblemInstance) -> Result<f64, SplitError> {
    let coef = |name: &str| -> Result<Rational, SplitError> {
        let c = inst.coefficients.get(name).ok_or_else(|| SplitError::bad_input(format!("[coefficients] {name}"), "this coefficient is required"))?;
        if c.values.is_some() {
            return Err(unsupported("a coefficient given per place"));
        }
        Ok(c.reference)
    };
    let fit = |x: Option<Rational>| x.ok_or_else(|| SplitError::bad_input("problem", "the step's coefficient does not fit an exact 128-bit fraction"));
    let (dt, dx) = (inst.dt, inst.spacing);
    let k = match kind {
        "heat" => fit(coef("alpha")?.checked_mul(dt).and_then(|x| x.checked_div(dx)).and_then(|x| x.checked_div(dx)))?,
        "wave" => {
            let x = fit(coef("c")?.checked_mul(dt).and_then(|x| x.checked_div(dx)))?;
            fit(x.checked_mul(x))?
        }
        _ => {
            let m = coef("m")?;
            fit(coef("k")?.checked_mul(dt).and_then(|x| x.checked_mul(dt)).and_then(|x| x.checked_div(m)))?
        }
    };
    Ok(k.to_f64())
}

/// The step's coefficient of every face of a flux-form solver: `up[v][a]` for the face between unit `v` and its
/// upper neighbour along axis `a`, `own[v]` for a face of `v` to a fixed edge. With a uniform coefficient all are
/// [`coefficient`]. `heat` also takes a coefficient per place: a face's value is the harmonic mean of its two
/// places' (`alpha_face * dt / dx²`, exact, then the nearest `f64`), the same from both sides. A face whose
/// coefficient is zero then (a place that conducts nothing) carries no flux: it adds `0.0`, the coupling graph has
/// no coupling across it, and nothing is exchanged for it.
pub(crate) struct FaceK {
    pub(crate) up: Vec<[f64; 3]>,
    pub(crate) own: Vec<f64>,
    /// The coefficient is given per place: faces of coefficient zero are closed.
    pub(crate) per_place: bool,
}

impl FaceK {
    /// The face above `v` along `a` carries no flux.
    pub(crate) fn closed(&self, v: usize, a: usize) -> bool {
        self.per_place && self.up[v][a] == 0.0
    }
}

/// What is across a face of a unit in the run on one device, with the face's coefficient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Across {
    /// Nothing comes through: no neighbour, or a closed face.
    Nothing,
    /// A fixed edge of value 0.
    Edge(f64),
    Unit(usize, f64),
}

/// The faces of every unit as [`run_builtin_single_in`] computes them: the lower and the upper one of each axis in turn.
pub(crate) fn faces_of(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance) -> Result<Vec<Vec<Across>>, SplitError> {
    let made = crate::entries::builtin(kind, instance)?;
    let n = made.graph.len();
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let mut point_of = vec![0usize; n];
    for (p, u) in made.unit_of[0].iter().enumerate() {
        if let Some(u) = u {
            point_of[*u as usize] = p;
        }
    }
    let grid = Grid { inst: instance, dims: [g(0), g(1), g(2)], unit_of: &made.unit_of[0], point_of };
    let k = arithmetic.coefficients(face_coefficients(kind, instance, &grid, n)?);
    let fixed = instance.boundary == Boundary::Fixed;
    let face = |v: usize, a: usize, up: bool| {
        let mut off = [0i32; 3];
        off[a] = if up { 1 } else { -1 };
        match grid.nb(v, off) {
            Nb::Unit(w) if k.closed(if up { v } else { w }, a) => Across::Nothing,
            Nb::Unit(w) => Across::Unit(w, k.up[if up { v } else { w }][a]),
            Nb::None if fixed => Across::Edge(k.own[v]),
            _ => Across::Nothing,
        }
    };
    Ok((0..n).map(|v| (0..instance.grid.len()).flat_map(|a| [face(v, a, false), face(v, a, true)]).collect()).collect())
}

pub(crate) fn face_coefficients(kind: &str, inst: &ProblemInstance, grid: &Grid<'_>, n: usize) -> Result<FaceK, SplitError> {
    let per_place = match kind {
        "heat" => inst.coefficients.get("alpha").and_then(|c| c.values.as_ref()),
        _ => None,
    };
    let Some(alpha) = per_place else {
        let k = coefficient(kind, inst)?;
        return Ok(FaceK { up: vec![[k; 3]; n], own: vec![k; n], per_place: false });
    };
    let wide = || SplitError::bad_input("problem", "a face's coefficient does not fit an exact 128-bit fraction");
    let dt_dx2 = inst.dt.checked_div(inst.spacing).and_then(|x| x.checked_div(inst.spacing)).ok_or_else(wide)?;
    let k = |a: usize, b: usize| -> Result<f64, SplitError> {
        crate::template::face(alpha[grid.point_of[a]], alpha[grid.point_of[b]]).and_then(|x| x.checked_mul(dt_dx2)).map(|x| x.to_f64()).ok_or_else(wide)
    };
    let mut out = FaceK { up: vec![[0.0; 3]; n], own: vec![0.0; n], per_place: true };
    for v in 0..n {
        out.own[v] = k(v, v)?;
        for a in 0..inst.grid.len() {
            let mut off = [0i32; 3];
            off[a] = 1;
            if let Nb::Unit(w) = grid.nb(v, off) {
                out.up[v][a] = k(v, w)?;
            }
        }
    }
    Ok(out)
}

/// Runs the built-in solver `kind` for `instance` from `initial` (one value per unit, in unit order) for `steps`
/// steps, split as `table` says (`None`: one part and no exchange, through the same code; the independent
/// reference is [`run_builtin_single`]). See the module's description.
///
/// Errors: `E_UNSTABLE` when the problem's stability condition does not hold; `E_BAD_INPUT` for a wrong number of
/// initial values or a missing coefficient; `E_MODE_UNSUPPORTED` for
/// another solver, a coefficient per place (except `heat`'s `alpha`), `lbm` on a grid of one axis or with a `fixed` boundary, and a table
/// with a period other than 1; `E_PLAN_INVALID` when a part needs a value the table does not deliver.
///
/// Heat on an instance with local time steps goes to [`crate::multirate_run`] when places need small steps (then
/// [`BuiltinRun::flux`] is empty); so do [`run_builtin_from`] and [`run_builtin_single`]. The other equations refuse
/// such an instance.
pub fn run_builtin(kind: &str, instance: &ProblemInstance, initial: &[f64], table: Option<&ExchangeTable>, steps: u64) -> Result<BuiltinRun, SplitError> {
    run_builtin_in(Arithmetic::F64, kind, instance, initial, table, steps)
}

/// [`run_builtin`] in the given floating-point format. The reference is [`run_builtin_single_in`] in the same
/// format. In `f32`, heat with places that take small steps is refused (`E_MODE_UNSUPPORTED`).
pub fn run_builtin_in(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance, initial: &[f64], table: Option<&ExchangeTable>, steps: u64) -> Result<BuiltinRun, SplitError> {
    if let Some(run) = with_small_steps(arithmetic, kind, instance, initial, table, steps)? {
        return Ok(run);
    }
    run_started(arithmetic, kind, instance, &Start { values: initial, previous: None, first_step: 0, populations: false }, table, steps)
}

/// What a built-in run needs to go on: the state after some step. A run continued from it gives the bits of the
/// run that was never interrupted (for a roll-back, or a change of plan in the middle of a run).
#[derive(Clone, Debug, PartialEq)]
pub struct BuiltinState {
    /// The number of the next step.
    pub step: u64,
    /// One value per unit (`lbm`: the 19 populations of every unit, on a 2D grid 9).
    pub values: Vec<f64>,
    /// `wave` and `vibration`: the values one step earlier (at step 0: the initial values, at rest). Empty for
    /// `heat` and `lbm`.
    pub previous: Vec<f64>,
}

impl BuiltinState {
    /// The state before the first step, from the initial values (`lbm`: the density per unit, at rest).
    pub fn initial(kind: &str, instance: &ProblemInstance, initial: &[f64]) -> BuiltinState {
        BuiltinState::initial_in(Arithmetic::F64, kind, instance, initial)
    }

    /// [`BuiltinState::initial`] in the given floating-point format.
    pub fn initial_in(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance, initial: &[f64]) -> BuiltinState {
        let initial = &arithmetic.all(initial)[..];
        match kind {
            "lbm" => {
                // (on a grid of one axis, which no run takes, nothing)
                let values = Lattice::for_axes(instance.grid.len()).map_or(Vec::new(), |lat| lat.state(&initial.iter().map(|&rho| lat.at_rest(arithmetic, rho)).collect::<Vec<_>>()));
                BuiltinState { step: 0, values, previous: Vec::new() }
            }
            "heat" => BuiltinState { step: 0, values: initial.to_vec(), previous: Vec::new() },
            _ => BuiltinState { step: 0, values: initial.to_vec(), previous: initial.to_vec() },
        }
    }
}

fn small_steps_in(arithmetic: Arithmetic) -> Result<(), SplitError> {
    match arithmetic {
        Arithmetic::F64 => Ok(()),
        Arithmetic::F32 => Err(unsupported("local time steps are computed in f64 only, and the devices compute in f32")),
    }
}

/// The run of a heat problem in which places need small steps of their own ([`crate::multirate_run`]); `None` for a
/// problem that has none. The small steps begin and end inside one step, so the values after a step are all that a
/// later step needs, as without them.
fn with_small_steps(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance, values: &[f64], table: Option<&ExchangeTable>, steps: u64) -> Result<Option<BuiltinRun>, SplitError> {
    if kind != "heat" || !instance.local_time_steps {
        return Ok(None);
    }
    if crate::template::check_stability(&crate::entries::builtin_template(kind).expect("one of the four"), instance, false)?.max_substeps == 1 {
        return Ok(None);
    }
    small_steps_in(arithmetic)?;
    let run = crate::multirate_run::run_heat_multirate(instance, values, table, steps)?;
    Ok(Some(BuiltinRun { states: run.states, flux: Vec::new(), measured: run.measured }))
}

/// [`run_builtin`] continued: runs the steps `state.step .. state.step + steps` from `state`, under `table` (which
/// may be another table than the one the earlier steps ran under), and returns the run and the state after it.
/// The steps' numbers in the flux records go on from `state.step`.
pub fn run_builtin_from(kind: &str, instance: &ProblemInstance, state: &BuiltinState, table: Option<&ExchangeTable>, steps: u64) -> Result<(BuiltinRun, BuiltinState), SplitError> {
    run_builtin_from_in(Arithmetic::F64, kind, instance, state, table, steps)
}

/// [`run_builtin_from`] in the given floating-point format.
pub fn run_builtin_from_in(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance, state: &BuiltinState, table: Option<&ExchangeTable>, steps: u64) -> Result<(BuiltinRun, BuiltinState), SplitError> {
    let leapfrog = kind == "wave" || kind == "vibration";
    if leapfrog && state.previous.len() != state.values.len() {
        return Err(SplitError::bad_input("state.previous", "wave and vibration need the values one step earlier"));
    }
    let start = Start { values: &state.values, previous: if leapfrog { Some(&state.previous) } else { None }, first_step: state.step, populations: kind == "lbm" };
    let run = match with_small_steps(arithmetic, kind, instance, &state.values, table, steps)? {
        Some(run) => run,
        None => run_started(arithmetic, kind, instance, &start, table, steps)?,
    };
    let n = run.states.len();
    let next = BuiltinState {
        step: state.step + steps,
        values: if n == 0 { state.values.clone() } else { run.states[n - 1].clone() },
        previous: if !leapfrog {
            Vec::new()
        } else if n == 0 {
            state.previous.clone()
        } else if n == 1 {
            state.values.clone()
        } else {
            run.states[n - 2].clone()
        },
    };
    Ok((run, next))
}

/// Where a run starts.
struct Start<'a> {
    values: &'a [f64],
    previous: Option<&'a [f64]>,
    first_step: u64,
    /// `lbm`: `values` are populations, not densities.
    populations: bool,
}

fn run_started(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance, start: &Start<'_>, table: Option<&ExchangeTable>, steps: u64) -> Result<BuiltinRun, SplitError> {
    run_delivering(arithmetic, kind, instance, start, table, steps, &mut |_, _| Ok(true))
}

/// Sends the message of a step over a flow of the table (by its index), and says whether it arrived.
pub type Deliver<'a> = dyn FnMut(usize, u64) -> Result<bool, SplitError> + 'a;

/// [`run_builtin`] with every message in the hands of `deliver`. A receiver has the values of a message only if that says it arrived: a part that
/// needs one that did not stops the run with an error.
pub fn run_builtin_delivering(kind: &str, instance: &ProblemInstance, initial: &[f64], table: &ExchangeTable, steps: u64, deliver: &mut Deliver<'_>) -> Result<BuiltinRun, SplitError> {
    run_delivering(Arithmetic::F64, kind, instance, &Start { values: initial, previous: None, populations: false, first_step: 0 }, Some(table), steps, deliver)
}

fn run_delivering(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance, start: &Start<'_>, table: Option<&ExchangeTable>, steps: u64, deliver: &mut Deliver<'_>) -> Result<BuiltinRun, SplitError> {
    let initial = start.values;
    if !["heat", "wave", "vibration", "lbm"].contains(&kind) {
        return Err(unsupported(&format!("the solver \"{kind}\"")));
    }
    let made = crate::entries::builtin(kind, instance)?;
    // an unstable problem is not run (REQ-ST-2)
    crate::template::check_stability(&crate::entries::builtin_template(kind).expect("one of the four"), instance, false)?;
    crate::template::whole_steps_only(&crate::entries::builtin_template(kind).expect("one of the four"), instance)?;
    let n = made.graph.len();
    let per_unit = if start.populations { Lattice::of(instance, &unsupported)?.0.q } else { 1 };
    if initial.len() != n * per_unit {
        return Err(SplitError::bad_input("initial", format!("{} values for {n} units", initial.len())));
    }
    let single;
    let table = match table {
        Some(t) => t,
        None => {
            single = ExchangeTable { part: vec![0; n], parts: 1, flows: Vec::new(), interval: vec![1; n] };
            &single
        }
    };
    if table.part.len() != n || table.part.iter().any(|&p| p >= table.parts) {
        return Err(invalid("parts", "the table does not give every unit a part"));
    }
    if table.flows.iter().any(|f| f.period_steps != 1) || table.interval.iter().any(|&i| i != 1) {
        return Err(unsupported("an exchange or update period other than every step"));
    }
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let mut point_of = vec![0usize; n];
    for (p, u) in made.unit_of[0].iter().enumerate() {
        if let Some(u) = u {
            point_of[*u as usize] = p;
        }
    }
    let grid = Grid { inst: instance, dims: [g(0), g(1), g(2)], unit_of: &made.unit_of[0], point_of };
    if kind == "lbm" {
        run_lbm(arithmetic, instance, &grid, start, table, steps, deliver)
    } else {
        let k = arithmetic.coefficients(face_coefficients(kind, instance, &grid, n)?);
        let leapfrog = kind != "heat";
        run_flux(&FloatRule { arithmetic, k: &k, leapfrog }, &k, leapfrog, instance, &grid, start, table, steps, deliver)
    }
}

/// [`run_builtin`] for heat with parts in fixed point: one flux per face, computed by the owner in the coarser of
/// the two units' formats and applied by both sides ([`crate::fixed_run`]). The reference is
/// [`crate::fixed_run::MixedDiffusion`] on one device.
#[cfg(feature = "std")]
pub fn run_heat_fixed(model: &crate::fixed_run::MixedDiffusion, instance: &ProblemInstance, initial: &[f64], table: &ExchangeTable, steps: u64) -> Result<BuiltinRun, SplitError> {
    // the checks of the problem and of the table: one step in floating point
    run_builtin("heat", instance, initial, Some(table), steps.min(1))?;
    crate::template::whole_steps_only(&crate::entries::builtin_template("heat").expect("one of the four"), instance)?;
    let made = crate::entries::builtin("heat", instance)?;
    let n = made.graph.len();
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    // (a problem with solid cells or a coefficient per place has no such model: the units are the grid points)
    let grid = Grid { inst: instance, dims: [g(0), g(1), g(2)], unit_of: &made.unit_of[0], point_of: (0..n).collect() };
    let k = face_coefficients("heat", instance, &grid, n)?;
    let run = run_flux(model, &k, false, instance, &grid, &Start { values: initial, previous: None, first_step: 0, populations: false }, table, steps, &mut |_, _| Ok(true))?;
    model.check_states(&run.states)?;
    Ok(run)
}

/// [`run_builtin`] from a partition plan: the exchange table is the plan's, and the plan must have been made for
/// the form this run exchanges in. `heat`, `wave` and `vibration` run in flux form, so every flux interface of the
/// plan must say `exchange.form = flux`; `lbm` exchanges values, so every interface must say `values`. A plan in
/// the other form counts other bytes than the run sends, and stops here with `E_PLAN_INVALID`.
#[cfg(feature = "std")]
pub fn run_builtin_plan(
    kind: &str,
    instance: &ProblemInstance,
    initial: &[f64],
    plan: &crate::plan::PartitionPlan,
    demand: &crate::matching::Demand,
    steps: u64,
) -> Result<BuiltinRun, SplitError> {
    check_form(kind, plan)?;
    let arithmetic = crate::formats::one_float(plan, &format!("the run of \"{kind}\""))?;
    let table = plan.exchange_table(demand)?;
    run_builtin_in(arithmetic, kind, instance, initial, Some(&table), steps)
}

/// The form `kind`'s run exchanges in against the form every interface of `plan` was counted in. (Heat exchanges
/// values in the realtime mode, [`crate::realtime_run`].)
#[cfg(feature = "std")]
pub fn check_form(kind: &str, plan: &crate::plan::PartitionPlan) -> Result<(), SplitError> {
    use crate::plan::Form;
    let runs = if kind == "lbm" || kind == "heat" && plan.mode == "realtime" { Form::Values } else { Form::Flux };
    for i in &plan.interfaces {
        // an interface that is not a flux interface carries values in either form
        let planned = i.exchange.form;
        let is_flux_interface = i.kind == crate::coupling::Kind::Flux;
        if planned != runs && (is_flux_interface || planned == Form::Flux) {
            return Err(SplitError::plan_invalid(
                "REQ-EXC-2",
                format!("interfaces[{}].exchange.form", i.id),
                format!("the plan counts this interface in the form \"{}\" and the run of \"{kind}\" exchanges in the form \"{}\"", planned.name(), runs.name()),
            ));
        }
    }
    Ok(())
}

/// The run on one device as a plain loop over the grid: the reference a split run is compared with. It does not
/// pass through a partitioner, an exchange table or any exchange code; it computes every face's flux
/// `k * (u_hi - u_lo)` and adds them per unit in the order the module's description gives (for `lbm`: collide
/// every unit, then stream). Returns the state after every step, as [`BuiltinRun::states`].
pub fn run_builtin_single(kind: &str, instance: &ProblemInstance, initial: &[f64], steps: u64) -> Result<Vec<Vec<f64>>, SplitError> {
    run_builtin_single_in(Arithmetic::F64, kind, instance, initial, steps)
}

/// [`run_builtin_single`] in the given floating-point format.
pub fn run_builtin_single_in(arithmetic: Arithmetic, kind: &str, instance: &ProblemInstance, initial: &[f64], steps: u64) -> Result<Vec<Vec<f64>>, SplitError> {
    if !["heat", "wave", "vibration", "lbm"].contains(&kind) {
        return Err(unsupported(&format!("the solver \"{kind}\"")));
    }
    let made = crate::entries::builtin(kind, instance)?;
    // an unstable problem is not run (REQ-ST-2)
    let check = crate::template::check_stability(&crate::entries::builtin_template(kind).expect("one of the four"), instance, false)?;
    if kind == "heat" && check.max_substeps > 1 {
        small_steps_in(arithmetic)?;
        return crate::multirate_run::run_heat_multirate_single(instance, initial, steps);
    }
    crate::template::whole_steps_only(&crate::entries::builtin_template(kind).expect("one of the four"), instance)?;
    let n = made.graph.len();
    if initial.len() != n {
        return Err(SplitError::bad_input("initial", format!("{} values for {n} units", initial.len())));
    }
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let mut point_of = vec![0usize; n];
    for (p, u) in made.unit_of[0].iter().enumerate() {
        if let Some(u) = u {
            point_of[*u as usize] = p;
        }
    }
    let grid = Grid { inst: instance, dims: [g(0), g(1), g(2)], unit_of: &made.unit_of[0], point_of };
    let mut states = Vec::with_capacity(steps as usize);
    if kind == "lbm" {
        let (lat, tau) = Lattice::of(instance, &unsupported)?;
        let omega = arithmetic.omega(tau);
        let mut f: Vec<Populations> = initial.iter().map(|&rho| lat.at_rest(arithmetic, rho)).collect();
        for _ in 0..steps {
            let mut post = vec![[0.0f64; MOST]; n];
            for v in 0..n {
                post[v] = lat.collide(arithmetic, &f[v], omega);
            }
            for v in 0..n {
                f[v][0] = post[v][0];
                for i in 1..lat.q {
                    f[v][i] = match grid.nb(v, lat.from(i)) {
                        Nb::Unit(w) => post[w][i],
                        Nb::Itself => post[v][i],
                        Nb::None => post[v][lat.opp(i)],
                    };
                }
            }
            states.push(lat.state(&f));
        }
        return Ok(states);
    }
    let ndim = instance.grid.len();
    let k = arithmetic.coefficients(face_coefficients(kind, instance, &grid, n)?);
    let leapfrog = kind != "heat";
    let fixed = instance.boundary == Boundary::Fixed;
    let mut cur = arithmetic.all(initial);
    let mut prev = cur.clone();
    for step in 0..steps {
        // the first step of a leapfrog scheme takes half the coefficient
        let ks = |x: f64| if leapfrog && step == 0 { arithmetic.mul(0.5, x) } else { x };
        let mut next = vec![0.0f64; n];
        for v in 0..n {
            let u = cur[v];
            let mut acc = 0.0f64;
            for a in 0..ndim {
                let mut off = [0i32; 3];
                off[a] = -1;
                let low = match grid.nb(v, off) {
                    Nb::Unit(w) if k.closed(w, a) => 0.0,
                    Nb::Unit(w) => -arithmetic.flux(ks(k.up[w][a]), cur[w], u),
                    Nb::None if fixed => -arithmetic.flux(ks(k.own[v]), 0.0, u),
                    _ => 0.0,
                };
                off[a] = 1;
                let high = match grid.nb(v, off) {
                    Nb::Unit(_) if k.closed(v, a) => 0.0,
                    Nb::Unit(w) => arithmetic.flux(ks(k.up[v][a]), u, cur[w]),
                    Nb::None if fixed => arithmetic.flux(ks(k.own[v]), u, 0.0),
                    _ => 0.0,
                };
                acc = arithmetic.add(if a == 0 { low } else { arithmetic.add(acc, low) }, high);
            }
            next[v] = arithmetic.advance(u, (leapfrog && step > 0).then(|| prev[v]), acc);
        }
        prev = cur;
        cur = next;
        states.push(cur.clone());
    }
    Ok(states)
}

/// The flow of the table from `from` to `to`, as an index.
pub(crate) fn flow_index(table: &ExchangeTable, from: usize, to: usize) -> Option<usize> {
    table.flows.iter().position(|f| f.from == from && f.to == to)
}

pub(crate) fn empty_measured(table: &ExchangeTable) -> Vec<Measured> {
    table
        .flows
        .iter()
        .map(|f| Measured { interface: f.interface, from: f.from, to: f.to, bytes_per_exchange: 0, values_per_exchange: 0, exchanges: 0, period_steps: 1, bytes: 0 })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_flux<R: FluxRule>(rule: &R, k: &FaceK, leapfrog: bool, inst: &ProblemInstance, grid: &Grid<'_>, start: &Start<'_>, table: &ExchangeTable, steps: u64, deliver: &mut Deliver<'_>) -> Result<BuiltinRun, SplitError> {
    let initial = start.values;
    let n = initial.len();
    let ndim = inst.grid.len();
    let part = &table.part;
    // every unit's upper neighbour along each axis: the faces (v, upper)
    let mut upper = vec![[Nb::None; 3]; n];
    let mut lower = vec![[Nb::None; 3]; n];
    for v in 0..n {
        for a in 0..ndim {
            let mut off = [0i32; 3];
            off[a] = 1;
            upper[v][a] = grid.nb(v, off);
            off[a] = -1;
            lower[v][a] = grid.nb(v, off);
        }
    }
    // the cut faces, in increasing (lo, axis) order: (lo, hi, owner part, other part, interface, value flow, flux flow)
    struct Cut {
        lo: usize,
        axis: usize,
        hi: usize,
        owner: usize,
        other: usize,
        interface: usize,
        /// The table's flow that brings the other side's value to the owner.
        value_flow: usize,
        /// The table's flow from the owner to the other part, which carries the flux.
        flux_flow: usize,
    }
    let mut cuts: Vec<Cut> = Vec::new();
    for lo in 0..n {
        for a in 0..ndim {
            let Nb::Unit(hi) = upper[lo][a] else { continue };
            if part[lo] == part[hi] || k.closed(lo, a) {
                continue;
            }
            let (owner, other) = (part[lo].min(part[hi]), part[lo].max(part[hi]));
            let theirs = if part[lo] == owner { hi } else { lo };
            let place = format!("face ({lo},{hi})");
            let value_flow = flow_index(table, other, owner).filter(|&i| table.flows[i].units.binary_search(&theirs).is_ok()).ok_or_else(|| {
                invalid(place.clone(), format!("part {owner} owns the face's flux and needs the value of unit {theirs}, which the table does not deliver"))
            })?;
            let flux_flow =
                flow_index(table, owner, other).ok_or_else(|| invalid(place, format!("the table has no exchange from part {owner} to part {other} to carry the face's flux")))?;
            cuts.push(Cut { lo, axis: a, hi, owner, other, interface: table.flows[value_flow].interface, value_flow, flux_flow });
        }
    }
    let mut measured = empty_measured(table);
    // per exchange: the values the owner receives (the table's units that way), and the fluxes it sends
    for (i, f) in table.flows.iter().enumerate() {
        let fluxes = cuts.iter().filter(|c| c.flux_flow == i).count() as u64;
        let is_value_flow = cuts.iter().any(|c| c.value_flow == i);
        let values = if fluxes > 0 { fluxes } else if is_value_flow { f.units.len() as u64 } else { 0 };
        measured[i].values_per_exchange = values;
        measured[i].bytes_per_exchange = rule.value_bytes() * values;
    }
    let own = |x: &[f64]| -> Vec<f64> { x.iter().enumerate().map(|(v, &x)| rule.start(v, x)).collect() };
    let mut cur: Vec<f64> = own(initial);
    let mut prev: Vec<f64> = own(start.previous.unwrap_or(initial));
    let mut states = Vec::with_capacity(steps as usize);
    let mut flux_log = Vec::new();
    for step in start.first_step..start.first_step + steps {
        let first = step == 0;
        // 1. the values the owners need arrive: halo[part][unit]
        let mut halo: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); table.parts];
        let mut arrived = vec![false; table.flows.len()];
        for (i, f) in table.flows.iter().enumerate() {
            if measured[i].values_per_exchange == 0 {
                continue;
            }
            arrived[i] = deliver(i, step)?;
            if arrived[i] && cuts.iter().any(|c| c.value_flow == i) && !cuts.iter().any(|c| c.flux_flow == i) {
                for &u in &f.units {
                    halo[f.to].insert(u, cur[u]);
                }
            }
            measured[i].exchanges += 1;
            measured[i].bytes += measured[i].bytes_per_exchange;
        }
        // 2. every owner computes its cut faces' fluxes and writes them into the message of its exchange with
        //    the other part; the other part reads its fluxes from the bytes it received
        let mut sent: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut wire: Vec<Vec<u8>> = vec![Vec::new(); table.flows.len()];
        let first_record = flux_log.len();
        for c in &cuts {
            let read = |u: usize| -> Result<f64, SplitError> {
                if part[u] == c.owner {
                    Ok(cur[u])
                } else {
                    halo[c.owner].get(&u).copied().ok_or_else(|| invalid(format!("face ({},{})", c.lo, c.hi), "the owner did not receive the other side's value in this step"))
                }
            };
            let f = rule.face(c.lo, c.axis, c.hi, read(c.lo)?, read(c.hi)?, first);
            sent.insert((c.lo, c.hi), f);
            wire[c.flux_flow].extend_from_slice(&f.to_le_bytes());
            // what the other side applied is written when it applies it; until then it is not the owner's value
            flux_log.push(FluxRecord {
                step,
                interface: c.interface,
                lo: c.lo as u64,
                hi: c.hi as u64,
                owner: c.owner,
                owner_bits: f.to_bits(),
                receiver_bits: !f.to_bits(),
            });
        }
        // the other parts decode their messages: the fluxes of a flow come in the order of its cut faces
        let mut received: BTreeMap<(usize, usize), (f64, usize)> = BTreeMap::new();
        let mut offset = vec![0usize; table.flows.len()];
        for (k, c) in cuts.iter().enumerate() {
            if !arrived[c.flux_flow] {
                return Err(invalid(format!("face ({},{})", c.lo, c.hi), format!("part {} did not receive the face's flux of step {step} from part {}", c.other, c.owner)));
            }
            let at = offset[c.flux_flow];
            offset[c.flux_flow] += 8;
            let mut b = [0u8; 8];
            b.copy_from_slice(&wire[c.flux_flow][at..at + 8]);
            received.insert((c.lo, c.hi), (f64::from_le_bytes(b), first_record + k));
        }
        let mut applied: Vec<(usize, u64)> = Vec::new();
        // 3. every unit adds its faces' fluxes: a face inside the part is computed there, a cut face is the
        //    owner's value (computed by the unit's part if it is the owner, received otherwise)
        let mut face = |lo: usize, hi: usize, a: usize, me: usize| -> f64 {
            if part[lo] == part[hi] {
                rule.face(lo, a, hi, cur[lo], cur[hi], first)
            } else if part[me] == part[lo].min(part[hi]) {
                sent[&(lo, hi)]
            } else {
                let (f, record) = received[&(lo, hi)];
                applied.push((record, f.to_bits()));
                f
            }
        };
        let mut next = vec![0.0f64; n];
        for v in 0..n {
            let u = cur[v];
            let mut gained = [0.0f64; 6];
            for a in 0..ndim {
                let low = match lower[v][a] {
                    Nb::Unit(w) if k.closed(w, a) => 0.0,
                    Nb::Unit(w) => -face(w, v, a, v),
                    Nb::None if inst.boundary == Boundary::Fixed => -rule.edge(v, 0.0, u, first),
                    _ => 0.0,
                };
                let high = match upper[v][a] {
                    Nb::Unit(_) if k.closed(v, a) => 0.0,
                    Nb::Unit(w) => face(v, w, a, v),
                    Nb::None if inst.boundary == Boundary::Fixed => rule.edge(v, u, 0.0, first),
                    _ => 0.0,
                };
                (gained[2 * a], gained[2 * a + 1]) = (low, high);
            }
            next[v] = rule.step(v, u, (leapfrog && step > 0).then(|| prev[v]), &gained[..2 * ndim]);
        }
        for (record, bits) in applied {
            flux_log[record].receiver_bits = bits;
        }
        prev = cur;
        cur = next;
        states.push(cur.clone());
    }
    Ok(BuiltinRun { states, flux: flux_log, measured })
}

fn run_lbm(arithmetic: Arithmetic, inst: &ProblemInstance, grid: &Grid<'_>, start: &Start<'_>, table: &ExchangeTable, steps: u64, deliver: &mut Deliver<'_>) -> Result<BuiltinRun, SplitError> {
    let initial = start.values;
    let (lat, tau) = Lattice::of(inst, &unsupported)?;
    let omega = arithmetic.omega(tau);
    let n = if start.populations { initial.len() / lat.q } else { initial.len() };
    let part = &table.part;
    // the source of every population: the unit at -c_i
    let source: Vec<Vec<Nb>> = (0..n).map(|v| (0..lat.q).map(|i| if i == 0 { Nb::Itself } else { grid.nb(v, lat.from(i)) }).collect()).collect();
    let mut f: Vec<Populations> = if start.populations {
        (0..n).map(|v| lat.of_cell(initial, v).map(|x| arithmetic.round(x))).collect()
    } else {
        initial.iter().map(|&rho| lat.at_rest(arithmetic, rho)).collect()
    };
    let mut measured = empty_measured(table);
    for (i, fl) in table.flows.iter().enumerate() {
        measured[i].values_per_exchange = (fl.units.len() * lat.q) as u64;
        measured[i].bytes_per_exchange = (fl.units.len() * lat.q) as u64 * arithmetic.value_bytes();
    }
    let collide = |pop: &Populations| lat.collide(arithmetic, pop, omega);
    let mut states = Vec::with_capacity(steps as usize);
    for step in start.first_step..start.first_step + steps {
        // 1. every part receives its neighbours' populations and collides them itself
        let mut halo: Vec<BTreeMap<usize, Populations>> = vec![BTreeMap::new(); table.parts];
        for (i, fl) in table.flows.iter().enumerate() {
            let arrived = deliver(i, step)?;
            for &u in fl.units.iter().filter(|_| arrived) {
                halo[fl.to].insert(u, collide(&f[u]));
            }
            measured[i].exchanges += 1;
            measured[i].bytes += measured[i].bytes_per_exchange;
        }
        let own: Vec<Populations> = f.iter().map(collide).collect();
        // 2. streaming
        let mut next = vec![[0.0f64; MOST]; n];
        for v in 0..n {
            for i in 0..lat.q {
                next[v][i] = match source[v][i] {
                    Nb::Itself => own[v][i],
                    Nb::None => own[v][lat.opp(i)],
                    Nb::Unit(w) if part[w] == part[v] => own[w][i],
                    Nb::Unit(w) => match halo[part[v]].get(&w) {
                        Some(pop) => pop[i],
                        None => return Err(invalid(format!("unit {v}"), format!("it reads unit {w} of another part, which the table does not deliver"))),
                    },
                };
            }
        }
        f = next;
        states.push(lat.state(&f));
    }
    Ok(BuiltinRun { states, flux: Vec::new(), measured })
}
