//! The arithmetic of the equations a problem file can name, vertex by vertex (issue #561).
//!
//! [`GridSolver`] is a [`VertexModel`] for a [`ProblemFile`]: it runs on the problem of the file's own coupling
//! graph (`file.graph()?.graph.to_problem()`), under any split, and reads exactly the inputs that graph has. A
//! unit's update depends only on the unit, the step and its inputs, so every split gives the bits of one device.
//!
//! The steps, with `u` the unit's value, in 1 to 3 dimensions. Sums run in a fixed order: axis by axis, the lower
//! neighbour first, then the diagonals, then the far points.
//!
//! | `kind` | one step |
//! |---|---|
//! | `heat` | `u + r * sum(nb - u)`, `r = alpha dt / dx²` |
//! | `wave` | `2u - u_prev + s * sum(nb - u)`, `s = (c dt / dx)²`; the first step, from rest, `u + s/2 * sum(nb - u)` |
//! | `vibration` | as `wave` with `s = k dt² / m` |
//! | `anisotropic_diffusion` | `u + sum over axes a of r_a * ((lower - u) + (upper - u))`, `r_a = alpha_a dt / dx²` |
//! | `advection_upwind` | `u - sum over axes a of C_a * (u - upstream_a)`, `C_a = u_a dt / dx` |
//! | `fourth_order` | `u - K * (-4d * sum(near - u) + 2 * sum(diagonal - u) + sum(far - u))`, `K = kappa dt / dx⁴`: the square of the discrete Laplacian |
//! | `one_way_pair` | source: in the last step of every `source_every` steps (steps `s` with `(s + 1) % source_every == 0`, the executor's convention for update intervals) a heat step with `r = source_every * alpha_source dt / dx²`, else unchanged; driven: `u + r * sum(nb - u) + gamma dt * source` |
//!
//! Outside the grid a neighbour is the unit's own value (`insulated`), 0 (`fixed`) or the far side (`periodic`).
//! A term whose coefficient is exactly zero is left out, as its coupling is left out of the graph.
//!
//! Not here: `lbm` (its arithmetic is in dyne-native), `poisson` (solved by iteration with
//! [`crate::global::solve_plan`]; [`poisson_rhs`] gives its right-hand side from a problem file), coefficients per
//! place and solid cells. [`GridSolver::new`] stops with `E_MODE_UNSUPPORTED` for those.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::vec::Vec;

use crate::builtin_run::Arithmetic;
use crate::error::SplitError;
use crate::exec::VertexModel;
use crate::problem_file::ProblemFile;
use crate::rational::Rational;
use crate::template::Boundary;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Diffusion with a coefficient per axis (heat: the same on all).
    Diffusion,
    /// Leapfrog (wave, vibration).
    Leapfrog,
    Upwind,
    FourthOrder,
    /// Field 0 the source, field 1 driven.
    Pair,
}

/// The explicit step of a problem file's equation. See the module's description.
#[derive(Clone, Debug)]
pub struct GridSolver {
    step: Step,
    dims: [usize; 3],
    ndim: usize,
    boundary: Boundary,
    /// The values before the first step, one per grid point.
    initial: Vec<f64>,
    /// Per axis: `r_a`, `s` or `C_a`; for the fourth-order step `K` in `k[0]`; for the pair the driven field's `r`.
    k: [f64; 3],
    /// Upwind: the upstream neighbour is the upper one (the flow runs in the negative direction).
    flow_negative: [bool; 3],
    /// The pair: the source's `r`, its interval, and `gamma dt`.
    source_r: f64,
    source_every: u64,
    drive: f64,
    /// The floating-point format of every unit.
    arithmetic: Arithmetic,
}

fn unsupported(why: &str) -> SplitError {
    SplitError::mode_unsupported("exact", format!("there is no arithmetic for this problem ({why}); its plan can still be made"))
}

impl GridSolver {
    /// The solver of `file`. `E_UNSTABLE` when a stability condition of the equation does not hold; `E_MODE_UNSUPPORTED` for `lbm`, `poisson`, coefficients per place and solid cells;
    /// `E_BAD_INPUT` for a missing coefficient.
    pub fn new(file: &ProblemFile) -> Result<GridSolver, SplitError> {
        let inst = &file.instance;
        // an unstable problem is not run (REQ-ST-2)
        crate::template::check_stability(&file.template(), inst, false)?;
        crate::template::whole_steps_only(&file.template(), inst)?;
        if !file.velocity_schedule.entries.is_empty() {
            return Err(unsupported("a velocity that changes during the run (flow_run runs it)"));
        }
        if inst.solid.is_some() {
            return Err(unsupported("solid cells"));
        }
        let ndim = inst.grid.len();
        let coef = |name: &str| -> Result<Rational, SplitError> {
            let c = inst.coefficients.get(name).ok_or_else(|| SplitError::bad_input(format!("[coefficients] {name}"), "this coefficient is required"))?;
            if c.values.is_some() {
                return Err(unsupported("a coefficient given per place"));
            }
            Ok(c.reference)
        };
        let fit = |x: Option<Rational>| x.ok_or_else(|| SplitError::bad_input("problem", "the step's coefficient does not fit an exact 128-bit fraction"));
        // exactly, then the nearest f64
        let over_dx = |x: Rational, times: u32| -> Result<Rational, SplitError> {
            let mut x = Some(x);
            for _ in 0..times {
                x = x.and_then(|v| v.checked_div(inst.spacing));
            }
            fit(x)
        };
        let diffusion = |name: &str| -> Result<f64, SplitError> { Ok(over_dx(fit(coef(name)?.checked_mul(inst.dt))?, 2)?.to_f64()) };
        let mut s = GridSolver {
            step: Step::Diffusion,
            dims: [0; 3],
            ndim,
            boundary: inst.boundary,
            initial: file.initial_state()?,
            k: [0.0; 3],
            flow_negative: inst.flow_negative,
            source_r: 0.0,
            source_every: file.source_every.max(1) as u64,
            drive: 0.0,
            arithmetic: Arithmetic::F64,
        };
        for a in 0..3 {
            s.dims[a] = inst.grid.get(a).copied().unwrap_or(1) as usize;
        }
        const AXES: [&str; 3] = ["x", "y", "z"];
        match file.kind.as_str() {
            "heat" => s.k = [diffusion("alpha")?; 3],
            "anisotropic_diffusion" => {
                for a in 0..ndim {
                    s.k[a] = diffusion(&format!("alpha_{}", AXES[a]))?;
                }
            }
            "wave" => {
                let x = over_dx(fit(coef("c")?.checked_mul(inst.dt))?, 1)?;
                s.step = Step::Leapfrog;
                s.k = [fit(x.checked_mul(x))?.to_f64(); 3];
            }
            "vibration" => {
                let x = fit(coef("k")?.checked_mul(inst.dt).and_then(|v| v.checked_mul(inst.dt)).and_then(|v| v.checked_div(coef("m").ok()?)))?;
                coef("m")?;
                s.step = Step::Leapfrog;
                s.k = [x.to_f64(); 3];
            }
            "advection_upwind" => {
                s.step = Step::Upwind;
                for a in 0..ndim {
                    s.k[a] = over_dx(fit(coef(&format!("u_{}", AXES[a]))?.checked_mul(inst.dt))?, 1)?.to_f64();
                }
            }
            "fourth_order" => {
                s.step = Step::FourthOrder;
                s.k = [over_dx(fit(coef("kappa")?.checked_mul(inst.dt))?, 4)?.to_f64(); 3];
            }
            "one_way_pair" => {
                s.step = Step::Pair;
                s.k = [diffusion("alpha")?; 3];
                let every = Rational::from_int(s.source_every);
                s.source_r = over_dx(fit(coef("alpha_source")?.checked_mul(inst.dt).and_then(|v| v.checked_mul(every)))?, 2)?.to_f64();
                s.drive = fit(coef("gamma")?.checked_mul(inst.dt))?.to_f64();
            }
            other => return Err(unsupported(&format!("the equation \"{other}\""))),
        }
        Ok(s)
    }

    /// The same step in the format `arithmetic`: the initial values, the coefficients and every operation are
    /// rounded to it.
    pub fn in_arithmetic(mut self, arithmetic: Arithmetic) -> GridSolver {
        let r = |x: f64| arithmetic.round(x);
        self.initial = arithmetic.all(&self.initial);
        self.k = self.k.map(r);
        self.source_r = r(self.source_r);
        self.drive = r(self.drive);
        self.arithmetic = arithmetic;
        self
    }

    /// Transport by a flow: every cell with each of its upstream neighbours and the share of the neighbour's value that
    /// comes from there in a step, `(cell, upstream, share)`, in increasing order. Empty for another equation.
    #[cfg(feature = "std")]
    pub(crate) fn upstream(&self) -> Vec<(usize, usize, f64)> {
        let Some((k, negative)) = self.per_axis().filter(|_| self.step == Step::Upwind) else { return Vec::new() };
        let mut out = Vec::new();
        for v in 0..self.points() {
            for a in (0..self.ndim).filter(|&a| k[a] != 0.0) {
                let mut off = [0i32; 3];
                off[a] = if negative[a] { 1 } else { -1 };
                let up = core::cell::Cell::new(None);
                self.at(0, self.coords(v), off, 0.0, &|q| {
                    up.set(Some(q));
                    0.0
                });
                out.extend(up.get().map(|up| (v, up, k[a])));
            }
        }
        out
    }

    /// The coefficients per axis, `C_a` of a flow, `r_a` of diffusion or the fourth-order step's `K` on each, and whether the flow runs towards lower indices;
    /// `None` for the other equations.
    #[cfg(feature = "std")]
    pub(crate) fn per_axis(&self) -> Option<([f64; 3], [bool; 3])> {
        matches!(self.step, Step::Upwind | Step::Diffusion | Step::FourthOrder).then_some((self.k, self.flow_negative))
    }

    /// A field that drives another one: the driven field's `r`, the source's, its interval, and `gamma dt`.
    #[cfg(feature = "std")]
    pub(crate) fn pair(&self) -> Option<(f64, f64, u64, f64)> {
        (self.step == Step::Pair).then_some((self.k[0], self.source_r, self.source_every, self.drive))
    }

    /// Grid points of one field.
    fn points(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    fn coords(&self, p: usize) -> [usize; 3] {
        [p % self.dims[0], p / self.dims[0] % self.dims[1], p / (self.dims[0] * self.dims[1])]
    }

    /// The value at the grid point `c + off` of the field that starts at unit `base`: an input, or what the
    /// boundary gives outside the grid (`own` when insulated).
    fn at(&self, base: usize, c: [usize; 3], off: [i32; 3], own: f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let mut q = [0usize; 3];
        for a in 0..3 {
            let n = self.dims[a] as i64;
            let mut x = c[a] as i64 + off[a] as i64;
            if x < 0 || x >= n {
                match self.boundary {
                    Boundary::Insulated => return own,
                    Boundary::Fixed => return 0.0,
                    Boundary::Periodic => x = x.rem_euclid(n),
                }
            }
            q[a] = x as usize;
        }
        if q == c {
            return own; // a periodic axis that wraps onto the unit itself
        }
        input(base + q[0] + self.dims[0] * (q[1] + self.dims[1] * q[2]))
    }

    /// `sum over axes of r_a * ((lower - u) + (upper - u))`, leaving out the axes whose `r_a` is zero.
    fn diffuse(&self, r: [f64; 3], base: usize, c: [usize; 3], u: f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let f = self.arithmetic;
        let mut total = 0.0;
        for a in 0..self.ndim {
            if r[a] == 0.0 {
                continue;
            }
            let mut off = [0i32; 3];
            off[a] = -1;
            let lower = self.at(base, c, off, u, input);
            off[a] = 1;
            let upper = self.at(base, c, off, u, input);
            total = f.add(total, f.mul(r[a], f.add(f.sub(lower, u), f.sub(upper, u))));
        }
        total
    }
}

impl VertexModel for GridSolver {
    /// The current and the previous value.
    type State = (f64, f64);

    fn init(&self, v: usize) -> (f64, f64) {
        (self.initial[v % self.points()], 0.0)
    }

    fn value(&self, _v: usize, s: &(f64, f64)) -> f64 {
        s.0
    }

    fn update(&self, v: usize, step: u64, own: &(f64, f64), input: &dyn Fn(usize) -> f64) -> (f64, f64) {
        let f = self.arithmetic;
        let u = own.0;
        let n = self.points();
        let (field, p) = (v / n, v % n);
        let c = self.coords(p);
        let base = field * n;
        let new = match self.step {
            Step::Diffusion => f.add(u, self.diffuse(self.k, base, c, u, input)),
            Step::Leapfrog => {
                if self.k[0] == 0.0 {
                    u
                } else {
                    // the same coefficient on every axis: one sum, then one product
                    let sum = self.diffuse([1.0; 3], base, c, u, input);
                    if step == 0 {
                        f.add(u, f.mul(f.mul(0.5, self.k[0]), sum))
                    } else {
                        f.add(f.sub(f.mul(2.0, u), own.1), f.mul(self.k[0], sum))
                    }
                }
            }
            Step::Upwind => {
                let mut total = 0.0;
                for a in 0..self.ndim {
                    if self.k[a] == 0.0 {
                        continue;
                    }
                    let mut off = [0i32; 3];
                    off[a] = if self.flow_negative[a] { 1 } else { -1 };
                    total = f.add(total, f.mul(self.k[a], f.sub(u, self.at(base, c, off, u, input))));
                }
                f.sub(u, total)
            }
            Step::FourthOrder => {
                if self.k[0] == 0.0 {
                    u
                } else {
                    let near = self.diffuse([1.0; 3], base, c, u, input);
                    let mut diagonal = 0.0;
                    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                        if b >= self.ndim {
                            continue;
                        }
                        for (sa, sb) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                            let mut off = [0i32; 3];
                            off[a] = sa;
                            off[b] = sb;
                            diagonal = f.add(diagonal, f.sub(self.at(base, c, off, u, input), u));
                        }
                    }
                    let mut far = 0.0;
                    for a in 0..self.ndim {
                        for sign in [-2, 2] {
                            let mut off = [0i32; 3];
                            off[a] = sign;
                            far = f.add(far, f.sub(self.at(base, c, off, u, input), u));
                        }
                    }
                    let sum = f.add(f.add(f.mul(-4.0 * self.ndim as f64, near), f.mul(2.0, diagonal)), far);
                    f.sub(u, f.mul(self.k[0], sum))
                }
            }
            Step::Pair => {
                if field == 0 {
                    // the last step of each period, as the executor's update intervals count them
                    if (step + 1) % self.source_every == 0 {
                        f.add(u, self.diffuse([self.source_r; 3], base, c, u, input))
                    } else {
                        u
                    }
                } else {
                    let heat = f.add(u, self.diffuse(self.k, base, c, u, input));
                    if self.drive == 0.0 {
                        heat
                    } else {
                        // the source's unit at the same grid point
                        f.add(heat, f.mul(self.drive, input(p)))
                    }
                }
            }
        };
        (new, u)
    }
}

/// The right-hand side of a `poisson` problem file for [`crate::global::solve_plan`] and
/// [`crate::global::solve_single`], which solve `u_i - sum w_ij u_j = c_i`: `c_i = dx² f_i / (2 d)`, with `f` the
/// file's initial values (for this equation they are the source term): the values of its `[initial] file` when
/// one was loaded, its pattern otherwise.
pub fn poisson_rhs(file: &ProblemFile) -> Vec<f64> {
    let inst = &file.instance;
    if let Some(f) = &file.initial_values {
        return poisson_constants(inst, f);
    }
    let g = |a: usize| inst.grid.get(a).copied().unwrap_or(1) as usize;
    let dims = [g(0), g(1), g(2)];
    let f: Vec<f64> = (0..dims[0] * dims[1] * dims[2]).map(|p| file.initial.value(&inst.grid, [p % dims[0], p / dims[0] % dims[1], p / (dims[0] * dims[1])])).collect();
    poisson_constants(inst, &f)
}

/// An upper estimate of the condition number of the system the Poisson iteration solves, `u_i - sum w_ij u_j = c_i`
/// with weights `1 / (2 d)` on a grid of `grid` points per axis and the value 0 outside. The eigenvalues are
/// `1 - (1/d) sum_a cos(k_a pi / (n_a + 1))`: the smallest, `l`, has every `k_a = 1`, the largest is `2 - l`. `l` is
/// estimated from below by `1 - cos x >= x²/2 - x⁴/24` and `pi² > 9.8696`. Without some of the points (solid cells)
/// the eigenvalues stay between these two. `None` for a grid too large for the 128-bit numbers used.
pub fn poisson_condition(grid: &[u32]) -> Option<crate::rational::Rational> {
    const ONE: u128 = 1_000_000_000_000_000_000;
    const PI_SQUARED: u128 = 98_696; // in units of 1/10000
    let mut sum = 0u128; // the sum of the axes' terms, in units of 1/ONE, rounded down
    for &n in grid {
        let m2 = (u128::from(n) + 1).pow(2);
        let num = PI_SQUARED.checked_mul(m2.checked_mul(120_000)?.checked_sub(PI_SQUARED)?)?;
        sum += num.checked_mul(ONE)? / m2.checked_pow(2)?.checked_mul(2_400_000_000)?;
    }
    if sum == 0 {
        return None;
    }
    crate::rational::Rational::new((2 * ONE * grid.len() as u128).checked_sub(sum)?, sum)
}

/// The constants `c_i = dx² f_i / (2 d)` of the iteration `u_i = c_i + sum w_ij u_j` for `-laplace(u) = f` on
/// `instance`'s grid (`d` dimensions, spacing `dx`), from the source term `f` at every grid point: what
/// [`crate::global::solve_plan`] takes as `rhs`. (Passing `f` itself solves for a source `2 d / dx²` times as
/// large.)
pub fn poisson_constants(instance: &crate::template::ProblemInstance, f: &[f64]) -> Vec<f64> {
    let dx = instance.spacing.to_f64();
    let scale = dx * dx / (2.0 * instance.grid.len() as f64);
    f.iter().map(|x| scale * x).collect()
}

/// Whether the constants of the Poisson iteration can stand for the source term of `file`. They are `dx² f / (2 d)`, and
/// for a very small or very large spacing or source that is 0 or not finite although the source is neither: a solve of
/// them would give a wrong answer without a sign of it. Every run of a Poisson problem asks this first; what the
/// devices' own format can hold is asked by the solve itself.
#[cfg(feature = "std")]
pub fn check_poisson_source(file: &ProblemFile) -> Result<(), SplitError> {
    let source = file.initial_state().map_err(|e| SplitError::bad_input(e.place.clone(), e.reason.clone()))?;
    check_source(&file.instance, &source)
}

#[cfg(feature = "std")]
fn check_source(instance: &crate::template::ProblemInstance, source: &[f64]) -> Result<(), SplitError> {
    let of = |v: &[f64]| crate::norm::largest(v.iter().copied());
    let (largest, constants) = (of(source), of(&poisson_constants(instance, source)));
    if largest != 0.0 && !(constants >= f64::MIN_POSITIVE && constants.is_finite()) {
        return Err(SplitError::bad_input("[problem] spacing", format!("spacing² times the source, divided by twice the number of axes, is {constants:e} at its largest (spacing {:e}, largest source {largest:e}): a 64-bit number cannot hold it in full, so choose other units", instance.spacing.to_f64())));
    }
    Ok(())
}

/// Solves `-laplace(u) = f` on `instance`'s grid as `plan` says, from the source term at every grid point: the
/// checked way to [`crate::global::solve_plan`], which sees only the graph. In the graph an edge that is kept at 0
/// and an insulated edge look the same (no coupling leaves the grid), and the solve treats both as 0 outside; so
/// a problem with another boundary than `fixed`, or with solid cells, is `E_MODE_UNSUPPORTED` here.
#[cfg(feature = "std")]
pub fn solve_poisson(instance: &crate::template::ProblemInstance, demand: &crate::matching::Demand, plan: &crate::plan::PartitionPlan, source: &[f64], use_global: bool) -> Result<crate::global::GlobalRun, SplitError> {
    check_poisson(instance)?;
    check_source(instance, source)?;
    crate::global::solve_plan(demand, plan, &poisson_constants(instance, source), use_global)
}

/// Whether [`crate::global`]'s solves compute this Poisson problem: `E_MODE_UNSUPPORTED` when its boundary is not
/// `fixed` (0 outside the grid) or it has solid cells.
pub fn check_poisson(instance: &crate::template::ProblemInstance) -> Result<(), SplitError> {
    if instance.boundary != Boundary::Fixed {
        return Err(unsupported("a Poisson problem whose edge is not kept at 0 (boundary \"fixed\"): the solve would take 0 outside all the same"));
    }
    if instance.solid.is_some() {
        return Err(unsupported("a Poisson problem with solid cells"));
    }
    Ok(())
}
