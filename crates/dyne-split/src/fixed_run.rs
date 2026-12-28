//! Running a split on devices of different number formats (issue #561; requirement REQ-MAP-3 of the
//! maintainer's instructions): each unit computes in the format of its device, and the difference from the run in
//! 64-bit floating point has a worked-out bound.
//!
//! A device computes in 64-bit floating point unless its `numeric` in the device map is a fixed-point format
//! `q<I>.<F>`. The arithmetic and the bounds of fixed point are [`crate::fixed`]'s ([`Q`], [`Q::mul`],
//! [`LinearBound`]); this module applies them to a split in which some devices are fixed-point and others
//! are not.
//!
//! # What is converted
//!
//! The explicit diffusion step (the built-in `heat`, one coefficient for the whole grid, no solid cells), in the
//! flux form of [`crate::builtin_run`]: between two neighbouring units there is one flux, `F = r × (u_hi − u_lo)`
//! with `r = alpha dt / dx²`, which one side loses and the other gains. A unit on a fixed-point device keeps its
//! value as a whole number of units of its format. The flux of a face is computed **in the coarser format of its
//! two units** ([`face_format`]: the fewer bits after the point, the more before it; fixed point is coarser than
//! `f64`): `r` and the two values are converted to it, their difference is exact, the product is rounded to the
//! nearest. Such a flux is a whole number of units of the finer format too, so both sides add the same number.
//! Between units in `f64` the step is the built-in one, bit for bit. Values and fluxes travel as `f64` (a
//! fixed-point value of up to 52 bits is exactly an `f64`; wider formats are refused).
//!
//! In a split run the owner of a face computes its flux and the other part applies what it receives
//! ([`crate::builtin_run::run_heat_fixed`]). A board's module computes the flux on both sides, from the same two
//! values and with the same operations, and so gets the same bits ([`crate::part_module`]).
//!
//! **Conservation.** When every unit is in fixed point, of one format or several, and nothing leaves through a fixed
//! edge, the total is the same after every step, to the bit: every flux is added on one side and subtracted on the
//! other, and sums in fixed point are sums of whole numbers. A unit in `f64` rounds when it adds the flux; there it is the flux, not the total, that
//! both sides agree on to the bit, as in a run that is `f64` throughout.
//!
//! The wave equation and the other steps are not converted: their errors are not damped from step to step, so no
//! bound of this kind holds, and a run without a bound is refused ([`MixedDiffusion::new`] stops with
//! `E_MODE_UNSUPPORTED`).
//!
//! # The bound
//!
//! Compare the mixed run with the same update in `f64` on every unit ([`MixedDiffusion::floating`]). `U`, the
//! largest magnitude of an initial value, bounds the exact values of every step (for a stable step a new value is a
//! weighted mean of old ones and the boundary value 0), and `2U` the difference of two of them. Let `E` bound the
//! error of every value before a step, `r'` be the converted coefficient of a face and `h` half a unit of the
//! face's format. The error of a face's flux is at most `r'·|e_hi − e_lo| + |r − r'|·2U + h`, and `2 r' h` more
//! where the values had to be converted to the face's format. The errors `e` go through the step as the values do, so
//!
//! ```text
//! E' <= (|1 − sum r'| + sum r') E + sum over the faces of (|r − r'| 2U + h (+ 2 r' h))
//! ```
//!
//! and the factor is 1 because `sum r' <= 1`: a stable coefficient whose nearest number in the format is above
//! `1 / (2 × dimensions)`, the limit of a stable step, is taken as the largest number below it. The same holds when a unit reads older values of its
//! neighbours, if both runs read the same ones, because `E` never falls: the bound is also that of a realtime run
//! in which each side computes the flux from the newest values it has
//! ([`crate::realtime_run::run_heat_realtime_fixed`]). It does not hold for fluxes that arrive late.
//! The rounding of `f64` itself, which both runs have, adds at most `(faces + 2) × 2^-52 × (U + bound)` per step and
//! run.
//!
//! [`MixedDiffusion::error_bound`] takes the largest factor and the largest sum over the units and applies
//! [`crate::fixed::LinearBound::after`]. It bounds the largest absolute difference of any unit after the given
//! number of steps. `crates/dyne-split/tests/fixed_run.rs` measures the real difference on grids of one to three
//! dimensions and checks that it is within the bound.
//!
//! The instructions (24.1 item 13) also name a short form that a plan records: `steps × operations of one update ×
//! 2^-(fraction bits + 1)` with the assumed magnitude next to it. [`MixedDiffusion::recorded_bound`] gives that
//! number (operations: one product per face and one for the unit itself). It leaves out the conversion of the
//! coefficient, so it can be below the bound above; a comparison is judged by [`MixedDiffusion::error_bound`].
//!
//! Needs the `std` feature, as [`crate::fixed`] does.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::format;
use std::vec::Vec;

use crate::error::SplitError;
use crate::exec::VertexModel;
use crate::builtin_run::{Arithmetic, FluxRule};
use crate::fixed::{LinearBound, Q};
use crate::matching::Ratio;
use crate::problem_file::ProblemFile;
use crate::template::Boundary;

/// The explicit diffusion step in which every unit computes in the number format of its device. See the module's
/// description.
#[derive(Clone, Debug)]
pub struct MixedDiffusion {
    dims: [usize; 3],
    ndim: usize,
    boundary: Boundary,
    /// The value of every grid point before the first step (the problem's pattern, or its file of initial values).
    initial: Vec<f64>,
    /// `r = alpha dt / dx²` as the nearest `f64`.
    r: f64,
    /// Per unit: its device's fixed-point format, or `None` for `f64`.
    format: Vec<Option<Q>>,
}

impl MixedDiffusion {
    /// The step of the problem `file` with `format[unit]` the fixed-point format of the unit's device (`None`:
    /// 64-bit floating point).
    ///
    /// `E_MODE_UNSUPPORTED` for an equation other than `heat`, a coefficient per place or solid cells (they have no
    /// fixed-point arithmetic here), and for a coefficient or an initial value outside a device's format;
    /// `E_BAD_INPUT` for a wrong number of formats.
    pub fn new(file: &ProblemFile, format: Vec<Option<Q>>) -> Result<MixedDiffusion, SplitError> {
        let no = |why: &str| SplitError::mode_unsupported("exact", format!("a device with a fixed-point number format cannot run this problem ({why})"));
        if file.kind != "heat" {
            return Err(no(&format!("only the explicit heat step is converted to fixed point, with a bound of the error; \"{}\" has no such bound", file.kind)));
        }
        let inst = &file.instance;
        if inst.solid.is_some() {
            return Err(no("solid cells"));
        }
        crate::template::whole_steps_only(&file.template(), inst)?;
        let c = inst.coefficients.get("alpha").ok_or_else(|| SplitError::bad_input("[coefficients] alpha", "this coefficient is required"))?;
        if c.values.is_some() {
            return Err(no("a coefficient given per place"));
        }
        let r = c
            .reference
            .checked_mul(inst.dt)
            .and_then(|x| x.checked_div(inst.spacing))
            .and_then(|x| x.checked_div(inst.spacing))
            .ok_or_else(|| SplitError::bad_input("problem", "the step's coefficient does not fit an exact 128-bit fraction"))?
            .to_f64();
        let g = |a: usize| inst.grid.get(a).copied().unwrap_or(1) as usize;
        let dims = [g(0), g(1), g(2)];
        if format.len() != dims[0] * dims[1] * dims[2] {
            return Err(SplitError::bad_input("formats", format!("{} formats for {} units", format.len(), dims[0] * dims[1] * dims[2])));
        }
        let m = MixedDiffusion { dims, ndim: inst.grid.len(), boundary: inst.boundary, initial: file.initial_state()?, r, format };
        for (v, q) in m.format.iter().enumerate() {
            if let Some(q) = q {
                if q.int_bits as u32 + q.frac_bits as u32 > 52 {
                    return Err(no(&format!("{} is wider than the 52 bits a value is exchanged with", q.name())));
                }
                if q.to_fixed(r).is_err() || q.to_fixed(m.start(v)).is_err() {
                    return Err(no(&format!("a coefficient or an initial value does not fit {}", q.name())));
                }
            }
        }
        Ok(m)
    }

    /// The problem's graph: every unit reads its neighbours across the faces.
    pub fn problem(&self) -> crate::Problem {
        let inputs = (0..self.format.len())
            .map(|v| {
                let mut ins: Vec<usize> = self.neighbours(v).iter().filter_map(|n| if let Neighbour::Unit(w) = n { Some(*w) } else { None }).collect();
                ins.sort_unstable();
                ins.dedup();
                ins
            })
            .collect();
        let vertex = crate::Vertex { ops: 2.0 * self.faces() as f64 + 2.0, memory: 8, out_bytes: 8, raw_owner: None };
        crate::Problem { vertices: std::vec![vertex; self.format.len()], inputs, couplings: Vec::new() }
    }

    /// What `split-actor`'s [`dyne_wire::abi::split::MODEL_HEAT_FIXED`] is told about the units `own` of one device
    /// (which must share one number format): the grid, the step, the format and the initial values.
    pub(crate) fn actor_values(&self, own: &[usize]) -> Vec<(u32, crate::board::Val)> {
        use crate::board::Val::{Float, Int};
        use dyne_wire::abi::split::*;
        let q = own.first().and_then(|&v| self.format[v]);
        let boundary = match self.boundary {
            Boundary::Insulated => 0,
            Boundary::Fixed => 1,
            Boundary::Periodic => 2,
        };
        let mut out = std::vec![
            (CFG_MODEL, Int(MODEL_HEAT_FIXED as u64)),
            (CFG_NX, Int(self.dims[0] as u64)),
            (CFG_NY, Int(self.dims[1] as u64)),
            (CFG_NZ, Int(self.dims[2] as u64)),
            (CFG_NDIM, Int(self.ndim as u64)),
            (CFG_BOUNDARY, Int(boundary)),
            (CFG_INT_BITS, Int(q.map_or(0, |q| q.int_bits as u64))),
            (CFG_FRAC_BITS, Int(q.map_or(0, |q| q.frac_bits as u64))),
            (CFG_R, Float(self.r)),
        ];
        // one value and how often it repeats
        let mut i = 0;
        while i < own.len() {
            let x = self.start(own[i]);
            let same = own[i..].iter().take_while(|&&v| self.start(v).to_bits() == x.to_bits()).count();
            out.push((CFG_INIT, Float(x)));
            if same > 1 {
                out.push((CFG_INIT_REPEAT, Int(same as u64 - 1)));
            }
            i += same;
        }
        out
    }

    /// The number format of unit `v`'s device (`None`: 64-bit floating point).
    pub fn format(&self, v: usize) -> Option<Q> {
        self.format[v]
    }

    fn coords(&self, v: usize) -> [usize; 3] {
        [v % self.dims[0], v / self.dims[0] % self.dims[1], v / (self.dims[0] * self.dims[1])]
    }

    /// The initial value of unit `v` as the problem gives it.
    fn start(&self, v: usize) -> f64 {
        self.initial[v]
    }


    /// The largest number of faces of a unit: two per dimension.
    pub fn faces(&self) -> u32 {
        2 * self.ndim as u32
    }

    /// The largest magnitude of an initial value: the magnitude the bound assumes.
    pub fn magnitude(&self) -> f64 {
        (0..self.format.len()).map(|v| self.start(v).abs()).fold(0.0, f64::max)
    }

    /// The step's coefficient as the format `q` computes with it: the nearest whole number of units, but for a
    /// stable step never more than `1 / (2 × dimensions)`, where it stops being stable: a coefficient just below that
    /// limit can have its nearest number above it. `E_BAD_INPUT` outside the format.
    fn coefficient(&self, q: Q) -> Result<i64, SplitError> {
        let nearest = q.to_fixed(self.r)?;
        let stable = self.r * self.faces() as f64 <= 1.0;
        Ok(if stable { nearest.min((1i64 << q.frac_bits) / self.faces() as i64) } else { nearest })
    }

    /// The flux from the value `lo` on the lower side of a face to `hi` on its upper side, computed in `format`. Not a
    /// number when something leaves the format: it then spreads, and the run ends with an error
    /// ([`MixedDiffusion::check_states`]).
    fn flux(&self, format: Option<Q>, lo: f64, hi: f64) -> f64 {
        let Some(q) = format else { return Arithmetic::F64.flux(self.r, lo, hi) };
        let of = || -> Result<f64, SplitError> { Ok(q.to_f64(q.mul(self.coefficient(q)?, q.to_fixed(hi)? - q.to_fixed(lo)?)?)) };
        of().unwrap_or(f64::NAN)
    }

    /// Unit `v` after a step in which it gains `gained` through its faces. In fixed point the sum is one of whole
    /// numbers of units: one large flux can cancel another, so it need not be exact in `f64` on the way. Not a number
    /// when the result is outside the unit's format.
    fn after(&self, v: usize, u: f64, gained: &[f64]) -> f64 {
        let Some(q) = self.format[v] else {
            return u + gained[1..].iter().fold(gained[0], |acc, g| acc + g);
        };
        // every term is a whole number of units (a face's format has no more bits after the point), below 2^104
        let units = |x: f64| x * (1u64 << q.frac_bits) as f64;
        if gained.iter().chain([&u]).any(|x| !x.is_finite()) {
            return f64::NAN;
        }
        let sum = gained.iter().fold(units(u) as i128, |acc, &g| acc + units(g) as i128);
        if sum.unsigned_abs() >= 1u128 << (q.int_bits as u32 + q.frac_bits as u32) {
            return f64::NAN;
        }
        q.to_f64(sum as i64)
    }

    /// `E_MODE_UNSUPPORTED` when a value left its format in one of `states` (the state after every step).
    pub fn check_states(&self, states: &[Vec<f64>]) -> Result<(), SplitError> {
        for (step, state) in states.iter().enumerate() {
            if let Some(v) = state.iter().position(|x| x.is_nan()) {
                let own = self.format[v].map_or(std::string::String::from("f64"), |q| q.name());
                return Err(SplitError::mode_unsupported(
                    "exact",
                    format!("in step {step} a value or a flux at unit {v} (computed in {own}) left a fixed-point format; the values start as large as {:e}, and a device needs a format with room for all of them, also for those of its neighbours", self.magnitude()),
                ));
            }
        }
        Ok(())
    }

    /// The format with the fewest bits after the point among the units'; `None` if every unit is in floating point.
    pub fn coarsest(&self) -> Option<Q> {
        self.format.iter().flatten().copied().min_by_key(|q| q.frac_bits)
    }

    /// The bound of the largest absolute difference between this run and [`MixedDiffusion::floating`] after
    /// `steps` steps (the module's description). `0` if no unit is in fixed point; infinite if the format is too
    /// coarse for the bound to stay finite.
    pub fn error_bound(&self, steps: u64) -> Result<f64, SplitError> {
        if self.coarsest().is_none() {
            return Ok(0.0);
        }
        let u = self.magnitude();
        // one bound per format of a unit and formats of its faces that occurs
        let mut seen: Vec<(Option<Q>, Vec<Option<Q>>)> = Vec::new();
        let mut worst = LinearBound { start: 0.0, gain: 0.0, per_step: 0.0 };
        for v in 0..self.format.len() {
            let own = self.format[v];
            let faces: Vec<Option<Option<Q>>> = self.neighbours(v).iter().map(|nb| match nb {
                Neighbour::Unit(w) => Some(face_format(own, self.format[*w])),
                Neighbour::Zero => Some(own),
                Neighbour::None => None,
            }).collect();
            let faces: Vec<Option<Q>> = faces.into_iter().flatten().collect();
            if seen.iter().any(|(o, f)| *o == own && *f == faces) {
                continue;
            }
            let (mut sum, mut per_step) = (0.0f64, 0.0f64);
            for &face in &faces {
                let Some(q) = face else {
                    sum += self.r;
                    continue;
                };
                let r = q.to_f64(self.coefficient(q)?);
                sum += r;
                per_step += (self.r - r).abs() * 2.0 * u + q.half_unit();
                // a value of another format is converted to the face's; the faces of a unit of this format can
                // have one on the other side
                per_step += 2.0 * r * q.half_unit();
            }
            // (1 up to rounding for a stable step: a face's coefficient is then at most one over the number of faces)
            let gain = if sum <= 1.0 { 1.0 } else { 2.0 * sum - 1.0 };
            seen.push((own, faces));
            worst = LinearBound { start: worst.start.max(own.map_or(0.0, |q| q.half_unit())), gain: worst.gain.max(gain), per_step: worst.per_step.max(per_step) };
        }
        let fixed = worst.after(steps);
        // the rounding of f64 itself, in both runs
        let floating = 2.0 * steps as f64 * (self.faces() as f64 + 2.0) * f64::EPSILON * (u + fixed);
        Ok(fixed + floating)
    }

    /// The short form a plan records (24.1 item 13 of the instructions): `steps × operations of one update ×
    /// 2^-(fraction bits + 1)`, for the coarsest format; the operations are one product per face and one for the
    /// unit itself. `0` if no unit is in fixed point.
    pub fn recorded_bound(&self, steps: u64) -> f64 {
        self.coarsest().map_or(0.0, |q| steps as f64 * (self.faces() as f64 + 1.0) * q.half_unit())
    }

    /// The same problem with every unit in floating point: the run the bound compares with.
    pub fn floating(&self) -> MixedDiffusion {
        MixedDiffusion { format: std::vec![None; self.format.len()], ..self.clone() }
    }

    /// The neighbours of `v` in a fixed order (axis by axis, the lower one first): `Some(unit)`, or `None` for a
    /// face that is not there (insulated) with `outside` saying whether a fixed boundary value 0 stands there.
    fn neighbours(&self, v: usize) -> Vec<Neighbour> {
        let c = self.coords(v);
        let stride = [1, self.dims[0], self.dims[0] * self.dims[1]];
        let mut out = Vec::with_capacity(2 * self.ndim);
        for a in 0..self.ndim {
            let n = self.dims[a];
            for up in [false, true] {
                let at_edge = if up { c[a] + 1 == n } else { c[a] == 0 };
                out.push(if !at_edge {
                    Neighbour::Unit(if up { v + stride[a] } else { v - stride[a] })
                } else {
                    match self.boundary {
                        Boundary::Insulated => Neighbour::None,
                        Boundary::Fixed => Neighbour::Zero,
                        Boundary::Periodic if n == 1 => Neighbour::None,
                        Boundary::Periodic => Neighbour::Unit(if up { v - (n - 1) * stride[a] } else { v + (n - 1) * stride[a] }),
                    }
                });
            }
        }
        out
    }
}

/// The grid, the boundary, the initial values and the coefficient `r` alone, every unit in `f64`: what the solver's
/// configuration for another update on the same grid is made from ([`crate::part_module::flux_part_modules`]).
pub(crate) fn grid_only(inst: &crate::template::ProblemInstance, initial: Vec<f64>, r: f64) -> MixedDiffusion {
    let g = |a: usize| inst.grid.get(a).copied().unwrap_or(1) as usize;
    let format = std::vec![None; initial.len()];
    MixedDiffusion { dims: [g(0), g(1), g(2)], ndim: inst.grid.len(), boundary: inst.boundary, initial, r, format }
}

#[derive(Clone, Copy)]
enum Neighbour {
    Unit(usize),
    /// No face: nothing flows.
    None,
    /// The fixed boundary value 0.
    Zero,
}

impl VertexModel for MixedDiffusion {
    /// The value; for a unit in fixed point it is always a whole number of units of its format.
    type State = f64;

    fn init(&self, v: usize) -> f64 {
        match self.format[v] {
            Some(q) => q.to_f64(q.to_fixed(self.start(v)).expect("checked when the model was made")),
            None => self.start(v),
        }
    }

    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }

    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        // the neighbours come axis by axis, the lower one first: the order of the built-in solver's sums
        let own = self.format[v];
        let mut gained = [0.0; 6];
        for (slot, (i, nb)) in gained.iter_mut().zip(self.neighbours(v).into_iter().enumerate()) {
            let (x, format) = match nb {
                Neighbour::Unit(w) => (input(w), face_format(own, self.format[w])),
                Neighbour::Zero => (0.0, own),
                Neighbour::None => continue,
            };
            *slot = if i % 2 == 0 { -self.flux(format, x, *u) } else { self.flux(format, *u, x) };
        }
        self.after(v, *u, &gained[..2 * self.ndim])
    }
}

/// The format the flux between two units is computed in: the coarser of the two, with the fewer bits after the point
/// and the more before it. Fixed point is coarser than floating point (`None`).
pub fn face_format(a: Option<Q>, b: Option<Q>) -> Option<Q> {
    match (a, b) {
        (Some(a), Some(b)) => Some(Q { int_bits: a.int_bits.max(b.int_bits), frac_bits: a.frac_bits.min(b.frac_bits) }),
        (a, b) => a.or(b),
    }
}

/// The same step for a split run ([`crate::builtin_run::run_heat_fixed`]).
impl FluxRule for MixedDiffusion {
    fn start(&self, v: usize, _x: f64) -> f64 {
        self.init(v)
    }
    fn face(&self, lo: usize, _axis: usize, hi: usize, u_lo: f64, u_hi: f64, _first: bool) -> f64 {
        self.flux(face_format(self.format[lo], self.format[hi]), u_lo, u_hi)
    }
    fn edge(&self, v: usize, u_lo: f64, u_hi: f64, _first: bool) -> f64 {
        self.flux(self.format[v], u_lo, u_hi)
    }
    fn step(&self, v: usize, u: f64, _before: Option<f64>, gained: &[f64]) -> f64 {
        self.after(v, u, gained)
    }
}

/// The smallest fraction found here that is not below `x`, exact when it has a denominator of at most `2^100`; `None` for a
/// number that is not finite or too large for it.
fn at_least(x: f64) -> Option<Ratio> {
    if !(0.0..1e30).contains(&x) {
        return None;
    }
    let mut den = 1u128;
    // 20 bits of the number are enough for a bound
    while x * (den as f64) < 1048576.0 && den < 1 << 100 {
        den *= 2;
    }
    Some(crate::matching::ratio((x * den as f64).ceil() as u128, den))
}

/// The bound a plan records for a problem with parts in fixed point, worked out for the formats of its parts, and the
/// magnitude it assumes: at least [`MixedDiffusion::error_bound`] after the problem's steps. `None` when no part is in
/// fixed point or the bound is not finite.
pub fn plan_bound(file: &ProblemFile, plan: &crate::plan::PartitionPlan) -> Result<Option<Ratio>, SplitError> {
    let mut formats: Vec<Option<Q>> = std::vec![None; file.instance.points()];
    for part in &plan.parts {
        let Some(numeric) = crate::device_map::Numeric::from_name(&part.target.1) else { continue };
        let q = Q::of(&numeric)?;
        for v in part.units.iter().flat_map(|&(a, b)| a..=b) {
            if let Some(slot) = formats.get_mut(v as usize) {
                *slot = q;
            }
        }
    }
    if formats.iter().all(Option::is_none) {
        return Ok(None);
    }
    // (a problem the fixed-point run refuses has no bound; the run says why)
    let Ok(model) = MixedDiffusion::new(file, formats) else { return Ok(None) };
    Ok(at_least(model.error_bound(file.steps)?))
}

/// The largest magnitude of an initial value of `file`, as a fraction that is not below it.
pub fn assumed_magnitude(file: &ProblemFile) -> Result<Option<Ratio>, SplitError> {
    let largest = file.initial_state()?.iter().map(|x| x.abs()).fold(0.0, f64::max);
    Ok(crate::rational::Rational::parse(&format!("{largest}")).or_else(|| at_least(largest)))
}
