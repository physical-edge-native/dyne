//! Running a split on devices of different number formats (issue #561; requirement REQ-MAP-3 of the
//! maintainer's instructions): each unit computes in the format of its device, and the difference from the run in
//! 64-bit floating point has a worked-out bound.
//!
//! A device computes in 64-bit floating point unless its `numeric` in the device map is a fixed-point format
//! `q<I>.<F>`. The arithmetic and the bounds of fixed point are [`crate::fixed`]'s ([`Q`], [`linear_step`],
//! [`linear_step_bound`]); this module applies them to a split in which some devices are fixed-point and others
//! are not.
//!
//! # What is converted
//!
//! The explicit diffusion step (the built-in `heat`, one coefficient for the whole grid, no solid cells), written
//! as the linear update `u' = c0 × u + Σ r × neighbour`, with `r = alpha dt / dx²` and `c0 = 1 − r × (the number
//! of the unit's faces)`; a face on an insulated boundary is not there, one on a fixed boundary counts with the
//! value 0. A unit on a fixed-point device keeps its value as a whole number of units of its format, converts what
//! it receives (to the nearest, as [`Q::to_fixed`] does) and computes [`linear_step`] with the converted
//! coefficients; a unit on a floating-point device computes the same sum in `f64`, in the same order. Values travel
//! as `f64` (a fixed-point value of up to 52 bits is exactly an `f64`; wider formats are refused).
//!
//! The wave equation and the other steps are not converted: their errors are not damped from step to step, so no
//! bound of this kind holds, and a run without a bound is refused ([`MixedDiffusion::new`] stops with
//! `E_MODE_UNSUPPORTED`).
//!
//! # The bound
//!
//! Compare the mixed run with the same update in `f64` on every unit ([`MixedDiffusion::floating`]). `U`, the
//! largest magnitude of an initial value, bounds the exact values of every step (for a stable step, `c0 ≥ 0`, a new
//! value is a weighted mean of old ones and the boundary value 0). For a unit on a fixed-point device,
//! [`linear_step_bound`] gives `E' ≤ L × E + ε` with `L` the sum of the converted coefficients' magnitudes and `ε`
//! the coefficients' conversion and the products' rounding. Two things are added here:
//!
//! - what a unit receives is converted to its own format, at most half a unit per neighbour before it is
//!   multiplied: at most `L × half a unit` more per step;
//! - for a unit on a floating-point device the difference does not grow (`E' ≤ E`, the coefficients sum to at most
//!   1), up to the rounding of `f64` itself, which both runs have: at most `(faces + 2) × 2^-52 × (U + bound)` per
//!   step and run.
//!
//! [`MixedDiffusion::error_bound`] takes the largest `L`, `ε` and half unit over the units' formats and face
//! counts and applies [`crate::fixed::LinearBound::after`]. It bounds the largest absolute difference of any unit
//! after the given number of steps. `crates/dyne-split/tests/fixed_run.rs` measures the real difference on grids of
//! one to three dimensions and checks that it is within the bound.
//!
//! The instructions (24.1 item 13) also name a short form that a plan records: `steps × operations of one update ×
//! 2^-(fraction bits + 1)` with the assumed magnitude next to it. [`MixedDiffusion::recorded_bound`] gives that
//! number (operations: one product per face and one for the unit itself). It leaves out the conversion of the
//! coefficients, so it can be below the bound above; a comparison is judged by [`MixedDiffusion::error_bound`].
//!
//! Needs the `std` feature, as [`crate::fixed`] does.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::format;
use std::vec::Vec;

use crate::error::SplitError;
use crate::exec::VertexModel;
use crate::fixed::{linear_step, linear_step_bound, LinearBound, Q};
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
        if inst.local_time_steps {
            // (an unstable problem without them is caught before the split; this model then stops at its format's edge)
            crate::template::check_stability_of_whole_steps(&file.template(), inst)?;
        }
        if inst.solid.is_some() {
            return Err(no("solid cells"));
        }
        let c = inst.coefficients.get("alpha").ok_or_else(|| SplitError::bad_input("coefficients.alpha", "this coefficient is required"))?;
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
                let (c0, _) = m.coefficients(v);
                if q.to_fixed(r).is_err() || q.to_fixed(c0).is_err() || q.to_fixed(m.start(v)).is_err() {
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

    /// What `split-actor`'s [`dyne_wire::abi::split::MODEL_HEAT_LINEAR`] is told about the units `own` of one device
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
            (CFG_MODEL, Int(MODEL_HEAT_LINEAR as u64)),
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

    /// The coefficient of the unit's own value and how many faces count (units and fixed boundary values).
    fn coefficients(&self, v: usize) -> (f64, usize) {
        let k = self.neighbours(v).iter().filter(|n| !matches!(n, Neighbour::None)).count();
        (1.0 - self.r * k as f64, k)
    }

    /// The format with the fewest bits after the point among the units'; `None` if every unit is in floating point.
    pub fn coarsest(&self) -> Option<Q> {
        self.format.iter().flatten().copied().min_by_key(|q| q.frac_bits)
    }

    /// The bound of the largest absolute difference between this run and [`MixedDiffusion::floating`] after
    /// `steps` steps (the module's description). `0` if no unit is in fixed point; infinite if the format is too
    /// coarse for the bound to stay finite.
    pub fn error_bound(&self, steps: u64) -> Result<f64, SplitError> {
        let Some(coarsest) = self.coarsest() else { return Ok(0.0) };
        let u = self.magnitude();
        // one bound per format and count of faces that occurs
        let mut seen: Vec<(Q, usize)> = Vec::new();
        let mut worst = LinearBound { start: 0.0, gain: 0.0, per_step: 0.0 };
        for v in 0..self.format.len() {
            let Some(q) = self.format[v] else { continue };
            let (c0, k) = self.coefficients(v);
            if seen.contains(&(q, k)) {
                continue;
            }
            seen.push((q, k));
            let mut coefficients = std::vec![self.r; k + 1];
            coefficients[0] = c0;
            let b = linear_step_bound(q, &coefficients, u)?;
            worst = LinearBound { start: worst.start.max(b.start), gain: worst.gain.max(b.gain), per_step: worst.per_step.max(b.per_step) };
        }
        // what is received is converted before it is multiplied
        worst.per_step += worst.gain * coarsest.half_unit();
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
        let (c0, _) = self.coefficients(v);
        match self.format[v] {
            None => {
                let mut sum = c0 * *u;
                for nb in self.neighbours(v) {
                    if let Neighbour::Unit(w) = nb {
                        sum += self.r * input(w);
                    }
                }
                sum
            }
            Some(q) => {
                // Whole numbers throughout; what was received is converted first. A value outside the format
                // cannot arise within the bound's assumptions (the values stay below the initial magnitude plus
                // the bound); if one does, the step stops loudly instead of wrapping round.
                let r = q.to_fixed(self.r).expect("checked when the model was made");
                let mut coefficients = std::vec![q.to_fixed(c0).expect("checked when the model was made")];
                let mut values = std::vec![q.to_fixed(*u).expect("a fixed-point unit holds a value of its format")];
                for nb in self.neighbours(v) {
                    if let Neighbour::Unit(w) = nb {
                        coefficients.push(r);
                        values.push(q.to_fixed(input(w)).expect("a received value outside the fixed-point format"));
                    }
                }
                q.to_f64(linear_step(q, &coefficients, &values).expect("a result outside the fixed-point format"))
            }
        }
    }
}
