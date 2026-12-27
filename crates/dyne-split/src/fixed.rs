//! Fixed-point arithmetic for a device whose map names a fixed-point format, with a worked-out bound of the
//! conversion's error (issue #561; requirement REQ-MAP-3 of the maintainer's instructions).
//!
//! A device computes in 64-bit floating point unless its `numeric` is a fixed-point format `q<I>.<F>`
//! ([`crate::device_map::Numeric::Fixed`]): a signed number with `I` bits before and `F` bits after the binary
//! point, kept as a whole number of quanta `q = 2^-F`. [`Format`] converts and multiplies with rounding to the
//! nearest quantum (a tie goes away from zero); a value outside the format is an error, never clipped.
//!
//! # What is converted
//!
//! The explicit diffusion step (the built-in `heat`): `u' = u + r × Σ (neighbour − u)` over a unit's faces, with
//! `r = alpha dt / dx²`. [`MixedDiffusion`] is that step as a [`VertexModel`] in which every unit computes in the
//! number format of its device: a unit on a fixed-point device keeps `u` as quanta, converts what it receives to
//! quanta, and computes `u + round(r̂ × Σ)` in whole numbers, with `r̂` the nearest quantum to `r`; a unit on a
//! floating-point device computes the same formula in `f64`. Values travel as `f64` (a fixed-point value is exactly
//! an `f64` here: formats wider than 52 bits are refused).
//!
//! The wave equation and the other steps are not converted: their errors are not damped from step to step, so
//! the bound below does not hold for them, and running them without a bound is refused
//! ([`MixedDiffusion::new`] stops with `E_MODE_UNSUPPORTED`).
//!
//! # The bound
//!
//! Compare the mixed run with the same step computed in `f64` on every unit, from the same initial values. Let
//! `e` be the largest difference between the two over all units after some step, `f` the largest number of faces
//! of a unit (2 per dimension), `U` the largest magnitude of an initial value (the exact step never exceeds it: for
//! `r × f ≤ 1`, the stability condition, a new value is a weighted mean of old ones and of the boundary value 0),
//! and `Û = U + e` a bound on the mixed run's magnitudes. For a unit on a fixed-point device, one step changes the
//! difference to
//!
//! ```text
//! (1 − r f)(û − u) + r Σ (n̂b − nb)        at most e in magnitude, because r f ≤ 1
//!   + r Σ (round(n̂b) − n̂b)                at most r f q/2 ≤ q/2: converting what was received
//!   + (r̂ − r) Σ̂                           at most q/2 × 2 f Û: the coefficient's own rounding
//!   + round(r̂ Σ̂) − r̂ Σ̂                    at most q/2: rounding the product
//! ```
//!
//! and for a unit on a floating-point device only the first line applies. So `e` grows by at most
//! `q/2 × (2 + 2 f Û)` per step, starting from `q/2` (converting the initial value). With `B` the bound after `N`
//! steps and `Û = U + B`:
//!
//! ```text
//! B = q/2 + N q (1 + f (U + B))      ⇒      B = (q/2 + N q (1 + f U)) / (1 − N q f)
//! ```
//!
//! which needs `N q f < 1` (otherwise the format is too coarse for that many steps and no bound is given). Both
//! runs also round in `f64`; each step adds at most `(f + 2) × 2^-52 × (U + B)` to the difference, and
//! [`error_bound`] adds that for `N` steps. The bound is on the largest absolute difference of any unit.
//! `crates/dyne-split/tests/fixed_point.rs` measures the real difference on several problems and checks that it is
//! within the bound.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::vec::Vec;

use crate::device_map::Numeric;
use crate::error::SplitError;
use crate::exec::VertexModel;
use crate::problem_file::ProblemFile;
use crate::template::Boundary;

/// A signed fixed-point format `q<int_bits>.<frac_bits>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub int_bits: u8,
    pub frac_bits: u8,
}

impl Format {
    /// The format of a device's `numeric`, if it is a fixed-point one. `E_MODE_UNSUPPORTED` for a format wider than
    /// 52 bits besides the sign: its values would not all be `f64` numbers, which this module relies on.
    pub fn of(numeric: Numeric) -> Result<Option<Format>, SplitError> {
        match numeric {
            Numeric::Fixed { int_bits, frac_bits } => {
                if int_bits as u32 + frac_bits as u32 > 52 {
                    return Err(SplitError::mode_unsupported(
                        "exact",
                        format!("the fixed-point format q{int_bits}.{frac_bits} is wider than 52 bits; this arithmetic handles formats whose values are all 64-bit floating-point numbers"),
                    ));
                }
                Ok(Some(Format { int_bits, frac_bits }))
            }
            _ => Ok(None),
        }
    }

    /// The quantum `2^-frac_bits`.
    pub fn quantum(&self) -> f64 {
        1.0 / (1u64 << self.frac_bits) as f64
    }

    /// The largest number of quanta the format holds (the smallest is its negative).
    pub fn max_raw(&self) -> i64 {
        (1i64 << (self.int_bits as u32 + self.frac_bits as u32)) - 1
    }

    /// The nearest representable value to `x`, in quanta; a tie goes away from zero. `None` if `x` is not finite
    /// or outside the format.
    pub fn raw(&self, x: f64) -> Option<i64> {
        if !x.is_finite() {
            return None;
        }
        // x × 2^F is exact in f64 (a power of two) unless it overflows, which the range check catches
        let scaled = x * (1u64 << self.frac_bits) as f64;
        if scaled.abs() > self.max_raw() as f64 + 0.5 {
            return None;
        }
        let r = round_half_away(scaled);
        (r.abs() <= self.max_raw()).then_some(r)
    }

    /// The value of `raw` quanta, exactly.
    pub fn value(&self, raw: i64) -> f64 {
        raw as f64 * self.quantum()
    }

    /// `a × b` for two numbers in quanta, rounded to the nearest quantum (a tie away from zero). `None` if the
    /// result is outside the format.
    pub fn mul(&self, a: i64, b: i64) -> Option<i64> {
        let p = a as i128 * b as i128;
        let half = 1i128 << (self.frac_bits.max(1) - 1);
        let r = if self.frac_bits == 0 {
            p
        } else if p >= 0 {
            (p + half) >> self.frac_bits
        } else {
            -((-p + half) >> self.frac_bits)
        };
        i64::try_from(r).ok().filter(|r| r.abs() <= self.max_raw())
    }
}

/// `x` rounded to the nearest whole number, a tie away from zero (`x` is finite and well inside `i64`).
fn round_half_away(x: f64) -> i64 {
    let t = x as i64; // towards zero
    let frac = x - t as f64;
    if frac >= 0.5 {
        t + 1
    } else if frac <= -0.5 {
        t - 1
    } else {
        t
    }
}

/// The bound of the module's description on the largest absolute difference between the mixed run and the `f64`
/// run after `steps` steps: `quantum` the coarsest quantum among the fixed-point devices, `faces` the largest
/// number of faces of a unit, `largest` the largest magnitude of an initial value. `None` when
/// `steps × quantum × faces ≥ 1`: no bound of this kind exists then.
pub fn error_bound(quantum: f64, faces: u32, largest: f64, steps: u64) -> Option<f64> {
    let (n, f) = (steps as f64, faces as f64);
    let growth = n * quantum * f;
    if !(growth < 1.0) || !largest.is_finite() {
        return None;
    }
    let b = (quantum / 2.0 + n * quantum * (1.0 + f * largest)) / (1.0 - growth);
    // the two runs' own rounding in f64
    let floating = n * (f + 2.0) * f64::EPSILON * (largest + b);
    Some(b + floating)
}

/// The explicit diffusion step with every unit in its device's number format. See the module's description.
#[derive(Clone, Debug)]
pub struct MixedDiffusion {
    dims: [usize; 3],
    ndim: usize,
    grid: Vec<u32>,
    boundary: Boundary,
    initial: crate::problem_file::Initial,
    /// `r = alpha dt / dx²` as the nearest `f64`.
    r: f64,
    /// Per unit: its device's fixed-point format, or `None` for `f64`.
    format: Vec<Option<Format>>,
}

impl MixedDiffusion {
    /// The step of the problem `file` with `format[unit]` the fixed-point format of the unit's device (`None`:
    /// 64-bit floating point).
    ///
    /// `E_MODE_UNSUPPORTED` for an equation other than `heat`, a coefficient per place or solid cells (they have no
    /// fixed-point arithmetic here), and for a coefficient or an initial value outside a device's format;
    /// `E_BAD_INPUT` for a wrong number of formats.
    pub fn new(file: &ProblemFile, format: Vec<Option<Format>>) -> Result<MixedDiffusion, SplitError> {
        let no = |why: &str| SplitError::mode_unsupported("exact", format!("a device with a fixed-point number format cannot run this problem ({why})"));
        if file.kind != "heat" {
            return Err(no(&format!("only the explicit heat step is converted to fixed point, with a bound of the error; \"{}\" has no such bound", file.kind)));
        }
        let inst = &file.instance;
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
        let m = MixedDiffusion { dims, ndim: inst.grid.len(), grid: inst.grid.clone(), boundary: inst.boundary, initial: file.initial, r, format };
        for (v, f) in m.format.iter().enumerate() {
            if let Some(f) = f {
                if f.raw(r).is_none() || f.raw(m.start(v)).is_none() {
                    return Err(no(&format!("the coefficient {r} or an initial value does not fit q{}.{}", f.int_bits, f.frac_bits)));
                }
            }
        }
        Ok(m)
    }

    fn coords(&self, v: usize) -> [usize; 3] {
        [v % self.dims[0], v / self.dims[0] % self.dims[1], v / (self.dims[0] * self.dims[1])]
    }

    /// The initial value of unit `v` as the problem gives it.
    fn start(&self, v: usize) -> f64 {
        self.initial.value(&self.grid, self.coords(v))
    }

    /// The largest number of faces of a unit: two per dimension.
    pub fn faces(&self) -> u32 {
        2 * self.ndim as u32
    }

    /// The largest magnitude of an initial value.
    pub fn largest_initial(&self) -> f64 {
        (0..self.format.len()).map(|v| self.start(v).abs()).fold(0.0, f64::max)
    }

    /// The coarsest quantum among the units' formats; `None` if every unit computes in floating point.
    pub fn coarsest_quantum(&self) -> Option<f64> {
        self.format.iter().flatten().map(Format::quantum).fold(None, |m: Option<f64>, q| Some(m.map_or(q, |m| m.max(q))))
    }

    /// [`error_bound`] for this problem after `steps` steps; `Some(0.0)` if no unit is in fixed point.
    pub fn error_bound(&self, steps: u64) -> Option<f64> {
        match self.coarsest_quantum() {
            None => Some(0.0),
            Some(q) => error_bound(q, self.faces(), self.largest_initial(), steps),
        }
    }

    /// The same problem with every unit in floating point: the run the bound compares with.
    pub fn floating(&self) -> MixedDiffusion {
        MixedDiffusion { format: alloc::vec![None; self.format.len()], ..self.clone() }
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

#[derive(Clone, Copy)]
enum Neighbour {
    Unit(usize),
    /// No face: nothing flows.
    None,
    /// The fixed boundary value 0.
    Zero,
}

impl VertexModel for MixedDiffusion {
    /// The value; for a unit in fixed point it is always a whole number of quanta.
    type State = f64;

    fn init(&self, v: usize) -> f64 {
        match self.format[v] {
            Some(f) => f.value(f.raw(self.start(v)).expect("checked when the model was made")),
            None => self.start(v),
        }
    }

    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }

    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let u = *u;
        match self.format[v] {
            None => {
                let mut sum = 0.0;
                for nb in self.neighbours(v) {
                    match nb {
                        Neighbour::Unit(w) => sum += input(w) - u,
                        Neighbour::Zero => sum += 0.0 - u,
                        Neighbour::None => {}
                    }
                }
                u + self.r * sum
            }
            Some(f) => {
                // whole numbers of quanta throughout; what was received is converted first. A value outside the
                // format cannot arise within the bound's assumptions; if it does, the step fails loudly.
                let own = f.raw(u).expect("a fixed-point unit holds a value of its format");
                let mut sum: i64 = 0;
                for nb in self.neighbours(v) {
                    match nb {
                        Neighbour::Unit(w) => sum += f.raw(input(w)).expect("a received value outside the fixed-point format") - own,
                        Neighbour::Zero => sum -= own,
                        Neighbour::None => {}
                    }
                }
                let r = f.raw(self.r).expect("checked when the model was made");
                let change = f.mul(r, sum).expect("a product outside the fixed-point format");
                f.value(own + change)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversion_and_products_round_to_the_nearest_quantum() {
        let q = Format { int_bits: 15, frac_bits: 16 };
        assert_eq!(q.quantum(), 1.0 / 65536.0);
        assert_eq!(q.raw(1.0), Some(65536));
        assert_eq!(q.raw(-0.5), Some(-32768));
        // a tie goes away from zero; below a tie, towards the nearer one
        assert_eq!(q.raw(1.5 / 65536.0), Some(2));
        assert_eq!(q.raw(-1.5 / 65536.0), Some(-2));
        assert_eq!(q.raw(1.49 / 65536.0), Some(1));
        assert_eq!(q.value(q.raw(0.2).unwrap()), 13107.0 / 65536.0);
        assert!((q.value(q.raw(0.2).unwrap()) - 0.2).abs() <= q.quantum() / 2.0);
        // the ends of the format
        assert_eq!(q.raw(32767.99998), Some(q.max_raw()));
        assert_eq!(q.raw(32768.0), None);
        assert_eq!(q.raw(-40000.0), None);
        assert_eq!(q.raw(f64::NAN), None);
        // 0.5 × 0.25 = 0.125 exactly; 3 quanta × 0.5 = 1.5 quanta, a tie: 2
        assert_eq!(q.mul(q.raw(0.5).unwrap(), q.raw(0.25).unwrap()), q.raw(0.125));
        assert_eq!(q.mul(3, 32768), Some(2));
        assert_eq!(q.mul(-3, 32768), Some(-2));
        assert_eq!(q.mul(q.raw(30000.0).unwrap(), q.raw(2.0).unwrap()), None);
        // formats and what is refused
        assert_eq!(Format::of(Numeric::F64).unwrap(), None);
        assert_eq!(Format::of(Numeric::Fixed { int_bits: 7, frac_bits: 24 }).unwrap(), Some(Format { int_bits: 7, frac_bits: 24 }));
        assert_eq!(Format::of(Numeric::Fixed { int_bits: 31, frac_bits: 32 }).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    }

    #[test]
    fn the_bound_grows_with_the_steps_and_ends_where_the_format_is_too_coarse() {
        let q = 1.0 / 65536.0;
        let b10 = error_bound(q, 4, 1.0, 10).unwrap();
        let b100 = error_bound(q, 4, 1.0, 100).unwrap();
        assert!(b10 > q / 2.0 && b100 > b10);
        // by hand for 100 steps: (q/2 + 100 q (1 + 4)) / (1 − 400 q), plus the floating-point term
        let by_hand = (q / 2.0 + 100.0 * q * 5.0) / (1.0 - 400.0 * q);
        assert!(b100 >= by_hand && b100 < by_hand * 1.000001);
        assert_eq!(error_bound(q, 4, 1.0, 0).map(|b| b >= q / 2.0), Some(true));
        // 2^16 / 4 steps and more: no bound
        assert!(error_bound(q, 4, 1.0, 16383).is_some());
        assert_eq!(error_bound(q, 4, 1.0, 16384), None);
    }
}
