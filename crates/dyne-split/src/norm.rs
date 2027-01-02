//! Sums of squares that neither overflow nor vanish.
//!
//! The square of a number leaves the range of a floating-point format long before the number does: in `f32` the square
//! of `1e25` is infinite and that of `1e-25` is 0. A measure formed from such squares says that everything is small, or
//! that two different things are the same. Here the numbers are multiplied by a power of two before they are squared,
//! which is exact, and only where the largest of them asks for it ([`factor`]): inside that range nothing is multiplied,
//! and every sum has the bits it has without this module.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use crate::builtin_run::Arithmetic;
#[cfg(feature = "std")]
use crate::error::SplitError;

/// The largest magnitude; a value that is not a number is not looked at.
pub(crate) fn largest(v: impl Iterator<Item = f64>) -> f64 {
    v.fold(0.0f64, |m, x| m.max(x.abs()))
}

/// The power of two that numbers with the largest magnitude `largest` are multiplied by before they are squared in the
/// format `f`: 1 while `largest` is between `2^-30` and `2^40` in `f32`, `2^-300` and `2^300` in `f64`, and else the one
/// that brings it to between 1 and 2. At the lower limit the squares of numbers down to `2^-33` (`f32`) or `2^-211`
/// (`f64`) of the largest are normal numbers, and those down to `2^-44` and `2^-237` are above 0; at the upper limit
/// `2^40` of the largest squares have a finite sum. 1 for 0 and for infinity.
pub(crate) fn factor(f: Arithmetic, largest: f64) -> f64 {
    let (low, high) = match f {
        Arithmetic::F32 => (-30, 40),
        Arithmetic::F64 => (-300, 300),
    };
    if largest == 0.0 || !largest.is_finite() {
        return 1.0;
    }
    let exponent = libm::ilogb(largest);
    if (low..high).contains(&exponent) {
        1.0
    } else {
        // (at most 2^1023: a number below 2^-1023 is brought to below 1, which is near enough)
        libm::ldexp(1.0, (-exponent).min(1023))
    }
}

/// How a solve measures its residuals against its right-hand side, by their 2-norms, in the format of the solve.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Measure {
    f: Arithmetic,
    /// one exact number for all parts: every part multiplies its residuals by it before it squares them
    factor: f64,
    /// the sum of the squares of the right-hand side, times `factor` squared; `None` for a right-hand side of zeros
    rhs: Option<f64>,
}

#[cfg(feature = "std")]
impl Measure {
    /// For the right-hand side `rhs`, not yet rounded to the format. An error when it is not zero and the format
    /// cannot hold it: when its largest value is not finite there, or is below the smallest normal number.
    pub fn of(f: Arithmetic, rhs: &[f64]) -> Result<Measure, SplitError> {
        if rhs.iter().all(|&c| c == 0.0) {
            return Ok(Measure { f, factor: 1.0, rhs: None });
        }
        let refuse = |why: &str| Err(SplitError::bad_input("rhs", alloc::format!("the right-hand side of the solve {why} in {}, the format the devices compute in (largest magnitude {:e}): choose other units, or compute in f64", f.name(), largest(rhs.iter().copied()))));
        if rhs.iter().any(|&c| !f.round(c).is_finite()) {
            return refuse("has a value that is not finite");
        }
        let most = largest(rhs.iter().map(|&c| f.round(c)));
        let smallest_normal = match f {
            Arithmetic::F32 => f64::from(f32::MIN_POSITIVE),
            Arithmetic::F64 => f64::MIN_POSITIVE,
        };
        if most < smallest_normal {
            return refuse("is not zero but too small for a full number");
        }
        let mut m = Measure { f, factor: factor(f, most), rhs: None };
        let sum = rhs.iter().fold(0.0, |s, &c| f.add(s, m.square(f.round(c))));
        if !(sum.is_finite() && sum > 0.0) {
            return refuse("has a sum of squares that is not a positive finite number");
        }
        m.rhs = Some(sum);
        Ok(m)
    }

    /// What every part multiplies its residuals by before it squares them.
    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// The square of a residual, as the sums have it.
    #[inline]
    pub fn square(&self, r: f64) -> f64 {
        let r = if self.factor == 1.0 { r } else { self.f.mul(r, self.factor) };
        self.f.mul(r, r)
    }

    /// The sum of the squares of one part's residuals, whose largest magnitude is `largest`: `sum`, or the smallest
    /// number above 0 where every square vanished although a residual is not zero.
    pub fn of_part(&self, sum: f64, largest: f64) -> f64 {
        if sum == 0.0 && largest > 0.0 {
            match self.f {
                Arithmetic::F32 => f64::from(f32::from_bits(1)),
                Arithmetic::F64 => f64::from_bits(1),
            }
        } else {
            sum
        }
    }

    /// Whether residuals whose squares add up to `squares` are within `tolerance` relative to the right-hand side
    /// (2-norms, compared in `f64`): `sqrt(sum r²) <= tolerance * sqrt(sum c²)`. Against a right-hand side of zeros
    /// only residuals of zero are. A sum that is not finite is not within any tolerance.
    pub fn converged(&self, squares: f64, tolerance: f64) -> bool {
        match self.rhs {
            Some(rhs) => squares.is_finite() && libm::sqrt(squares) <= tolerance * libm::sqrt(rhs),
            None => squares == 0.0,
        }
    }
}

/// The sums of the squares of the differences `x - reference` and of the references, over the pairs `(x, reference)`,
/// both times the same factor (1 for numbers of ordinary size): their quotient is the square of the relative L2
/// difference. The first is above 0 whenever two numbers differ.
pub(crate) fn difference_squares(pairs: impl Iterator<Item = (f64, f64)> + Clone) -> (f64, f64) {
    let by = factor(Arithmetic::F64, largest(pairs.clone().flat_map(|(a, b)| [a, b])));
    let (mut d, mut r, mut differ) = (0.0f64, 0.0f64, false);
    for (a, b) in pairs {
        let (a, b) = if by == 1.0 { (a, b) } else { (a * by, b * by) };
        d += (a - b) * (a - b);
        r += b * b;
        differ |= a != b;
    }
    (if d == 0.0 && differ { f64::from_bits(1) } else { d }, r)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn ordinary_numbers_are_not_scaled_and_the_others_exactly() {
        for x in [1.0, 1e-9, 1e12, 0.0, f64::INFINITY] {
            assert_eq!(factor(Arithmetic::F32, x), 1.0, "{x}");
        }
        for (f, sizes) in [(Arithmetic::F32, &[1e-37, 2.5e-25, 1e-10, 1e13, 2.5e19, 3e38][..]), (Arithmetic::F64, &[1e-307, 1e-160, 1e155, 1e308])] {
            for &x in sizes {
                let (x, by) = (f.round(x), factor(f, f.round(x)));
                let y = f.mul(x, by);
                assert!((1.0..2.0).contains(&y) && f.round(by) == by && y / by == x, "{x} {by} {y}");
            }
        }
    }

    #[test]
    fn a_measure_is_the_same_for_a_problem_in_other_units() {
        let c = [3.0, -0.5, 0.0, 1.25];
        for f in [Arithmetic::F32, Arithmetic::F64] {
            for power in [-120, -100, -40, 0, 30, 60, 120] {
                let unit = libm::ldexp(1.0, power);
                let m = Measure::of(f, &c.map(|x| x * unit)).unwrap();
                for (r, within) in [(0.0, true), (3.2e-4, true), (3.4e-4, false), (3.0, false)] {
                    assert_eq!(m.converged(m.of_part(m.square(f.round(r * unit)), r), 1e-4), within, "{f:?} {power} {r}");
                }
            }
        }
    }

    #[test]
    fn what_the_format_cannot_hold_is_refused_and_zeros_are_zeros() {
        for (f, bad) in [(Arithmetic::F32, &[1e39, 1e-46, 1e-39, f64::NAN][..]), (Arithmetic::F64, &[f64::INFINITY, 1e-310, f64::NAN])] {
            for &x in bad {
                assert!(Measure::of(f, &[0.0, x]).is_err(), "{f:?} {x}");
            }
            let zeros = Measure::of(f, &[0.0, 0.0]).unwrap();
            assert!(zeros.converged(0.0, 1e-6) && !zeros.converged(1e-300, 1e-6));
            let one = Measure::of(f, &[1.0]).unwrap();
            assert!(!one.converged(f64::INFINITY, 0.5) && !one.converged(f64::NAN, 0.5));
            // a residual whose square vanishes is not nothing
            assert!(one.of_part(one.square(1e-200), 1e-200) > 0.0 && one.of_part(0.0, 0.0) == 0.0);
        }
    }

    #[test]
    fn two_different_tiny_or_huge_vectors_differ() {
        for unit in [1e-200, 1e-170, 1.0, 1e170, 1e300] {
            let (d, r) = difference_squares([(1.5 * unit, unit), (2.0 * unit, 2.0 * unit)].into_iter());
            assert!((libm::sqrt(d / r) - libm::sqrt(0.25 / 5.0)).abs() < 1e-15, "{unit}");
        }
        assert!(difference_squares([(1.0, 1.0), (1e-300, 0.0)].into_iter()).0 > 0.0);
        assert_eq!(difference_squares([(1.0, 1.0)].into_iter()).0, 0.0);
    }
}
