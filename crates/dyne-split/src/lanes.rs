//! Dyne's functions and the element-by-element operators for many numbers at once (issue #623,
//! `docs/design/2027-01-01-faster-operators.md`), with the bits of [`crate::num`] and of one number after another.
//!
//! - `exp`, `tanh` and `sigmoid` do the operations of [`crate::num`] in the same order, for [`LANES`] arguments side by side.
//!   Where the scalar function chooses between two formulas, both are computed and one result is taken.
//! - `erf` in 32 bits is another formula: a polynomial whose result differs from [`crate::num::erf`] by less than a known
//!   bound. If every number within the bound rounds to the same 32-bit number, that is the result; if not (3 in 100,000),
//!   [`crate::num::erf`] itself is computed. A test compares a sample of all 32-bit arguments, and an ignored one all of them.
//! - The code is portable and compiled again for AVX2 and AVX-512, as in [`crate::products`].
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use core::ops::{Div, Sub};
use std::vec::Vec;

use crate::num;
use crate::products::Real;

/// Arguments computed side by side.
const LANES: usize = 16;

/// A number of one of the two formats, with all four operations.
pub(crate) trait Number: Real + Sub<Output = Self> + Div<Output = Self> + PartialOrd {
    /// `x` rounded to the format.
    fn rounded(x: f64) -> Self;
    fn root(self) -> Self;
    /// [`num::erf`] of the arguments, in the format.
    fn erf(x: &[Self; LANES]) -> [Self; LANES];
}

impl Number for f32 {
    #[inline(always)]
    fn rounded(x: f64) -> f32 {
        x as f32
    }
    #[inline(always)]
    fn root(self) -> f32 {
        self.sqrt()
    }
    #[inline(always)]
    fn erf(x: &[f32; LANES]) -> [f32; LANES] {
        erf_narrow(x)
    }
}

impl Number for f64 {
    #[inline(always)]
    fn rounded(x: f64) -> f64 {
        x
    }
    #[inline(always)]
    fn root(self) -> f64 {
        self.sqrt()
    }
    #[inline(always)]
    fn erf(x: &[f64; LANES]) -> [f64; LANES] {
        x.map(num::erf)
    }
}

/// `1 / n!` for `n` from `N - 1 + LAST` down to `LAST`, each as the scalar functions compute it: the factorial divided down
/// from the largest.
const fn inverse_factorials<const N: usize>(largest: f64) -> [f64; N] {
    let (mut out, mut factorial, mut n, mut k) = ([0.0; N], largest, 0.0, 0);
    // n! = `largest`
    let mut f = 1.0;
    while f < largest {
        n += 1.0;
        f *= n;
    }
    while k < N {
        out[k] = 1.0 / factorial;
        factorial /= n;
        n -= 1.0;
        k += 1;
    }
    out
}

/// For [`num::exp`]: n = 14 down to 0.
const FOR_EXP: [f64; 15] = inverse_factorials(87_178_291_200.0);
/// For `e^y - 1`: n = 18 down to 1.
const FOR_EXPM1: [f64; 18] = inverse_factorials(6_402_373_705_728_000.0);

/// `2^k` for `-1022 <= k <= 1023`.
#[inline(always)]
fn pow2(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// [`num::exp`].
#[inline(always)]
fn exp(x: &[f64; LANES]) -> [f64; LANES] {
    const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
    const INV_LN2: f64 = 1.442_695_040_888_963_387_00;
    let (mut out, mut k, mut r, mut p) = ([0.0; LANES], [0i32; LANES], [0.0; LANES], [FOR_EXP[0]; LANES]);
    for i in 0..LANES {
        // beyond these the result below is replaced; a not-a-number becomes the lower one
        let y = if x[i] > -746.0 { x[i] } else { -746.0 };
        let y = if y < 710.0 { y } else { 710.0 };
        k[i] = (y * INV_LN2 + if y < 0.0 { -0.5 } else { 0.5 }) as i32;
        let whole = f64::from(k[i]);
        r[i] = (y - whole * LN2_HI) - whole * LN2_LO;
    }
    for c in &FOR_EXP[1..] {
        for i in 0..LANES {
            p[i] = p[i] * r[i] + c;
        }
    }
    for i in 0..LANES {
        let half = k[i] / 2;
        let y = p[i] * pow2(half) * pow2(k[i] - half);
        let y = if x[i] > 709.782712893384 { f64::INFINITY } else { y };
        let y = if x[i] < -745.2 { 0.0 } else { y };
        out[i] = if x[i].is_nan() { x[i] } else { y };
    }
    out
}

/// [`num::tanh`].
#[inline(always)]
fn tanh(x: &[f64; LANES]) -> [f64; LANES] {
    let (mut a, mut y) = ([0.0; LANES], [0.0; LANES]);
    for i in 0..LANES {
        a[i] = if x[i] < 0.0 { -x[i] } else { x[i] };
        y[i] = 2.0 * a[i];
    }
    let e = exp(&y);
    let mut m = [FOR_EXPM1[0]; LANES];
    for c in &FOR_EXPM1[1..] {
        for i in 0..LANES {
            m[i] = m[i] * y[i] + c;
        }
    }
    let mut out = [0.0; LANES];
    for i in 0..LANES {
        let m = m[i] * y[i];
        let (small, middle) = (m / (m + 2.0), (e[i] - 1.0) / (e[i] + 1.0));
        let t = if a[i] < 20.0 { middle } else { 1.0 };
        let t = if a[i] < 0.25 { small } else { t };
        let t = if x[i] < 0.0 { -t } else { t };
        // (keeps the sign of zero)
        out[i] = if x[i] == 0.0 || x[i].is_nan() { x[i] } else { t };
    }
    out
}

/// [`num::sigmoid`].
#[inline(always)]
fn sigmoid(x: &[f64; LANES]) -> [f64; LANES] {
    let mut below = [0.0; LANES];
    for i in 0..LANES {
        below[i] = if x[i] >= 0.0 { -x[i] } else { x[i] };
    }
    let e = exp(&below);
    let mut out = [0.0; LANES];
    for i in 0..LANES {
        let y = if x[i] >= 0.0 { 1.0 } else { e[i] } / (1.0 + e[i]);
        out[i] = if x[i].is_nan() { x[i] } else { y };
    }
    out
}

/// `erf(x) / x` as a polynomial in `x^2` for `|x| < 2`, the highest power first (Chebyshev fit of 17 terms with 40 digits;
/// it is within 1e-16).
#[allow(clippy::excessive_precision)]
const ERF_LOW: [f64; 17] = [
    2.619882931797671e-16, -1.290558908799701e-14, 3.3058796986101817e-13, -6.060071346338324e-12, 9.151576260509744e-11, -1.2205905837961665e-09,
    1.478725591131933e-08, -1.6362302229665498e-07, 1.6461642709130725e-06, -1.4925603960432574e-05, 0.00012055329686329773, -0.0008548326860291486,
    0.005223977620103297, -0.026866170644069265, 0.11283791670943988, -0.3761263890318329, 1.1283791670955126,
];
/// `1 - erf(x)` as a polynomial in `x - 3` for `2 <= x < 4` (the same way; within 2e-13).
const ERF_HIGH: [f64; 17] = [
    -1.1257249478385739e-08, -1.0081607774388967e-07, 4.85879019381451e-07, -2.3695916346932455e-07, -3.0604485920381665e-06, 1.0898870664084416e-05,
    -1.5600879876907543e-05, -1.3962449423379508e-05, 0.00013477252263433898, -0.00039055500830514195, 0.0007380418905905844, -0.0010165499251232903,
    0.0010443978387871785, -0.0007891004388119949, 0.0004177591568964773, -0.0001392530558809378, 2.209049699858544e-05,
];
/// How far the polynomials may be from [`num::erf`], as a part of the result: several times what they are.
const ERF_BOUND: f64 = 1e-12;

/// [`num::erf`] rounded to 32 bits.
#[inline(always)]
fn erf_narrow(x: &[f32; LANES]) -> [f32; LANES] {
    let mut a = [0.0; LANES];
    for i in 0..LANES {
        a[i] = f64::from(x[i].abs());
    }
    let (mut low, mut high) = ([ERF_LOW[0]; LANES], [ERF_HIGH[0]; LANES]);
    for (l, h) in ERF_LOW[1..].iter().zip(&ERF_HIGH[1..]) {
        for i in 0..LANES {
            low[i] = low[i] * (a[i] * a[i]) + l;
            high[i] = high[i] * (a[i] - 3.0) + h;
        }
    }
    let (mut out, mut sure) = ([0.0f32; LANES], [true; LANES]);
    for i in 0..LANES {
        let y = if a[i] < 2.0 { low[i] * a[i] } else { 1.0 - high[i] };
        let y = if a[i] < 4.0 { y } else { 1.0 };
        let (below, above) = ((y * (1.0 - ERF_BOUND)) as f32, (y * (1.0 + ERF_BOUND)) as f32);
        sure[i] = below == above;
        // (the series of `num::erf` gives +0 for -0)
        out[i] = if x[i] == 0.0 { 0.0 } else { below.copysign(x[i]) };
    }
    for i in 0..LANES {
        // (not-a-number is never sure of itself)
        if !sure[i] || x[i].is_nan() {
            out[i] = num::erf(f64::from(x[i])) as f32;
        }
    }
    out
}

/// A function of one number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Function {
    Exp,
    Tanh,
    Sigmoid,
    Erf,
    Sqrt,
    Neg,
    Reciprocal,
}

/// An operation on two numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Operation {
    Add,
    Sub,
    Mul,
    Div,
}

/// A function of [`LANES`] numbers, as a type: a function or a closure that is handed over may be compiled by itself, without
/// the processor's wide instructions; a method of a type is compiled into its caller.
trait Lanes<T> {
    fn of(x: &[T; LANES]) -> [T; LANES];
}

macro_rules! lanes_of {
    ($($name:ident: $function:ident),*) => {$(
        struct $name;
        impl<T: Number> Lanes<T> for $name {
            #[inline(always)]
            fn of(x: &[T; LANES]) -> [T; LANES] {
                let mut wide = [0.0; LANES];
                for i in 0..LANES {
                    wide[i] = x[i].into();
                }
                let y = $function(&wide);
                let mut out = [T::default(); LANES];
                for i in 0..LANES {
                    out[i] = T::rounded(y[i]);
                }
                out
            }
        }
    )*};
}

lanes_of!(Exp: exp, Tanh: tanh, Sigmoid: sigmoid);

struct Erf;
impl<T: Number> Lanes<T> for Erf {
    #[inline(always)]
    fn of(x: &[T; LANES]) -> [T; LANES] {
        T::erf(x)
    }
}

#[inline(always)]
fn by_lanes<T: Number, F: Lanes<T>>(x: &[T], out: &mut Vec<T>) {
    let (whole, rest) = x.as_chunks::<LANES>();
    for x in whole {
        out.extend_from_slice(&F::of(x));
    }
    if !rest.is_empty() {
        let mut last = [T::default(); LANES];
        last[..rest.len()].copy_from_slice(rest);
        out.extend_from_slice(&F::of(&last)[..rest.len()]);
    }
}

#[inline(always)]
fn apply_here<T: Number>(f: Function, x: &[T], out: &mut Vec<T>) {
    match f {
        Function::Exp => by_lanes::<T, Exp>(x, out),
        Function::Tanh => by_lanes::<T, Tanh>(x, out),
        Function::Sigmoid => by_lanes::<T, Sigmoid>(x, out),
        Function::Erf => by_lanes::<T, Erf>(x, out),
        Function::Sqrt => out.extend(x.iter().map(|x| x.root())),
        // (`-x` of both formats is that of 64 bits)
        Function::Neg => out.extend(x.iter().map(|&x| T::rounded(-x.into()))),
        Function::Reciprocal => out.extend(x.iter().map(|&x| T::rounded(1.0) / x)),
    }
}

#[inline(always)]
fn combine_here<T: Number>(f: Operation, a: &[T], b: &[T], out: &mut Vec<T>) {
    let pairs = a.iter().zip(b);
    match f {
        Operation::Add => out.extend(pairs.map(|(&a, &b)| a + b)),
        Operation::Sub => out.extend(pairs.map(|(&a, &b)| a - b)),
        Operation::Mul => out.extend(pairs.map(|(&a, &b)| a * b)),
        Operation::Div => out.extend(pairs.map(|(&a, &b)| a / b)),
    }
}

/// `Softmax` of one row, as the general path computes it: the largest number, the sum of `e^(x - largest)` in the order of
/// the row, and the quotients.
#[inline(always)]
fn softmax_here<T: Number>(row: &[T], some: &mut Vec<T>, less: &mut Vec<T>, out: &mut Vec<T>) {
    let largest = row.iter().fold(T::rounded(f64::NEG_INFINITY), |m, &x| if x > m { x } else { m });
    less.clear();
    less.extend(row.iter().map(|&x| x - largest));
    some.clear();
    by_lanes::<T, Exp>(less, some);
    let sum = some.iter().fold(T::default(), |sum, &e| sum + e);
    out.extend(some.iter().map(|&e| e / sum));
}

/// Sums of rows of `n` numbers, each from 0 in the order of its row; up to [`LANES`] rows side by side.
#[inline(always)]
fn row_sums_here<T: Number>(x: &[T], n: usize, out: &mut Vec<T>) {
    for rows in x.chunks(n * LANES) {
        let mut sums = [T::default(); LANES];
        if rows.len() == n * LANES {
            for j in 0..n {
                for (r, sum) in sums.iter_mut().enumerate() {
                    *sum = *sum + rows[r * n + j];
                }
            }
        } else {
            for (sum, row) in sums.iter_mut().zip(rows.chunks(n)) {
                *sum = row.iter().fold(T::default(), |sum, &x| sum + x);
            }
        }
        out.extend_from_slice(&sums[..rows.len() / n]);
    }
}

/// Makes of `$here` a function that runs the widest version the processor has.
macro_rules! widest {
    ($(#[$doc:meta])* $name:ident, $here:ident, ($($arg:ident: $type:ty),*)) => {
        $(#[$doc])*
        pub(crate) fn $name<T: Number>($($arg: $type),*) {
            #[cfg(target_arch = "x86_64")]
            {
                /// # Safety
                /// The processor must have AVX-512F.
                #[target_feature(enable = "avx512f")]
                unsafe fn avx512<T: Number>($($arg: $type),*) {
                    $here($($arg),*);
                }
                /// # Safety
                /// The processor must have AVX2.
                #[target_feature(enable = "avx2")]
                unsafe fn avx2<T: Number>($($arg: $type),*) {
                    $here($($arg),*);
                }
                if std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: the processor has what the function needs, as just asked
                    return unsafe { avx512($($arg),*) };
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: as above
                    return unsafe { avx2($($arg),*) };
                }
            }
            $here($($arg),*);
        }
    };
}

widest!(
    /// Adds `f` of every number of `x` at the end of `out`.
    apply, apply_here, (f: Function, x: &[T], out: &mut Vec<T>));
widest!(
    /// Adds `a[i] f b[i]` at the end of `out`.
    combine, combine_here, (f: Operation, a: &[T], b: &[T], out: &mut Vec<T>));
widest!(
    /// Adds the `Softmax` of `row` at the end of `out`; `some` and `less` are room for numbers in between.
    softmax, softmax_here, (row: &[T], some: &mut Vec<T>, less: &mut Vec<T>, out: &mut Vec<T>));
widest!(
    /// Adds the sum of every row of `n` numbers of `x` at the end of `out`.
    row_sums, row_sums_here, (x: &[T], n: usize, out: &mut Vec<T>));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::Format;

    /// Bits, every not-a-number alike.
    fn bits<T: Number>(x: T) -> u64 {
        let x: f64 = x.into();
        if x.is_nan() { 1 } else { x.to_bits() }
    }

    /// Arguments over every size and sign, those where the functions change their formula, and not-a-number.
    fn arguments(count: u64) -> Vec<f64> {
        let edges = [0.0, 5e-324, 1e-300, 1e-45, 0.125, 0.25, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 708.4, 709.782712893384, 710.0, 745.1, 745.2, 746.0, 1e30, f64::MAX, f64::INFINITY, f64::NAN];
        let near = |x: f64| [x, f64::from_bits(x.to_bits().wrapping_sub(1)), f64::from_bits(x.to_bits() + 1)];
        let mut out: Vec<f64> = edges.iter().flat_map(|&x| near(x)).flat_map(|x| [x, -x]).collect();
        for k in 0..count {
            let b = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let part = (b >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            out.extend([f64::from_bits(b), part, part * 8.0, part * 760.0]);
        }
        out
    }

    /// The scalar code compiled in, and the widest version of this processor.
    fn both<T: Number>(f: Function, x: &[T]) -> [Vec<T>; 2] {
        let (mut here, mut widest) = (Vec::new(), Vec::new());
        apply_here(f, x, &mut here);
        apply(f, x, &mut widest);
        [here, widest]
    }

    fn functions_are_those_of_num<T: Number>(format: Format) {
        let x: Vec<T> = arguments(20_000).into_iter().map(T::rounded).collect();
        let scalar: [(Function, fn(Format, f64) -> f64); 7] = [
            (Function::Exp, Format::exp),
            (Function::Tanh, Format::tanh),
            (Function::Sigmoid, Format::sigmoid),
            (Function::Erf, Format::erf),
            (Function::Sqrt, Format::sqrt),
            (Function::Neg, |f, x| f.round(-x)),
            (Function::Reciprocal, |f, x| f.div(1.0, x)),
        ];
        for (f, one) in scalar {
            for got in both(f, &x) {
                assert_eq!(got.len(), x.len());
                for (&x, got) in x.iter().zip(got) {
                    assert_eq!(bits(got), bits(T::rounded(one(format, x.into()))), "{f:?} of {:e} in {}", x.into(), format.name());
                }
            }
        }
    }

    #[test]
    fn functions_side_by_side_have_the_bits_of_one_after_another() {
        functions_are_those_of_num::<f32>(Format::F32);
        functions_are_those_of_num::<f64>(Format::F64);
    }

    /// `erf` of every `step`-th 32-bit number from 0 to 8, and of its negative.
    fn erf_of_every(step: usize) {
        let all: Vec<u32> = (0..=8.0f32.to_bits()).step_by(step).collect();
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        std::thread::scope(|s| {
            for part in all.chunks(all.len().div_ceil(threads)) {
                s.spawn(move || {
                    for few in part.chunks(1024) {
                        let x: Vec<f32> = few.iter().flat_map(|&b| [f32::from_bits(b), -f32::from_bits(b)]).collect();
                        let mut got = Vec::new();
                        apply(Function::Erf, &x, &mut got);
                        for (x, got) in x.chunks(2).zip(got.chunks(2)) {
                            let want = num::erf(f64::from(x[0])) as f32;
                            let negative = num::erf(f64::from(x[1])) as f32;
                            assert_eq!((got[0].to_bits(), got[1].to_bits()), (want.to_bits(), negative.to_bits()), "erf({:e})", x[0]);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn erf_in_32_bits_is_the_64_bit_function_rounded() {
        erf_of_every(4801);
    }

    /// Every 32-bit number up to 8 (beyond, both give 1): a minute or two on four processors.
    #[test]
    #[ignore = "every 32-bit number; run it when `erf` changes: cargo test --release -p dyne-split --lib erf_of_all -- --ignored"]
    fn erf_of_all_32_bit_numbers() {
        // (in pieces: the list of arguments takes room)
        erf_of_every(3);
        let last = 8.0f32.to_bits();
        for first in [1, 2] {
            (first..=last).step_by(3 << 24).for_each(|from| {
                let x: Vec<f32> = (from..=last).step_by(3).take(1 << 24).map(f32::from_bits).collect();
                let threads = std::thread::available_parallelism().map_or(1, usize::from);
                std::thread::scope(|s| {
                    for x in x.chunks(x.len().div_ceil(threads)) {
                        s.spawn(move || {
                            let mut got = Vec::new();
                            apply(Function::Erf, x, &mut got);
                            x.iter().zip(got).for_each(|(&x, got)| assert_eq!(got.to_bits(), (num::erf(f64::from(x)) as f32).to_bits(), "erf({x:e})"));
                        });
                    }
                });
            });
        }
    }

    fn rows_are_their_plain_loops<T: Number>(format: Format) {
        let f = format;
        let x: Vec<T> = arguments(3000).into_iter().filter(|x| x.abs() < 1e30).map(T::rounded).collect();
        for n in [1, 3, 16, 77, 256] {
            let x = &x[..x.len() / n * n];
            let (mut soft, mut some, mut less, mut sums) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            row_sums(x, n, &mut sums);
            for (k, row) in x.chunks(n).enumerate() {
                softmax(row, &mut some, &mut less, &mut soft);
                let largest = row.iter().fold(f64::NEG_INFINITY, |m, &x| if x.into() > m { x.into() } else { m });
                let sum = f.sum(row.iter().map(|&x| f.exp(f.sub(x.into(), largest))));
                assert_eq!(bits(sums[k]), bits(T::rounded(f.sum(row.iter().map(|&x| x.into())))), "the sum of row {k} of {n}");
                for (j, &x) in row.iter().enumerate() {
                    assert_eq!(bits(soft[k * n + j]), bits(T::rounded(f.div(f.exp(f.sub(x.into(), largest)), sum))), "Softmax, row {k} of {n}");
                }
            }
        }
        let (a, b) = (&x[..x.len() - 7], &x[7..]);
        for (op, one) in [(Operation::Add, Format::add as fn(Format, f64, f64) -> f64), (Operation::Sub, Format::sub), (Operation::Mul, Format::mul), (Operation::Div, Format::div)] {
            let mut got = Vec::new();
            combine(op, a, b, &mut got);
            for ((&a, &b), got) in a.iter().zip(b).zip(got) {
                assert_eq!(bits(got), bits(T::rounded(one(f, a.into(), b.into()))), "{op:?}");
            }
        }
    }

    #[test]
    fn rows_and_pairs_have_the_bits_of_their_plain_loops() {
        rows_are_their_plain_loops::<f32>(Format::F32);
        rows_are_their_plain_loops::<f64>(Format::F64);
    }
}
