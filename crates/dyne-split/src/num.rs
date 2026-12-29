//! One number format on every device, and Dyne's own `exp`, `tanh`, `erf` and `sigmoid` (issue #561).
//!
//! A model that is split exactly must give the same bits on every device and on one device. Two things decide
//! the bits besides the order of the operations: the number format, and the mathematical functions. This module
//! fixes both.
//!
//! - **The format** ([`Format`]): 32-bit or 64-bit floating point, the same for every device of a plan and for
//!   the single-device run. Values are carried as `f64`; in the 32-bit format every operation rounds its operands
//!   and its result to 32 bits, which gives exactly the bits of computing in `f32` (a 32-bit value is also a
//!   64-bit value). Every operation is one addition, subtraction, multiplication or division of IEEE 754: no
//!   fused multiply-add, no reordering.
//! - **The functions** ([`exp`], [`tanh`], [`erf`], [`sigmoid`]): written here from additions, multiplications and
//!   divisions in a fixed order, so the same argument gives the same bits on every platform; no system library
//!   is called. In the 32-bit format a function is the 64-bit function of the 32-bit argument, rounded to 32
//!   bits. They are accurate to a few units in the last place of 64 bits (in the tests, against the `libm`
//!   crate: relative difference below 5e-16 for `exp`, 1e-15 for `tanh` and `sigmoid`, difference below 2e-15 for
//!   `erf`), which is not the same as correctly rounded: another library's last bits may differ.
//! - **Sums** ([`Format::sum_products`]): a sum of products starts from zero and adds one product at a time in the
//!   order given, the rule for every dot product, convolution and reduction.
//!
//! `no_std`; uses `libm` only for the square root, which IEEE 754 defines exactly.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

/// The largest finite number of 16-bit floating point (IEEE binary16).
pub const HALF_MAX: f32 = 65504.0;

/// `x` in 16-bit floating point (IEEE binary16), as its bits: rounded to the nearest, ties to the even one. What would be
/// beyond the range, infinities too, becomes the largest finite number of its sign, and the second value says so. Not-a-number stays so.
pub fn to_half(x: f32) -> (u16, bool) {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    if x.is_nan() {
        return (sign | 0x7e00, false);
    }
    let a = x.abs();
    // the distance of two neighbouring 16-bit numbers there is 2^(exponent - 10), and never below 2^-24
    let exponent = ((a.to_bits() >> 23) as i32 - 127).max(-14);
    let units = libm::rint(libm::scalbn(f64::from(a), 10 - exponent));
    // (the bits count the numbers upwards: rounding up to a power of 2 carries into the exponent by itself)
    let bits = if a.is_finite() { ((exponent + 14) as u32) * 1024 + units as u32 } else { u32::MAX };
    if bits > 0x7bff {
        return (sign | 0x7bff, true);
    }
    (sign | bits as u16, false)
}

/// The number that these bits of 16-bit floating point (IEEE binary16) stand for.
pub fn from_half(bits: u16) -> f32 {
    let (exponent, fraction) = (i32::from(bits >> 10 & 31), i32::from(bits & 1023));
    let a = match exponent {
        31 if fraction != 0 => f32::NAN,
        31 => f32::INFINITY,
        0 => libm::scalbnf(fraction as f32, -24),
        e => libm::scalbnf((1024 + fraction) as f32, e - 25),
    };
    if bits & 0x8000 != 0 { -a } else { a }
}

/// The number format of a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Format {
    /// 32-bit floating point.
    F32,
    /// 64-bit floating point.
    F64,
}

impl Format {
    /// The format's name: `f32` or `f64`.
    pub const fn name(self) -> &'static str {
        match self {
            Format::F32 => "f32",
            Format::F64 => "f64",
        }
    }

    /// Bytes of one value.
    pub const fn bytes(self) -> u64 {
        match self {
            Format::F32 => 4,
            Format::F64 => 8,
        }
    }

    /// `x` as a value of the format (rounded to 32 bits in the 32-bit format).
    #[inline]
    pub fn round(self, x: f64) -> f64 {
        match self {
            Format::F32 => f64::from(x as f32),
            Format::F64 => x,
        }
    }

    /// `a + b` in the format.
    #[inline]
    pub fn add(self, a: f64, b: f64) -> f64 {
        match self {
            Format::F32 => f64::from(a as f32 + b as f32),
            Format::F64 => a + b,
        }
    }

    /// `a - b` in the format.
    #[inline]
    pub fn sub(self, a: f64, b: f64) -> f64 {
        match self {
            Format::F32 => f64::from(a as f32 - b as f32),
            Format::F64 => a - b,
        }
    }

    /// `a * b` in the format.
    #[inline]
    pub fn mul(self, a: f64, b: f64) -> f64 {
        match self {
            Format::F32 => f64::from(a as f32 * b as f32),
            Format::F64 => a * b,
        }
    }

    /// `a / b` in the format.
    #[inline]
    pub fn div(self, a: f64, b: f64) -> f64 {
        match self {
            Format::F32 => f64::from(a as f32 / b as f32),
            Format::F64 => a / b,
        }
    }

    /// The square root in the format (exactly rounded, as IEEE 754 defines it).
    #[inline]
    pub fn sqrt(self, a: f64) -> f64 {
        match self {
            Format::F32 => f64::from(libm::sqrtf(a as f32)),
            Format::F64 => libm::sqrt(a),
        }
    }

    /// Dyne's [`exp`] in the format.
    pub fn exp(self, x: f64) -> f64 {
        self.round(exp(self.round(x)))
    }

    /// Dyne's [`tanh`] in the format.
    pub fn tanh(self, x: f64) -> f64 {
        self.round(tanh(self.round(x)))
    }

    /// Dyne's [`erf`] in the format.
    pub fn erf(self, x: f64) -> f64 {
        self.round(erf(self.round(x)))
    }

    /// Dyne's [`sigmoid`] in the format.
    pub fn sigmoid(self, x: f64) -> f64 {
        self.round(sigmoid(self.round(x)))
    }

    /// `Σ a_k * b_k` for the pairs in the order the iterator gives them: from zero, one product added at a
    /// time. The rule of every sum of a split model.
    pub fn sum_products(self, pairs: impl IntoIterator<Item = (f64, f64)>) -> f64 {
        let mut acc = 0.0f64;
        for (a, b) in pairs {
            acc = self.add(acc, self.mul(a, b));
        }
        acc
    }

    /// `Σ a_k` in the order the iterator gives the terms, from zero.
    pub fn sum(self, terms: impl IntoIterator<Item = f64>) -> f64 {
        let mut acc = 0.0f64;
        for a in terms {
            acc = self.add(acc, a);
        }
        acc
    }
}

/// `2^k` for `-1022 <= k <= 1023`, exactly.
fn pow2(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// `e^x`.
///
/// `x = k ln 2 + r` with `k` the nearest whole number and `|r| <= 0.35`; `e^r` is its Taylor polynomial of degree
/// 14 by Horner's rule; the result is scaled by `2^k` in two exact steps.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.782712893384 {
        return f64::INFINITY;
    }
    if x < -745.2 {
        return 0.0;
    }
    const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
    const INV_LN2: f64 = 1.442_695_040_888_963_387_00;
    let k = (x * INV_LN2 + if x < 0.0 { -0.5 } else { 0.5 }) as i64;
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    // 1 / n! for n = 14 down to 0; the factorials are whole numbers below 2^53
    let mut factorial = 87_178_291_200.0f64; // 14!
    let mut p = 1.0 / factorial;
    let mut n = 14.0f64;
    while n >= 1.0 {
        factorial /= n;
        p = p * r + 1.0 / factorial;
        n -= 1.0;
    }
    let k1 = k / 2;
    p * pow2(k1) * pow2(k - k1)
}

/// `e^y - 1` for `|y| <= 0.5`: the Taylor polynomial of degree 18 without its constant term.
fn expm1_small(y: f64) -> f64 {
    let mut factorial = 6_402_373_705_728_000.0f64; // 18!
    let mut p = 1.0 / factorial;
    let mut n = 18.0f64;
    while n >= 2.0 {
        factorial /= n;
        p = p * y + 1.0 / factorial;
        n -= 1.0;
    }
    p * y
}

/// The hyperbolic tangent.
///
/// For `|x| < 0.25`: `m / (m + 2)` with `m = e^(2|x|) - 1` from its own polynomial (no cancellation); up to 20:
/// `(e - 1) / (e + 1)` with `e = e^(2|x|)`; beyond: 1. The sign is put back at the end.
pub fn tanh(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = if x < 0.0 { -x } else { x };
    let t = if a < 0.25 {
        let m = expm1_small(2.0 * a);
        m / (m + 2.0)
    } else if a < 20.0 {
        let e = exp(2.0 * a);
        (e - 1.0) / (e + 1.0)
    } else {
        1.0
    };
    if x < 0.0 {
        -t
    } else if x == 0.0 {
        x // keeps the sign of zero
    } else {
        t
    }
}

/// The logistic function `1 / (1 + e^-x)`, computed as `e^x / (1 + e^x)` for negative `x` so that nothing
/// overflows.
pub fn sigmoid(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x >= 0.0 {
        1.0 / (1.0 + exp(-x))
    } else {
        let e = exp(x);
        e / (1.0 + e)
    }
}

/// The error function.
///
/// For `|x| < 2`: the series `2/√π Σ (-1)^n x^(2n+1) / (n! (2n+1))`, 41 terms added in order. From 2 to 6:
/// `1 - erfc(x)` with `erfc` from its continued fraction, 80 levels evaluated from the innermost. Beyond 6: 1.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    const TWO_OVER_SQRT_PI: f64 = 1.128_379_167_095_512_6;
    const ONE_OVER_SQRT_PI: f64 = 0.564_189_583_547_756_3;
    let a = if x < 0.0 { -x } else { x };
    let r = if a < 2.0 {
        let x2 = a * a;
        let mut term = a; // x^(2n+1) / n!
        let mut sum = a;
        let mut n = 1.0f64;
        while n <= 40.0 {
            term = term * (-x2) / n;
            sum += term / (2.0 * n + 1.0);
            n += 1.0;
        }
        TWO_OVER_SQRT_PI * sum
    } else if a < 6.0 {
        // erfc(a) = e^(-a²) / √π · 1 / (a + (1/2) / (a + 1 / (a + (3/2) / (a + …))))
        let mut f = a;
        let mut k = 80.0f64;
        while k >= 1.0 {
            f = a + (k / 2.0) / f;
            k -= 1.0;
        }
        1.0 - exp(-a * a) * ONE_OVER_SQRT_PI / f
    } else {
        1.0
    };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points over `[lo, hi]`, with fractions that are not round numbers.
    fn grid(lo: f64, hi: f64, n: usize) -> impl Iterator<Item = f64> {
        (0..=n).map(move |k| lo + (hi - lo) * (k as f64 + 0.137) / (n as f64 + 0.31))
    }

    #[test]
    fn exp_is_within_a_few_units_of_the_last_place() {
        let mut worst = 0.0f64;
        for x in grid(-700.0, 700.0, 40_000).chain(grid(-2.0, 2.0, 40_000)) {
            let (got, want) = (exp(x), libm::exp(x));
            worst = worst.max(((got - want) / want).abs());
        }
        assert!(worst < 5.0e-16, "largest relative difference {worst:e}");
        assert_eq!(exp(0.0), 1.0);
        // not correctly rounded: e itself is one unit in the last place off
        assert!((exp(1.0) - core::f64::consts::E).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(exp(-800.0), 0.0);
        assert_eq!(exp(800.0), f64::INFINITY);
        assert!(exp(f64::NAN).is_nan());
        // very small results stay close (the scaling may round twice there)
        assert!(((exp(-740.0) - libm::exp(-740.0)) / libm::exp(-740.0)).abs() < 1e-3);
    }

    #[test]
    fn tanh_sigmoid_and_erf_are_within_a_few_units_of_the_last_place() {
        let (mut t, mut s, mut e) = (0.0f64, 0.0f64, 0.0f64);
        for x in grid(-25.0, 25.0, 60_000).chain(grid(-0.3, 0.3, 20_000)).chain(grid(-7.0, 7.0, 40_000)) {
            let want = libm::tanh(x);
            t = t.max(if want == 0.0 { tanh(x).abs() } else { ((tanh(x) - want) / want).abs() });
            let want = 1.0 / (1.0 + libm::exp(-x));
            s = s.max(((sigmoid(x) - want) / want).abs());
            e = e.max((erf(x) - libm::erf(x)).abs());
        }
        assert!(t < 1.0e-15, "tanh: largest relative difference {t:e}");
        assert!(s < 1.0e-15, "sigmoid: largest relative difference {s:e}");
        assert!(e < 2.0e-15, "erf: largest difference {e:e}");
        // small arguments keep their relative accuracy
        for x in [1e-300, 1e-20, 1e-9, 3e-5] {
            assert!(((tanh(x) - x) / x).abs() < 1e-8 && ((erf(x) - libm::erf(x)) / libm::erf(x)).abs() < 1e-15);
        }
        // exact points, signs and limits
        assert_eq!((tanh(0.0), sigmoid(0.0), erf(0.0)), (0.0, 0.5, 0.0));
        assert!(tanh(-0.0).is_sign_negative());
        assert_eq!((tanh(50.0), tanh(-50.0), erf(9.0), erf(-9.0)), (1.0, -1.0, 1.0, -1.0));
        assert_eq!((sigmoid(800.0), sigmoid(-800.0)), (1.0, 0.0));
        for x in grid(-6.0, 6.0, 500) {
            assert_eq!(tanh(-x), -tanh(x));
            assert_eq!(erf(-x), -erf(x));
        }
    }

    #[test]
    fn the_32_bit_format_computes_as_f32_does() {
        let f = Format::F32;
        let (a, b) = (0.1f32, 0.7f32);
        assert_eq!(f.add(f64::from(a), f64::from(b)), f64::from(a + b));
        assert_eq!(f.mul(f64::from(a), f64::from(b)), f64::from(a * b));
        assert_eq!(f.div(f64::from(a), f64::from(b)), f64::from(a / b));
        assert_eq!(f.sub(f64::from(a), f64::from(b)), f64::from(a - b));
        assert_eq!(f.sqrt(f64::from(a)), f64::from(libm::sqrtf(a)));
        // a sum of products in order, against the same loop in f32
        let xs: [f32; 5] = [0.3, -1.7, 2.9, 0.001, 123.5];
        let ws: [f32; 5] = [1.1, 0.9, -0.33, 7.0, 0.01];
        let mut acc = 0.0f32;
        for k in 0..5 {
            acc += ws[k] * xs[k];
        }
        assert_eq!(f.sum_products((0..5).map(|k| (f64::from(ws[k]), f64::from(xs[k])))), f64::from(acc));
        // in 64 bits the same pairs give another number: the format matters
        let wide = Format::F64.sum_products((0..5).map(|k| (f64::from(ws[k]), f64::from(xs[k]))));
        assert_ne!(wide, f64::from(acc));
        // the order matters too
        let big = [1e16, 1.0, -1e16, 1.0];
        assert_ne!(Format::F64.sum(big), Format::F64.sum([1e16, -1e16, 1.0, 1.0]));
        // a function in 32 bits is the 64-bit function rounded
        assert_eq!(f.tanh(0.5), f64::from(tanh(0.5) as f32));
        assert_eq!(f.exp(f64::from(0.1f32)), f64::from(exp(f64::from(0.1f32)) as f32));
        assert_eq!((Format::F32.bytes(), Format::F64.bytes(), Format::F32.name()), (4, 8, "f32"));
    }

    #[test]
    fn half_precision_is_the_nearest_number_and_never_infinite() {
        use super::{from_half, to_half, HALF_MAX};
        // every finite number comes back with its bits, and they stand in order
        let mut finite: std::vec::Vec<f32> = std::vec::Vec::new();
        for bits in 0..0x7c00u16 {
            let v = from_half(bits);
            assert!(finite.last().is_none_or(|&l| l < v));
            assert_eq!((to_half(v), to_half(-v)), ((bits, false), (bits | 0x8000, false)));
            finite.push(v);
        }
        assert_eq!((finite[1], finite[0x400], finite[0x3c00], finite[0x7bff]), (5.960_464_5e-8, 6.103_515_6e-5, 1.0, HALF_MAX));
        // between two neighbours: the nearer one, and in the middle the even one
        for (k, w) in finite.windows(2).enumerate() {
            let middle = (w[0] + w[1]) / 2.0;
            let even = k + k % 2;
            assert_eq!(to_half(middle), (even as u16, false), "{middle}");
            assert_eq!(to_half(f32::from_bits(middle.to_bits() - 1)).0, k as u16);
            assert_eq!(to_half(f32::from_bits(middle.to_bits() + 1)).0, k as u16 + 1);
        }
        // beyond the range: the largest finite number, and it is said
        assert_eq!((to_half(65519.9), to_half(65520.0), to_half(-1e30), to_half(f32::INFINITY)), ((0x7bff, false), (0x7bff, true), (0xfbff, true), (0x7bff, true)));
        assert!(from_half(to_half(f32::NAN).0).is_nan() && !to_half(f32::NAN).1);
        assert_eq!((to_half(1e-40), to_half(-0.0)), ((0, false), (0x8000, false)));
    }
}
