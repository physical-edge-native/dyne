//! Exact non-negative rationals for the numbers a split is decided on (issue #561).
//!
//! The coupling graph ([`crate::coupling`]) keeps strengths, time scales and rates as [`Rational`]s, so that no
//! decision depends on the order of floating-point operations: the same graph gives the same bytes on every
//! machine. A [`Rational`] is `num / den` in lowest terms with 128-bit parts. Every operation is checked and
//! returns `None` when the exact result does not fit; nothing is rounded silently. The two places that do round
//! say so in their names: [`Rational::sqrt_floor`] and [`Rational::to_f64`].
//!
//! Text form: `"n/d"` (always written this way), and on input also an integer `"3"` or a decimal `"0.25"`,
//! `"5.0e-8"`, read exactly (`0.1` is `1/10`, not the nearest binary fraction).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::string::String;
use core::cmp::Ordering;
use core::fmt;

/// A non-negative rational number in lowest terms (`den > 0`, `gcd(num, den) = 1`; zero is `0/1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    num: u128,
    den: u128,
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    // with a power of two (the denominator of every binary fraction) the common factor is a count of zeros
    if a != 0 && b != 0 && (a.is_power_of_two() || b.is_power_of_two()) {
        return 1 << a.trailing_zeros().min(b.trailing_zeros());
    }
    while b != 0 {
        if let (Ok(x), Ok(y)) = (u64::try_from(a), u64::try_from(b)) {
            // the rest in 64 bits, which a processor divides by itself
            let (mut x, mut y) = (x, y);
            while y != 0 {
                (x, y) = (y, x % y);
            }
            return x as u128;
        }
        (a, b) = (b, a % b);
    }
    a
}

/// The full 256-bit product of two 128-bit numbers, as (high, low).
fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    const M: u128 = (1 << 64) - 1;
    let (a1, a0) = (a >> 64, a & M);
    let (b1, b0) = (b >> 64, b & M);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 & M) + (p10 & M);
    let lo = (p00 & M) | ((mid & M) << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

/// The largest `r` with `r * r <= n`.
fn isqrt(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    // Newton's iteration from above, in integers
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) / 2;
        if y >= x {
            return x;
        }
        x = y;
    }
}

impl Rational {
    pub const ZERO: Rational = Rational { num: 0, den: 1 };
    pub const ONE: Rational = Rational { num: 1, den: 1 };

    /// `num / den` in lowest terms; `None` if `den` is zero.
    pub fn new(num: u128, den: u128) -> Option<Rational> {
        if den == 0 {
            return None;
        }
        let g = gcd(num, den);
        Some(Rational { num: num / g, den: den / g })
    }

    pub const fn from_int(n: u64) -> Rational {
        Rational { num: n as u128, den: 1 }
    }

    pub fn num(&self) -> u128 {
        self.num
    }

    pub fn den(&self) -> u128 {
        self.den
    }

    pub fn is_zero(&self) -> bool {
        self.num == 0
    }

    /// The exact value of a finite, non-negative `f64` (every such value is a whole number times a power of two).
    /// `None` if it is negative, not finite, or needs more than 128 bits (below about 1e-22 with a full mantissa, or
    /// above about 3e38).
    pub fn from_f64(x: f64) -> Option<Rational> {
        if !x.is_finite() || x < 0.0 {
            return None;
        }
        if x == 0.0 {
            return Some(Rational::ZERO);
        }
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut mant, mut exp) = if exp_bits == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp_bits - 1075) };
        let tz = mant.trailing_zeros() as i32;
        mant >>= tz;
        exp += tz;
        if exp >= 0 {
            if exp as u32 > (mant as u128).leading_zeros() {
                return None;
            }
            Some(Rational { num: (mant as u128) << exp, den: 1 })
        } else if -exp <= 127 {
            Some(Rational { num: mant as u128, den: 1u128 << (-exp) })
        } else {
            None
        }
    }

    /// `|x|` as [`Rational::from_f64`] (the strength of a weight is its absolute value).
    pub fn from_f64_abs(x: f64) -> Option<Rational> {
        Rational::from_f64(if x < 0.0 { -x } else { x })
    }

    /// The nearest `f64` to show to a person or to feed a cost estimate. Not for decisions.
    pub fn to_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }

    pub fn checked_mul(self, o: Rational) -> Option<Rational> {
        // cross-reduce first so that products stay small
        let g1 = gcd(self.num, o.den);
        let g2 = gcd(o.num, self.den);
        let num = (self.num / g1).checked_mul(o.num / g2)?;
        let den = (self.den / g2).checked_mul(o.den / g1)?;
        Some(Rational { num, den })
    }

    /// `self / o`; `None` if `o` is zero or the result does not fit.
    pub fn checked_div(self, o: Rational) -> Option<Rational> {
        if o.num == 0 {
            return None;
        }
        self.checked_mul(Rational { num: o.den, den: o.num })
    }

    pub fn checked_add(self, o: Rational) -> Option<Rational> {
        if self.den.is_power_of_two() && o.den.is_power_of_two() {
            return self.add_binary(o);
        }
        let g = gcd(self.den, o.den);
        let den = (self.den / g).checked_mul(o.den)?;
        let a = self.num.checked_mul(o.den / g)?;
        let b = o.num.checked_mul(self.den / g)?;
        Rational::new(a.checked_add(b)?, den)
    }

    /// The sum of two binary fractions (the weights of a network), with shifts in place of divisions. It gives the
    /// same number as the general sum, and `None` in the same cases.
    fn add_binary(self, o: Rational) -> Option<Rational> {
        let (k, l) = (self.den.trailing_zeros(), o.den.trailing_zeros());
        let up = |x: u128, by: u32| (x == 0 || by <= x.leading_zeros()).then(|| x.checked_shl(by).unwrap_or(0));
        let sum = up(self.num, k.max(l) - k)?.checked_add(up(o.num, k.max(l) - l)?)?;
        if sum == 0 {
            return Some(Rational::ZERO);
        }
        let common = sum.trailing_zeros().min(k.max(l));
        Some(Rational { num: sum >> common, den: 1 << (k.max(l) - common) })
    }

    /// `self - o`; `None` if the result would be negative or does not fit.
    pub fn checked_sub(self, o: Rational) -> Option<Rational> {
        let g = gcd(self.den, o.den);
        let den = (self.den / g).checked_mul(o.den)?;
        let a = self.num.checked_mul(o.den / g)?;
        let b = o.num.checked_mul(self.den / g)?;
        Rational::new(a.checked_sub(b)?, den)
    }

    /// The square root: exact when numerator and denominator are both squares, else rounded **down** to a multiple
    /// of `2^-frac_bits` (a deterministic, integer computation; the error is below `2^-frac_bits`). `None` if the scaled value does not fit. Used for the time scale of a mass on
    /// a spring, `sqrt(m / k)`, which is not rational in general.
    pub fn sqrt_floor(self, frac_bits: u32) -> Option<Rational> {
        // floor(sqrt(num / den) * 2^f) = floor(sqrt(floor(num * 4^f / den)))
        if frac_bits > 60 {
            return None;
        }
        // exact when both parts are squares
        let (rn, rd) = (isqrt(self.num), isqrt(self.den));
        if rn * rn == self.num && rd * rd == self.den {
            return Rational::new(rn, rd);
        }
        let scaled = self.num.checked_mul(1u128 << (2 * frac_bits))? / self.den;
        Rational::new(isqrt(scaled), 1u128 << frac_bits)
    }

    /// Reads `"n/d"`, an integer, or a decimal with an optional exponent (`"0.25"`, `"5.0e-8"`), exactly.
    pub fn parse(s: &str) -> Option<Rational> {
        let s = s.trim();
        if let Some((n, d)) = s.split_once('/') {
            let n: u128 = parse_digits(n.trim())?;
            let d: u128 = parse_digits(d.trim())?;
            return Rational::new(n, d);
        }
        let (mant, exp) = match s.find(['e', 'E']) {
            Some(i) => (&s[..i], s[i + 1..].parse::<i32>().ok()?),
            None => (s, 0),
        };
        let mant = mant.strip_prefix('+').unwrap_or(mant);
        let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
        if int.is_empty() && frac.is_empty() {
            return None;
        }
        let mut num: u128 = 0;
        for c in int.bytes().chain(frac.bytes()) {
            if !c.is_ascii_digit() {
                return None;
            }
            num = num.checked_mul(10)?.checked_add((c - b'0') as u128)?;
        }
        let exp = exp.checked_sub(frac.len() as i32)?;
        let mut r = Rational { num, den: 1 };
        let ten = Rational::from_int(10);
        for _ in 0..exp.unsigned_abs() {
            r = if exp > 0 { r.checked_mul(ten)? } else { r.checked_div(ten)? };
        }
        Some(r)
    }

    /// The text form `"n/d"`.
    pub fn text(&self) -> String {
        alloc::format!("{self}")
    }
}

fn parse_digits(s: &str) -> Option<u128> {
    if s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

impl Ord for Rational {
    fn cmp(&self, o: &Rational) -> Ordering {
        mul_wide(self.num, o.den).cmp(&mul_wide(o.num, self.den))
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, o: &Rational) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ways without divisions give what the plain ones give, and refuse the same sums.
    #[test]
    fn binary_fractions_add_as_all_others() {
        fn plain_gcd(a: u128, b: u128) -> u128 {
            if b == 0 { a } else { plain_gcd(b, a % b) }
        }
        fn plain_add(x: Rational, y: Rational) -> Option<(u128, u128)> {
            let g = plain_gcd(x.den, y.den);
            let den = (x.den / g).checked_mul(y.den)?;
            let num = x.num.checked_mul(y.den / g)?.checked_add(y.num.checked_mul(x.den / g)?)?;
            let g = plain_gcd(num, den);
            Some((num / g, den / g))
        }
        let mut state = 7u64;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            state >> 31
        };
        let (mut sums, mut refused) = (0, 0);
        for i in 0..200_000u32 {
            let mut one = |binary: bool| {
                let num = (((next() as u128) << 95) | ((next() as u128) << 60) | next() as u128) >> (next() % 128);
                let den = if binary { 1 << (next() % 128) } else { ((next() as u128 * next() as u128) >> (next() % 66)).max(1) };
                Rational::new(num, den).unwrap()
            };
            let (x, y) = (one(i % 4 != 0), one(i % 3 != 0));
            let sum = x.checked_add(y);
            assert_eq!(sum.map(|s| (s.num, s.den)), plain_add(x, y), "{x:?} + {y:?}");
            assert_eq!(gcd(x.num, y.den), plain_gcd(x.num, y.den));
            assert_eq!(gcd(x.num, y.num), plain_gcd(x.num, y.num));
            if sum.is_some() { sums += 1 } else { refused += 1 }
        }
        assert!(sums > 10_000 && refused > 10_000, "{sums} {refused}");
    }

    #[test]
    fn lowest_terms_and_text() {
        let r = Rational::new(6, 8).unwrap();
        assert_eq!((r.num(), r.den()), (3, 4));
        assert_eq!(r.text(), "3/4");
        assert_eq!(Rational::parse("3/4"), Some(r));
        assert_eq!(Rational::parse("0.75"), Some(r));
        assert_eq!(Rational::parse("7.5e-1"), Some(r));
        assert_eq!(Rational::parse("5.0e-8"), Rational::new(1, 20_000_000));
        assert_eq!(Rational::parse("1000"), Some(Rational::from_int(1000)));
        assert_eq!(Rational::parse("1/0"), None);
        assert_eq!(Rational::parse("-1"), None);
        assert_eq!(Rational::parse(""), None);
        assert_eq!(Rational::new(0, 5), Some(Rational::ZERO));
    }

    #[test]
    fn decimals_are_exact_and_floats_are_their_binary_value() {
        assert_eq!(Rational::parse("0.1"), Rational::new(1, 10));
        // the f64 nearest to 0.1 is not 1/10
        let f = Rational::from_f64(0.1).unwrap();
        assert_ne!(Some(f), Rational::new(1, 10));
        assert_eq!(f.to_f64(), 0.1);
        assert_eq!(Rational::from_f64(0.25), Rational::new(1, 4));
        assert_eq!(Rational::from_f64(3.0), Some(Rational::from_int(3)));
        assert_eq!(Rational::from_f64_abs(-0.5), Rational::new(1, 2));
        assert_eq!(Rational::from_f64(1e-5).unwrap().to_f64(), 1e-5);
        assert_eq!(Rational::from_f64(-1.0), None);
        assert_eq!(Rational::from_f64(f64::NAN), None);
        assert_eq!(Rational::from_f64(1e-300), None);
    }

    #[test]
    fn arithmetic_and_order() {
        let a = Rational::new(1, 3).unwrap();
        let b = Rational::new(1, 6).unwrap();
        assert_eq!(a.checked_add(b), Rational::new(1, 2));
        assert_eq!(a.checked_sub(b), Some(b));
        assert_eq!(b.checked_sub(a), None);
        assert_eq!(a.checked_mul(b), Rational::new(1, 18));
        assert_eq!(a.checked_div(b), Some(Rational::from_int(2)));
        assert_eq!(a.checked_div(Rational::ZERO), None);
        assert!(b < a);
        // comparison does not overflow where a cross product would
        let big = Rational::new(u128::MAX, u128::MAX - 1).unwrap();
        assert!(big > Rational::ONE);
        assert_eq!(Rational::new(u128::MAX, 1).unwrap().checked_mul(Rational::from_int(2)), None);
    }

    #[test]
    fn square_root_rounds_down() {
        assert_eq!(Rational::from_int(4).sqrt_floor(32), Some(Rational::from_int(2)));
        assert_eq!(Rational::new(1, 4).unwrap().sqrt_floor(32), Rational::new(1, 2));
        let r = Rational::from_int(2).sqrt_floor(32).unwrap();
        assert!(r.checked_mul(r).unwrap() < Rational::from_int(2));
        assert!((r.to_f64() - core::f64::consts::SQRT_2).abs() < 1.0 / (1u64 << 32) as f64);
    }
}
