//! Exact rational numbers for the numbers that decisions depend on (issue #561).
//!
//! The device map's bandwidths, latencies and energies, and the times and loads derived from them, are compared
//! when a split is chosen. Floating-point sums depend on the order of the additions, so these numbers are kept as
//! reduced fractions of two integers. The same inputs then give the same decision on every machine.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::String;
use core::cmp::Ordering;

/// A reduced fraction `num / den` with `den > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    num: i128,
    den: i128,
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Rational {
    pub const ZERO: Rational = Rational { num: 0, den: 1 };
    pub const ONE: Rational = Rational { num: 1, den: 1 };

    /// `num / den`, reduced. `None` if `den` is zero.
    pub fn new(num: i128, den: i128) -> Option<Rational> {
        if den == 0 || num == i128::MIN || den == i128::MIN {
            return None;
        }
        let g = gcd(num.unsigned_abs(), den.unsigned_abs()) as i128;
        let (n, d) = (num / g, den / g);
        Some(if d < 0 { Rational { num: -n, den: -d } } else { Rational { num: n, den: d } })
    }

    pub const fn from_int(n: i64) -> Rational {
        Rational { num: n as i128, den: 1 }
    }

    pub const fn from_u64(n: u64) -> Rational {
        Rational { num: n as i128, den: 1 }
    }

    pub fn num(&self) -> i128 {
        self.num
    }

    pub fn den(&self) -> i128 {
        self.den
    }

    pub fn is_zero(&self) -> bool {
        self.num == 0
    }

    pub fn is_negative(&self) -> bool {
        self.num < 0
    }

    /// `Some(n)` if the value is a whole number that fits a `u64`.
    pub fn to_u64(&self) -> Option<u64> {
        if self.den == 1 {
            u64::try_from(self.num).ok()
        } else {
            None
        }
    }

    /// The nearest `f64`, for reports and for the older cost model ([`crate::Devices`]). Never use it in a decision.
    pub fn to_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// Reads a whole number (`42`), a decimal (`0.005`), a decimal with an exponent (`5.0e-8`) or a fraction
    /// (`1000/1`), exactly. `None` if the text is none of these or the value does not fit.
    pub fn parse(text: &str) -> Option<Rational> {
        if let Some((n, d)) = text.split_once('/') {
            let (n, d) = (Rational::parse_decimal(n)?, Rational::parse_decimal(d)?);
            return n.checked_div(d);
        }
        Rational::parse_decimal(text)
    }

    fn parse_decimal(text: &str) -> Option<Rational> {
        let (neg, body) = match text.as_bytes().first()? {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        let (mantissa, exp) = match body.find(['e', 'E']) {
            Some(i) => (&body[..i], body[i + 1..].parse::<i32>().ok()?),
            None => (body, 0),
        };
        let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        if int.is_empty() && frac.is_empty() {
            return None;
        }
        let mut num: i128 = 0;
        for c in int.bytes().chain(frac.bytes()) {
            if !c.is_ascii_digit() {
                return None;
            }
            num = num.checked_mul(10)?.checked_add((c - b'0') as i128)?;
        }
        let exp = exp.checked_sub(i32::try_from(frac.len()).ok()?)?;
        let pow = 10i128.checked_pow(exp.unsigned_abs())?;
        let r = if exp >= 0 { Rational::new(num.checked_mul(pow)?, 1)? } else { Rational::new(num, pow)? };
        Some(if neg { Rational { num: -r.num, den: r.den } } else { r })
    }

    pub fn checked_add(self, o: Rational) -> Option<Rational> {
        let g = gcd(self.den as u128, o.den as u128) as i128;
        let (a, b) = (o.den / g, self.den / g);
        Rational::new(self.num.checked_mul(a)?.checked_add(o.num.checked_mul(b)?)?, self.den.checked_mul(a)?)
    }

    pub fn checked_sub(self, o: Rational) -> Option<Rational> {
        self.checked_add(Rational { num: -o.num, den: o.den })
    }

    pub fn checked_mul(self, o: Rational) -> Option<Rational> {
        // cross-reduce first so that the products stay small
        let g1 = gcd(self.num.unsigned_abs(), o.den as u128).max(1) as i128;
        let g2 = gcd(o.num.unsigned_abs(), self.den as u128).max(1) as i128;
        Rational::new((self.num / g1).checked_mul(o.num / g2)?, (self.den / g2).checked_mul(o.den / g1)?)
    }

    /// `None` if `o` is zero or the result does not fit.
    pub fn checked_div(self, o: Rational) -> Option<Rational> {
        if o.num == 0 {
            return None;
        }
        let inv = if o.num < 0 { Rational { num: -o.den, den: -o.num } } else { Rational { num: o.den, den: o.num } };
        self.checked_mul(inv)
    }

    /// The fraction form used in the partition plan: `"1000/1"`, `"1/4"`.
    pub fn to_fraction_string(&self) -> String {
        format!("{}/{}", self.num, self.den)
    }
}

/// Panics if the result does not fit 128 bits; use the `checked_` methods where the inputs are not bounded.
impl core::ops::Add for Rational {
    type Output = Rational;
    fn add(self, o: Rational) -> Rational {
        self.checked_add(o).expect("rational overflow")
    }
}

impl core::ops::Sub for Rational {
    type Output = Rational;
    fn sub(self, o: Rational) -> Rational {
        self.checked_sub(o).expect("rational overflow")
    }
}

impl core::ops::Mul for Rational {
    type Output = Rational;
    fn mul(self, o: Rational) -> Rational {
        self.checked_mul(o).expect("rational overflow")
    }
}

impl core::ops::Div for Rational {
    type Output = Rational;
    fn div(self, o: Rational) -> Rational {
        self.checked_div(o).expect("rational overflow or division by zero")
    }
}

impl Ord for Rational {
    /// Exact, without overflow: compares the whole parts, then the remainders through their reciprocals (the steps
    /// of Euclid's algorithm).
    fn cmp(&self, o: &Rational) -> Ordering {
        let (mut a, mut b, mut c, mut d) = (self.num, self.den, o.num, o.den);
        let mut flip = false;
        loop {
            let (qa, ra) = (a.div_euclid(b), a.rem_euclid(b));
            let (qc, rc) = (c.div_euclid(d), c.rem_euclid(d));
            let ord = if qa != qc {
                qa.cmp(&qc)
            } else if ra == 0 || rc == 0 {
                // equal whole parts: the one with a remainder is larger
                (ra != 0).cmp(&(rc != 0))
            } else {
                // ra/b ? rc/d  <=>  d/rc ? b/ra
                (a, b, c, d) = (b, ra, d, rc);
                flip = !flip;
                continue;
            };
            return if flip { ord.reverse() } else { ord };
        }
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, o: &Rational) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl core::fmt::Display for Rational {
    /// The canonical text: a whole number (`100000000`), else an exact decimal if the value has one (`0.005`,
    /// `0.00000005`), else a fraction (`1/3`). [`Rational::parse`] reads all three back to the same value.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.den == 1 {
            return write!(f, "{}", self.num);
        }
        // den = 2^a 5^b has the exact decimal num × 10^k / den / 10^k with k = max(a, b)
        let (mut d, mut twos, mut fives) = (self.den, 0u32, 0u32);
        while d % 2 == 0 {
            d /= 2;
            twos += 1;
        }
        while d % 5 == 0 {
            d /= 5;
            fives += 1;
        }
        let k = twos.max(fives);
        let scaled = 10i128.checked_pow(k).and_then(|p| self.num.unsigned_abs().checked_mul((p / self.den) as u128));
        match scaled {
            Some(digits) if d == 1 => {
                let p = 10u128.pow(k);
                let sign = if self.num < 0 { "-" } else { "" };
                write!(f, "{sign}{}.{:0width$}", digits / p, digits % p, width = k as usize)
            }
            _ => write!(f, "{}/{}", self.num, self.den),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    fn r(s: &str) -> Rational {
        Rational::parse(s).unwrap()
    }

    #[test]
    fn parses_exactly_and_prints_canonically() {
        assert_eq!(r("0.8"), Rational::new(4, 5).unwrap());
        assert_eq!(r("5.0e-8"), Rational::new(1, 20_000_000).unwrap());
        assert_eq!(r("2e6"), Rational::from_int(2_000_000));
        assert_eq!(r("1000/1"), Rational::from_int(1000));
        assert_eq!(r("-1.25"), Rational::new(-5, 4).unwrap());
        assert_eq!(r(".5"), r("1/2"));
        for bad in ["", "-", "abc", "1/0", "1e", "1.2.3", "0x10", "1e400", "."] {
            assert_eq!(Rational::parse(bad), None, "{bad}");
        }
        for (text, canonical) in [
            ("100000000", "100000000"),
            ("0.005", "0.005"),
            ("5.0e-8", "0.00000005"),
            ("1.60", "1.6"),
            ("1/3", "1/3"),
            ("2/4", "0.5"),
            ("-0.75", "-0.75"),
            ("0.0", "0"),
        ] {
            assert_eq!(r(text).to_string(), canonical);
            assert_eq!(r(&r(text).to_string()), r(text));
        }
        assert_eq!(r("0.25").to_fraction_string(), "1/4");
    }

    #[test]
    fn arithmetic_and_order() {
        assert_eq!(r("2000000") * r("0.8"), r("1600000"));
        assert_eq!(r("1/3") + r("1/6"), r("1/2"));
        assert_eq!(r("1/3") - r("1/2"), r("-1/6"));
        assert_eq!(r("3") / r("4"), r("0.75"));
        assert_eq!(r("1").checked_div(Rational::ZERO), None);
        assert!(r("1/3") < r("0.34"));
        assert!(r("-1/3") < r("-0.33"));
        assert!(r("-2") < r("1/1000"));
        assert_eq!(r("7/7").cmp(&Rational::ONE), Ordering::Equal);
        // a comparison whose cross products do not fit 128 bits
        let big = 1i128 << 100;
        let (a, b) = (Rational::new(big + 1, big).unwrap(), Rational::new(big + 3, big + 2).unwrap());
        assert!(a > b);
        assert!(b < a);
        // the sum is the same whatever the order
        let xs = [r("0.1"), r("0.2"), r("0.3"), r("1e-9"), r("1/7")];
        let fwd = xs.iter().fold(Rational::ZERO, |s, &x| s + x);
        let rev = xs.iter().rev().fold(Rational::ZERO, |s, &x| s + x);
        assert_eq!(fwd, rev);
    }
}
