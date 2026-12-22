//! An exact, order-independent sum of f64 values (issue #473: the room's total heat in the split set-up must be the
//! same bits for every partitioning).
//!
//! Every finite f64 is an integer mantissa times a power of two. [`ExactSum`] keeps the sum as one wide integer, in
//! 32-bit digits from 2⁻¹⁰⁷⁴ (the smallest subnormal) upwards, so adding is integer addition: exact, and the same
//! whatever the order or grouping. Two sums are added digit by digit, the way the central device adds the regions'
//! accumulators. [`ExactSum::value`] normalises the digits (a unique representation) and rounds once, by a fixed
//! procedure, so equal sums give equal bits. It is a superaccumulator in the sense of Kulisch's exact dot product;
//! only the finite values Dyne's fields hold are supported (a non-finite input panics).

/// Digits of 32 bits, from bit 0 = 2⁻¹⁰⁷⁴ up to beyond 2¹⁰²⁴.
const DIGITS: usize = 70;

/// The exact sum of some f64 values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactSum {
    digits: Vec<i64>,
}

impl Default for ExactSum {
    fn default() -> Self {
        ExactSum { digits: vec![0; DIGITS] }
    }
}

impl ExactSum {
    /// The empty sum.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one finite value, exactly.
    pub fn add(&mut self, v: f64) {
        assert!(v.is_finite(), "ExactSum holds finite values only");
        if v == 0.0 {
            return;
        }
        let bits = v.to_bits();
        let negative = bits >> 63 == 1;
        let e = ((bits >> 52) & 0x7ff) as usize;
        let frac = bits & ((1u64 << 52) - 1);
        // value = mantissa · 2^(position − 1074)
        let (mantissa, position) = if e == 0 { (frac, 0) } else { (frac | (1u64 << 52), e - 1) };
        let shifted = (mantissa as u128) << (position % 32);
        let base = position / 32;
        for k in 0..3 {
            let chunk = ((shifted >> (32 * k)) & 0xffff_ffff) as i64;
            if negative {
                self.digits[base + k] -= chunk;
            } else {
                self.digits[base + k] += chunk;
            }
        }
        self.carry_if_needed();
    }

    /// Add another exact sum (the central device adding a region's accumulator).
    pub fn merge(&mut self, other: &ExactSum) {
        for (a, b) in self.digits.iter_mut().zip(&other.digits) {
            *a += *b;
        }
        self.carry_if_needed();
    }

    fn carry_if_needed(&mut self) {
        if self.digits.iter().any(|d| d.unsigned_abs() > 1 << 61) {
            self.normalise();
        }
    }

    /// Carry so that every digit but the top one lies in `0..2³²`.
    fn normalise(&mut self) {
        for i in 0..DIGITS - 1 {
            let carry = self.digits[i].div_euclid(1 << 32);
            self.digits[i] = self.digits[i].rem_euclid(1 << 32);
            self.digits[i + 1] += carry;
        }
    }

    /// The sum rounded to f64 by a fixed procedure: the same bits for equal sums, within about one unit in the last
    /// place of the exact value.
    pub fn value(&self) -> f64 {
        let mut d = self.digits.clone();
        for i in 0..DIGITS - 1 {
            let carry = d[i].div_euclid(1 << 32);
            d[i] = d[i].rem_euclid(1 << 32);
            d[i + 1] += carry;
        }
        let negative = d[DIGITS - 1] < 0;
        if negative {
            // negate the whole number and normalise again
            for x in d.iter_mut() {
                *x = -*x;
            }
            for i in 0..DIGITS - 1 {
                let carry = d[i].div_euclid(1 << 32);
                d[i] = d[i].rem_euclid(1 << 32);
                d[i + 1] += carry;
            }
        }
        let Some(top) = d.iter().rposition(|&x| x != 0) else { return 0.0 };
        // the top three digits, high to low, then scaled to their place
        let mut v = 0.0f64;
        for i in (top.saturating_sub(2)..=top).rev() {
            v = v * 4_294_967_296.0 + d[i] as f64;
        }
        let low = top.saturating_sub(2) as i32;
        let v = libm::ldexp(v, 32 * low - 1074);
        if negative {
            -v
        } else {
            v
        }
    }

    /// Bytes a region sends for its accumulator: the digits from the lowest to the highest nonzero one, 8 bytes each,
    /// and 2 bytes for the position.
    pub fn wire_bytes(&self) -> usize {
        match (self.digits.iter().position(|&x| x != 0), self.digits.iter().rposition(|&x| x != 0)) {
            (Some(lo), Some(hi)) => (hi - lo + 1) * 8 + 2,
            _ => 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_and_order_independent() {
        let vals = [1e16, 1.0, -1e16, 3.5, 1e-300, -2.25, 0.1, 0.2, 0.3];
        let mut a = ExactSum::new();
        for v in vals {
            a.add(v);
        }
        let mut b = ExactSum::new();
        for v in vals.iter().rev() {
            b.add(*v);
        }
        assert_eq!(a.value().to_bits(), b.value().to_bits());
        // plain left-to-right f64 loses the 1.0 against 1e16; the exact sum keeps it
        assert!((a.value() - (1.0 + 3.5 - 2.25 + 0.1 + 0.2 + 0.3)).abs() < 1e-12);
        // grouping: sums of parts merged in any order give the same bits
        let (mut p, mut q) = (ExactSum::new(), ExactSum::new());
        for v in &vals[..4] {
            p.add(*v);
        }
        for v in &vals[4..] {
            q.add(*v);
        }
        let mut pq = p.clone();
        pq.merge(&q);
        let mut qp = q.clone();
        qp.merge(&p);
        assert_eq!(pq.value().to_bits(), a.value().to_bits());
        assert_eq!(qp.value().to_bits(), a.value().to_bits());
    }

    #[test]
    fn simple_values_round_trip() {
        for v in [0.0, 1.0, -1.0, 0.5, 123456.789, -3.0e-10, 5e-324, f64::MAX / 4.0] {
            let mut s = ExactSum::new();
            s.add(v);
            assert_eq!(s.value(), v, "{v}");
        }
    }
}
