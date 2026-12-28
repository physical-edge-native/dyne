//! The step time of a split, compared exactly.
//!
//! A step time is a sum of fractions: operations over a device's speed, bits over networks' bandwidths, latencies.
//! Where all speeds and bandwidths of a device map have a common denominator within 128 bits, every step time is
//! a numerator over it. Measured speeds are unrelated numbers and soon have none; a step time is then kept as its
//! fractions, and two of them are compared over a denominator of their own, as long as it needs to be.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// A step time in seconds, for comparing splits of the same graph and device map.
#[derive(Clone, Debug)]
pub enum StepTime {
    /// The numerator (high and low half of 256 bits) over the device map's common denominator
    /// ([`super::Matching::t_denominator`]).
    Common((u128, u128)),
    /// The sum of these `(numerator, denominator)`, each denominator once.
    Sum(Vec<(u128, u128)>),
}

impl StepTime {
    /// Adds a fraction to a sum. A denominator that is there already is not repeated.
    pub(super) fn add(sum: &mut Vec<(u128, u128)>, num: u128, den: u128) {
        if num == 0 {
            return;
        }
        for x in sum.iter_mut() {
            if x.1 == den {
                if let Some(both) = x.0.checked_add(num) {
                    x.0 = both;
                    return;
                }
            }
        }
        sum.push((num, den));
    }
}

/// A whole number of any length, lowest 64 bits first.
type Long = Vec<u64>;

fn times(a: &[u64], b: u128) -> Long {
    let mut out = vec![0u64; a.len() + 2];
    for (shift, digit) in [(0, b as u64), (1, (b >> 64) as u64)] {
        let mut carry = 0u128;
        for (i, &x) in a.iter().enumerate() {
            let t = x as u128 * digit as u128 + out[i + shift] as u128 + carry;
            out[i + shift] = t as u64;
            carry = t >> 64;
        }
        let mut i = a.len() + shift;
        while carry > 0 {
            let t = out[i] as u128 + carry;
            out[i] = t as u64;
            carry = t >> 64;
            i += 1;
        }
    }
    out
}

fn plus(a: &mut Long, b: &[u64]) {
    if a.len() < b.len() {
        a.resize(b.len(), 0);
    }
    a.push(0);
    let mut carry = 0u128;
    for (i, x) in a.iter_mut().enumerate() {
        let t = *x as u128 + b.get(i).copied().unwrap_or(0) as u128 + carry;
        *x = t as u64;
        carry = t >> 64;
    }
}

fn compare(a: &[u64], b: &[u64]) -> Ordering {
    let n = a.len().max(b.len());
    (0..n).rev().map(|i| a.get(i).copied().unwrap_or(0).cmp(&b.get(i).copied().unwrap_or(0))).find(|o| o.is_ne()).unwrap_or(Ordering::Equal)
}

/// The sum of `x`, rounded down term by term, in units of 1 / `scale`: the sum itself is at least this and less than
/// one unit per term more.
fn rough(x: &[(u128, u128)], scale: u128) -> Option<u128> {
    x.iter().try_fold(0u128, |sum, &(num, den)| {
        let whole = (num / den).checked_mul(scale)?;
        sum.checked_add(whole)?.checked_add((num % den).checked_mul(scale)? / den)
    })
}

fn compare_sums(a: &[(u128, u128)], b: &[(u128, u128)]) -> Ordering {
    if a == b {
        return Ordering::Equal;
    }
    // most pairs differ by far more than the rounding
    const SCALE: u128 = 1_000_000_000_000;
    if let (Some(x), Some(y)) = (rough(a, SCALE), rough(b, SCALE)) {
        if x >= y + b.len() as u128 {
            return Ordering::Greater;
        }
        if y >= x + a.len() as u128 {
            return Ordering::Less;
        }
    }
    // over the product of all different denominators of the two
    let mut dens: Vec<u128> = a.iter().chain(b).map(|x| x.1).collect();
    dens.sort_unstable();
    dens.dedup();
    let over = |x: &[(u128, u128)]| -> Long {
        let mut sum = vec![0u64];
        for &(num, den) in x {
            let part = dens.iter().filter(|&&d| d != den).fold(vec![num as u64, (num >> 64) as u64], |p, &d| times(&p, d));
            plus(&mut sum, &part);
        }
        sum
    };
    compare(&over(a), &over(b))
}

impl Ord for StepTime {
    fn cmp(&self, other: &StepTime) -> Ordering {
        match (self, other) {
            (StepTime::Common(a), StepTime::Common(b)) => a.cmp(b),
            (StepTime::Sum(a), StepTime::Sum(b)) => compare_sums(a, b),
            // two device maps: nothing to compare, only an order
            (StepTime::Common(_), StepTime::Sum(_)) => Ordering::Less,
            (StepTime::Sum(_), StepTime::Common(_)) => Ordering::Greater,
        }
    }
}

impl PartialOrd for StepTime {
    fn partial_cmp(&self, other: &StepTime) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for StepTime {
    fn eq(&self, other: &StepTime) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for StepTime {}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(x: &[(u128, u128)]) -> StepTime {
        let mut s = Vec::new();
        x.iter().for_each(|&(n, d)| StepTime::add(&mut s, n, d));
        StepTime::Sum(s)
    }

    #[test]
    fn sums_of_fractions_are_compared_exactly() {
        assert_eq!(sum(&[(1, 3), (1, 6)]), sum(&[(1, 2)]));
        assert_eq!(sum(&[(1, 7), (2, 7)]), sum(&[(3, 7)]));
        assert_eq!(sum(&[]), sum(&[(0, 5)]));
        assert!(sum(&[(1, 3)]) < sum(&[(1, 2)]));
        // neighbours closer than any rounding: n/(n+1) and (n+1)/(n+2), with n near 2^100
        let n = (1u128 << 100) + 12_345;
        assert!(sum(&[(n, n + 1)]) < sum(&[(n + 1, n + 2)]));
        assert!(sum(&[(n + 1, n + 2)]) > sum(&[(n, n + 1)]));
        // 1/p + 1/q against (p + q)/(p q), and one more in the last place of the numerator
        let (p, q) = ((1u128 << 61) - 1, (1u128 << 62) - 57);
        assert_eq!(sum(&[(1, p), (1, q)]), sum(&[(p + q, p * q)]));
        assert!(sum(&[(1, p), (1, q)]) < sum(&[(p + q + 1, p * q)]));
        // the same with whole parts, so that carries pass through every digit
        assert_eq!(sum(&[(u128::MAX, 1), (1, p), (1, q)]), sum(&[(p + q, p * q), (u128::MAX, 1)]));
        assert!(sum(&[(u128::MAX, 1), (1, p)]) > sum(&[(u128::MAX, 1), (1, p + 1)]));
    }
}
