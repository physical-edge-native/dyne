//! What the units of a matrix product or a `Softmax` read, summed row by row instead of product by product: a
//! part of [`crate::opcoupling`], for units that hold whole rows (tokens) (issue #561).
//!
//! In a product, output element (batch, row, column) reads one row of the left operand and one column of the
//! right one. What a unit reads from a row depends only on the row and on the columns it is multiplied by. So
//! the sums over the columns are taken once for every different set of columns, and what follows from a set of
//! rows once for every different set; the units that share a set (all tokens, for a layer of weights or the keys of an
//! attention) share the result. The sums are the exact ones of the walk over every product.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::vec;
use std::vec::Vec;

use crate::coupling::UnitId;
use crate::rational::Rational;

/// A set of elements of values, as runs of elements next to each other: (value, first, one past the last), sorted.
/// Most couplings read one run, and a large model has millions of couplings: one run takes no list of its own.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Runs {
    One(Run),
    /// Not one run: none, or several.
    List(Vec<Run>),
}

type Run = (u32, u32, u32);

impl Default for Runs {
    fn default() -> Runs {
        Runs::List(Vec::new())
    }
}

impl Runs {
    fn from_list(runs: Vec<Run>) -> Runs {
        match runs[..] {
            [run] => Runs::One(run),
            _ => Runs::List(runs),
        }
    }

    fn runs(&self) -> &[Run] {
        match self {
            Runs::One(run) => std::slice::from_ref(run),
            Runs::List(runs) => runs,
        }
    }

    pub fn insert(&mut self, value: u32, element: u32) {
        self.insert_run((value, element, element + 1));
    }

    /// `n` elements next to each other.
    pub fn insert_range(&mut self, value: u32, element: u32, n: u32) {
        self.insert_run((value, element, element + n));
    }

    fn insert_run(&mut self, run: Run) {
        let (v, mut from, mut to) = run;
        let runs = self.runs();
        // the runs that touch the new one: from the first that ends at or after its start ...
        let first = runs.partition_point(|r| (r.0, r.2) < (v, from));
        // ... to the last that starts at or before its end
        let last = first + runs[first..].partition_point(|r| (r.0, r.1) <= (v, to));
        if first < last {
            from = from.min(runs[first].1);
            to = to.max(runs[last - 1].2);
        }
        let run = (v, from, to);
        match self {
            Runs::One(one) if first < last => *one = run,
            Runs::One(one) => *self = Runs::List(if first == 0 { vec![run, *one] } else { vec![*one, run] }),
            Runs::List(list) if last - first == 1 => list[first] = run,
            Runs::List(list) if last - first == list.len() => *self = Runs::One(run),
            Runs::List(list) => {
                list.splice(first..last, [run]);
            }
        }
    }

    pub fn insert_all(&mut self, other: &Runs) {
        if self.runs().is_empty() {
            *self = other.clone();
        } else {
            other.runs().iter().for_each(|&r| self.insert_run(r));
        }
    }

    /// Elements in any order, repeated or not.
    pub fn of(elements: Vec<(u32, u32)>) -> Runs {
        Runs::of_runs(elements.into_iter().map(|(v, e)| (v, e, e + 1)).collect())
    }

    /// Runs in any order, which may overlap.
    fn of_runs(mut given: Vec<Run>) -> Runs {
        given.sort_unstable();
        let mut runs: Vec<Run> = Vec::new();
        for run in given {
            // sorted: a run starts in the last one, continues it, or starts a new one
            match runs.last_mut() {
                Some(r) if r.0 == run.0 && run.1 <= r.2 => r.2 = r.2.max(run.2),
                _ => runs.push(run),
            }
        }
        Runs::from_list(runs)
    }

    /// The first `len` elements of a value.
    pub fn whole(value: u32, len: u32) -> Runs {
        if len > 0 { Runs::One((value, 0, len)) } else { Runs::default() }
    }

    /// `n` elements next to each other, at least one.
    pub fn range(value: u32, element: u32, n: u32) -> Runs {
        Runs::One((value, element, element + n))
    }

    pub fn one(value: u32, element: u32) -> Runs {
        Runs::One((value, element, element + 1))
    }

    /// The number of elements.
    pub fn len(&self) -> u64 {
        self.counts().map(|c| c.1).sum()
    }

    pub fn is_subset(&self, of: &Runs) -> bool {
        // no two runs touch, so a run that is contained is contained in one
        let of = of.runs();
        self.runs().iter().all(|r| {
            let k = of.partition_point(|o| (o.0, o.1) <= (r.0, r.1));
            k > 0 && of[k - 1].0 == r.0 && r.2 <= of[k - 1].2
        })
    }

    /// Splits the elements of all `sets` by who has them: calls `visit(value, first..one past the last, members)` for
    /// stretches of elements with the same members, a member being one of the units that go with a set, sorted and
    /// each once.
    pub fn by_members(sets: &[(Vec<UnitId>, &Runs)], mut visit: impl FnMut(u32, std::ops::Range<u32>, Vec<UnitId>)) {
        // where a set starts and where it ends, in the order of the elements
        let mut edges: Vec<(u32, u32, bool, usize)> = Vec::new();
        for (k, (_, runs)) in sets.iter().enumerate() {
            for &(v, from, to) in runs.runs() {
                edges.extend([(v, from, true, k), (v, to, false, k)]);
            }
        }
        edges.sort_unstable();
        let mut inside: BTreeSet<usize> = BTreeSet::new();
        for (n, &(v, at, start, k)) in edges.iter().enumerate() {
            if start {
                inside.insert(k);
            } else {
                inside.remove(&k);
            }
            // the last run of a value ends the last set inside, so what follows is of the same value
            if let (false, Some(next)) = (inside.is_empty(), edges.get(n + 1)) {
                if next.1 > at {
                    let members: BTreeSet<UnitId> = inside.iter().flat_map(|&k| sets[k].0.iter().copied()).collect();
                    visit(v, at..next.1, members.into_iter().collect());
                }
            }
        }
    }

    /// The elements of every run: (value, how many).
    pub fn counts(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.runs().iter().map(|r| (r.0 as usize, u64::from(r.2 - r.1)))
    }
}

/// An exact sum of magnitudes of binary floating-point numbers: `num * 2^exp`. The same number as the sum of
/// [`Rational`]s, without a common divisor to look for at every step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sum {
    num: u128,
    exp: i32,
}

impl Sum {
    pub const ZERO: Sum = Sum { num: 0, exp: 0 };

    pub fn count(n: u64) -> Sum {
        Sum { num: u128::from(n), exp: 0 }
    }

    /// `|x|`; `None` where [`Rational::from_f64_abs`] has none.
    pub fn of(x: f64) -> Option<Sum> {
        let r = Rational::from_f64_abs(x)?;
        // the denominator is a power of two
        Some(Sum { num: r.num(), exp: -(r.den().trailing_zeros() as i32) })
    }

    /// `None` if the sum needs more than 128 bits.
    pub fn add(self, o: Sum) -> Option<Sum> {
        if self.num == 0 {
            return Some(o);
        }
        if o.num == 0 {
            return Some(self);
        }
        let exp = self.exp.min(o.exp);
        let at = |s: Sum| {
            let shift = (s.exp - exp) as u32;
            (shift <= s.num.leading_zeros()).then(|| s.num << shift)
        };
        Some(Sum { num: at(self)?.checked_add(at(o)?)?, exp })
    }

    /// The exponent is never above 0: it starts at 0 or below and only falls.
    pub fn rational(self) -> Option<Rational> {
        if self.num == 0 {
            return Some(Rational::ZERO);
        }
        let twos = (self.num.trailing_zeros() as i32).min(-self.exp);
        let den = -self.exp - twos;
        (den <= 127).then(|| Rational::new(self.num >> twos, 1u128 << den)).flatten()
    }
}

/// Why no sum could be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// A weight is not finite or not an exact rational of 128 bits.
    Weight,
    /// A sum does not fit an exact rational of 128 bits.
    Sum,
}

/// What one unit reads from another at one node.
pub(crate) struct Read {
    pub src: UnitId,
    pub strength: Rational,
    pub elements: Runs,
    /// How many gradient terms the reading unit gives back to those elements in a training step.
    pub terms: u64,
}

/// One operand of a product: its lines (rows of the left operand, columns of the right one), each of `inner`
/// elements.
pub(crate) struct Side<'a> {
    /// Of line `l` the elements `q`, `q + 1`, ... as far as they stand next to each other in one value (that is not a view) and
    /// belong to one unit: (value, element, how many, the unit and whether it takes gradient terms).
    pub stretch: &'a dyn Fn(usize, usize) -> Stretch,
    /// The stored number there, if the operand is stored in the model.
    pub stored: Option<&'a dyn Fn(usize, usize) -> f64>,
}

/// See [`Side::stretch`].
pub(crate) type Stretch = (usize, usize, usize, Option<(UnitId, bool)>);

/// The unit an element belongs to, if any, and whether it takes gradient terms.
type UnitOf<'a> = &'a dyn Fn((usize, usize)) -> Option<(UnitId, bool)>;

/// Output elements of a product next to each other: they belong to one unit and read one line of an operand, and
/// `lines` lines of the other one from `partner` on, one each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Outputs {
    pub unit: UnitId,
    pub line: u32,
    pub partner: u32,
    pub lines: u32,
}

impl Outputs {
    /// Adds one output element to the list.
    pub fn push(list: &mut Vec<Outputs>, unit: UnitId, line: u32, partner: u32) {
        match list.last_mut() {
            Some(o) if (o.unit, o.line, o.partner + o.lines) == (unit, line, partner) => o.lines += 1,
            _ => list.push(Outputs { unit, line, partner, lines: 1 }),
        }
    }

    pub fn partners(&self) -> std::ops::Range<u32> {
        self.partner..self.partner + self.lines
    }

    /// The same elements seen from the other operand.
    pub fn turned(list: &[Outputs]) -> Vec<Outputs> {
        list.iter().flat_map(|o| o.partners().map(|l| Outputs { unit: o.unit, line: l, partner: o.line, lines: 1 })).collect()
    }
}

/// What each unit reads from the operand `side` of a product, `partner` being the other operand. `outputs` holds
/// every output element once, `line` being that of `side`, and is sorted here. The strength of a reading is the magnitude of the stored number the element is multiplied by, or 1.
pub(crate) fn of_products(side: &Side<'_>, partner: &Side<'_>, inner: usize, mut outputs: Vec<Outputs>) -> Result<Vec<(UnitId, Rc<Vec<Read>>)>, Refused> {
    outputs.sort_unstable();
    // per different list of partner lines: the strength of a reading at every position along the line
    let mut weights: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
    // (and how many readings that is)
    let mut strengths: Vec<(Vec<Sum>, u64)> = Vec::new();
    // per such list and stretch of positions: the sum over them
    let mut totals: BTreeMap<(usize, usize, usize), Sum> = BTreeMap::new();
    // per different list of (line, its strengths): what is read, by unit
    let mut results: BTreeMap<Vec<(u32, usize)>, Rc<Vec<Read>>> = BTreeMap::new();
    let mut out = Vec::new();
    for of_unit in outputs.chunk_by(|a, b| a.unit == b.unit) {
        let mut key: Vec<(u32, usize)> = Vec::new();
        for of_line in of_unit.chunk_by(|a, b| a.line == b.line) {
            let elements: u32 = of_line.iter().map(|o| o.lines).sum();
            // without stored numbers only the number of readings matters
            let list: Vec<u32> = if partner.stored.is_some() { of_line.iter().flat_map(Outputs::partners).collect() } else { vec![elements] };
            let id = match weights.get(&list) {
                Some(&id) => id,
                None => {
                    let sums = match partner.stored {
                        None => vec![Sum::count(u64::from(elements)); inner],
                        Some(number) => {
                            let mut sums = vec![Sum::ZERO; inner];
                            for &line in &list {
                                for (q, sum) in sums.iter_mut().enumerate() {
                                    *sum = sum.add(Sum::of(number(line as usize, q)).ok_or(Refused::Weight)?).ok_or(Refused::Sum)?;
                                }
                            }
                            sums
                        }
                    };
                    strengths.push((sums, u64::from(elements)));
                    weights.insert(list, strengths.len() - 1);
                    strengths.len() - 1
                }
            };
            key.push((of_line[0].line, id));
        }
        let reads = match results.get(&key) {
            Some(r) => r.clone(),
            None => {
                let mut by_unit = ByUnit::default();
                for &(line, id) in &key {
                    let (sums, readings) = &strengths[id];
                    let mut q = 0;
                    while q < inner {
                        let (v, e, n, unit) = (side.stretch)(line as usize, q);
                        if let Some(unit) = unit {
                            let total = match totals.get(&(id, q, n)) {
                                Some(&total) => total,
                                None => {
                                    let total = sums[q..q + n].iter().try_fold(Sum::ZERO, |sum, &x| sum.add(x)).ok_or(Refused::Sum)?;
                                    totals.insert((id, q, n), total);
                                    total
                                }
                            };
                            by_unit.add_stretch(unit, (v, e, n), total, *readings * n as u64)?;
                        }
                        q += n;
                    }
                }
                let r = Rc::new(by_unit.finish()?);
                results.insert(key, r.clone());
                r
            }
        };
        out.push((of_unit[0].unit, reads));
    }
    Ok(out)
}

/// What each unit reads in a `Softmax`: an output element reads every element of its row twice (for the largest
/// and for the sum) and then its own once, and gives every element of the row one gradient term. `outputs` holds, for every output element, (its unit, the first
/// element of its row, the element itself) and is sorted here; `offs` are the row's elements from its first.
pub(crate) fn of_softmax(offs: &[u32], mut outputs: Vec<(UnitId, u32, u32)>, element: &dyn Fn(usize) -> (usize, usize), unit_of: UnitOf<'_>) -> Result<Vec<(UnitId, Rc<Vec<Read>>)>, Refused> {
    outputs.sort_unstable();
    let mut out = Vec::new();
    for of_unit in outputs.chunk_by(|a, b| a.0 == b.0) {
        let mut by_unit = ByUnit::default();
        for of_row in of_unit.chunk_by(|a, b| a.1 == b.1) {
            for &o in offs {
                by_unit.add(element((of_row[0].1 + o) as usize), Sum::count(2 * of_row.len() as u64), of_row.len() as u64, unit_of)?;
            }
            for o in of_row {
                by_unit.add(element(o.2 as usize), Sum::count(1), 0, unit_of)?;
            }
        }
        out.push((of_unit[0].0, Rc::new(by_unit.finish()?)));
    }
    Ok(out)
}

/// Readings summed by the unit they come from.
#[derive(Default)]
struct ByUnit(BTreeMap<UnitId, (Sum, Vec<Run>, u64)>);

impl ByUnit {
    fn add(&mut self, at: (usize, usize), strength: Sum, terms: u64, unit_of: UnitOf<'_>) -> Result<(), Refused> {
        unit_of(at).map_or(Ok(()), |unit| self.add_stretch(unit, (at.0, at.1, 1), strength, terms))
    }

    /// `n` elements next to each other, `(value, the first, n)`, of one unit; `strength` and `terms` are the sums over
    /// them.
    fn add_stretch(&mut self, (unit, graded): (UnitId, bool), (v, e, n): (usize, usize, usize), strength: Sum, terms: u64) -> Result<(), Refused> {
        let entry = self.0.entry(unit).or_insert((Sum::ZERO, Vec::new(), 0));
        entry.0 = entry.0.add(strength).ok_or(Refused::Sum)?;
        let run = (v as u32, e as u32, (e + n) as u32);
        match entry.1.last_mut() {
            Some(last) if last.0 == run.0 && last.2 == run.1 => last.2 = run.2,
            _ => entry.1.push(run),
        }
        entry.2 += if graded { terms } else { 0 };
        Ok(())
    }

    fn finish(self) -> Result<Vec<Read>, Refused> {
        self.0
            .into_iter()
            .map(|(src, (sum, elements, terms))| Ok(Read { src, strength: sum.rational().ok_or(Refused::Sum)?, elements: Runs::of_runs(elements), terms }))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_hold_the_elements_given_in_any_order() {
        let mut state = 7u64;
        for _ in 0..200 {
            let (mut runs, mut set) = (Runs::default(), BTreeSet::new());
            for _ in 0..60 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let (v, e, n) = ((state >> 60) as u32 % 2, (state >> 40) as u32 % 40, 1 + (state >> 50) as u32 % 4);
                if n == 1 {
                    runs.insert(v, e);
                } else {
                    runs.insert_all(&Runs::One((v, e, e + n)));
                }
                set.extend((e..e + n).map(|x| (v, x)));
            }
            let held: Vec<(u32, u32)> = runs.runs().iter().flat_map(|r| (r.1..r.2).map(move |e| (r.0, e))).collect();
            assert_eq!(held, set.into_iter().collect::<Vec<_>>());
            assert_eq!(matches!(runs, Runs::One(_)), runs.runs().len() == 1);
            assert!(runs.runs().windows(2).all(|w| w[0].0 < w[1].0 || w[0].2 < w[1].1), "two runs touch");
        }
    }

    #[test]
    fn elements_are_split_by_who_has_them() {
        let runs = |r: &[Run]| Runs::from_list(r.to_vec());
        let (a, b, c) = (runs(&[(0, 0, 4), (1, 5, 7)]), runs(&[(0, 2, 6)]), runs(&[(0, 2, 4)]));
        assert!(c.is_subset(&a) && c.is_subset(&b) && a.is_subset(&a) && !a.is_subset(&b) && !b.is_subset(&a) && !a.is_subset(&c));
        assert_eq!((a.len(), Runs::one(3, 9).len()), (6, 1));
        let mut seen = Vec::new();
        // the third set goes with two units, one of which has another set too
        Runs::by_members(&[(vec![7], &a), (vec![3], &b), (vec![3, 5], &c)], |v, of, who| seen.push((v, of.len(), who)));
        assert_eq!(seen, [(0, 2, vec![7]), (0, 2, vec![3, 5, 7]), (0, 2, vec![3]), (1, 2, vec![7])]);
    }

    #[test]
    fn a_sum_is_the_sum_of_the_rationals() {
        let numbers = [0.1f64, -3.5, 0.0, 1e-7f32 as f64, 1024.0, -0.3f32 as f64, 7.0, 1e10];
        let (mut sum, mut rational) = (Sum::ZERO, Rational::ZERO);
        for x in numbers {
            sum = sum.add(Sum::of(x).unwrap()).unwrap();
            rational = rational.checked_add(Rational::from_f64_abs(x).unwrap()).unwrap();
            assert_eq!(sum.rational(), Some(rational));
        }
        assert!(Sum::of(f64::NAN).is_none() && Sum::of(f64::INFINITY).is_none() && Sum::of(1e-300).is_none());
        // 2^127 + 2^-127 needs 255 bits
        assert!(Sum::of(2f64.powi(127)).unwrap().add(Sum::of(2f64.powi(-127)).unwrap()).is_none());
    }
}
