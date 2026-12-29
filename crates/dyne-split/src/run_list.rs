//! A list whose neighbours are mostly equal, kept as runs (issue #561).
//!
//! The points of a large model are numbered value by value, and the unit or the device of a point is the same for
//! long stretches: with the tokens of a sequence as units, a value of `[tokens, width]` has one run per token. A
//! [`RunList`] keeps `(value, one past its last position)` per run instead of one entry per position.
//!
//! `no_std` with `alloc`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::vec::Vec;
#[cfg(feature = "std")]
use core::cell::Cell;
use core::ops::{Index, Range};

/// See the module documentation. Two lists with the same entries are equal: neighbouring runs always differ.
#[derive(Clone, PartialEq, Eq)]
pub struct RunList<T> {
    /// `(entry, one past its last position)`, no run empty.
    runs: Vec<(T, usize)>,
}

/// Written as the list it stands for.
impl<T: core::fmt::Debug> core::fmt::Debug for RunList<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T> Default for RunList<T> {
    fn default() -> Self {
        RunList { runs: Vec::new() }
    }
}

impl<T: PartialEq> RunList<T> {
    pub fn new() -> RunList<T> {
        RunList { runs: Vec::new() }
    }

    /// Adds `count` entries `x` at the end.
    pub fn push(&mut self, x: T, count: usize) {
        if count == 0 {
            return;
        }
        let end = self.len() + count;
        match self.runs.last_mut() {
            Some(last) if last.0 == x => last.1 = end,
            _ => self.runs.push((x, end)),
        }
    }

    /// The list of these entries, if they are at most `most` runs.
    #[cfg(feature = "std")]
    pub(crate) fn of_slice(entries: &[T], most: usize) -> Option<RunList<T>>
    where
        T: Copy,
    {
        let mut runs: Vec<(T, usize)> = Vec::new();
        let mut end = 0;
        for run in entries.chunk_by(|a, b| a == b) {
            if runs.len() == most {
                return None;
            }
            end += run.len();
            runs.push((run[0], end));
        }
        runs.shrink_to_fit();
        Some(RunList { runs })
    }

    /// Every entry in order, written out.
    #[cfg(feature = "std")]
    pub(crate) fn to_vec(&self) -> Vec<T>
    where
        T: Copy,
    {
        let mut out = Vec::with_capacity(self.len());
        self.runs().for_each(|(&x, n)| out.resize(out.len() + n, x));
        out
    }

    /// The list with every entry replaced; equal neighbours become one run.
    pub fn map<U: PartialEq>(&self, f: impl Fn(&T) -> U) -> RunList<U> {
        let mut out = RunList::new();
        self.runs().for_each(|(x, n)| out.push(f(x), n));
        out
    }
}

impl<T> RunList<T> {
    pub fn len(&self) -> usize {
        self.runs.last().map_or(0, |r| r.1)
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    pub fn get(&self, i: usize) -> Option<&T> {
        self.runs.get(self.runs.partition_point(|r| r.1 <= i)).map(|r| &r.0)
    }

    /// The runs as `(entry, how many)`.
    pub fn runs(&self) -> impl Iterator<Item = (&T, usize)> + '_ {
        self.runs_in(0..self.len())
    }

    /// The runs of the positions `range`, the first and the last cut to it.
    pub fn runs_in(&self, range: Range<usize>) -> impl Iterator<Item = (&T, usize)> + '_ {
        let first = self.runs.partition_point(|r| r.1 <= range.start);
        let mut at = range.start;
        self.runs[first..].iter().map_while(move |(x, end)| {
            let n = (*end).min(range.end).saturating_sub(at);
            at += n;
            (n > 0).then_some((x, n))
        })
    }

    /// Every entry in order.
    pub fn iter(&self) -> impl Iterator<Item = &T> + '_ {
        self.runs().flat_map(|(x, n)| core::iter::repeat_n(x, n))
    }
}

impl<T> Index<usize> for RunList<T> {
    type Output = T;
    /// By a binary search over the runs; panics outside the list, as a slice does.
    fn index(&self, i: usize) -> &T {
        self.get(i).expect("a position inside the list")
    }
}

impl<T: PartialEq> FromIterator<T> for RunList<T> {
    fn from_iter<I: IntoIterator<Item = T>>(entries: I) -> RunList<T> {
        let mut out = RunList::new();
        entries.into_iter().for_each(|x| out.push(x, 1));
        out
    }
}

impl<T: PartialEq, const N: usize> PartialEq<[T; N]> for RunList<T> {
    fn eq(&self, other: &[T; N]) -> bool {
        self.len() == N && self.iter().eq(other.iter())
    }
}

/// A list of whole numbers kept as stretches of equal steps: `7 7 7 7`, `100 101 102 ...`, `0 512 1024 ...` are one
/// stretch each. For the point, the unit and the position of every element of a value, which are mostly such
/// stretches; a list without any order takes 6 bytes an entry instead of 4. Filled from its start to its end.
///
/// Reading remembers the last stretch, so that readings next to each other do not search.
#[cfg(feature = "std")]
#[derive(Clone, Debug, Default)]
pub(crate) struct StepList {
    stretches: Vec<Stretch>,
    last: Cell<usize>,
}

#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
struct Stretch {
    first: u32,
    /// Added from one entry to the next, modulo 2^32, so that it may also fall.
    step: u32,
    /// One past its last position.
    end: u32,
}

#[cfg(feature = "std")]
impl StepList {
    /// `first`, `first + 1`, ..., `len` of them.
    pub fn counting(first: u32, len: usize) -> StepList {
        StepList { stretches: if len > 0 { alloc::vec![Stretch { first, step: 1, end: len as u32 }] } else { Vec::new() }, last: Cell::new(0) }
    }

    pub fn len(&self) -> usize {
        self.stretches.last().map_or(0, |s| s.end as usize)
    }

    fn start(&self, k: usize) -> usize {
        if k == 0 { 0 } else { self.stretches[k - 1].end as usize }
    }

    /// Adds `n` entries, `first`, `first + step`, ...
    pub fn push_steps(&mut self, first: u32, step: u32, n: usize) {
        if n == 0 {
            return;
        }
        let len = self.len();
        self.push(first);
        if n > 1 {
            // (the entry pushed ends a stretch: it goes on with this step, or a new one starts with the next entry)
            let k = self.stretches.len() - 1;
            let alone = len == self.start(k);
            let s = &mut self.stretches[k];
            if alone || s.step == step {
                s.step = step;
                s.end = (len + n) as u32;
            } else {
                self.stretches.push(Stretch { first: first.wrapping_add(step), step, end: (len + n) as u32 });
            }
        }
    }

    /// The entries from `i` on that are at one step: `(entry, step, how many)`.
    pub fn stretch(&self, i: usize) -> Option<(u32, u32, usize)> {
        let x = self.get(i)?;
        let s = &self.stretches[self.last.get()];
        Some((x, s.step, s.end as usize - i))
    }

    pub fn push(&mut self, x: u32) {
        let len = self.len() as u32;
        if let Some(k) = self.stretches.len().checked_sub(1) {
            let n = len - self.start(k) as u32;
            let s = &mut self.stretches[k];
            if n == 1 {
                s.step = x.wrapping_sub(s.first);
            }
            if s.first.wrapping_add(s.step.wrapping_mul(n)) == x {
                s.end += 1;
                return;
            }
        }
        self.stretches.push(Stretch { first: x, step: 0, end: len + 1 });
    }

    pub fn get(&self, i: usize) -> Option<u32> {
        let holds = |k: usize| k < self.stretches.len() && self.start(k) <= i && i < self.stretches[k].end as usize;
        let mut k = self.last.get();
        if !holds(k) {
            if i >= self.len() {
                return None;
            }
            k += 1;
            if !holds(k) {
                // stretches of one length are found at once
                k = (i as u64 * self.stretches.len() as u64 / self.len() as u64) as usize;
                if !holds(k) {
                    k = self.stretches.partition_point(|s| s.end as usize <= i);
                }
            }
            self.last.set(k);
        }
        let s = &self.stretches[k];
        Some(s.first.wrapping_add(s.step.wrapping_mul((i - self.start(k)) as u32)))
    }

    /// The entry at `i`; panics outside the list, as a slice does.
    pub fn at(&self, i: usize) -> u32 {
        self.get(i).expect("a position inside the list")
    }

    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.len()).map(|i| self.at(i))
    }

    /// How many stretches the list takes.
    #[cfg(test)]
    fn stretches(&self) -> usize {
        self.stretches.len()
    }
}

#[cfg(feature = "std")]
impl FromIterator<u32> for StepList {
    fn from_iter<I: IntoIterator<Item = u32>>(entries: I) -> StepList {
        let mut out = StepList::default();
        entries.into_iter().for_each(|x| out.push(x));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn a_run_list_is_the_list_of_its_entries() {
        let lists = [vec![], vec![7u64], vec![1, 1, 1], vec![1, 2, 2, 1, 1, 3], vec![0, 1, 2, 3]];
        for v in &lists {
            let r: RunList<u64> = v.iter().copied().collect();
            assert_eq!((r.len(), r.is_empty()), (v.len(), v.is_empty()));
            assert_eq!(r.iter().copied().collect::<Vec<_>>(), *v);
            assert_eq!(alloc::format!("{r:?}"), alloc::format!("{v:?}"));
            assert!((0..v.len()).all(|i| r[i] == v[i]) && r.get(v.len()).is_none());
            let runs = v.chunk_by(|a, b| a == b).count();
            assert_eq!(r.runs().count(), runs);
            assert_eq!((r.to_vec(), RunList::of_slice(v, runs)), (v.clone(), Some(r.clone())));
            assert!(runs == 0 || RunList::of_slice(v, runs - 1).is_none());
            for a in 0..=v.len() {
                for b in a..=v.len() {
                    let part: Vec<u64> = r.runs_in(a..b).flat_map(|(&x, n)| vec![x; n]).collect();
                    assert_eq!(part, v[a..b]);
                }
            }
            // runs pushed in pieces are the same list, and equal neighbours after a map are one run
            let mut pieces = RunList::new();
            v.chunk_by(|a, b| a == b).for_each(|c| {
                pieces.push(c[0], c.len() - 1);
                pieces.push(c[0], 1);
            });
            assert_eq!(pieces, r);
            assert_eq!(r.map(|_| 0u8).runs().count(), usize::from(!v.is_empty()));
        }
        assert!(lists[4].iter().copied().collect::<RunList<u64>>() == [0, 1, 2, 3]);
    }

    #[test]
    fn a_step_list_is_the_list_of_its_entries_read_in_any_order() {
        let mut state = 5u64;
        let mut next = |n: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        for _ in 0..300 {
            // stretches of any step, up and down, mixed with entries without order and with the largest number
            let mut v: Vec<u32> = Vec::new();
            for _ in 0..next(8) {
                let (first, step, n) = (next(50) as u32, next(5) as i64 - 2, next(9) as i64);
                v.extend((0..n).map(|k| if first == 0 { u32::MAX } else { (100 + i64::from(first) + k * step) as u32 }));
            }
            let mut list: StepList = v.iter().copied().collect();
            assert_eq!((list.len(), list.get(v.len())), (v.len(), None));
            assert_eq!(list.iter().collect::<Vec<_>>(), v);
            for _ in 0..if v.is_empty() { 0 } else { 60 } {
                let i = next(v.len() as u64 + 2) as usize;
                assert_eq!(list.get(i), v.get(i).copied(), "entry {i} of {v:?}");
                if let Some((x, step, n)) = list.stretch(i) {
                    assert!((0..n).all(|k| v[i + k] == x.wrapping_add(step.wrapping_mul(k as u32))), "from {i} in {v:?}");
                }
            }
            // entries added as a stretch are those entries, whatever stood before
            let (first, step, n) = (next(120) as u32, (next(5) as u32).wrapping_sub(2), next(5) as usize);
            v.extend((0..n as u32).map(|k| first.wrapping_add(step.wrapping_mul(k))));
            list.push_steps(first, step, n);
            list.push(7);
            v.push(7);
            assert_eq!(list.iter().collect::<Vec<_>>(), v);
        }
        let list = |f: &dyn Fn(u32) -> u32| (0..5120).map(f).collect::<StepList>().stretches();
        assert_eq!([list(&|_| 7), list(&|i| 100 + i), list(&|i| 512 * i), list(&|i| 9000 - i), list(&|i| i / 512)], [1, 1, 1, 1, 10]);
        assert_eq!(StepList::counting(4, 3).iter().collect::<Vec<_>>(), [4, 5, 6]);
        assert_eq!(StepList::counting(4, 0).get(0), None);
    }
}
