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
            assert_eq!(r.runs().count(), v.chunk_by(|a, b| a == b).count());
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
}
