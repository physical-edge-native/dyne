//! A compact list of what joins pairs of units (issue #561).
//!
//! A coupling graph and the matcher's view of it say many things about every pair of units: strength, time scale,
//! bytes, kind and more, about 200 bytes. On a grid, or in a layer of a network, many pairs say the same. A
//! [`PairList`] keeps every pair as two unit numbers and a number into a table of the different things said: 12 bytes a
//! pair on a grid with a few directions and materials, and 12 more than written out where every pair differs. It
//! reads as a list of [`Pair`]s by value.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

/// Something said about an ordered pair of units.
pub trait Pair: Copy + Ord {
    /// The two units: from, to.
    fn ends(&self) -> (usize, usize);
    /// The same, about another pair.
    fn with_ends(self, src: usize, dst: usize) -> Self;
}

/// See the module's description.
#[derive(Clone, Debug)]
pub struct PairList<T> {
    src: Vec<u32>,
    dst: Vec<u32>,
    what: Vec<u32>,
    /// what edges say, each with `src` and `dst` 0
    table: Vec<T>,
}

impl<T> Default for PairList<T> {
    fn default() -> PairList<T> {
        PairList { src: Vec::new(), dst: Vec::new(), what: Vec::new(), table: Vec::new() }
    }
}

impl<T: Pair> PairList<T> {
    pub fn new() -> PairList<T> {
        PairList::default()
    }

    pub fn len(&self) -> usize {
        self.src.len()
    }

    /// All of them written out.
    pub fn to_vec(&self) -> Vec<T> {
        self.iter().collect()
    }

    /// The different things said, each about the pair (0, 0).
    pub fn said(&self) -> &[T] {
        &self.table
    }

    pub fn is_empty(&self) -> bool {
        self.src.is_empty()
    }

    pub fn src(&self, i: usize) -> usize {
        self.src[i] as usize
    }

    pub fn dst(&self, i: usize) -> usize {
        self.dst[i] as usize
    }

    /// Everything edge `i` says but its two units (`src` and `dst` are 0 in it).
    pub fn what(&self, i: usize) -> &T {
        &self.table[self.what[i] as usize]
    }

    pub fn get(&self, i: usize) -> T {
        self.what(i).with_ends(self.src(i), self.dst(i))
    }

    pub fn iter(&self) -> impl Iterator<Item = T> + Clone + '_ {
        (0..self.len()).map(|i| self.get(i))
    }

    /// The number of the edge from `src` to `dst`, in a list sorted by (src, dst).
    pub fn find(&self, src: usize, dst: usize) -> Option<usize> {
        let (mut lo, mut hi) = (0, self.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            match (self.src(mid), self.dst(mid)).cmp(&(src, dst)) {
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Greater => hi = mid,
                core::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    pub fn push(&mut self, e: T) {
        let said = e.with_ends(0, 0);
        let from = self.table.len().saturating_sub(8);
        let k = match self.table[from..].iter().position(|x| *x == said) {
            Some(k) => from + k,
            None => {
                self.table.push(said);
                self.table.len() - 1
            }
        };
        self.add(&e, k);
    }

    fn add(&mut self, e: &T, what: usize) {
        let (src, dst) = e.ends();
        self.src.push(u32::try_from(src).expect("fewer than 2^32 units"));
        self.dst.push(u32::try_from(dst).expect("fewer than 2^32 units"));
        self.what.push(u32::try_from(what).expect("fewer than 2^32 pairs"));
    }

    /// Changes every edge by `change`.
    pub fn edit(&mut self, mut change: impl FnMut(&mut T)) {
        *self = self
            .iter()
            .map(|mut e| {
                change(&mut e);
                e
            })
            .collect();
    }

    /// Sorts by (src, dst).
    pub fn sort(&mut self) {
        if (1..self.len()).all(|i| (self.src[i - 1], self.dst[i - 1]) <= (self.src[i], self.dst[i])) {
            return;
        }
        let mut order: Vec<u32> = (0..self.len() as u32).collect();
        order.sort_by_key(|&i| (self.src[i as usize], self.dst[i as usize]));
        let pick = |v: &[u32]| -> Vec<u32> { order.iter().map(|&i| v[i as usize]).collect() };
        (self.src, self.dst, self.what) = (pick(&self.src), pick(&self.dst), pick(&self.what));
    }
}

/// A [`PairList`] while it is filled one by one: a thing said before is found again among the first 4096 different
/// ones; beyond that every new one gets a place of its own.
pub struct Collector<T> {
    list: PairList<T>,
    known: BTreeMap<T, usize>,
    last: Option<(T, usize)>,
}

impl<T: Pair> Collector<T> {
    /// Goes on with `list`, with room for `more`.
    pub fn after(mut list: PairList<T>, more: usize) -> Collector<T> {
        list.src.reserve(more);
        list.dst.reserve(more);
        list.what.reserve(more);
        let known = list.table.iter().take(4096).enumerate().map(|(k, x)| (*x, k)).rev().collect();
        Collector { list, known, last: None }
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn push(&mut self, e: T) {
        let said = e.with_ends(0, 0);
        let k = match self.last {
            Some((x, k)) if x == said => k,
            _ => match self.known.get(&said) {
                Some(&k) => k,
                None => {
                    self.list.table.push(said);
                    let k = self.list.table.len() - 1;
                    if self.known.len() < 4096 {
                        self.known.insert(said, k);
                    }
                    k
                }
            },
        };
        self.last = Some((said, k));
        self.list.add(&e, k);
    }

    pub fn finish(self) -> PairList<T> {
        self.list
    }
}

impl<T: Pair> FromIterator<T> for PairList<T> {
    fn from_iter<I: IntoIterator<Item = T>>(edges: I) -> PairList<T> {
        let edges = edges.into_iter();
        let empty = PairList { src: Vec::new(), dst: Vec::new(), what: Vec::new(), table: Vec::new() };
        let mut out = Collector::after(empty, edges.size_hint().0);
        edges.for_each(|e| out.push(e));
        out.finish()
    }
}

impl<T: Pair> From<Vec<T>> for PairList<T> {
    fn from(edges: Vec<T>) -> PairList<T> {
        edges.into_iter().collect()
    }
}

impl<'a, T: Pair> IntoIterator for &'a PairList<T> {
    type Item = T;
    type IntoIter = alloc::boxed::Box<dyn Iterator<Item = T> + 'a>;
    fn into_iter(self) -> Self::IntoIter {
        alloc::boxed::Box::new(self.iter())
    }
}

impl<T: Pair> PartialEq for PairList<T> {
    fn eq(&self, other: &PairList<T>) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct Link {
        src: usize,
        dst: usize,
        weight: u64,
    }

    impl Pair for Link {
        fn ends(&self) -> (usize, usize) {
            (self.src, self.dst)
        }
        fn with_ends(self, src: usize, dst: usize) -> Self {
            Link { src, dst, ..self }
        }
    }

    #[test]
    fn a_list_gives_back_what_was_put_in_and_sorts_like_the_values() {
        let written: Vec<Link> = (0..200usize).map(|i| Link { src: (i * 37) % 50, dst: (i * 11) % 23, weight: (i % 3) as u64 }).collect();
        let mut list: PairList<Link> = written.iter().copied().collect();
        assert_eq!(list.len(), written.len());
        assert_eq!(list.to_vec(), written);
        list.sort();
        let mut sorted = written;
        sorted.sort();
        assert_eq!(list.to_vec(), sorted);
    }
}
