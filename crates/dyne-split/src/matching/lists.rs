//! Many short lists of numbers in one piece of memory.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::vec;
use alloc::vec::Vec;

/// One list per number `0..len()`, each a slice of `items`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Lists {
    start: Vec<usize>,
    items: Vec<usize>,
}

impl Lists {
    /// From `(list, item)` pairs, which are asked for twice; a list keeps the order of its items.
    pub(super) fn of_pairs<I: Iterator<Item = (usize, usize)>>(lists: usize, pairs: impl Fn() -> I) -> Lists {
        let mut start = vec![0usize; lists + 1];
        pairs().for_each(|(l, _)| start[l + 1] += 1);
        for l in 0..lists {
            start[l + 1] += start[l];
        }
        let mut at = start.clone();
        let mut items = vec![0usize; start[lists]];
        for (l, x) in pairs() {
            items[at[l]] = x;
            at[l] += 1;
        }
        Lists { start, items }
    }

    /// Every list in increasing order, each item once.
    pub(super) fn sorted(mut self) -> Lists {
        let mut to = 0;
        for l in 0..self.len() {
            let (a, b) = (self.start[l], self.start[l + 1]);
            self.items[a..b].sort_unstable();
            self.start[l] = to;
            for i in a..b {
                if i == a || self.items[i] != self.items[to - 1] {
                    self.items[to] = self.items[i];
                    to += 1;
                }
            }
        }
        let last = self.start.len() - 1;
        self.start[last] = to;
        self.items.truncate(to);
        self.items.shrink_to_fit();
        self
    }

    pub(super) fn len(&self) -> usize {
        self.start.len() - 1
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &[usize]> + '_ {
        self.start.windows(2).map(|w| &self.items[w[0]..w[1]])
    }
}

impl core::ops::Index<usize> for Lists {
    type Output = [usize];
    fn index(&self, l: usize) -> &[usize] {
        &self.items[self.start[l]..self.start[l + 1]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_are_what_was_put_in_and_sorted_without_repeats() {
        let pairs = [(2, 5), (0, 3), (2, 1), (2, 5), (0, 1), (3, 9), (0, 3)];
        let l = Lists::of_pairs(5, || pairs.iter().copied());
        assert_eq!(l.iter().collect::<Vec<_>>(), [&[3usize, 1, 3][..], &[], &[5, 1, 5], &[9], &[]]);
        let l = l.sorted();
        assert_eq!((0..l.len()).map(|i| &l[i]).collect::<Vec<_>>(), [&[1usize, 3][..], &[], &[1, 5], &[9], &[]]);
    }
}
