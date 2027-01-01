//! What a device needs room for, when values are held only for a time.
//!
//! A run of an operator model computes the operators one after the other and gives a value back after its last
//! reader. A device then needs room for what is there all the time (state, weights) and for the largest set of
//! values alive at one time, not for all of them.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::Demand;

/// The different spans of positions over which values are held: the operators of a model have few, its units many.
#[derive(Default)]
pub(super) struct Spans {
    /// first and last position
    list: Vec<(u32, u32)>,
    /// the number in `list` of every row of [`Demand::held`]
    row: Vec<u32>,
    /// of the span over all rows of every unit ([`spans`]), `u32::MAX` for a unit without rows; empty without rows
    unit: Vec<u32>,
}

impl Spans {
    pub(super) fn of(demand: &Demand) -> Spans {
        let mut number: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut list = Vec::new();
        let mut find = |span: (u32, u32)| {
            *number.entry(span).or_insert_with(|| {
                list.push(span);
                list.len() as u32 - 1
            })
        };
        let row = demand.held.iter().map(|h| find((h.first, h.last))).collect();
        let unit = spans(demand).into_iter().map(|x| x.map_or(u32::MAX, &mut find)).collect();
        Spans { list, row, unit }
    }

    /// The number of the span of row `i`.
    pub(super) fn of_row(&self, i: usize) -> u32 {
        self.row[i]
    }

    /// The span over which unit `u`'s values are held, by its number; `None` when they are there all the time.
    pub(super) fn of_unit(&self, u: usize) -> Option<u32> {
        self.unit.get(u).copied().filter(|&k| k != u32::MAX)
    }

    pub(super) fn span(&self, k: u32) -> (u32, u32) {
        self.list[k as usize]
    }
}

/// Per device: bytes that are there all the time, and the changes of the others over the positions of the run.
pub(super) struct Memory {
    fixed: Vec<u64>,
    /// `change[d][p]`: what is added (or given back) at position `p`; empty until the device holds such a value
    change: Vec<Vec<i128>>,
    /// the largest piece of a message of bytes that only pass through
    passing: Vec<u64>,
    /// one more than the last position; 0 when nothing is held for a time
    positions: usize,
    /// `sum[d][k]`: what is held over span `k` of a [`Spans`]; empty until the device holds such a value
    sum: Vec<Vec<u64>>,
}

impl Memory {
    pub(super) fn new(devices: usize, positions: usize) -> Memory {
        let timed = if positions == 0 { 0 } else { devices };
        Memory { fixed: vec![0; devices], passing: vec![0; devices], change: vec![Vec::new(); timed], positions, sum: vec![Vec::new(); timed] }
    }

    /// Bytes that are there all the time.
    pub(super) fn keep(&mut self, d: usize, bytes: u64) {
        self.fixed[d] = self.fixed[d].saturating_add(bytes);
    }

    /// A message of bytes that the device adds to what it holds, or replaces it with, piece by piece on arrival.
    pub(super) fn pass(&mut self, d: usize, bytes: u64) {
        self.passing[d] = self.passing[d].max(bytes.min(super::PASSING_PIECE));
    }

    /// Bytes that are there from position `first` to position `last`.
    pub(super) fn hold(&mut self, d: usize, bytes: u64, (first, last): (u32, u32)) {
        let c = &mut self.change[d];
        if c.is_empty() {
            c.resize(self.positions + 1, 0);
        }
        c[first as usize] += bytes as i128;
        c[last as usize + 1] -= bytes as i128;
    }

    /// Bytes that are there over span `k` of `spans`: [`Memory::hold`] for many values of few spans.
    pub(super) fn hold_over(&mut self, d: usize, bytes: u64, k: u32, spans: &Spans) {
        let s = &mut self.sum[d];
        if s.is_empty() {
            s.resize(spans.list.len(), 0);
        }
        s[k as usize] += bytes;
    }

    /// The most a device holds at one time, after what was held over `spans` is put to its positions.
    pub(super) fn most_with(&mut self, d: usize, spans: &Spans) -> u64 {
        if let Some(s) = self.sum.get_mut(d).map(core::mem::take) {
            for (&bytes, &span) in s.iter().zip(&spans.list).filter(|x| *x.0 > 0) {
                self.hold(d, bytes, span);
            }
        }
        self.most(d)
    }

    /// The most a device holds at one time.
    pub(super) fn most(&self, d: usize) -> u64 {
        let (mut now, mut top) = (0i128, 0i128);
        for x in self.change.get(d).into_iter().flatten() {
            now += x;
            top = top.max(now);
        }
        self.fixed[d].saturating_add(self.passing[d]).saturating_add(top.min(u64::MAX as i128) as u64)
    }
}

/// When every unit's values are held: the first and the last position over all its rows in [`Demand::held`]; `None`
/// for a unit without rows, whose values are there all the time. Empty when nothing is held for a time.
pub(super) fn spans(demand: &Demand) -> Vec<Option<(u32, u32)>> {
    if demand.held.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<Option<(u32, u32)>> = vec![None; demand.units.len()];
    for h in &demand.held {
        let x = out[h.unit].get_or_insert((h.first, h.last));
        *x = (x.0.min(h.first), x.1.max(h.last));
    }
    out
}

/// The most of intervals `(bytes, first, last)` that lies over one position.
pub(super) fn peak(rows: impl Iterator<Item = (u64, u32, u32)>) -> u64 {
    let mut at: Vec<(u32, bool, u64)> = Vec::new();
    for (bytes, first, last) in rows {
        at.push((first, true, bytes));
        at.push((last + 1, false, bytes));
    }
    // what ends before a position is given back before what begins there
    at.sort_unstable();
    let (mut now, mut top) = (0u128, 0u128);
    for (_, begins, bytes) in at {
        if begins {
            now += bytes as u128;
            top = top.max(now);
        } else {
            now -= bytes as u128;
        }
    }
    top.min(u64::MAX as u128) as u64
}

/// The largest sum over positions of intervals added one by one: a tree of positions with, in every node, what was
/// added to all of it and the largest sum below.
pub(super) struct Peak {
    size: usize,
    node: Vec<(i128, i128)>,
    dirty: Vec<usize>,
}

impl Peak {
    pub(super) fn new(positions: usize) -> Peak {
        let size = positions.max(1).next_power_of_two();
        Peak { size, node: vec![(0, 0); 2 * size], dirty: Vec::new() }
    }

    pub(super) fn clear(&mut self) {
        for i in self.dirty.drain(..) {
            self.node[i] = (0, 0);
        }
    }

    /// Adds `bytes` (or takes them away) at the positions `first..=last`.
    pub(super) fn add(&mut self, bytes: i128, first: u32, last: u32) {
        if bytes != 0 {
            self.put(1, 0, self.size, bytes, first as usize, last as usize + 1);
        }
    }

    fn put(&mut self, i: usize, a: usize, b: usize, bytes: i128, first: usize, end: usize) {
        if first >= b || end <= a {
            return;
        }
        if self.node[i] == (0, 0) {
            self.dirty.push(i);
        }
        if first <= a && b <= end {
            self.node[i].0 += bytes;
            self.node[i].1 += bytes;
            return;
        }
        let mid = (a + b) / 2;
        self.put(2 * i, a, mid, bytes, first, end);
        self.put(2 * i + 1, mid, b, bytes, first, end);
        self.node[i].1 = self.node[i].0 + self.node[2 * i].1.max(self.node[2 * i + 1].1);
    }

    pub(super) fn most(&self) -> u64 {
        self.node[1].1.clamp(0, u64::MAX as i128) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_added_up_by_their_spans_give_the_same_figure() {
        let unit = |bytes: u64| crate::matching::DemandHeld { unit: 0, bytes, first: 0, last: 0 };
        let mut held = Vec::new();
        for i in 0..200u32 {
            let (a, b) = (i * 7 % 13, i * 5 % 11);
            held.push(crate::matching::DemandHeld { unit: i as usize / 4, first: a.min(b), last: a.max(b), ..unit(1 + (i as u64 * 37) % 100) });
        }
        let demand = Demand { units: Vec::new(), held, ..Default::default() };
        let spans = {
            // (the spans of the units are not needed here)
            let mut number: Vec<(u32, u32)> = Vec::new();
            let row = demand.held.iter().map(|h| number.iter().position(|&x| x == (h.first, h.last)).unwrap_or_else(|| { number.push((h.first, h.last)); number.len() - 1 }) as u32).collect();
            Spans { list: number, row, unit: Vec::new() }
        };
        let (mut one, mut other) = (Memory::new(3, 14), Memory::new(3, 14));
        for (i, h) in demand.held.iter().enumerate() {
            one.hold(h.unit % 3, h.bytes, (h.first, h.last));
            other.hold_over(h.unit % 3, h.bytes, spans.of_row(i), &spans);
        }
        (0..3).for_each(|d| assert_eq!(one.most(d), other.most_with(d, &spans)));
    }

    #[test]
    fn the_three_ways_to_the_largest_set_alive_agree() {
        let mut x = 12345u64;
        let mut next = |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        for positions in [1usize, 2, 7, 64, 100] {
            let mut tree = Peak::new(positions);
            for _ in 0..3 {
                tree.clear();
                assert_eq!(tree.most(), 0);
                let mut memory = Memory::new(1, positions);
                let mut rows: Vec<(u64, u32, u32)> = Vec::new();
                for _ in 0..40 {
                    let (a, b) = (next(positions as u64) as u32, next(positions as u64) as u32);
                    let row = (1 + next(1000), a.min(b), a.max(b));
                    rows.push(row);
                    memory.hold(0, row.0, (row.1, row.2));
                    tree.add(row.0 as i128, row.1, row.2);
                    let slow = (0..positions as u32).map(|p| rows.iter().filter(|r| r.1 <= p && p <= r.2).map(|r| r.0).sum::<u64>()).max().unwrap();
                    assert_eq!((memory.most(0), tree.most(), peak(rows.iter().copied())), (slow, slow, slow));
                }
                // taken away again, in another order
                rows.reverse();
                rows.iter().for_each(|r| tree.add(-(r.0 as i128), r.1, r.2));
                assert_eq!(tree.most(), 0);
            }
        }
    }
}
