//! Where the rows computed from stored numbers alone belong, for units along an axis of the inputs (issue #561).
//!
//! With [`crate::opcoupling::Grain::Along`] a point has the position of the first element it reads that has one, and
//! positions start at the model's inputs. An operator that reads stored numbers only (the encoder of a graph's edge
//! features) finds none, and all its points would be one unit: 1.2 GB in GraphCast. [`positions`] gives such a point
//! the position of **the first point with a position that reads it** (nodes in order, then elements in order). So the row
//! of an edge is in a unit of the node its message is computed at, and stays on that node's device.
//!
//! A position given here decides only which unit the point is in. What reads it still takes its own position from the
//! other elements it reads, so no other unit changes. A point that nothing with a position reads gets none.
//!
//! The nodes are walked once forward, for the positions of what reads such rows, and once backward from the last of
//! these readers. Both take elements next to each other together, as [`crate::opcoupling`] does: a value of a large model
//! has a hundred million elements in some hundred thousand rows.
//!
//! Limit: a value counts as computed from stored numbers when all of it is; rows of it that are joined with rows that
//! depend on an input are found (they are its readers), a single operator over such a joined value is not looked into.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::BTreeMap;
use std::vec;
use std::vec::Vec;

use crate::opgraph::{Even, Kind, Op, OpGraph, ValueId};
use crate::oprun::NodeOperator;
use crate::run_list::StepList;

const NONE: u32 = u32::MAX;

/// Positions of the elements of one value: stretches that do not overlap, `first -> (end, position)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Given(BTreeMap<usize, (usize, u32)>);

impl Given {
    /// Gives `position` to those of the elements `from..to` that have none yet.
    fn fill(&mut self, mut from: usize, to: usize, position: u32) {
        while from < to {
            // the stretch at or before `from`, and the next one
            let before = self.0.range(..=from).next_back().map(|(&first, &(end, p))| (first, end, p));
            if let Some((_, end, _)) = before.filter(|b| b.1 > from) {
                from = end;
                continue;
            }
            let until = self.0.range(from..).next().map_or(to, |(&first, _)| first.min(to));
            match before {
                Some((first, end, p)) if end == from && p == position => self.0.insert(first, (until, position)),
                _ => self.0.insert(from, (until, position)),
            };
            from = until;
        }
    }

    /// The position of element `e` ([`NONE`]: none), and how many from it on have the same.
    fn run(&self, e: usize, len: usize) -> (u32, usize) {
        match self.0.range(..=e).next_back() {
            Some((_, &(end, p))) if end > e => (p, end - e),
            _ => (NONE, self.0.range(e..).next().map_or(len, |(&first, _)| first) - e),
        }
    }

    pub(crate) fn at(&self, e: usize) -> u32 {
        self.0.range(..=e).next_back().filter(|(_, r)| r.0 > e).map_or(NONE, |(_, r)| r.1)
    }
}

/// The positions of the walk, by value.
struct Labels<'g> {
    g: &'g OpGraph,
    /// Of what depends on an input; empty for every other value.
    of: Vec<StepList>,
}

impl Labels<'_> {
    /// The position of element `e` of the value `v` (no view), and how many from it on have the same.
    fn run(&self, v: ValueId, e: usize) -> (u32, usize) {
        match self.of[v].stretch(e) {
            None => (NONE, usize::MAX),
            Some((l, step, n)) => (l, if step == 0 { n } else { 1 }),
        }
    }

    /// The first of the elements `e..e + n` of `v` (which can be a view) with a position: `(its place, the position)`.
    fn first(&self, v: ValueId, e: usize, n: usize) -> Option<(usize, u32)> {
        let mut at = 0;
        while at < n {
            let (root, first, step, m) = self.g.root_stretch(v, None, e + at);
            let (l, same) = self.run(root, first);
            if l != NONE {
                return Some((at, l));
            }
            at += match step {
                0 => m,
                1 => m.min(same),
                _ => 1,
            };
        }
        None
    }
}

/// The stretches `offs` consists of: `(first, how many)`.
fn stretches(offs: &[u32]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &o in offs {
        match out.last_mut() {
            Some(last) if last.0 + last.1 == o as usize => last.1 += 1,
            _ => out.push((o as usize, 1)),
        }
    }
    out
}

/// What an operator of one or two operands reads, element by element.
fn direct(op: &Op) -> Option<Vec<(ValueId, Option<&Even>)>> {
    match op {
        Op::Unary { x, .. } => Some(vec![(*x, None)]),
        Op::Binary { a, b, ia, ib, .. } => Some(vec![(*a, Some(ia)), (*b, Some(ib))]),
        _ => None,
    }
}

/// The positions of the points computed from stored numbers alone, by value; see the module's description. Empty when
/// the model has no operator that reads several elements and only such ones. `inputs`: the positions of the elements of the model's
/// inputs, by value.
pub(crate) fn positions(g: &OpGraph, inputs: &[StepList]) -> BTreeMap<ValueId, Given> {
    let roots = |v: ValueId| -> Vec<ValueId> {
        match &g.values[v].kind {
            Kind::View(map) => map.roots().collect(),
            _ => vec![v],
        }
    };
    let stored = |v: ValueId| matches!(g.values[v].kind, Kind::Const { .. });
    // the values computed from stored numbers alone (a row of a ScatterND has a position of its own, and a block that runs
    // elsewhere is one unit)
    let mut fixed = vec![false; g.values.len()];
    let mut any = false;
    for node in &g.nodes {
        if !matches!(node.op, Op::ScatterAdd { .. } | Op::Fallback { .. }) && node.op.operands().into_iter().flat_map(roots).all(|v| stored(v) || fixed[v]) {
            fixed[node.out] = true;
            any |= !node.op.is_elementwise();
        }
    }
    if !any {
        return BTreeMap::new();
    }
    let reads_fixed: Vec<bool> = g.nodes.iter().map(|n| n.op.operands().into_iter().flat_map(roots).any(|v| fixed[v])).collect();
    let Some(last) = reads_fixed.iter().rposition(|&r| r) else { return BTreeMap::new() };

    // forward: the positions of what depends on an input, kept for the readers
    let mut last_reader = vec![0usize; g.values.len()];
    for (k, node) in g.nodes[..=last].iter().enumerate() {
        node.op.operands().into_iter().flat_map(roots).for_each(|v| last_reader[v] = k);
    }
    // (what a reader of such rows computes is needed again on the way back)
    let mut again = vec![false; g.values.len()];
    g.nodes[..=last].iter().zip(&reads_fixed).for_each(|(n, &r)| again[n.out] = r);
    let mut labels = Labels { g, of: inputs.to_vec() };
    for (k, node) in g.nodes[..=last].iter().enumerate() {
        if !fixed[node.out] {
            labels.of[node.out] = forward(&labels, k);
        }
        for v in node.op.operands().into_iter().flat_map(roots) {
            if last_reader[v] <= k && !again[v] {
                labels.of[v] = StepList::default();
            }
        }
    }

    // backward: an earlier node, and in it an earlier element, comes first
    let mut out: BTreeMap<ValueId, Given> = BTreeMap::new();
    for (k, node) in g.nodes[..=last].iter().enumerate().rev().filter(|(k, _)| reads_fixed[*k]) {
        let mut now: BTreeMap<ValueId, Given> = BTreeMap::new();
        {
            let own = out.get(&node.out);
            let len = g.values[node.out].len();
            let position = |i: usize| match own {
                Some(given) => given.run(i, len),
                None if fixed[node.out] => (NONE, len - i),
                None => labels.run(node.out, i),
            };
            // the elements `e..e + n` of `v` are read by a point at `position`
            let mut give = |v: ValueId, e: usize, n: usize, position: u32| {
                let mut at = 0;
                while at < n {
                    let (root, first, step, m) = g.root_stretch(v, None, e + at);
                    let m = if step == 1 { m.min(n - at) } else { 1 };
                    if fixed[root] {
                        now.entry(root).or_default().fill(first, first + m, position);
                    }
                    at += m;
                }
            };
            backward(g, k, &|v| roots(v).into_iter().any(|r| fixed[r]), &position, &mut give);
        }
        for (v, mut given) in now {
            if let Some(later) = out.remove(&v) {
                later.0.into_iter().for_each(|(first, (end, p))| given.fill(first, end, p));
            }
            out.insert(v, given);
        }
    }
    out
}

/// The positions of the elements node `k` computes: for each that of the first element it reads that has one, in the
/// order of [`crate::opcoupling`]'s walk.
fn forward(labels: &Labels<'_>, k: usize) -> StepList {
    let g = labels.g;
    let node = &g.nodes[k];
    let len = g.values[node.out].len();
    let mut out = StepList::default();
    let has = |v: ValueId| match &g.values[v].kind {
        Kind::View(map) => map.roots().any(|r| labels.of[r].len() > 0),
        _ => labels.of[v].len() > 0,
    };
    if let Some(reads) = direct(&node.op) {
        let mut i = 0;
        while i < len {
            let (mut n, mut position) = (len - i, NONE);
            for &(v, at) in &reads {
                let (root, e, step, m) = g.root_stretch(v, at, i);
                let (l, same) = labels.run(root, e);
                n = n.min(m).min(match step {
                    0 => m,
                    1 => same,
                    _ if same == usize::MAX => m,
                    _ => 1,
                });
                position = if position == NONE { l } else { position };
            }
            out.push_steps(position, 0, n);
            i += n;
        }
        return out;
    }
    match &node.op {
        Op::MatMul { a, b, rows, inner, cols, ba, bb, c, .. } if len > 0 && c.as_ref().is_none_or(|c| !has(c.0)) => {
            let columns: Vec<Option<(usize, u32)>> = if has(*b) {
                (0..g.values[*b].len() / inner.max(&1))
                    .map(|l| (0..*inner).find_map(|q| labels.first(*b, l / cols * inner * cols + l % cols + q * cols, 1).map(|(_, p)| (q, p))))
                    .collect()
            } else {
                Vec::new()
            };
            for (t, (&ba, &bb)) in ba.iter().zip(bb).enumerate() {
                for row in 0..*rows {
                    let left = labels.first(*a, (ba as usize * rows + row) * inner, *inner);
                    debug_assert_eq!(out.len(), (t * rows + row) * cols);
                    if columns.is_empty() {
                        out.push_steps(left.map_or(NONE, |p| p.1), 0, *cols);
                        continue;
                    }
                    for col in 0..*cols {
                        // of the two factors of one product the left one comes first
                        out.push(match (left, columns[bb as usize * cols + col]) {
                            (Some(p), Some(q)) => if p.0 <= q.0 { p.1 } else { q.1 },
                            (p, q) => p.or(q).map_or(NONE, |p| p.1),
                        });
                    }
                }
            }
        }
        Op::Reduce { x, offs, .. } | Op::Softmax { x, offs, .. } => {
            let rows = stretches(offs);
            let mut row: Option<(usize, u32)> = None;
            for i in 0..len {
                let base = match &node.op {
                    Op::Reduce { base, .. } => base[i] as usize,
                    Op::Softmax { base, .. } => base.at(i),
                    _ => unreachable!("matched above"),
                };
                let known = row.filter(|r| r.0 == base).map(|r| r.1);
                let position = known.unwrap_or_else(|| rows.iter().find_map(|&(o, n)| labels.first(*x, base + o, n)).map_or(NONE, |p| p.1));
                row = Some((base, position));
                out.push(position);
            }
        }
        Op::ScatterAdd { .. } => {
            let width: usize = g.values[node.out].dims[1..].iter().product();
            (0..len / width.max(1)).for_each(|r| out.push_steps(r as u32, 0, width));
        }
        // the output channels of a group read the same elements
        Op::Conv { x, w, b, group, win } if !has(*w) && b.is_none_or(|b| !has(b)) => {
            let (samples, channels) = (g.values[*x].dims[0], g.values[*x].dims[1]);
            let (m, cg) = (g.values[*w].dims[0], g.values[*w].dims[1]);
            for n in 0..samples {
                for gi in 0..*group {
                    let of_group: Vec<u32> = (0..win.out_len())
                        .map(|sp| {
                            let mut taps = Vec::new();
                            win.taps(sp, |_, at| taps.push(at));
                            (0..cg).find_map(|c| taps.iter().find_map(|&at| labels.first(*x, (n * channels + gi * cg + c) * win.in_len() + at, 1))).map_or(NONE, |p| p.1)
                        })
                        .collect();
                    for _ in 0..m / group {
                        of_group.iter().for_each(|&l| out.push(l));
                    }
                }
            }
        }
        _ => {
            let operands = node.op.operands();
            let operator = NodeOperator { graph: g, node: k };
            for i in 0..len {
                let mut position = NONE;
                operator.reads_in_order(i, &mut |input, e| {
                    if position == NONE {
                        let (v, e) = g.root(operands[input], e);
                        position = labels.run(v, e).0;
                    }
                });
                out.push(position);
            }
        }
    }
    out
}

/// Calls `give(value, element, how many, position)` for what the elements of node `k` read, in their order, of the
/// values that are `wanted`; an element can be given again by a later reader, and the first one counts.
/// `position(i)`: that of element `i`, and how many from it on have the same.
fn backward(g: &OpGraph, k: usize, wanted: &dyn Fn(ValueId) -> bool, position: &dyn Fn(usize) -> (u32, usize), give: &mut dyn FnMut(ValueId, usize, usize, u32)) {
    let node = &g.nodes[k];
    let len = g.values[node.out].len();
    if let Some(reads) = direct(&node.op) {
        for (v, at) in reads.into_iter().filter(|r| wanted(r.0)) {
            let mut i = 0;
            while i < len {
                let (l, same) = position(i);
                let (e, step, m) = at.map_or((i, 1, len - i), |at| at.stretch(i));
                let n = same.min(m).min(len - i);
                if l != NONE {
                    match step {
                        0 => give(v, e, 1, l),
                        1 => give(v, e, n, l),
                        _ => (0..n).for_each(|j| give(v, e.wrapping_add_signed(j as isize * step), 1, l)),
                    }
                }
                i += n;
            }
        }
        return;
    }
    match &node.op {
        Op::MatMul { a, b, rows, inner, cols, ba, bb, c, .. } if c.as_ref().is_none_or(|c| !wanted(c.0)) => {
            let (left, right) = (wanted(*a), wanted(*b));
            // the lines that have a position already: the first reader counts
            let mut done = (vec![false; if left { g.values[*a].len() / inner.max(&1) } else { 0 }], vec![false; if right { g.values[*b].len() / inner.max(&1) } else { 0 }]);
            let mut i = 0;
            while i < len {
                let (l, same) = position(i);
                let (t, row, col) = (i / (rows * cols), i / cols % rows, i % cols);
                let n = same.min(cols - col);
                if l != NONE {
                    let la = ba[t] as usize * rows + row;
                    if left && !std::mem::replace(&mut done.0[la], true) {
                        give(*a, la * inner, *inner, l);
                    }
                    for col in if right { col..col + n } else { 0..0 } {
                        let lb = bb[t] as usize * cols + col;
                        if !std::mem::replace(&mut done.1[lb], true) {
                            (0..*inner).for_each(|q| give(*b, lb / cols * inner * cols + lb % cols + q * cols, 1, l));
                        }
                    }
                }
                i += n;
            }
        }
        Op::Reduce { x, offs, .. } | Op::Softmax { x, offs, .. } => {
            let rows = stretches(offs);
            let mut given: Option<usize> = None;
            for i in 0..len {
                let base = match &node.op {
                    Op::Reduce { base, .. } => base[i] as usize,
                    Op::Softmax { base, .. } => base.at(i),
                    _ => unreachable!("matched above"),
                };
                let l = position(i).0;
                if l != NONE && given != Some(base) {
                    rows.iter().for_each(|&(o, n)| give(*x, base + o, n, l));
                    given = Some(base);
                }
            }
        }
        Op::ScatterAdd { data, updates, row, start, list } => {
            // a row of the result has one position
            for (r, i) in (0..len).step_by((*row).max(1)).enumerate() {
                let l = position(i).0;
                give(*data, i, *row, l);
                list[start[r] as usize..start[r + 1] as usize].iter().for_each(|&from| give(*updates, from as usize * row, *row, l));
            }
        }
        // a block that runs elsewhere is a unit without a position
        Op::Fallback { .. } => {}
        op => {
            let operands = op.operands();
            let operator = NodeOperator { graph: g, node: k };
            for i in 0..len {
                let l = position(i).0;
                if l != NONE {
                    operator.reads_in_order(i, &mut |input, e| give(operands[input], e, 1, l));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_position_given_stays() {
        let mut g = Given::default();
        g.fill(4, 8, 1);
        g.fill(2, 10, 2);
        g.fill(0, 12, 2);
        g.fill(5, 6, 9);
        let want = [2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, NONE, NONE];
        assert_eq!((0..14).map(|e| g.at(e)).collect::<Vec<_>>(), want);
        for e in 0..14 {
            let (p, n) = g.run(e, 14);
            assert!(n > 0 && want[e..e + n].iter().all(|&w| w == p), "{e}: {p} for {n}");
        }
    }
}
