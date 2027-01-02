//! Running a model in turns: every device loads a part, computes it and puts it away before the next one (issue #570;
//! `docs/design/2027-01-01-parts-in-turns.md`).
//!
//! The nodes of the model, in the order in which they are computed, are cut into **turns** ([`Turn`]). In a turn every
//! device brings the stored numbers it reads into its memory, computes its elements of the turn's nodes, sends what
//! others read, and gives the stored numbers back. Computed values are kept until their last reader, across turns. One
//! turn on several devices is the parallel run, several turns on one device are a queue, and the rest is both at once.
//!
//! The devices are threads that share no numbers: each has the values of its own elements and of those it was sent. Who
//! sends what follows from the operators alone and is worked out once ([`trace`]): an element goes to the devices that
//! read it as soon as it is computed. So every device goes through the nodes in the same order, never waits for
//! something that is sent later, and the result has the bits of [`super::infer`].
//!
//! With [`Turns::ahead`] a device loads the stored numbers of its next turn while it computes, which takes room for
//! both.
//!
//! Between two turns the computed values ([`Live`]) are all a run needs to go on: [`run`] is [`begin`], [`go`] and [`end`],
//! and [`go`] may stop after any turn.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::sync::mpsc::{Receiver, Sender};
use std::time::Instant;

use super::*;
use crate::computers::{gather, Away};
use crate::engine::{self, Engine};
use crate::opgraph::Elements;

/// Elements `.0 .. .1` of a value.
pub type Stretch = (usize, usize);

/// One turn: the nodes `nodes.0 .. nodes.1`, and those of them whose stored numbers are not loaded but read from the file
/// in pieces while they are computed, because they are too large for a device's memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub nodes: (usize, usize),
    pub streamed: Vec<usize>,
}

/// How a run goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turns {
    /// The turns, whose nodes together are all nodes in order.
    pub turns: Vec<Turn>,
    /// Load the next turn's numbers during the present one.
    pub ahead: bool,
    /// How many bytes of a matrix are copied at one time, and how much of a tensor read in pieces is kept.
    pub piece: usize,
    pub kept: usize,
}

/// Who computes, sends and reads what on several devices.
#[derive(Clone)]
pub struct Trace {
    pub devices: usize,
    /// per input and computed value and device: the elements the device computes (an element computed from stored numbers
    /// only is computed by every device that is in the run)
    pub own: Vec<Vec<Vec<Stretch>>>,
    /// per input and computed value: `(from, to, elements)` that are sent once they are there
    pub sent: Vec<Vec<(usize, usize, Vec<Stretch>)>>,
    /// per stored value and device: the numbers the device reads
    pub read: Vec<Vec<Vec<Stretch>>>,
    /// for training, per parameter and device: the numbers the device is the first to read. It adds their gradients
    pub home: Vec<Vec<Vec<Stretch>>>,
    /// the stored values that something else than a matrix product reads
    read_by_others: BTreeSet<usize>,
}

pub fn size(stretches: &[Stretch]) -> usize {
    stretches.iter().map(|s| s.1 - s.0).sum()
}

/// All elements of any of the lists, in order.
#[cold]
fn together(lists: Vec<Vec<Stretch>>) -> Vec<Stretch> {
    let mut all: Vec<Stretch> = lists.concat();
    all.sort_unstable();
    let mut out: Vec<Stretch> = Vec::new();
    for (a, b) in all {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Some columns of a matrix stored row after row: of every `period` numbers, `width` from `first` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Columns {
    pub period: usize,
    pub first: usize,
    pub width: usize,
}

/// `read`, of a tensor of `len` numbers, as columns, if it is that and not one stretch.
#[cold]
pub fn columns_of(read: &[Stretch], len: usize) -> Option<Columns> {
    let (&(first, end), &(second, _)) = (read.first()?, read.get(1)?);
    let c = Columns { period: second - first, first, width: end - first };
    let all = c.first + c.width <= c.period && len == c.period * read.len() && read.iter().enumerate().all(|(r, &s)| s == (r * c.period + first, r * c.period + end));
    all.then_some(c)
}

fn add(to: &mut Vec<Stretch>, from: usize, end: usize) {
    match to.last_mut() {
        Some(last) if last.1 == from => last.1 = end,
        _ => to.push((from, end)),
    }
}

/// The stored tables that `k` looks up rows of. Which rows is known only when the numbers are there, so they are never
/// loaded as a whole.
#[cold]
pub fn looked_up(g: &OpGraph, k: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if let Op::Lookup { table, .. } = &g.nodes[k].op {
        roots_of(g, *table, &mut |r| out.push(r));
    }
    out
}

#[cold]
pub fn roots_of(g: &OpGraph, v: usize, take: &mut dyn FnMut(usize)) {
    match &g.values[v].kind {
        Kind::View(map) => map.roots().for_each(take),
        _ => take(v),
    }
}

/// The stored tensors left in their file that node `k` reads and that are loaded for it, each once.
#[cold]
pub fn loaded_by(g: &OpGraph, k: usize) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for v in g.nodes[k].op.operands() {
        roots_of(g, v, &mut |r| {
            if matches!(&g.values[r].kind, Kind::Const { data, .. } if data.stored_type().is_some()) {
                out.insert(r);
            }
        });
    }
    for r in looked_up(g, k) {
        out.remove(&r);
    }
    out
}

/// Works out who computes, sends and reads what when point `p` is on device `device_of_point[p]`, without computing
/// anything.
#[cold]
pub fn trace(g: &OpGraph, device_of_point: Devices<'_>) -> SplitResult<Trace> {
    trace_for(g, device_of_point, None)
}

/// Per node that looks up rows of a stored table: the table's element of every result, for these inputs of the model.
#[cold]
fn elements_looked_up(g: &OpGraph, inputs: &[Tensor]) -> SplitResult<BTreeMap<usize, Vec<Option<usize>>>> {
    let mut out = BTreeMap::new();
    let of_stored = |k: usize| looked_up(g, k).iter().any(|&r| matches!(g.values[r].kind, Kind::Const { .. }));
    let Some(last) = (0..g.nodes.len()).rev().find(|&k| of_stored(k)) else { return Ok(out) };
    let mut st = prepare(g, inputs, None, None, false)?;
    let done = last_readers(g);
    for k in 0..=last {
        if of_stored(k) {
            out.insert(k, (0..g.values[g.nodes[k].out].len()).map(|i| st.lookup(k, 0, i, false)).collect());
        }
        st.compute(k, true)?;
        st.give_back(&done[k]);
    }
    Ok(out)
}

/// [`trace()`]; for a training step with these inputs of the model also who owns the gradient of every parameter's number
/// ([`Trace::home`]), and which elements of stored tables are read.
#[cold]
pub fn trace_for(g: &OpGraph, device_of_point: Devices<'_>, step: Option<&[Tensor]>) -> SplitResult<Trace> {
    let training = step.is_some();
    let looked = step.map_or(Ok(BTreeMap::new()), |inputs| elements_looked_up(g, inputs))?;
    let empty: Vec<Tensor> = g.inputs.iter().map(|&v| Tensor { name: String::new(), dtype: if g.values[v].int { Dtype::I64 } else if g.format == Format::F32 { Dtype::F32 } else { Dtype::F64 }, dims: g.values[v].dims.clone(), data: vec![0.0; g.values[v].len()] }).collect();
    let mut st = prepare(g, &empty, Some(device_of_point), None, false)?;
    st.only_reads = true;
    if let (Some(s), true) = (&mut st.split, training) {
        g.params.iter().for_each(|&v| s.home[v] = (0..g.values[v].len().div_ceil(MARKED)).map(|_| Home::None).collect());
    }
    let nd = st.split.as_ref().map_or(1, |s| s.nd);
    let count = g.values.len();
    let mut out = Trace { devices: nd, own: vec![Vec::new(); count], sent: vec![Vec::new(); count], read: vec![Vec::new(); count], home: vec![vec![Vec::new(); nd]; if training { count } else { 0 }], read_by_others: BTreeSet::new() };
    for node in g.nodes.iter().filter(|n| !matches!(n.op, Op::MatMul { .. })) {
        for v in node.op.operands() {
            roots_of(g, v, &mut |r| {
                out.read_by_others.insert(r);
            });
        }
    }
    let done = last_readers(g);
    for k in 0..g.nodes.len() {
        st.attend(st.of_node(k));
        st.split.as_mut().expect("a split").open(g.nodes[k].out, g.values[g.nodes[k].out].len());
        st.note_reads(k);
        if let (Some(elements), Op::Lookup { table, .. }) = (looked.get(&k), &g.nodes[k].op) {
            for (i, e) in elements.iter().enumerate().filter_map(|(i, e)| Some((i, (*e)?))) {
                let d = st.split.as_ref().expect("a split").owner[g.nodes[k].out][i];
                st.rd(d, *table, e);
            }
        }
        for &v in &done[k] {
            out.take(&mut st, v);
        }
    }
    for v in 0..count {
        if matches!(g.values[v].kind, Kind::Node(_) | Kind::Input) && out.own[v].is_empty() {
            out.take(&mut st, v);
        }
    }
    let s = st.split.as_ref().expect("a split");
    for &v in g.params.iter().filter(|_| training) {
        for e in 0..g.values[v].len() {
            let d = s.home_of(v, e);
            if d != FREE {
                add(&mut out.home[v][d as usize], e, e + 1);
            }
        }
    }
    for (v, value) in g.values.iter().enumerate() {
        if !matches!(value.kind, Kind::Const { .. }) {
            continue;
        }
        let marks = &s.marks[v];
        out.read[v] = (0..nd)
            .map(|d| {
                let mut of = Vec::new();
                for m in 0..marks.per_device {
                    let (first, end) = (m * MARKED, ((m + 1) * MARKED).min(marks.len));
                    match &marks.marks[d * marks.per_device + m] {
                        Mark::None => {}
                        Mark::All => add(&mut of, first, end),
                        Mark::Some(..) => (first..end).filter(|&e| marks.has(d, e)).for_each(|e| add(&mut of, e, e + 1)),
                    }
                }
                match st.columns.remove(&(v, d)) {
                    Some(mut lists) => {
                        lists.push(of);
                        together(lists)
                    }
                    None => of,
                }
            })
            .collect();
    }
    // what is computed from stored numbers only, by everyone, is read by everyone
    for node in &g.nodes {
        if nd == 1 || out.own[node.out].windows(2).any(|w| w[0].iter().any(|a| w[1].iter().any(|b| a.0 < b.1 && b.0 < a.1))) {
            for v in node.op.operands() {
                roots_of(g, v, &mut |r| {
                    if matches!(g.values[r].kind, Kind::Const { .. }) {
                        out.read[r] = vec![vec![(0, g.values[r].len())]; nd];
                    }
                });
            }
        }
    }
    #[cfg(test)]
    {
        out.sent = crate::planted::shortened(std::mem::take(&mut out.sent));
    }
    Ok(out)
}

impl Trace {
    /// Who has value `v`, all of whose readers were seen.
    #[cold]
    fn take(&mut self, st: &mut State<'_>, v: usize) {
        let s = st.split.as_mut().expect("a split");
        s.unpack(v);
        let (owner, held) = (std::mem::take(&mut s.owner[v]), std::mem::take(&mut s.held[v]));
        let nd = self.devices;
        let mut own: Vec<Vec<Stretch>> = vec![Vec::new(); nd];
        let mut sent: BTreeMap<(usize, usize), Vec<Stretch>> = BTreeMap::new();
        for (e, &o) in owner.iter().enumerate() {
            if o == FREE {
                own.iter_mut().for_each(|of| add(of, e, e + 1));
                continue;
            }
            add(&mut own[o as usize], e, e + 1);
            if !held.is_empty() {
                for d in 0..nd {
                    let at = e * nd + d;
                    if held[at / 64] >> (at % 64) & 1 != 0 {
                        add(sent.entry((o as usize, d)).or_default(), e, e + 1);
                    }
                }
            }
        }
        self.own[v] = own;
        self.sent[v] = sent.into_iter().map(|((a, b), e)| (a, b, e)).collect();
    }

    /// The columns that device `d` keeps of the stored matrix `v`, if it reads columns and only products read it. (A
    /// convolution looks at all numbers of its kernels to see whether they are finite, and those it does not compute
    /// with must be there as 0.)
    #[cold]
    pub fn columns(&self, g: &OpGraph, v: usize, d: usize) -> Option<Columns> {
        columns_of(&self.read[v][d], g.values[v].len()).filter(|_| !self.read_by_others.contains(&v))
    }

    /// The bytes every device sends to every other one in one inference, `[from * devices + to]`.
    #[cold]
    pub fn bytes(&self, g: &OpGraph) -> Vec<u64> {
        let mut out = vec![0; self.devices * self.devices];
        for (v, sent) in self.sent.iter().enumerate() {
            for (a, b, e) in sent {
                out[a * self.devices + b] += size(e) as u64 * number_bytes(g, v);
            }
        }
        out
    }
}

/// The bytes of one number of value `v` on a device and in a message.
pub fn number_bytes(g: &OpGraph, v: usize) -> u64 {
    if g.values[v].int { 8 } else { g.format.bytes() }
}

/// `own` of a result of `batches` matrices of `rows` x `cols` elements as blocks `(batch, rows, columns)`, neighbouring
/// rows with the same columns together.
fn blocks(own: &[Stretch], rows: usize, cols: usize) -> Vec<(usize, Stretch, Stretch)> {
    let mut out: Vec<(usize, Stretch, Stretch)> = Vec::new();
    // the blocks that end in the row before, which the next row may go on
    let mut open: Vec<usize> = Vec::new();
    let mut now: Vec<usize> = Vec::new();
    let mut row = usize::MAX;
    for &(from, end) in own {
        let mut at = from;
        while at < end {
            let (r, c) = (at / cols, at % cols);
            let stop = (end - at).min(cols - c) + c;
            if r != row {
                open = if row != usize::MAX && r == row + 1 { std::mem::take(&mut now) } else { Vec::new() };
                now.clear();
                row = r;
            }
            let (batch, in_batch) = (r / rows, r % rows);
            match open.iter().find(|&&b| out[b].0 == batch && out[b].1 .1 == in_batch && out[b].2 == (c, stop)) {
                Some(&b) => {
                    out[b].1 .1 += 1;
                    now.push(b);
                }
                None => {
                    now.push(out.len());
                    out.push((batch, (in_batch, in_batch + 1), (c, stop)));
                }
            }
            at += stop - c;
        }
    }
    out
}

impl<'g> State<'g> {
    /// What the devices read of the stored matrix `root`, the right side of product `k`, for the elements of batch `t`:
    /// whole columns.
    #[cold]
    pub(super) fn read_columns(&mut self, k: usize, t: usize, root: usize) {
        let g = self.g;
        let Op::MatMul { b, rows, inner, cols, .. } = &g.nodes[k].op else { return };
        let (rows, inner, cols) = (*rows, *inner, *cols);
        let s = self.split.as_ref().expect("a split");
        let mut needed = vec![vec![false; cols]; s.nd];
        for (i, &d) in s.owner[g.nodes[k].out][t * rows * cols..(t + 1) * rows * cols].iter().enumerate() {
            if let Some(of) = needed.get_mut(d as usize) {
                of[i % cols] = true;
            }
        }
        for (d, of) in needed.iter().enumerate() {
            let mut columns: Vec<Stretch> = Vec::new();
            of.iter().enumerate().filter(|x| *x.1).for_each(|(c, _)| add(&mut columns, c, c + 1));
            if columns.is_empty() {
                continue;
            }
            let mut read: Vec<Stretch> = Vec::new();
            let turned = match &g.values[*b].kind {
                Kind::View(Elements::Even(_, at)) => (inner > 1).then(|| at.column(0, cols, inner)).flatten().filter(|x| x.1 == 1).map(|_| at),
                _ => None,
            };
            if let Some(at) = turned {
                // (a column of a turned matrix lies along the file)
                columns.iter().flat_map(|s| s.0..s.1).for_each(|c| read.push((at.at(c), at.at(c) + inner)));
            } else {
                for q in 0..inner {
                    for &(from, end) in &columns {
                        let mut at = q * cols + from;
                        while at < q * cols + end {
                            let (_, e, step, n) = g.root_stretch(*b, None, at);
                            let n = if step == 1 { n.min(q * cols + end - at) } else { 1 };
                            read.push((e, e + n));
                            at += n;
                        }
                    }
                }
            }
            let of = self.columns.entry((root, d)).or_default();
            let read = together(vec![read]);
            if !of.contains(&read) {
                of.push(read);
            }
        }
    }

    /// What the devices read for node `k`, without computing it.
    #[cold]
    fn note_reads(&mut self, k: usize) {
        let g = self.g;
        let node = &g.nodes[k];
        let (out, len) = (node.out, g.values[node.out].len());
        match &node.op {
            Op::MatMul { c, .. } => {
                self.read_products(k);
                if let Some((c, ci)) = c {
                    for i in 0..len {
                        let d = self.split.as_ref().expect("a split").owner[out][i];
                        self.rd(d, *c, ci[i % ci.len()] as usize);
                    }
                }
            }
            Op::Conv { b, win, .. } => {
                self.read_convolution(k, &Patches::of(win));
                if let Some(b) = b {
                    let (osz, m) = (win.out_len(), g.values[out].dims[1]);
                    for i in 0..len {
                        let d = self.split.as_ref().expect("a split").owner[out][i];
                        self.rd(d, *b, i / osz % m);
                    }
                }
            }
            Op::Lookup { table, indices, dim, post } => {
                let (table, count) = (*table, g.values[*indices].len());
                let stored = self.roots(table).iter().all(|&r| matches!(g.values[r].kind, Kind::Const { .. }));
                let mut seen: BTreeSet<(u32, usize, usize)> = BTreeSet::new();
                for i in 0..len {
                    let d = self.elementwise_device(k, i);
                    self.split.as_mut().expect("a split").owner[out][i] = d;
                    self.rd(d, *indices, (i / post) % count);
                    // the row is known only when the numbers are there: all of them may be read. (A stored table is read from
                    // its file)
                    let (pre, q) = (i / (count * post), i % post);
                    if !stored && seen.insert((d, pre, q)) {
                        (0..*dim).for_each(|j| {
                            self.rd(d, table, (pre * dim + j) * post + q);
                        });
                    }
                }
            }
            op => {
                for i in 0..len {
                    let d = if op.is_elementwise() {
                        let d = self.elementwise_device(k, i);
                        self.split.as_mut().expect("a split").owner[out][i] = d;
                        d
                    } else {
                        self.split.as_ref().expect("a split").owner[out][i]
                    };
                    self.forward(k, i, d);
                }
            }
        }
    }

    /// Computes the elements `own` of node `k`.
    pub(super) fn compute_own(&mut self, k: usize, own: &[Stretch]) -> SplitResult<()> {
        let g = self.g;
        let out = g.nodes[k].out;
        if own == [(0, g.values[out].len())] {
            return self.compute(k, true);
        }
        if self.val[out].len() == 0 {
            self.val[out] = Held::filled(self.f, &g.values[out], self.unsent);
        }
        if let Some(x) = self.side_by_side_of(k, own) {
            let mut at = 0;
            for &(from, to) in own {
                match &x {
                    Held::Narrow(x) => self.val[out].put(from, &x[at..at + to - from]),
                    Held::Wide(x) => self.val[out].put(from, &x[at..at + to - from]),
                    Held::Columns { .. } => unreachable!("computed numbers"),
                }
                at += to - from;
            }
            return self.close_stored(k);
        }
        let done = match self.f {
            Format::F32 => self.blocks_in::<f32>(k, own),
            Format::F64 => self.blocks_in::<f64>(k, own),
        };
        if done.is_none() {
            let checked = has_whole_arithmetic(g, k);
            for i in own.iter().flat_map(|s| s.0..s.1) {
                let y = self.forward(k, i, 0);
                if checked && !g.values[out].holds(y) {
                    return Err(too_large(g, k));
                }
                self.val[out].set(i, y);
            }
        }
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        self.close_stored(k)
    }

    /// The elements `own` of a matrix product or a convolution by blocks ([`crate::products`]): every sum has the terms of
    /// [`State::forward`] in the same order. `None`: another operator, or one to be computed element by element.
    fn blocks_in<T: Real>(&mut self, k: usize, own: &[Stretch]) -> Option<()> {
        let g = self.g;
        let out = g.nodes[k].out;
        match &g.nodes[k].op {
            Op::MatMul { a, b, rows, inner, cols, ba, bb, c, alpha, beta } => {
                if [*a, *b, out].iter().any(|&v| g.values[v].int) {
                    return None;
                }
                let (inner, f) = (*inner, self.f);
                let (mut have, mut piece): (Option<(u32, Stretch, usize)>, Vec<T>) = (None, Vec::new());
                for (t, r, col) in blocks(own, *rows, *cols) {
                    let (height, width) = (r.1 - r.0, col.1 - col.0);
                    let mut room = Vec::new();
                    let left = self.numbers(*a, (ba[t] as usize * rows + r.0) * inner, height * inner, &mut room)?;
                    let mut sum = vec![T::default(); height * width];
                    let first = bb[t] as usize * inner * cols;
                    let in_place = if width == *cols { self.in_place(*b, first, inner * cols) } else { self.columns_in_place(*b, first, inner, *cols, col) };
                    if let Some(right) = in_place {
                        add_products(left, inner, 0, right, width, &mut sum, width, 0);
                    }
                    let most = self.piece / core::mem::size_of::<T>();
                    let turned = in_place.is_none() && self.lies_turned(*b, first, inner, *cols);
                    if turned {
                        let step = (most / inner).clamp(1, width);
                        for c0 in (col.0..col.1).step_by(step) {
                            let some = (c0, (c0 + step).min(col.1));
                            if have != Some((bb[t], some, 0)) {
                                self.turned_piece(*b, first + c0, (inner, *cols), some.1 - c0, &mut piece)?;
                                have = Some((bb[t], some, 0));
                            }
                            add_products(left, inner, 0, &piece, some.1 - c0, &mut sum, width, c0 - col.0);
                        }
                    }
                    let step = (most / width).clamp(1, inner.max(1));
                    for q0 in (0..if turned || in_place.is_some() { 0 } else { inner }).step_by(step) {
                        if have != Some((bb[t], col, q0)) {
                            piece.clear();
                            for q in q0..(q0 + step).min(inner) {
                                let line = (bb[t] as usize * inner + q) * cols;
                                self.copy(*b, line + col.0, width, &mut piece)?;
                            }
                            have = Some((bb[t], col, q0));
                        }
                        add_products(left, inner, q0, &piece, width, &mut sum, width, 0);
                    }
                    if *alpha == 1.0 && c.is_none() {
                        for (row, x) in sum.chunks(width).enumerate() {
                            self.val[out].put((t * rows + r.0 + row) * cols + col.0, x);
                        }
                        continue;
                    }
                    for (e, x) in sum.into_iter().enumerate() {
                        let i = (t * rows + r.0 + e / width) * cols + col.0 + e % width;
                        let mut acc: f64 = x.into();
                        if *alpha != 1.0 {
                            acc = f.m(acc, *alpha);
                        }
                        if let Some((c, ci)) = c {
                            let cv = self.pk(*c, ci[i % ci.len()] as usize);
                            acc = f.a(acc, if *beta == 1.0 { cv } else { f.m(*beta, cv) });
                        }
                        self.val[out].set(i, acc);
                    }
                }
                Some(())
            }
            Op::Conv { x, w, b, group, win } => {
                let patches = self.patches(k)?;
                let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
                let (m, cg, per_group) = (wd[0], wd[1], wd[0] / group);
                let (osz, isz, ksz) = (win.out_len(), win.in_len(), win.kernel_len());
                let line = cg * ksz;
                let mut patch: Vec<T> = Vec::new();
                // (a "batch" here is one group of one input; the output positions of the same channels are taken together)
                let mut parts: Vec<((usize, Stretch), Vec<usize>)> = Vec::new();
                for (t, o, s) in blocks(own, per_group, osz) {
                    match parts.iter_mut().rev().find(|p| p.0 == (t, o)) {
                        Some(p) => p.1.extend(s.0..s.1),
                        None => parts.push(((t, o), (s.0..s.1).collect())),
                    }
                }
                let (mut kernels, mut input): (Vec<T>, Vec<T>) = (Vec::new(), Vec::new());
                let step = (self.piece.min(super::PIECE_BYTES / 8) / core::mem::size_of::<T>() / line.max(1)).clamp(1, osz.max(1));
                for ((t, o), positions) in parts {
                    let (n, gi) = (t / group, t % group);
                    kernels.clear();
                    self.copy(*w, (gi * per_group + o.0) * line, (o.1 - o.0) * line, &mut kernels)?;
                    input.clear();
                    self.copy(*x, (n * xd[1] + gi * cg) * isz, cg * isz, &mut input)?;
                    for some in positions.chunks(step) {
                        patches.fill(&mut patch, &input, (cg, isz, ksz), some, false);
                        let mut sum = vec![T::default(); (o.1 - o.0) * some.len()];
                        add_products(&kernels, line, 0, &patch, some.len(), &mut sum, some.len(), 0);
                        for (e, y) in sum.into_iter().enumerate() {
                            let channel = gi * per_group + o.0 + e / some.len();
                            let y = match b {
                                Some(b) => y + T::of(self.pk(*b, channel))?,
                                None => y,
                            };
                            self.val[out].set((n * m + channel) * osz + some[e % some.len()], y.into());
                        }
                    }
                }
                Some(())
            }
            _ => None,
        }
    }
}

/// Where the time of one device went in one turn, in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spent {
    /// reading stored numbers from the file, whether or not the device waited for it
    pub loading: f64,
    /// of that, and of giving them back: what the device waited for
    pub exchanging: f64,
    pub computing: f64,
    /// waiting for other devices' values
    pub waiting: f64,
    pub loaded_bytes: u64,
}

/// What [`run`] gives.
#[derive(Clone, Debug, PartialEq)]
pub struct TurnsRun {
    /// per set of inputs, the model's outputs
    pub outputs: Vec<Vec<Tensor>>,
    /// bytes sent, `[from * devices + to]`, over all sets
    pub bytes: Vec<u64>,
    /// `[turn][device]`
    pub spent: Vec<Vec<Spent>>,
}

/// One message: numbers of one value for one set of inputs, in the order of the sender's stretches.
struct Message<'g> {
    /// `None`: the message was lost.
    numbers: Option<Held<'g>>,
}

impl<'g> Held<'g> {
    /// The numbers from `first` on become `x`, numbers of the format.
    fn put<T: Real>(&mut self, first: usize, x: &[T]) {
        match self {
            Held::Wide(all) => all.to_mut()[first..first + x.len()].iter_mut().zip(x).for_each(|(a, &b)| *a = b.into()),
            Held::Narrow(all) => all.to_mut()[first..first + x.len()].iter_mut().zip(x).for_each(|(a, &b)| *a = b.into() as f32),
            Held::Columns { .. } => unreachable!("stored numbers are not written"),
        }
    }

    fn all(&self) -> Vec<f64> {
        (0..self.len()).map(|e| self.get(e)).collect()
    }

    /// The elements `of`, one after another.
    pub(super) fn taken(&self, of: &[Stretch]) -> Held<'g> {
        match self {
            Held::Wide(x) => Held::Wide(Cow::Owned(of.iter().flat_map(|s| &x[s.0..s.1]).copied().collect())),
            Held::Narrow(x) => Held::Narrow(Cow::Owned(of.iter().flat_map(|s| &x[s.0..s.1]).copied().collect())),
            Held::Columns { .. } => unreachable!("stored numbers are not sent"),
        }
    }

    /// A copy with the elements `of` and 0 for the others.
    pub(super) fn only(&self, of: &[Stretch]) -> Held<'g> {
        let mut out = match self {
            Held::Narrow(x) => Held::Narrow(Cow::Owned(vec![0.0; x.len()])),
            _ => Held::Wide(Cow::Owned(vec![0.0; self.len()])),
        };
        out.give(of, &self.taken(of));
        out
    }

    /// The elements `of` become the numbers `x`, which [`Held::taken`] gave.
    pub(super) fn give(&mut self, of: &[Stretch], x: &Held<'_>) {
        let mut at = 0;
        for &(a, b) in of {
            match x {
                Held::Wide(x) => self.put(a, &x[at..at + b - a]),
                Held::Narrow(x) => self.put(a, &x[at..at + b - a]),
                Held::Columns { .. } => unreachable!("stored numbers are not sent"),
            }
            at += b - a;
        }
    }
}

/// The stored numbers of `turn` that device `d` does not have yet, read from the file.
#[cold]
fn load<'g>(g: &'g OpGraph, trace: Option<&Trace>, d: usize, values: &[usize]) -> SplitResult<(Vec<(usize, Held<'g>)>, u64, f64)> {
    let started = Instant::now();
    let (mut out, mut bytes) = (Vec::new(), 0);
    for &v in values {
        let (Kind::Const { data, .. }, value) = (&g.values[v].kind, &g.values[v]) else { continue };
        let whole = [(0, value.len())];
        let wanted = near_together(trace.map_or(&whole[..], |t| &t.read[v][d]), 16384);
        let narrow = data.stored_type() == Some(Format::F32);
        if let Some(c) = trace.and_then(|t| t.columns(g, v, d)) {
            // the whole matrix is read, some rows at a time, and its columns are kept
            let rows = ((1 << 20) / (c.period * 8)).max(1) * c.period;
            let kept = value.len() / c.period * c.width;
            let (mut short, mut long) = (Vec::with_capacity(if narrow { kept } else { 0 }), Vec::with_capacity(if narrow { 0 } else { kept }));
            for a in (0..value.len()).step_by(rows) {
                let n = rows.min(value.len() - a);
                if narrow {
                    let mut x = vec![0.0f32; n];
                    bytes += data.read_narrow(a, &mut x)?;
                    x.chunks(c.period).for_each(|row| short.extend_from_slice(&row[c.first..c.first + c.width]));
                } else {
                    let mut x = vec![0.0f64; n];
                    bytes += data.read_wide(a, &mut x)?;
                    x.chunks(c.period).for_each(|row| long.extend_from_slice(&row[c.first..c.first + c.width]));
                }
            }
            let numbers = Box::new(if narrow { Held::Narrow(Cow::Owned(short)) } else { Held::Wide(Cow::Owned(long)) });
            out.push((v, Held::Columns { numbers, period: c.period, first: c.first, width: c.width }));
            continue;
        }
        // (pages of the memory that nothing is written to are not taken)
        out.push((v, if narrow {
            let mut x = vec![0.0f32; value.len()];
            for (a, b) in wanted {
                bytes += data.read_narrow(a, &mut x[a..b])?;
            }
            Held::Narrow(Cow::Owned(x))
        } else {
            let mut x = vec![0.0f64; value.len()];
            for (a, b) in wanted {
                bytes += data.read_wide(a, &mut x[a..b])?;
            }
            Held::Wide(Cow::Owned(x))
        }));
    }
    Ok((out, bytes, started.elapsed().as_secs_f64()))
}

/// The stretches with gaps of up to `gap` elements closed: a file is read faster along than in many short pieces.
#[cold]
pub fn near_together(stretches: &[Stretch], gap: usize) -> Vec<Stretch> {
    let mut out: Vec<Stretch> = Vec::new();
    for &(a, b) in stretches {
        match out.last_mut() {
            Some(last) if a <= last.1 + gap => last.1 = b,
            _ => out.push((a, b)),
        }
    }
    out
}

/// What device `d` loads for `turn`: the stored tensors it reads there, without those read in pieces.
#[cold]
pub fn wanted(g: &OpGraph, trace: Option<&Trace>, d: usize, turn: &Turn) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for k in turn.nodes.0..turn.nodes.1 {
        if !turn.streamed.contains(&k) && trace.is_none_or(|t| !t.own[g.nodes[k].out][d].is_empty()) {
            out.extend(loaded_by(g, k).into_iter().filter(|&v| trace.is_none_or(|t| !t.read[v][d].is_empty())));
        }
    }
    out
}

/// What device `d` has of input `v`, whose numbers are `x`: its own elements only.
fn mine<'g>(g: &OpGraph, trace: Option<&Trace>, d: usize, v: usize, x: &Held<'g>) -> Held<'g> {
    let Some(t) = trace else { return x.clone() };
    let mut y = Held::zeros(g.format, &g.values[v]);
    y.give(&t.own[v][d], &x.taken(&t.own[v][d]));
    y
}

fn own_of(g: &OpGraph, trace: Option<&Trace>, v: usize, d: usize) -> Vec<Stretch> {
    trace.map_or_else(|| vec![(0, g.values[v].len())], |t| t.own[v][d].clone())
}

/// What a caller of [`go`] puts in the runner's way.
#[derive(Default)]
pub struct Hooks<'h> {
    /// Per device: what computes its parts in place of Dyne's own arithmetic ([`crate::engine`]). Empty: nothing does.
    pub engines: &'h mut [Option<Box<dyn Engine>>],
    /// The devices that other computers compute ([`crate::computers`]); `None`: all are threads here.
    pub away: Option<Away<'h>>,
    /// For tests: an element that a device neither computed nor was sent is NaN there and not 0, so that reading it shows.
    pub mark_missing: bool,
    /// What a device goes on with in place of a message it takes from the network: as many numbers as the message has. `None`:
    /// the message itself. (The run still waits for the message; whoever lets messages be late decides here what was there.)
    pub received: Option<&'h (dyn Fn(Received) -> Vec<f64> + Sync)>,
    /// Simulated losses: says of every message whether it arrives. Only where all devices are threads here: between computers
    /// the messages go over TCP, and [`go`] refuses the two together.
    pub deliver: Option<Deliver<'h>>,
}

/// A message that has come to a device.
#[derive(Clone, Debug, PartialEq)]
pub struct Received {
    /// The value it is of. In one inference a device sends another at most one message of a value.
    pub value: usize,
    pub from: usize,
    pub to: usize,
    /// Its numbers in the order of the sender's stretches ([`Trace::sent`]).
    pub numbers: Vec<f64>,
}

/// Where a device's messages to another one go.
enum To<'g, 'a> {
    Thread(Sender<Message<'g>>),
    Computer(&'a (dyn Fn(usize, usize, &[f64]) -> SplitResult<()> + Sync)),
}

/// Where they come from: a computer's in pieces.
enum From<'g, 'a> {
    Thread(Receiver<Message<'g>>),
    Computer(&'a mut Receiver<Vec<f64>>),
    /// A device that nothing comes from.
    Nowhere,
}

struct Worker<'g, 'a> {
    g: &'g OpGraph,
    d: usize,
    trace: Option<&'a Trace>,
    turns: &'a Turns,
    /// the turns to compute, `.0 .. .1`
    range: (usize, usize),
    st: State<'g>,
    /// per set of inputs: the values that are there between two turns
    sets: Vec<BTreeMap<usize, Held<'g>>>,
    to: Vec<To<'g, 'a>>,
    from: Vec<From<'g, 'a>>,
    /// per node: the values given back after it
    done: Vec<Vec<usize>>,
    spent: Vec<Spent>,
    engine: Option<&'a mut Box<dyn Engine>>,
    received: Option<&'a (dyn Fn(Received) -> Vec<f64> + Sync)>,
    deliver: Option<Deliver<'a>>,
    /// per device: the messages sent to it so far
    sent: Vec<u64>,
}

const GONE: &str = "another device stopped";

impl<'g> Worker<'g, '_> {
    /// Sends and receives value `v`, which is there now.
    #[cold]
    fn exchange(&mut self, v: usize, spent: &mut Spent) -> SplitResult<()> {
        let Some(trace) = self.trace else { return Ok(()) };
        for (_, to, stretches) in trace.sent[v].iter().filter(|x| x.0 == self.d) {
            let numbers = self.st.val[v].taken(stretches);
            let arrives = self.deliver.map_or(Ok(true), |f| f(self.d, *to, self.sent[*to]))?;
            self.sent[*to] += 1;
            match &self.to[*to] {
                To::Thread(t) => t.send(Message { numbers: arrives.then_some(numbers) }).map_err(|_| bad("a run in turns", GONE))?,
                To::Computer(send) => send(self.d, *to, &numbers.all())?,
            }
        }
        for (from, _, stretches) in trace.sent[v].iter().filter(|x| x.1 == self.d) {
            let started = Instant::now();
            let message = match &mut self.from[*from] {
                From::Thread(f) => f.recv().ok(),
                From::Computer(f) => gather(f, size(stretches)).map(|x| Message { numbers: Some(Held::Wide(Cow::Owned(x))) }),
                From::Nowhere => None,
            };
            let message = message.ok_or_else(|| bad("a run in turns", GONE))?;
            spent.waiting += started.elapsed().as_secs_f64();
            if self.st.val[v].len() == 0 {
                self.st.val[v] = Held::filled(self.st.f, &self.g.values[v], self.st.unsent);
            }
            let mut numbers = message.numbers.ok_or_else(|| bad("a run in turns", format!("device {} did not get the numbers of value {v} that device {from} sent", self.d)))?;
            if let Some(received) = self.received {
                let count = numbers.len();
                let others = received(Received { value: v, from: *from, to: self.d, numbers: (0..count).map(|e| numbers.get(e)).collect() });
                if others.len() != count {
                    return Err(bad("a run in turns", format!("{} numbers in place of a message of {count}", others.len())));
                }
                numbers = Held::Wide(Cow::Owned(others));
            }
            self.st.val[v].give(stretches, &numbers);
        }
        Ok(())
    }

    /// The nodes of a turn for the set of inputs whose values are in place.
    #[cold]
    fn nodes(&mut self, turn: &Turn, spent: &mut Spent) -> SplitResult<()> {
        let g = self.g;
        for k in turn.nodes.0..turn.nodes.1 {
            let out = g.nodes[k].out;
            let started = Instant::now();
            self.st.row = None;
            match self.trace {
                None => self.st.compute(k, true)?,
                Some(t) if !t.own[out][self.d].is_empty() => self.st.compute_own(k, &t.own[out][self.d])?,
                Some(_) => {}
            }
            let before = spent.waiting;
            self.exchange(out, spent)?;
            for &v in &self.done[k] {
                self.st.val[v] = Held::NONE;
            }
            spent.computing += started.elapsed().as_secs_f64() - (spent.waiting - before);
        }
        Ok(())
    }

    /// The stretches of a turn: the device's nodes up to where it receives something, with what it computes of them and what
    /// of that is needed elsewhere or later.
    #[cold]
    fn stretches(&self, turn: &Turn) -> Vec<engine::Stretch> {
        let (g, d) = (self.g, self.d);
        let sent = |k: usize| self.trace.map_or(&[][..], |t| &t.sent[g.nodes[k].out]);
        let own = |k: usize| self.trace.map_or_else(|| vec![(0, g.values[g.nodes[k].out].len())], |t| t.own[g.nodes[k].out][d].clone());
        let make = |nodes: (usize, usize)| {
            let over: BTreeSet<usize> = self.done[nodes.0..nodes.1].iter().flatten().copied().collect();
            let mut gives: Vec<engine::Share> = (nodes.0..nodes.1)
                .map(|k| {
                    let value = g.nodes[k].out;
                    // all of a value that is read after the stretch; of another what the other devices read
                    let elements = if over.contains(&value) { together(sent(k).iter().filter(|x| x.0 == d).map(|x| x.2.clone()).collect()) } else { own(k) };
                    engine::Share { value, elements }
                })
                .filter(|s| !s.is_empty())
                .collect();
            gives.sort_by_key(|s| s.value);
            engine::Stretch { nodes, computes: (nodes.0..nodes.1).map(own).collect(), gives }
        };
        engine::cut(turn.nodes, |k| sent(k).iter().any(|x| x.1 == d)).into_iter().map(make).collect()
    }

    /// [`Worker::nodes`] by the device's engine, which has loaded the stretches.
    #[cold]
    fn nodes_by_engine(&mut self, stretches: &[(engine::Stretch, engine::Loaded)], spent: &mut Spent) -> SplitResult<()> {
        let g = self.g;
        let wrong = |what: &str| bad("an engine", format!("it gave {what} than it was asked for"));
        for (s, loaded) in stretches {
            let started = Instant::now();
            let engine = self.engine.as_mut().expect("the device has an engine");
            let given = engine
                .reads(*loaded)
                .iter()
                .map(|share| {
                    let x = &self.st.val[share.value];
                    if share.elements.last().is_some_and(|r| r.1 > x.len()) {
                        return Err(bad("an engine", format!("it reads {}, which the device does not have", g.values[share.value].name)));
                    }
                    let dtype = if g.values[share.value].int { crate::onnx_run::Dtype::I64 } else if g.format == Format::F32 { crate::onnx_run::Dtype::F32 } else { crate::onnx_run::Dtype::F64 };
                    Tensor::new(dtype, vec![share.len()], share.elements.iter().flat_map(|r| r.0..r.1).map(|e| x.get(e)).collect())
                })
                .collect::<SplitResult<Vec<_>>>()?;
            let got = engine.compute(*loaded, &given)?;
            if got.len() != s.gives.len() {
                return Err(wrong("another number of values"));
            }
            for (share, t) in s.gives.iter().zip(got) {
                if t.data.len() != share.len() {
                    return Err(wrong("another number of elements"));
                }
                let mut x = Held::filled(g.format, &g.values[share.value], self.st.unsent);
                x.give(&share.elements, &Held::Wide(Cow::Owned(t.data)));
                self.st.val[share.value] = x;
            }
            spent.computing += started.elapsed().as_secs_f64();
            // what other devices wait for goes out in the order of the nodes, as without an engine
            for k in s.nodes.0..s.nodes.1 {
                self.exchange(g.nodes[k].out, spent)?;
            }
            for &v in self.done[s.nodes.0..s.nodes.1].iter().flatten() {
                self.st.val[v] = Held::NONE;
            }
        }
        Ok(())
    }

    /// The turns of a device with an engine: it reads the stored numbers itself, for one turn after another.
    #[cold]
    fn run_by_engine(&mut self) -> SplitResult<()> {
        let g = self.g;
        for t in self.range.0..self.range.1 {
            let turn = &self.turns.turns[t];
            if turn.streamed.iter().any(|&k| self.trace.is_none_or(|x| !x.own[g.nodes[k].out][self.d].is_empty())) {
                return Err(SplitError::mode_unsupported("an engine", "a part has an operator whose weights are read in pieces because they are too large for the device, and an engine loads them whole"));
            }
            let mut spent = Spent::default();
            let started = Instant::now();
            let mut stretches = Vec::new();
            for s in self.stretches(turn) {
                let loaded = self.engine.as_mut().expect("the device has an engine").load(g, &s)?;
                stretches.push((s, loaded));
            }
            (spent.loading, spent.exchanging) = (started.elapsed().as_secs_f64(), started.elapsed().as_secs_f64());
            for s in 0..self.sets.len() {
                for (v, x) in std::mem::take(&mut self.sets[s]) {
                    self.st.val[v] = x;
                }
                if t == 0 {
                    for &v in &g.inputs {
                        self.exchange(v, &mut spent)?;
                    }
                }
                self.nodes_by_engine(&stretches, &mut spent)?;
                self.keep(s);
            }
            let started = Instant::now();
            for (_, loaded) in stretches {
                self.engine.as_mut().expect("the device has an engine").unload(loaded)?;
            }
            spent.exchanging += started.elapsed().as_secs_f64();
            self.spent.push(spent);
        }
        Ok(())
    }

    /// Puts the values that are there aside for the next turn of set `s`.
    #[cold]
    fn keep(&mut self, s: usize) {
        for (v, value) in self.g.values.iter().enumerate() {
            if !matches!(value.kind, Kind::Const { .. }) && self.st.val[v].len() > 0 {
                self.sets[s].insert(v, std::mem::replace(&mut self.st.val[v], Held::NONE));
            }
        }
    }

    #[cold]
    fn run(&mut self) -> SplitResult<()> {
        if self.engine.is_some() {
            return self.run_by_engine();
        }
        let g = self.g;
        let (trace, d, turns) = (self.trace, self.d, self.turns);
        // (nothing of a stored tensor is kept but what a turn loads, or the pieces of one that is read from the file)
        for (v, value) in g.values.iter().enumerate() {
            if let (Some(_), Kind::Const { data, .. }) = (&self.st.stored[v], &value.kind) {
                self.st.stored[v] = Some(RefCell::new(data.reader(turns.kept)));
            }
        }
        // of the tensors that are in memory and not in a file, a device has a copy of the numbers it reads and no others
        if let Some(t) = trace {
            let whole: BTreeSet<usize> = (0..g.nodes.len()).filter(|&k| !t.own[g.nodes[k].out][d].is_empty()).flat_map(|k| looked_up(g, k)).collect();
            for (v, value) in g.values.iter().enumerate() {
                if matches!(value.kind, Kind::Const { .. }) && self.st.stored[v].is_none() {
                    let all = [(0, value.len())];
                    self.st.val[v] = self.st.val[v].only(if whole.contains(&v) { &all } else { &t.read[v][d] });
                }
            }
        }
        let mut here: BTreeSet<usize> = BTreeSet::new();
        let mut coming: Option<(Vec<(usize, Held<'g>)>, u64, f64)> = None;
        for t in self.range.0..self.range.1 {
            let turn = &turns.turns[t];
            let mut spent = Spent::default();
            let started = Instant::now();
            let needed = wanted(g, trace, d, turn);
            for &v in here.difference(&needed) {
                let Kind::Const { data, .. } = &g.values[v].kind else { continue };
                self.st.val[v] = Held::NONE;
                self.st.stored[v] = Some(RefCell::new(data.reader(turns.kept)));
            }
            let (numbers, bytes, seconds) = match coming.take() {
                Some(c) => c,
                None => load(g, trace, d, &needed.difference(&here).copied().collect::<Vec<_>>())?,
            };
            (spent.loading, spent.loaded_bytes) = (seconds, bytes);
            for (v, x) in numbers {
                self.st.val[v] = x;
                self.st.stored[v] = None;
            }
            here = needed;
            let next: Option<Vec<usize>> = turns.turns.get(t + 1).filter(|_| turns.ahead && t + 1 < self.range.1).map(|next| wanted(g, trace, d, next).difference(&here).copied().collect());
            spent.exchanging = started.elapsed().as_secs_f64();
            let arrived = std::thread::scope(|scope| -> SplitResult<Option<_>> {
                let loader = next.map(|values| scope.spawn(move || load(g, trace, d, &values)));
                for s in 0..self.sets.len() {
                    for (v, x) in std::mem::take(&mut self.sets[s]) {
                        self.st.val[v] = x;
                    }
                    if t == 0 {
                        for &v in &g.inputs {
                            self.exchange(v, &mut spent)?;
                        }
                    }
                    self.nodes(turn, &mut spent)?;
                    self.keep(s);
                }
                let started = Instant::now();
                let arrived = loader.map(|l| l.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).transpose()?;
                spent.exchanging += started.elapsed().as_secs_f64();
                Ok(arrived)
            })?;
            coming = arrived;
            self.spent.push(spent);
        }
        Ok(())
    }
}

/// The computed values that are there between two turns: by device and by set of inputs. What a run that was stopped there
/// needs to go on, besides the model.
pub struct Live<'g> {
    devices: Vec<Vec<BTreeMap<usize, Held<'g>>>>,
}

/// The values before the first turn: every device has its own elements of the inputs.
#[cold]
pub fn begin<'g>(g: &'g OpGraph, trace: Option<&Trace>, sets: &[Vec<Tensor>]) -> SplitResult<Live<'g>> {
    if !g.fallback.is_empty() {
        return Err(SplitError::mode_unsupported("parts in turns", "the model has operators that another runtime runs, and those are not computed in turns"));
    }
    if sets.is_empty() {
        return Err(bad("inputs", "there are none"));
    }
    let mut given: Vec<BTreeMap<usize, Held<'g>>> = Vec::new();
    for inputs in sets {
        let mut st = prepare(g, inputs, None, None, false)?;
        given.push(g.inputs.iter().map(|&v| (v, std::mem::replace(&mut st.val[v], Held::NONE))).collect());
    }
    Ok(Live { devices: (0..trace.map_or(1, |t| t.devices)).map(|d| given.iter().map(|of| of.iter().map(|(&v, x)| (v, mine(g, trace, d, v, x))).collect()).collect()).collect() })
}

/// Computes the turns `range.0 .. range.1` from the values `live`, and gives the values after them and the times
/// `[turn][device]`.
#[cold]
pub fn go<'g>(g: &'g OpGraph, trace: Option<&Trace>, turns: &Turns, range: (usize, usize), sets: &[Vec<Tensor>], live: Live<'g>, hooks: &mut Hooks<'_>) -> SplitResult<(Live<'g>, Vec<Vec<Spent>>)> {
    // (planted here, so that it is in every way to run a model; the amounts are counted from the caller's trace)
    #[cfg(test)]
    let fewer = trace.map(|t| Trace { sent: crate::planted::withheld(t.sent.clone()), ..t.clone() });
    #[cfg(test)]
    let trace = fewer.as_ref();
    let nd = trace.map_or(1, |t| t.devices);
    let follow = turns.turns.iter().try_fold(0, |at, t| (t.nodes.0 == at && t.nodes.1 >= at).then_some(t.nodes.1));
    if follow != Some(g.nodes.len()) || range.0 > range.1 || range.1 > turns.turns.len() || live.devices.len() != nd || (0..nd).any(|d| hooks.is_here(d) && live.devices[d].len() != sets.len()) {
        return Err(bad("turns", format!("{:?} are not the model's {} nodes in order, or the values are of another run", turns.turns.iter().map(|t| t.nodes).collect::<Vec<_>>(), g.nodes.len())));
    }
    if hooks.away.is_some() && hooks.deliver.is_some() {
        return Err(bad("a run in turns", "simulated losses are for devices that are all on this computer"));
    }
    if !hooks.engines.is_empty() && hooks.engines.len() != nd {
        return Err(bad("engines", format!("{} for {nd} devices", hooks.engines.len())));
    }
    let is_here: Vec<bool> = (0..nd).map(|d| hooks.is_here(d)).collect();
    let is_here = &is_here;
    let mark = hooks.mark_missing;
    let received = hooks.received;
    let deliver = hooks.deliver;
    let engines = hooks.engines.iter_mut().map(Option::as_mut).chain(std::iter::repeat_with(|| None)).take(nd);
    // a channel for every ordered pair of devices, or a connection to a device elsewhere
    let (send, mut receive) = match &mut hooks.away {
        Some(a) => (Some(a.send), a.receive.iter_mut().map(|(k, r)| (*k, r)).collect::<BTreeMap<_, _>>()),
        None => (None, BTreeMap::new()),
    };
    let (mut to, mut from): (Vec<Vec<To<'g, '_>>>, Vec<Vec<From<'g, '_>>>) = ((0..nd).map(|_| Vec::new()).collect(), (0..nd).map(|_| Vec::new()).collect());
    for (a, out) in to.iter_mut().enumerate() {
        for (b, arrive) in from.iter_mut().enumerate() {
            if let (Some(send), true) = (send, is_here[a] != is_here[b]) {
                out.push(To::Computer(send));
                arrive.push(receive.remove(&(a, b)).map_or(From::Nowhere, From::Computer));
                continue;
            }
            let (tx, rx) = std::sync::mpsc::channel();
            out.push(To::Thread(tx));
            arrive.push(From::Thread(rx));
        }
    }
    let done = &last_readers(g);
    let work = move |d: usize, mine, to: Vec<To<'g, '_>>, from: Vec<From<'g, '_>>, engine| -> SplitResult<(Vec<BTreeMap<usize, Held<'g>>>, Vec<Spent>)> {
        if !is_here[d] {
            return Ok((mine, vec![Spent::default(); range.1 - range.0]));
        }
        let mut st = prepare(g, &sets[0], None, None, false)?;
        st.piece = turns.piece;
        st.unsent = if mark { f64::NAN } else { 0.0 };
        g.inputs.iter().for_each(|&v| st.val[v] = Held::NONE);
        let mut w = Worker { g, d, trace, turns, range, st, sets: mine, to, from, done: done.clone(), spent: Vec::new(), engine, received, deliver, sent: vec![0; nd] };
        w.run()?;
        Ok((w.sets, w.spent))
    };
    let each = live.devices.into_iter().zip(to).zip(from).zip(engines).enumerate();
    let results: Vec<SplitResult<_>> = if nd == 1 {
        each.map(|(d, (((mine, to), from), engine))| work(d, mine, to, from, engine)).collect()
    } else {
        std::thread::scope(|scope| {
            let threads: Vec<_> = each.map(|(d, (((mine, to), from), engine))| scope.spawn(move || work(d, mine, to, from, engine))).collect();
            threads.into_iter().map(|t| t.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
        })
    };
    // (the error of the device that stopped first, not of those that then got no messages)
    let first = results.iter().filter_map(|r| r.as_ref().err()).min_by_key(|e| e.message.contains(GONE)).cloned();
    if let Some(e) = first {
        return Err(e);
    }
    let (mut devices, mut spent) = (Vec::new(), vec![Vec::new(); range.1 - range.0]);
    for (values, times) in results.into_iter().map(|r| r.expect("no error")) {
        devices.push(values);
        spent.iter_mut().zip(times).for_each(|(of, t): (&mut Vec<Spent>, Spent)| of.push(t));
    }
    Ok((Live { devices }, spent))
}

/// The model's outputs, per set of inputs, from the values after the last turn.
#[cold]
pub fn end(g: &OpGraph, trace: Option<&Trace>, sets: &[Vec<Tensor>], mut live: Live<'_>) -> SplitResult<Vec<Vec<Tensor>>> {
    let mut outputs = Vec::new();
    for (s, inputs) in sets.iter().enumerate() {
        let mut st = prepare(g, inputs, None, None, false)?;
        let roots: BTreeSet<usize> = g.outputs.iter().flat_map(|&v| st.roots(v)).filter(|&r| matches!(g.values[r].kind, Kind::Node(_))).collect();
        for r in roots {
            match trace {
                None => st.val[r] = live.devices[0][s].remove(&r).ok_or_else(|| bad("turns", "an output was not computed"))?,
                Some(t) => {
                    st.val[r] = Held::zeros(g.format, &g.values[r]);
                    for (d, values) in live.devices.iter().enumerate() {
                        if let Some(x) = values[s].get(&r) {
                            st.val[r].give(&t.own[r][d], &x.taken(&t.own[r][d]));
                        }
                    }
                }
            }
        }
        outputs.push(st.outputs());
    }
    Ok(outputs)
}

impl Hooks<'_> {
    fn is_here(&self, d: usize) -> bool {
        self.away.as_ref().is_none_or(|a| a.here.contains(&d))
    }
}

/// The given and computed values that the model's outputs are made of.
#[cold]
pub fn output_values(g: &OpGraph) -> Vec<usize> {
    let mut out = BTreeSet::new();
    g.outputs.iter().for_each(|&v| roots_of(g, v, &mut |r| {
        if matches!(g.values[r].kind, Kind::Node(_)) {
            out.insert(r);
        }
    }));
    out.into_iter().collect()
}

/// Inputs of the model's shapes whose numbers are all 0: for a computer that is sent its elements.
#[cold]
pub fn blank(g: &OpGraph) -> SplitResult<Vec<Tensor>> {
    let of = |v: &usize| {
        let value = &g.values[*v];
        let dtype = if value.int { crate::onnx_run::Dtype::I64 } else if g.format == Format::F32 { crate::onnx_run::Dtype::F32 } else { crate::onnx_run::Dtype::F64 };
        Tensor::new(dtype, value.dims.clone(), vec![0.0; value.len()])
    };
    g.inputs.iter().map(of).collect()
}

impl<'g> Live<'g> {
    /// The inputs' elements that a device does not have are NaN ([`Hooks::mark_missing`]).
    #[cold]
    fn mark_inputs(&mut self, g: &'g OpGraph, t: &Trace) {
        for (d, sets) in self.devices.iter_mut().enumerate() {
            for (&v, x) in sets.iter_mut().flatten() {
                let mut y = Held::filled(g.format, &g.values[v], f64::NAN);
                y.give(&t.own[v][d], &x.taken(&t.own[v][d]));
                *x = y;
            }
        }
    }

    /// Nothing for any device.
    #[cold]
    pub fn none(trace: Option<&Trace>) -> Live<'g> {
        Live { devices: (0..trace.map_or(1, |t| t.devices)).map(|_| Vec::new()).collect() }
    }

    /// Device `d`'s own elements of the values `of`, set after set: what [`Live::put`] takes.
    #[cold]
    pub fn of_device(&self, g: &OpGraph, trace: Option<&Trace>, d: usize, of: &[usize]) -> Vec<f64> {
        let mut out = Vec::new();
        for set in &self.devices[d] {
            for &v in of {
                let own = own_of(g, trace, v, d);
                if let Some(x) = set.get(&v).filter(|_| !own.is_empty()) {
                    out.extend(own.iter().flat_map(|s| s.0..s.1).map(|e| x.get(e)));
                }
            }
        }
        out
    }

    /// Device `d` has its own elements of the values `of` for `sets` sets of inputs, and nothing else.
    #[cold]
    pub fn put(&mut self, g: &'g OpGraph, trace: Option<&Trace>, d: usize, of: &[usize], sets: usize, x: &[f64]) -> SplitResult<()> {
        let each: usize = of.iter().map(|&v| size(&own_of(g, trace, v, d))).sum();
        if x.len() != each * sets {
            return Err(bad("values", format!("{} came and {} were expected", x.len(), each * sets)));
        }
        let mut at = 0;
        self.devices[d] = (0..sets)
            .map(|_| {
                let mut set = BTreeMap::new();
                for &v in of {
                    let own = own_of(g, trace, v, d);
                    let n = size(&own);
                    let mut y = Held::zeros(g.format, &g.values[v]);
                    y.give(&own, &Held::Wide(Cow::Borrowed(&x[at..at + n])));
                    at += n;
                    set.insert(v, y);
                }
                set
            })
            .collect();
        Ok(())
    }

    /// Writes the values as 64-bit words, which [`Live::read`] reads.
    pub fn write(&self, to: &mut crate::saves::Part) -> SplitResult<()> {
        let words = |to: &mut crate::saves::Part, x: &[u64]| to.write(&x.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        words(to, &[self.devices.len() as u64, self.devices.first().map_or(0, Vec::len) as u64])?;
        for values in self.devices.iter().flatten() {
            words(to, &[values.len() as u64])?;
            for (&v, x) in values {
                words(to, &[v as u64, x.len() as u64, u64::from(matches!(x, Held::Narrow(_)))])?;
                match x {
                    Held::Wide(x) => to.numbers(x.iter().copied())?,
                    // (two numbers of 32 bits in a word)
                    Held::Narrow(x) => {
                        for piece in x.chunks(1 << 14) {
                            let mut bytes: Vec<u8> = piece.iter().flat_map(|n| n.to_le_bytes()).collect();
                            bytes.resize(bytes.len().next_multiple_of(8), 0);
                            to.write(&bytes)?;
                        }
                    }
                    Held::Columns { .. } => unreachable!("stored numbers are not among the values"),
                }
            }
        }
        Ok(())
    }

    /// The values that [`Live::write`] wrote for the model `g`.
    pub fn read(g: &'g OpGraph, bytes: &[u8]) -> SplitResult<Live<'g>> {
        let wrong = || bad("saved values", "they are not values of this model");
        let mut at = 0usize;
        let mut take = |n: usize| -> SplitResult<&[u8]> {
            let end = at.checked_add(n).filter(|&e| e <= bytes.len()).ok_or_else(wrong)?;
            at = end;
            Ok(&bytes[end - n..end])
        };
        let word = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("eight bytes")) as usize;
        let (nd, sets) = (word(take(8)?), word(take(8)?));
        let mut devices = Vec::new();
        for _ in 0..nd {
            let mut of_device = Vec::new();
            for _ in 0..sets {
                let mut values = BTreeMap::new();
                for _ in 0..word(take(8)?) {
                    let (v, len, narrow) = (word(take(8)?), word(take(8)?), word(take(8)?) == 1);
                    let value = g.values.get(v).filter(|x| x.len() == len && Held::narrow(g.format, x) == narrow).ok_or_else(wrong)?;
                    let x = if narrow {
                        let numbers = take((4 * value.len()).next_multiple_of(8))?;
                        Held::Narrow(Cow::Owned(numbers.chunks_exact(4).take(len).map(|b| f32::from_le_bytes(b.try_into().expect("four bytes"))).collect()))
                    } else {
                        Held::Wide(Cow::Owned(take(8 * len)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes"))).collect()))
                    };
                    values.insert(v, x);
                }
                of_device.push(values);
            }
            devices.push(of_device);
        }
        if at != bytes.len() {
            return Err(wrong());
        }
        Ok(Live { devices })
    }
}

/// Runs the model for every set of inputs in `sets`, in turns; the stored numbers of a turn are loaded once for all of
/// them. `trace`: the devices ([`trace()`]); `None`: one. The outputs have the bits of [`super::infer`].
///
/// A model with parts that another runtime runs is refused.
#[cold]
pub fn run(g: &OpGraph, trace: Option<&Trace>, turns: &Turns, sets: &[Vec<Tensor>]) -> SplitResult<TurnsRun> {
    run_with(g, trace, turns, sets, &mut Hooks::default())
}

/// [`run`] with what `hooks` says. With an engine the outputs have the bits of [`super::infer`] only if the engine's do.
#[cold]
pub fn run_with(g: &OpGraph, trace: Option<&Trace>, turns: &Turns, sets: &[Vec<Tensor>], hooks: &mut Hooks<'_>) -> SplitResult<TurnsRun> {
    let mut live = begin(g, trace, sets)?;
    if let (true, Some(t)) = (hooks.mark_missing, trace) {
        live.mark_inputs(g, t);
    }
    let (live, spent) = go(g, trace, turns, (0, turns.turns.len()), sets, live, hooks)?;
    Ok(TurnsRun { outputs: end(g, trace, sets, live)?, bytes: bytes_of(g, trace, sets.len()), spent })
}

/// One inference with every device by itself: a thread that has its own elements, those it was sent and the stored numbers
/// it reads from the model's file, and nothing of another device (issue #636). `device_of_point`: as for
/// [`super::infer_split`], whose devices share one memory and only count what they would send.
///
/// A number that a device reads and was not sent is 0 there, so a mistake in who sends what changes the result.
/// Small stored tensors, which are not left in the file, are in one memory that all devices read.
/// Gives the outputs and the bytes sent, `[from * devices + to]`.
#[cold]
pub fn run_apart<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor]) -> SplitResult<(Vec<Tensor>, usize, Vec<u64>)> {
    run_apart_delivering(g, device_of_point, inputs, None)
}

/// [`run_apart`] with every message in the hands of `deliver`. The bytes are those of one sending of each.
#[cold]
pub fn run_apart_delivering<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], deliver: Option<Deliver<'_>>) -> SplitResult<(Vec<Tensor>, usize, Vec<u64>)> {
    let trace = trace(g, device_of_point.into())?;
    // the devices are on one computer here: they have the stored numbers of one node at a time, as [`super::infer`] does
    let (mut turns, mut first, mut loaded) = (Vec::new(), 0, false);
    for k in 0..g.nodes.len() {
        let loads = !loaded_by(g, k).is_empty();
        if loads && loaded {
            turns.push(Turn { nodes: (first, k), streamed: Vec::new() });
            first = k;
        }
        loaded |= loads;
    }
    turns.push(Turn { nodes: (first, g.nodes.len()), streamed: Vec::new() });
    let turns = Turns { turns, ahead: false, piece: PIECE_BYTES, kept: PIECE_BYTES };
    let sets = [inputs.to_vec()];
    let live = begin(g, Some(&trace), &sets)?;
    let (live, _) = go(g, Some(&trace), &turns, (0, turns.turns.len()), &sets, live, &mut Hooks { deliver, ..Hooks::default() })?;
    Ok((end(g, Some(&trace), &sets, live)?.remove(0), trace.devices, bytes_of(g, Some(&trace), 1)))
}

/// The bytes the devices send each other for `sets` inferences.
#[cold]
pub fn bytes_of(g: &OpGraph, trace: Option<&Trace>, sets: usize) -> Vec<u64> {
    trace.map_or(vec![0], |t| t.bytes(g)).into_iter().map(|b| b * sets as u64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_as_blocks() {
        // two matrices of 3 x 4: the whole first one, and columns 1 and 2 of the last two rows of the second
        assert_eq!(blocks(&[(0, 12), (17, 19), (21, 23)], 3, 4), [(0, (0, 3), (0, 4)), (1, (1, 3), (1, 3))]);
        // a stretch that begins and ends inside a row
        assert_eq!(blocks(&[(2, 9)], 3, 4), [(0, (0, 1), (2, 4)), (0, (1, 2), (0, 4)), (0, (2, 3), (0, 1))]);
        // rows that do not follow each other, and two blocks side by side
        assert_eq!(blocks(&[(0, 1), (3, 5), (7, 8)], 3, 4), [(0, (0, 2), (0, 1)), (0, (0, 2), (3, 4))]);
        assert_eq!(blocks(&[(0, 4), (8, 12)], 3, 4), [(0, (0, 1), (0, 4)), (0, (2, 3), (0, 4))]);
    }

    #[test]
    fn columns_of_a_matrix() {
        assert_eq!(columns_of(&[(1, 3), (6, 8), (11, 13)], 15), Some(Columns { period: 5, first: 1, width: 2 }));
        // another last row, a row too few, one stretch, and columns that do not fit in the rows
        for (read, len) in [(vec![(1, 3), (6, 8), (11, 12)], 15), (vec![(1, 3), (6, 8)], 15), (vec![(0, 15)], 15), (vec![(4, 6), (9, 11)], 10)] {
            assert_eq!(columns_of(&read, len), None, "{read:?}");
        }
        assert_eq!(together(vec![vec![(5, 7), (0, 2)], vec![(2, 3), (6, 9)]]), [(0, 3), (5, 9)]);
    }

    #[test]
    fn gaps_are_closed() {
        assert_eq!(near_together(&[(0, 2), (4, 5), (9, 10)], 2), [(0, 5), (9, 10)]);
    }
}
