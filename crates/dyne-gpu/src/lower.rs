//! Some output elements of one node, written as ONNX operators.
//!
//! [`node`] is run twice for every node of a piece: with an [`Emit`] that only notes which elements are read, so that the
//! piece's inputs are known, and with one that writes. Every operand is first gathered into a dense tensor that holds
//! just what is read; the operator then computes the wanted elements, and they come out as a tensor of one dimension, in
//! increasing order. Sums keep the order of `dyne_split::oprun`, so Dyne's own arithmetic gives the same bits.

use std::collections::{BTreeMap, BTreeSet};

use dyne_split::error::{SplitError, SplitResult, UnsupportedOp};
use dyne_split::num::Format;
use dyne_split::opgraph::{Binary, Kind, Op, OpGraph, Unary, ValueId, Window};

use crate::onnx::{self, Attr, BOOL, INT32, INT64};

/// The elements of values that are not stored in the model, per value.
pub type Needs = BTreeMap<ValueId, Vec<u32>>;

/// The stored numbers that some nodes read.
#[derive(Default)]
pub struct Stored(BTreeMap<ValueId, Vec<f64>>);

impl Stored {
    /// Reads the stored numbers of node `k` that are not there yet, and gives back those it does not read: a model's
    /// weights need not be in memory together.
    pub fn only_for(&mut self, g: &OpGraph, k: usize) -> SplitResult<()> {
        let mut read = BTreeSet::new();
        for v in g.nodes[k].op.operands() {
            match &g.values[v].kind {
                Kind::View(map) => read.extend(map.roots()),
                _ => drop(read.insert(v)),
            }
        }
        self.0.retain(|v, _| read.contains(v));
        for v in read {
            let value = &g.values[v];
            if matches!(value.kind, Kind::Const { .. }) && !self.0.contains_key(&v) {
                let data = g.stored(v).ok_or_else(|| SplitError::bad_input(&value.name, "its stored numbers cannot be read"))?;
                self.0.insert(v, data);
            }
        }
        Ok(())
    }
}

/// The most elements one gathered tensor may have: an operator written term by term could otherwise ask for more memory
/// than the model itself.
const MOST_ELEMENTS: usize = 1 << 28;

pub struct Emit<'a> {
    pub g: &'a OpGraph,
    stored: Stored,
    /// Only notes what is read.
    noting: bool,
    /// Elements that no tensor holds are between those a window reads, and are written as 0.
    gaps: bool,
    needs: Needs,
    nodes: Vec<Vec<u8>>,
    tensors: Vec<Vec<u8>>,
    /// Per value: the tensors that hold some of its elements, with these in increasing order.
    have: BTreeMap<ValueId, Vec<(String, Vec<u32>)>>,
    joined: BTreeMap<Vec<String>, String>,
    next: usize,
}

impl<'a> Emit<'a> {
    pub fn noting(g: &'a OpGraph) -> Emit<'a> {
        Emit { noting: true, ..Emit::writing(g) }
    }

    pub fn writing(g: &'a OpGraph) -> Emit<'a> {
        Emit { g, stored: Stored::default(), noting: false, gaps: false, needs: Needs::new(), nodes: Vec::new(), tensors: Vec::new(), have: BTreeMap::new(), joined: BTreeMap::new(), next: 0 }
    }

    /// What was read, each element once, in increasing order.
    pub fn needs(mut self) -> Needs {
        for list in self.needs.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        self.needs
    }

    /// From here on tensor `name` holds `elements` of value `v`.
    pub fn hold(&mut self, v: ValueId, name: String, elements: Vec<u32>) {
        self.have.entry(v).or_default().push((name, elements));
    }

    /// The whole file. An output is `(its name, value, elements)`.
    pub fn finish(mut self, inputs: &[(String, ValueId, usize)], outputs: &[(String, ValueId, &[u32])]) -> SplitResult<Vec<u8>> {
        for (name, v, elements) in outputs {
            let from = self.gather_roots(&elements.iter().map(|&e| (*v, e as usize)).collect::<Vec<_>>(), self.g.values[*v].int, &[elements.len()]);
            self.nodes.push(onnx::node("Identity", &[&from], name, &[]));
        }
        let elem_type = |v: ValueId| if self.g.values[v].int { INT64 } else { onnx::type_of(self.g.format) };
        let ins: Vec<[usize; 1]> = inputs.iter().map(|i| [i.2]).collect();
        let outs: Vec<[usize; 1]> = outputs.iter().map(|o| [o.2.len()]).collect();
        let ins: Vec<onnx::Port<'_>> = inputs.iter().zip(&ins).map(|(i, dims)| onnx::Port { name: &i.0, elem_type: elem_type(i.1), dims }).collect();
        let outs: Vec<onnx::Port<'_>> = outputs.iter().zip(&outs).map(|(o, dims)| onnx::Port { name: &o.0, elem_type: elem_type(o.1), dims }).collect();
        let file = onnx::model(&self.nodes, &self.tensors, &ins, &outs);
        // the limit of the format's encoding
        if file.len() >= i32::MAX as usize {
            return Err(SplitError::mode_unsupported("gpu", format!("a part's ONNX file would take {} bytes, and one file holds less than 2 GiB: divide the model into more parts", file.len())));
        }
        Ok(file)
    }

    fn name(&mut self) -> String {
        self.next += 1;
        format!("t{}", self.next)
    }

    fn op(&mut self, op: &str, inputs: &[&str], attrs: &[Attr<'_>]) -> String {
        if self.noting {
            return String::new();
        }
        let out = self.name();
        self.nodes.push(onnx::node(op, inputs, &out, attrs));
        out
    }

    fn floats(&mut self, dims: &[usize], data: &[f64]) -> String {
        if self.noting {
            return String::new();
        }
        let raw: Vec<u8> = match self.g.format {
            Format::F32 => data.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
            Format::F64 => data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let name = self.name();
        self.tensors.push(onnx::tensor(&name, onnx::type_of(self.g.format), dims, &raw));
        name
    }

    fn ints(&mut self, dims: &[usize], data: impl IntoIterator<Item = i64>) -> String {
        if self.noting {
            return String::new();
        }
        let raw: Vec<u8> = data.into_iter().flat_map(i64::to_le_bytes).collect();
        let name = self.name();
        self.tensors.push(onnx::tensor(&name, INT64, dims, &raw));
        name
    }

    fn reshape(&mut self, x: &str, dims: &[usize]) -> String {
        let shape = self.ints(&[dims.len()], dims.iter().map(|&d| d as i64));
        self.op("Reshape", &[x, &shape], &[])
    }

    fn cast(&mut self, x: &str, to: u64) -> String {
        self.op("Cast", &[x], &[Attr::Int("to", to as i64)])
    }

    /// The elements `at` of value `v`, a view or not, as a tensor of shape `dims`.
    fn gather(&mut self, v: ValueId, at: impl IntoIterator<Item = usize>, dims: &[usize]) -> SplitResult<String> {
        let n: usize = dims.iter().product();
        if n > MOST_ELEMENTS {
            return Err(SplitError::mode_unsupported("gpu", format!("an operator that reads {} would gather {n} numbers at once: divide the model into more parts", self.g.values[v].name)));
        }
        if self.noting {
            if !matches!(self.g.values[v].kind, Kind::Const { .. }) {
                for e in at {
                    let (r, e) = self.g.root(v, e);
                    if !matches!(self.g.values[r].kind, Kind::Const { .. }) {
                        let list = self.needs.entry(r).or_default();
                        list.push(e as u32);
                        // many elements are read by several outputs: each once, before the list grows further
                        if list.len() == list.capacity() {
                            list.sort_unstable();
                            list.dedup();
                        }
                    }
                }
            }
            return Ok(String::new());
        }
        let roots: Vec<(ValueId, usize)> = at.into_iter().map(|e| self.g.root(v, e)).collect();
        debug_assert_eq!(roots.len(), n);
        Ok(self.gather_roots(&roots, self.g.values[v].int, dims))
    }

    fn gather_roots(&mut self, roots: &[(ValueId, usize)], int: bool, dims: &[usize]) -> String {
        let g = self.g;
        let is_stored = |r: ValueId| matches!(g.values[r].kind, Kind::Const { .. });
        let mut numbers: Vec<f64> = Vec::new();
        if roots.iter().all(|r| is_stored(r.0)) {
            numbers.extend(roots.iter().map(|&(r, e)| self.stored.0[&r][e]));
            return self.numbers(int, dims, &numbers);
        }
        // the tensors the elements are in, and where each element is when these are joined
        let mut used: Vec<(ValueId, usize)> = Vec::new();
        let mut places: Vec<(usize, usize)> = Vec::with_capacity(roots.len());
        let mut last = 0;
        for &(r, e) in roots {
            if is_stored(r) {
                places.push((usize::MAX, numbers.len()));
                numbers.push(self.stored.0[&r][e]);
                continue;
            }
            let holders = self.have.get(&r).map_or(&[][..], |h| &h[..]);
            let find = |k: usize| holders.get(k).and_then(|h| place(&h.1, e as u32));
            let Some((k, at)) = find(last).map(|at| (last, at)).or_else(|| (0..holders.len()).find_map(|k| find(k).map(|at| (k, at)))) else {
                assert!(self.gaps, "the first pass noted every element that is read");
                places.push((usize::MAX, numbers.len()));
                numbers.push(0.0);
                continue;
            };
            last = k;
            let source = used.iter().position(|u| *u == (r, k)).unwrap_or_else(|| {
                used.push((r, k));
                used.len() - 1
            });
            places.push((source, at));
        }
        let mut names = Vec::new();
        let mut starts = Vec::new();
        let mut len = 0;
        for &(r, k) in &used {
            let (name, held) = &self.have[&r][k];
            names.push(name.clone());
            starts.push(len);
            len += held.len();
        }
        let stored_start = len;
        let joined = if numbers.is_empty() {
            self.join(names)
        } else {
            names.push(self.numbers(int, &[numbers.len()], &numbers));
            len += numbers.len();
            self.join(names)
        };
        let places: Vec<usize> = places.into_iter().map(|(s, at)| if s == usize::MAX { stored_start + at } else { starts[s] + at }).collect();
        let flat = self.pick(&joined, len, &places);
        if dims.len() == 1 { flat } else { self.reshape(&flat, dims) }
    }

    fn numbers(&mut self, int: bool, dims: &[usize], data: &[f64]) -> String {
        if int { self.ints(dims, data.iter().map(|&x| x as i64)) } else { self.floats(dims, data) }
    }

    /// Tensors of one dimension, one after another.
    fn join(&mut self, names: Vec<String>) -> String {
        if let [one] = &names[..] {
            return one.clone();
        }
        if let Some(done) = self.joined.get(&names) {
            return done.clone();
        }
        let out = self.op("Concat", &names.iter().map(String::as_str).collect::<Vec<_>>(), &[Attr::Int("axis", 0)]);
        self.joined.insert(names, out.clone());
        out
    }

    /// The elements `places` of `x`, a tensor of one dimension with `len` elements.
    fn pick(&mut self, x: &str, len: usize, places: &[usize]) -> String {
        let first = places.first().copied().unwrap_or(0);
        if places.iter().enumerate().all(|(k, &p)| p == first + k) {
            if places.len() == len {
                return x.to_string();
            }
            let bound = |s: &mut Self, b: usize| s.ints(&[1], [b as i64]);
            let (from, to) = (bound(self, first), bound(self, first + places.len()));
            return self.op("Slice", &[x, &from, &to], &[]);
        }
        let at = self.ints(&[places.len()], places.iter().map(|&p| p as i64));
        self.op("Gather", &[x, &at], &[Attr::Int("axis", 0)])
    }

    /// Joins tensors whose elements are the wanted ones of these numbers, so that they come in increasing number.
    fn in_order(&mut self, chunks: Vec<(String, Vec<usize>)>) -> String {
        let total = chunks.iter().map(|c| c.1.len()).sum();
        let mut places = vec![0; total];
        let (mut names, mut at) = (Vec::new(), 0);
        for (name, which) in chunks {
            names.push(name);
            for w in which {
                places[w] = at;
                at += 1;
            }
        }
        let all = if self.noting { String::new() } else { self.join(names) };
        self.pick(&all, total, &places)
    }

    fn reduce(&mut self, op: &str, x: &str) -> String {
        let axis = self.ints(&[1], [1]);
        // (ReduceMean has its axis as an input only from operator set 18 on, like ReduceMin; ReduceSum from 13 on)
        self.op(op, &[x, &axis], &[Attr::Int("keepdims", 0)])
    }

    /// For wanted element `i` the sum of the products of one element of every factor, over its terms. `factors[k]` is
    /// the value, `terms(i)` lists for every term the element of each factor.
    fn sums(&mut self, factors: &[ValueId], lists: &[Vec<usize>]) -> SplitResult<String> {
        self.by_length(factors.len(), lists, &mut |s, which, len| {
            let shape = [which.len(), len];
            let mut product = String::new();
            for (k, &v) in factors.iter().enumerate() {
                let x = s.gather(v, which.iter().flat_map(|&w| lists[w].iter().skip(k).step_by(factors.len()).copied()), &shape)?;
                product = if k == 0 { x } else { s.op("Mul", &[&product, &x], &[]) };
            }
            Ok(s.reduce("ReduceSum", &product))
        })
    }

    /// Calls `f` once for all lists that are equally long (in groups of `width`), and puts the results in order.
    fn by_length(&mut self, width: usize, lists: &[Vec<usize>], f: &mut dyn FnMut(&mut Self, &[usize], usize) -> SplitResult<String>) -> SplitResult<String> {
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (w, list) in lists.iter().enumerate() {
            groups.entry(list.len() / width).or_default().push(w);
        }
        let mut chunks = Vec::new();
        for (len, which) in groups {
            let y = if len == 0 { self.floats(&[which.len()], &vec![0.0; which.len()]) } else { f(self, &which, len)? };
            chunks.push((y, which));
        }
        Ok(self.in_order(chunks))
    }
}

/// Where `e` is in an increasing list.
fn place(list: &[u32], e: u32) -> Option<usize> {
    let first = *list.first()?;
    // most lists are one stretch
    let guess = e.checked_sub(first)? as usize;
    if list.get(guess) == Some(&e) { Some(guess) } else { list.binary_search(&e).ok() }
}

fn refused(g: &OpGraph, k: usize, why: &str) -> SplitError {
    let n = &g.nodes[k];
    let mut e = SplitError::unsupported_op([UnsupportedOp { op: n.onnx_op.clone(), count: 1, first_node: n.name.clone(), first_node_index: k as u64 }]);
    e.message = format!("{}: {why}", e.message);
    e
}

/// The output elements `own` (increasing) of node `k`, as a tensor of one dimension.
pub fn node(s: &mut Emit<'_>, k: usize, own: &[u32]) -> SplitResult<String> {
    let g = s.g;
    if !s.noting {
        s.stored.only_for(g, k)?;
    }
    let n = own.len();
    let each = || own.iter().map(|&i| i as usize);
    let out = &g.values[g.nodes[k].out];
    match &g.nodes[k].op {
        Op::Unary { x, f } => {
            let x = s.gather(*x, each(), &[n])?;
            Ok(unary(s, &x, *f))
        }
        Op::Binary { a, b, f, ia, ib } => {
            use Binary::*;
            if out.int && matches!(f, Div | Pow) || out.small && matches!(f, Add | Sub | Mul) {
                return Err(refused(g, k, "this arithmetic of whole numbers is not written for a GPU"));
            }
            let (a, b) = (s.gather(*a, each().map(|i| ia.at(i)), &[n])?, s.gather(*b, each().map(|i| ib.at(i)), &[n])?);
            let name = match f {
                Add => "Add", Sub => "Sub", Mul => "Mul", Div => "Div", Pow => "Pow", Max => "Max", Min => "Min",
                Equal => "Equal", Greater => "Greater", GreaterOrEqual => "GreaterOrEqual", LessOrEqual => "LessOrEqual", And => "And",
            };
            match f {
                Add | Sub | Mul | Div | Pow | Max | Min => Ok(s.op(name, &[&a, &b], &[])),
                And => {
                    let (a, b) = (s.cast(&a, BOOL), s.cast(&b, BOOL));
                    let y = s.op(name, &[&a, &b], &[]);
                    Ok(s.cast(&y, INT64))
                }
                _ => {
                    let y = s.op(name, &[&a, &b], &[]);
                    Ok(s.cast(&y, INT64))
                }
            }
        }
        Op::Where { c, a, b, ic, ia, ib } => {
            let (a, b) = (s.gather(*a, each().map(|i| ia.at(i)), &[n])?, s.gather(*b, each().map(|i| ib.at(i)), &[n])?);
            let c = s.gather(*c, each().map(|i| ic.at(i)), &[n])?;
            let c = s.cast(&c, BOOL);
            Ok(s.op("Where", &[&c, &a, &b], &[]))
        }
        Op::BatchNorm { x, scale, bias, mean, var, eps } => {
            let dims = &g.values[*x].dims;
            let per_channel: usize = dims[2..].iter().product();
            let channel = |i: usize| i / per_channel % dims[1];
            let x = s.gather(*x, each(), &[n])?;
            let mut of = |v: ValueId| s.gather(v, each().map(channel), &[n]);
            let (var, mean, scale, bias) = (of(*var)?, of(*mean)?, of(*scale)?, of(*bias)?);
            let eps = s.floats(&[1], &[*eps]);
            let var = s.op("Add", &[&var, &eps], &[]);
            let sd = s.op("Sqrt", &[&var], &[]);
            let x = s.op("Sub", &[&x, &mean], &[]);
            let x = s.op("Div", &[&x, &sd], &[]);
            let x = s.op("Mul", &[&x, &scale], &[]);
            Ok(s.op("Add", &[&x, &bias], &[]))
        }
        Op::Lookup { table, indices, dim, post } => {
            if g.is_variable(*table) {
                return Err(refused(g, k, "a table that is computed cannot be read by computed indices on a GPU yet"));
            }
            // the rows that the wanted elements need, of the whole table; then the elements
            let count = g.values[*indices].len();
            let mut which: Vec<usize> = each().map(|i| i / post % count).collect();
            which.sort_unstable();
            which.dedup();
            let pre = g.values[*table].len() / (dim * post);
            let table = s.gather(*table, 0..pre * dim * post, &[pre, *dim, *post])?;
            let indices = s.gather(*indices, which.iter().copied(), &[which.len()])?;
            let rows = s.op("Gather", &[&table, &indices], &[Attr::Int("axis", 1)]);
            let len = pre * which.len() * post;
            let flat = s.reshape(&rows, &[len]);
            let places: Vec<usize> = each().map(|i| (i / (count * post) * which.len() + which.binary_search(&(i / post % count)).expect("listed")) * post + i % post).collect();
            Ok(s.pick(&flat, len, &places))
        }
        Op::MatMul { a, b, rows, inner, cols, ba, bb, c, alpha, beta } => {
            // wanted elements of output matrix t that are whole rows times whole columns, gathered over the matrices
            // with the same ones: (rows, columns) -> matrices
            type Block = (Vec<usize>, Vec<usize>);
            let mut blocks: BTreeMap<Block, Vec<usize>> = BTreeMap::new();
            for (t, in_t) in groups(each(), |i| i / (rows * cols)) {
                let mut by_columns: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
                for (r, in_r) in groups(in_t.into_iter(), |i| i / cols % rows) {
                    by_columns.entry(in_r.iter().map(|i| i % cols).collect()).or_default().push(r);
                }
                for (c, r) in by_columns {
                    blocks.entry((r, c)).or_default().push(t);
                }
            }
            let mut chunks = Vec::new();
            for ((r, c), ts) in &blocks {
                let left = s.gather(*a, ts.iter().flat_map(|&t| r.iter().flat_map(move |&r| { let at = (ba[t] as usize * rows + r) * inner; at..at + inner })), &[ts.len(), r.len(), *inner])?;
                // one right matrix for all of them is written once
                let shared = ts.iter().all(|&t| bb[t] == bb[ts[0]]);
                let of: &[usize] = if shared { &ts[..1] } else { ts };
                let mut dims = vec![*inner, c.len()];
                if !shared {
                    dims.insert(0, ts.len());
                }
                let right = s.gather(*b, of.iter().flat_map(|&t| (0..*inner).flat_map(move |q| c.iter().map(move |&c| (bb[t] as usize * inner + q) * cols + c))), &dims)?;
                let y = s.op("MatMul", &[&left, &right], &[]);
                let y = s.reshape(&y, &[ts.len() * r.len() * c.len()]);
                chunks.push((y, ts.iter().flat_map(|&t| r.iter().flat_map(move |&r| c.iter().map(move |&c| (t * rows + r) * cols + c))).map(|i| own.binary_search(&(i as u32)).expect("a wanted element")).collect()));
            }
            let mut y = s.in_order(chunks);
            if *alpha != 1.0 {
                let alpha = s.floats(&[1], &[*alpha]);
                y = s.op("Mul", &[&y, &alpha], &[]);
            }
            if let Some((c, ci)) = c {
                let mut c = s.gather(*c, each().map(|i| ci[i % ci.len()] as usize), &[n])?;
                if *beta != 1.0 {
                    let beta = s.floats(&[1], &[*beta]);
                    c = s.op("Mul", &[&beta, &c], &[]);
                }
                y = s.op("Add", &[&y, &c], &[]);
            }
            Ok(y)
        }
        Op::Conv { x, w, b, group, win } => {
            let (xd, wd, osz) = (&g.values[*x].dims, &g.values[*w].dims, win.out_len());
            let y = conv(s, own, (*x, xd), (*w, wd), *group, win)?;
            match b {
                None => Ok(y),
                Some(b) => {
                    let b = s.gather(*b, each().map(|i| i / osz % wd[0]), &[n])?;
                    Ok(s.op("Add", &[&y, &b], &[]))
                }
            }
        }
        Op::ConvTranspose { x, w, b, group, win } => {
            let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
            let (mg, cg, osz, isz, ksz) = (wd[1], wd[0] / group, win.in_len(), win.out_len(), win.kernel_len());
            let channel = |i: usize| i / osz % (mg * group);
            let lists: Vec<Vec<usize>> = each()
                .map(|i| {
                    let (batch, o) = (i / (mg * group * osz), channel(i));
                    let mut terms = Vec::new();
                    for ch in (0..cg).map(|c| o / mg * cg + c) {
                        win.sources(i % osz, |kp, at| terms.extend([(ch * mg + o % mg) * ksz + kp, (batch * xd[1] + ch) * isz + at]));
                    }
                    terms
                })
                .collect();
            let y = s.sums(&[*w, *x], &lists)?;
            match b {
                None => Ok(y),
                Some(b) => {
                    let b = s.gather(*b, each().map(channel), &[n])?;
                    Ok(s.op("Add", &[&y, &b], &[]))
                }
            }
        }
        Op::Pool { x, max, include_pad, win } => {
            let lists: Vec<Vec<usize>> = each()
                .map(|i| {
                    let mut at = Vec::new();
                    win.taps(i % win.out_len(), |_, p| at.push(i / win.out_len() * win.in_len() + p));
                    at
                })
                .collect();
            if *max {
                return largest(s, *x, &lists);
            }
            let sum = s.sums(&[*x], &lists)?;
            let count: Vec<f64> = lists.iter().map(|l| if *include_pad { win.kernel_len() } else { l.len() } as f64).collect();
            let count = s.floats(&[n], &count);
            Ok(s.op("Div", &[&sum, &count], &[]))
        }
        Op::Reduce { x, base, offs, mean } => {
            if out.int && *mean || out.small {
                return Err(refused(g, k, "this arithmetic of whole numbers is not written for a GPU"));
            }
            let x = s.gather(*x, each().flat_map(|i| offs.iter().map(move |&o| (base[i] + o) as usize)), &[n, offs.len()])?;
            Ok(s.reduce(if *mean { "ReduceMean" } else { "ReduceSum" }, &x))
        }
        Op::Extreme { x, base, offs, max } => {
            let lists: Vec<Vec<usize>> = each().map(|i| offs.iter().map(|&o| (base[i] + o) as usize).collect()).collect();
            if *max {
                return largest(s, *x, &lists);
            }
            let x = s.gather(*x, lists.into_iter().flatten(), &[n, offs.len()])?;
            Ok(s.reduce("ReduceMin", &x))
        }
        Op::Softmax { x, base, offs } => {
            let mut rows: Vec<usize> = each().map(|i| base.at(i)).collect();
            rows.sort_unstable();
            rows.dedup();
            let in_row: BTreeMap<usize, usize> = offs.iter().enumerate().map(|(k, &o)| (o as usize, k)).collect();
            let len = rows.len() * offs.len();
            let x = s.gather(*x, rows.iter().flat_map(|&b| offs.iter().map(move |&o| b + o as usize)), &[rows.len(), offs.len()])?;
            let y = s.op("Softmax", &[&x], &[Attr::Int("axis", -1)]);
            let y = s.reshape(&y, &[len]);
            let places: Vec<usize> = each().map(|i| rows.binary_search(&base.at(i)).expect("a row") * offs.len() + in_row[&(i - base.at(i))]).collect();
            Ok(s.pick(&y, len, &places))
        }
        Op::ScatterAdd { data, updates, row, start, list } => {
            let start_from = s.gather(*data, each(), &[n])?;
            let lists: Vec<Vec<usize>> = each().map(|i| list[start[i / row] as usize..start[i / row + 1] as usize].iter().map(|&u| u as usize * row + i % row).collect()).collect();
            // one addition after another from the data element on, as far as the longest list goes
            let most = lists.iter().map(Vec::len).max().unwrap_or(0);
            let mut y = start_from;
            let mut at: Vec<usize> = (0..n).collect();
            for t in 0..most {
                let (go_on, done): (Vec<usize>, Vec<usize>) = (0..n).partition(|&w| lists[w].len() > t);
                let inverse = |at: &[usize], of: &[usize]| of.iter().map(|&w| at[w]).collect::<Vec<_>>();
                let held = s.pick(&y, n, &inverse(&at, &go_on));
                let term = s.gather(*updates, go_on.iter().map(|&w| lists[w][t]), &[go_on.len()])?;
                let sum = s.op("Add", &[&held, &term], &[]);
                if done.is_empty() {
                    y = sum;
                } else {
                    let rest = s.pick(&y, n, &inverse(&at, &done));
                    y = if s.noting { String::new() } else { s.join(vec![sum, rest]) };
                }
                go_on.iter().chain(&done).enumerate().for_each(|(p, &w)| at[w] = p);
            }
            Ok(s.pick(&y, n, &at))
        }
        Op::Interpolate { x, taps } => {
            let mut lists = Vec::with_capacity(n);
            let mut weights: Vec<Vec<f64>> = Vec::with_capacity(n);
            for i in each() {
                let (mut at, mut w) = (Vec::new(), Vec::new());
                taps.each(i, &mut |e, weight| {
                    at.push(e);
                    w.push(weight);
                });
                lists.push(at);
                weights.push(w);
            }
            s.by_length(1, &lists, &mut |s, which, len| {
                let shape = [which.len(), len];
                let v = s.gather(*x, which.iter().flat_map(|&w| lists[w].iter().copied()), &shape)?;
                let w = s.floats(&shape, &which.iter().flat_map(|&w| weights[w].iter().copied()).collect::<Vec<_>>());
                let product = s.op("Mul", &[&w, &v], &[]);
                Ok(s.reduce("ReduceSum", &product))
            })
        }
        Op::Sums { .. } | Op::Einsum { .. } if out.int => Err(refused(g, k, "this arithmetic of whole numbers is not written for a GPU")),
        Op::Sums { x, start, list } => {
            let lists: Vec<Vec<usize>> = each().map(|i| list[start[i] as usize..start[i + 1] as usize].iter().map(|&e| e as usize).collect()).collect();
            s.sums(&[*x], &lists)
        }
        Op::Einsum { operands, out_part, sum_part } => {
            let terms = sum_part[0].len();
            let mut product = String::new();
            for (k, &v) in operands.iter().enumerate() {
                let x = s.gather(v, each().flat_map(|i| sum_part[k].iter().map(move |&t| (out_part[k][i] + t) as usize)), &[n, terms])?;
                product = if k == 0 { x } else { s.op("Mul", &[&product, &x], &[]) };
            }
            Ok(s.reduce("ReduceSum", &product))
        }
        Op::Fallback { .. } => Err(refused(g, k, "an operator that Dyne has no implementation of is not written into a part yet")),
    }
}

/// `keys` in runs: every key with its elements, which come in increasing order.
fn groups(items: impl Iterator<Item = usize>, key: impl Fn(usize) -> usize) -> Vec<(usize, Vec<usize>)> {
    let mut out: Vec<(usize, Vec<usize>)> = Vec::new();
    for i in items {
        let k = key(i);
        match out.last_mut() {
            Some((last, list)) if *last == k => list.push(i),
            _ => out.push((k, vec![i])),
        }
    }
    out
}

/// The first largest element of every list, by a maximum over a window as long as the list.
fn largest(s: &mut Emit<'_>, x: ValueId, lists: &[Vec<usize>]) -> SplitResult<String> {
    s.by_length(1, lists, &mut |s, which, len| {
        let v = s.gather(x, which.iter().flat_map(|&w| lists[w].iter().copied()), &[which.len(), 1, len])?;
        let y = s.op("MaxPool", &[&v], &[Attr::Ints("kernel_shape", &[len])]);
        Ok(s.reshape(&y, &[which.len()]))
    })
}

fn unary(s: &mut Emit<'_>, x: &str, f: Unary) -> String {
    let name = match f {
        Unary::Relu => "Relu",
        Unary::Tanh => "Tanh",
        Unary::Sigmoid => "Sigmoid",
        Unary::Erf => "Erf",
        Unary::Sqrt => "Sqrt",
        Unary::Neg => "Neg",
        Unary::Reciprocal => "Reciprocal",
        Unary::Exp => "Exp",
        Unary::Softplus => "Softplus",
        Unary::Sin => "Sin",
        Unary::Cos => "Cos",
        Unary::Tan => "Tan",
        Unary::Elu(alpha) => return s.op("Elu", &[x], &[Attr::Float("alpha", alpha)]),
        Unary::LeakyRelu(alpha) => return s.op("LeakyRelu", &[x], &[Attr::Float("alpha", alpha)]),
        Unary::Clip(low, high) => {
            let (low, high) = (s.floats(&[], &[low]), s.floats(&[], &[high]));
            return s.op("Clip", &[x, &low, &high], &[]);
        }
        Unary::Number => return s.cast(x, onnx::type_of(s.g.format)),
        Unary::Whole => return s.cast(x, INT64),
        Unary::IsNaN => {
            let y = s.op("IsNaN", &[x], &[]);
            return s.cast(&y, INT64);
        }
        Unary::NotZero => {
            let y = s.cast(x, BOOL);
            return s.cast(&y, INT64);
        }
        Unary::Low32 => {
            let y = s.cast(x, INT32);
            return s.cast(&y, INT64);
        }
    };
    s.op(name, &[x], &[])
}

/// A box of output positions: per dimension the first and the last.
type Region = Vec<(usize, usize)>;

/// Increasing row-major positions of a grid as boxes: one if they are one, else runs along the last dimension, joined
/// along the dimension before it where neighbours are alike.
fn boxes(at: &[usize], grid: &[usize]) -> Vec<Region> {
    let coords = |mut p: usize| {
        let mut c = vec![0; grid.len()];
        for k in (0..grid.len()).rev() {
            c[k] = p % grid[k];
            p /= grid[k];
        }
        c
    };
    let mut around: Region = coords(at[0]).into_iter().map(|c| (c, c)).collect();
    for &p in at {
        for (b, c) in around.iter_mut().zip(coords(p)) {
            *b = (b.0.min(c), b.1.max(c));
        }
    }
    if around.iter().map(|b| b.1 - b.0 + 1).product::<usize>() == at.len() {
        return vec![around];
    }
    let mut out: Vec<Region> = Vec::new();
    for &p in at {
        let c = coords(p);
        let (last, outer) = c.split_last().expect("a dimension");
        match out.last_mut() {
            Some(run) if run.last().expect("a dimension").1 + 1 == *last && run.iter().zip(outer).all(|(b, c)| b.0 == *c) => run.last_mut().expect("a dimension").1 = *last,
            _ => out.push(c.iter().map(|&c| (c, c)).collect()),
        }
    }
    let Some(d) = grid.len().checked_sub(2) else { return out };
    let mut joined: Vec<Region> = Vec::new();
    for run in out {
        let above = joined.iter_mut().find(|b| b[..d] == run[..d] && b[d + 1] == run[d + 1] && b[d].1 + 1 == run[d].0);
        match above {
            Some(b) => b[d].1 = run[d].1,
            None => joined.push(run),
        }
    }
    joined
}

fn conv(s: &mut Emit<'_>, own: &[u32], (x, xd): (ValueId, &[usize]), (w, wd): (ValueId, &[usize]), group: usize, win: &Window) -> SplitResult<String> {
    let (m, cg, osz, isz, ksz) = (wd[0], wd[1], win.out_len(), win.in_len(), win.kernel_len());
    let per_group = m / group;
    // the same positions of several channels, of several samples, are one convolution:
    // (channels, positions) -> samples
    type Same = (Vec<usize>, Vec<usize>);
    let mut blocks: BTreeMap<Same, Vec<usize>> = BTreeMap::new();
    for (sample, list) in groups(own.iter().map(|&i| i as usize), |i| i / (m * osz)) {
        let mut by_positions: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
        for (o, list) in groups(list.into_iter(), |i| i / osz % m) {
            by_positions.entry(list.iter().map(|i| i % osz).collect()).or_default().push(o);
        }
        for (positions, channels) in by_positions {
            // groups of channels can be computed together if equally many of each are wanted
            let mut equal: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (_, list) in groups(channels.into_iter(), |o| o / per_group) {
                equal.entry(list.len()).or_default().extend(list);
            }
            for channels in equal.into_values() {
                blocks.entry((channels, positions.clone())).or_default().push(sample);
            }
        }
    }
    let mut chunks = Vec::new();
    for ((channels, positions), samples) in &blocks {
        if s.noting {
            // only what the sums read, not what lies between it in the box
            let mut read = Vec::new();
            positions.iter().for_each(|&p| win.taps(p, |_, at| read.push(at)));
            read.sort_unstable();
            read.dedup();
            let mut of: Vec<usize> = channels.iter().map(|o| o / per_group).collect();
            of.dedup();
            for at in samples.iter().flat_map(|&n| of.iter().flat_map(move |grp| (grp * cg..(grp + 1) * cg).map(move |c| (n * xd[1] + c) * isz))) {
                s.gather(x, read.iter().map(|&p| at + p), &[read.len()])?;
            }
        }
        let in_groups = groups(channels.iter().copied(), |o| o / per_group);
        let weights = s.gather(w, channels.iter().flat_map(|&o| o * cg * ksz..(o + 1) * cg * ksz), &[&[channels.len()], &wd[1..]].concat())?;
        for region in boxes(positions, &win.out_spatial) {
            // the input positions the box reads, and the padding that is left around them
            let (mut first, mut size, mut before, mut after) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (d, &(from, to)) in region.iter().enumerate() {
                let low = (from * win.strides[d]) as isize - win.pads[d] as isize;
                let high = (to * win.strides[d] + (win.kernel[d] - 1) * win.dilations[d]) as isize - win.pads[d] as isize;
                let last = win.in_spatial[d] as isize - 1;
                if high < 0 || low > last {
                    return Err(SplitError::mode_unsupported("gpu", "a convolution with windows that lie in the padding only is not written into a part"));
                }
                let (a, b) = (low.max(0), high.min(last));
                first.push(a as usize);
                size.push((b - a + 1) as usize);
                before.push((a - low).max(0) as usize);
                after.push((high - b).max(0) as usize);
            }
            let inside = positions_of(&first, &size, &win.in_spatial);
            let inputs = samples.iter().flat_map(|&n| in_groups.iter().flat_map(move |(grp, _)| (grp * cg..(grp + 1) * cg).map(move |c| (n * xd[1] + c) * isz)));
            let dims = [&[samples.len(), in_groups.len() * cg], &size[..]].concat();
            let part = if s.noting {
                String::new()
            } else {
                s.gaps = true;
                let part = s.gather(x, inputs.flat_map(|at| inside.iter().map(move |&p| at + p)), &dims)?;
                s.gaps = false;
                part
            };
            let attrs = [Attr::Ints("kernel_shape", &win.kernel), Attr::Ints("strides", &win.strides), Attr::Ints("dilations", &win.dilations), Attr::Ints("pads", &[before, after].concat()), Attr::Int("group", in_groups.len() as i64)];
            let y = s.op("Conv", &[&part, &weights], &attrs);
            let wanted = positions_of(&region.iter().map(|b| b.0).collect::<Vec<_>>(), &region.iter().map(|b| b.1 - b.0 + 1).collect::<Vec<_>>(), &win.out_spatial);
            let y = s.reshape(&y, &[samples.len() * channels.len() * wanted.len()]);
            let which = samples.iter().flat_map(|&n| channels.iter().map(move |&o| (n * m + o) * osz)).flat_map(|at| wanted.iter().map(move |&p| at + p));
            chunks.push((y, which.map(|i| own.binary_search(&(i as u32)).expect("a wanted element")).collect()));
        }
    }
    Ok(s.in_order(chunks))
}

/// The row-major positions, in a grid, of the box that starts at `first` and has the size `size`.
fn positions_of(first: &[usize], size: &[usize], grid: &[usize]) -> Vec<usize> {
    let mut out = vec![0];
    for d in 0..grid.len() {
        out = out.iter().flat_map(|p| (first[d]..first[d] + size[d]).map(move |c| p * grid[d] + c)).collect();
    }
    out
}
