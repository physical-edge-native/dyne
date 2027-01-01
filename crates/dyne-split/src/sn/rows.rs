//! A message-passing model read from an ONNX file as a program over rows, and its run on some of the rows only
//! (issue #561).
//!
//! **What is recognised.** A graph network keeps one row of values per vertex and one per edge. In the ONNX graph
//!
//! - `Gather` on the first axis with a constant list of numbers takes the rows of a vertex set to the edges: the
//!   list says which vertex every edge reads;
//! - `ScatterND` with `reduction = "add"`, a base of zeros and a constant list adds the rows of the edges up at the
//!   vertices: the list says which vertex every edge goes to;
//! - everything between works row by row: element by element, a product with a constant matrix on the last axis, a
//!   concatenation, a mean or a sum along another axis than the first.
//!
//! [`Program::from_onnx`] traces every value to its set of rows ([`Space`]) and the edge lists come out of the
//! graph; nothing is declared. A graph of another form stops with `E_MODE_UNSUPPORTED` and the node.
//!
//! **What a run on some rows is.** Every operation between `Gather` and `ScatterND` gives a row from the same row of
//! its operands, so a worker that holds some rows computes them with the same formulas and the same weights as the
//! whole model. Only two things need others: a `Gather` reads rows of vertices the worker may not hold, and a
//! `ScatterND` needs the sum over every edge into a vertex. [`run`] provides both by messages.
//!
//! **The arithmetic.** Values are 32-bit; every sum (of a matrix product, of a mean, of the edges into a vertex) is
//! taken in 64 bits in a fixed order and rounded once, because a model of many rounds makes some rounding errors
//! grow. The same division into workers gives the same bits on every computer; another division adds the edges into
//! a vertex up in another order, with the global model's share rounded on its way. The result is therefore compared
//! with the original model's within a tolerance, not bit for bit.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::prelude::v1::*;
use std::sync::{mpsc, Arc};
use std::{format, vec};

use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::sn::mailbox::{Mailboxes, Which};
use crate::onnx_run::{Attr, Dtype, Model, Node, Tensor};

/// Values in 32 bits with their shape, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

impl Block {
    /// The numbers per row (the first axis).
    fn width(&self) -> usize {
        self.dims[1..].iter().product()
    }

    /// The given rows, in the given order.
    fn rows(&self, list: &[u32]) -> Block {
        let w = self.width();
        let mut data = Vec::with_capacity(list.len() * w);
        for &r in list {
            data.extend_from_slice(&self.data[r as usize * w..(r as usize + 1) * w]);
        }
        let mut dims = self.dims.clone();
        dims[0] = list.len();
        Block { dims, data }
    }
}

/// What a set of rows stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Rows {
    /// One row per vertex.
    Vertices,
    /// One row per edge: edge `e` goes to vertex `to[e]` of the vertex space `into`, and reads vertices as `reads`
    /// says: `(vertex space, list)`, without repeats.
    Edges { into: usize, to: Arc<Vec<u32>>, reads: Vec<(usize, Arc<Vec<u32>>)> },
}

/// A set of rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Space {
    pub rows: usize,
    pub kind: Rows,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pair {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
    Greater,
    GreaterOrEqual,
    Less,
    LessOrEqual,
    Equal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum One {
    Sqrt,
    Exp,
    Neg,
    Abs,
    Reciprocal,
    Sigmoid,
    Tanh,
    Relu,
    Erf,
    Identity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fold {
    Sum,
    SumSquare,
    Mean,
}

#[derive(Clone, Debug)]
enum Kind {
    Pair(Pair),
    One(One),
    Where,
    /// A product with a matrix on the last axis; `Gemm` with an optional third operand added.
    Product { transposed: bool, scale: f32, offset: f32 },
    Join { axis: usize },
    Fold { how: Fold, axes: Vec<usize>, keep: bool },
    /// LayerNormalization over the last axis: scale, optional bias.
    Normalise { epsilon: f32 },
    /// Another shape of the same numbers; the shape of one row.
    Shape { row: Vec<usize> },
    /// The rows `list` of a vertex value, one per edge.
    Gather { list: Arc<Vec<u32>> },
    /// The sums of the edges' rows at the vertices `list` names.
    Scatter { list: Arc<Vec<u32>> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operand {
    /// The result of an operation, or an input of the model.
    Value(usize),
    /// A constant every row reads whole.
    Shared(usize),
    /// A constant with one row per row of the result.
    PerRow(usize),
}

#[derive(Clone, Debug)]
struct Op {
    kind: Kind,
    inputs: Vec<Operand>,
    out: usize,
    /// The node's name, for messages.
    at: String,
}

/// A message-passing model as a program over rows.
#[derive(Clone, Debug)]
pub struct Program {
    pub spaces: Vec<Space>,
    /// The space of every value; the first ones are the model's inputs.
    value_space: Vec<usize>,
    /// The shape of one row of every value.
    value_row: Vec<Vec<usize>>,
    constants: Vec<Block>,
    ops: Vec<Op>,
    /// The number of inputs, and the values that are the outputs.
    pub inputs: usize,
    pub outputs: Vec<usize>,
    /// The SHA-256 of the ONNX file (as `model.onnx`) and of every file with weights beside it.
    pub files: Vec<(String, String)>,
    /// For every operation the values no later one reads.
    drop_after: Vec<Vec<usize>>,
}

fn bad(at: &str, reason: impl Into<String>) -> SplitError {
    SplitError::mode_unsupported("inherit", format!("the model is not message passing over constant lists of edges in a form that is read here: {at}: {}", reason.into()))
}

/// The common shape of two shapes by ONNX's rule of broadcasting.
fn broadcast(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let n = a.len().max(b.len());
    let at = |d: &[usize], k: usize| if k + d.len() < n { 1 } else { d[k + d.len() - n] };
    (0..n)
        .map(|k| match (at(a, k), at(b, k)) {
            (x, y) if x == y => Some(x),
            (1, y) => Some(y),
            (x, 1) => Some(x),
            _ => None,
        })
        .collect()
}

/// Calls `f(position in the result, position in every operand)` for the start of every run along the last axis;
/// `steps[k]` is 1 when operand `k` moves along the last axis and 0 when it stays.
fn walk(out: &[usize], operands: &[&[usize]], mut f: impl FnMut(usize, &[usize])) -> Vec<usize> {
    let n = out.len();
    let strides: Vec<Vec<usize>> = operands
        .iter()
        .map(|d| {
            let mut s = vec![0; n];
            let mut step = 1;
            for k in (0..d.len()).rev() {
                if d[k] != 1 {
                    s[k + n - d.len()] = step;
                }
                step *= d[k];
            }
            s
        })
        .collect();
    let steps: Vec<usize> = strides.iter().map(|s| s.last().copied().unwrap_or(0).min(1)).collect();
    if out.contains(&0) {
        return steps;
    }
    let last = out.last().copied().unwrap_or(1);
    let outer: usize = out[..n.saturating_sub(1)].iter().product();
    let mut index = vec![0usize; n.saturating_sub(1)];
    let mut at = vec![0usize; operands.len()];
    for o in 0..outer {
        f(o * last, &at);
        for k in (0..index.len()).rev() {
            index[k] += 1;
            for (a, s) in at.iter_mut().zip(&strides) {
                *a += s[k];
            }
            if index[k] < out[k] {
                break;
            }
            for (a, s) in at.iter_mut().zip(&strides) {
                *a -= s[k] * out[k];
            }
            index[k] = 0;
        }
    }
    steps
}

fn pairwise(a: &Block, b: &Block, f: impl Fn(f32, f32) -> f32) -> Block {
    let dims = broadcast(&a.dims, &b.dims).expect("the shapes were checked when the model was read");
    let last = dims.last().copied().unwrap_or(1);
    let mut data = Vec::with_capacity(dims.iter().product());
    let moves = |d: &[usize]| d.last().is_some_and(|&l| l != 1);
    let (ma, mb) = (moves(&a.dims), moves(&b.dims));
    walk(&dims, &[&a.dims, &b.dims], |_, at| match (ma, mb) {
        (true, true) => data.extend(a.data[at[0]..at[0] + last].iter().zip(&b.data[at[1]..at[1] + last]).map(|(&x, &y)| f(x, y))),
        (true, false) => {
            let y = b.data[at[1]];
            data.extend(a.data[at[0]..at[0] + last].iter().map(|&x| f(x, y)));
        }
        (false, true) => {
            let x = a.data[at[0]];
            data.extend(b.data[at[1]..at[1] + last].iter().map(|&y| f(x, y)));
        }
        (false, false) => data.extend(core::iter::repeat_n(f(a.data[at[0]], b.data[at[1]]), last)),
    });
    Block { dims, data }
}

/// The columns of a matrix that are summed at the same time, so that their sums stay in registers.
const LANES: usize = 32;
/// The rows whose sums are taken together, and the terms of them that are added before the next row's (a multiple of 4,
/// so that the terms are grouped as without).
const ROWS: usize = 64;
const TERMS: usize = 64;

/// `a` (rows of `k` numbers) times the matrix `w` (`k` by `m`, or `m` by `k` when transposed). Every sum is taken in
/// 64 bits, in a fixed order, and rounded once.
fn product(a: &Block, w: &Block, transposed: bool) -> Block {
    let (k, m) = if transposed { (w.dims[1], w.dims[0]) } else { (w.dims[0], w.dims[1]) };
    // the matrix in panels of [`LANES`] columns, row after row; the last one is filled up with zeros
    let mut panels = vec![[0.0f64; LANES]; m.div_ceil(LANES) * k];
    for i in 0..k {
        for j in 0..m {
            panels[j / LANES * k + i][j % LANES] = f64::from(w.data[if transposed { j * k + i } else { i * m + j }]);
        }
    }
    let mut dims = a.dims.clone();
    *dims.last_mut().expect("a row") = m;
    let mut data = vec![0.0f32; a.data.len() / k.max(1) * m];
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: the processor has the instructions the function is compiled for
        unsafe { product_rows_avx512(&a.data, &panels, k, m, &mut data) };
        return Block { dims, data };
    } else if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has the instructions the function is compiled for
        unsafe { product_rows_avx2(&a.data, &panels, k, m, &mut data) };
        return Block { dims, data };
    }
    product_rows(&a.data, &panels, k, m, &mut data);
    Block { dims, data }
}

/// [`product_rows`] compiled for wider registers: the same operations in the same order, so the same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn product_rows_avx2(a: &[f32], panels: &[[f64; LANES]], k: usize, m: usize, out: &mut [f32]) {
    product_rows(a, panels, k, m, out);
}

/// [`product_rows`] compiled for wider registers still, with the same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn product_rows_avx512(a: &[f32], panels: &[[f64; LANES]], k: usize, m: usize, out: &mut [f32]) {
    product_rows(a, panels, k, m, out);
}

#[inline(always)]
fn product_rows(a: &[f32], panels: &[[f64; LANES]], k: usize, m: usize, out: &mut [f32]) {
    if k == 0 {
        return;
    }
    // some terms of the sums of some rows with one panel after the other: what is read again and again stays in the
    // processor's first cache
    let mut sums = [[0.0f64; LANES]; ROWS];
    for (a, out) in a.chunks(ROWS * k).zip(out.chunks_mut(ROWS * m)) {
        for (c, panel) in panels.chunks_exact(k).enumerate() {
            sums.fill([0.0; LANES]);
            for (at, part) in panel.chunks(TERMS).enumerate() {
                for (x, sums) in a.chunks_exact(k).zip(&mut sums) {
                    let x = &x[at * TERMS..at * TERMS + part.len()];
                    let mut t = *sums;
                    // four rows of the matrix at a time, always in the same order
                    let (fours, x4) = (part.chunks_exact(4), x.chunks_exact(4));
                    let rest = (fours.remainder(), x4.remainder());
                    for (w, x) in fours.zip(x4) {
                        let [p, q, r, s] = [x[0], x[1], x[2], x[3]].map(f64::from);
                        let [wp, wq, wr, ws] = [&w[0], &w[1], &w[2], &w[3]];
                        for j in 0..LANES {
                            t[j] += (p * wp[j] + q * wq[j]) + (r * wr[j] + s * ws[j]);
                        }
                    }
                    for (w, &p) in rest.0.iter().zip(rest.1) {
                        for j in 0..LANES {
                            t[j] += f64::from(p) * w[j];
                        }
                    }
                    *sums = t;
                }
            }
            for (y, sums) in out.chunks_exact_mut(m).zip(&sums) {
                for (y, &t) in y[c * LANES..].iter_mut().zip(sums) {
                    *y = t as f32;
                }
            }
        }
    }
}

impl Pair {
    fn of(op: &str) -> Option<Pair> {
        Some(match op {
            "Add" => Pair::Add,
            "Sub" => Pair::Sub,
            "Mul" => Pair::Mul,
            "Div" => Pair::Div,
            "Pow" => Pair::Pow,
            "Max" => Pair::Max,
            "Min" => Pair::Min,
            "Greater" => Pair::Greater,
            "GreaterOrEqual" => Pair::GreaterOrEqual,
            "Less" => Pair::Less,
            "LessOrEqual" => Pair::LessOrEqual,
            "Equal" => Pair::Equal,
            _ => return None,
        })
    }

    fn eval(self, a: &Block, b: &Block) -> Block {
        let is = |c: bool| if c { 1.0 } else { 0.0 };
        match self {
            Pair::Add => pairwise(a, b, |x, y| x + y),
            Pair::Sub => pairwise(a, b, |x, y| x - y),
            Pair::Mul => pairwise(a, b, |x, y| x * y),
            Pair::Div => pairwise(a, b, |x, y| x / y),
            Pair::Pow => pairwise(a, b, |x, y| if y == 2.0 { x * x } else { libm::powf(x, y) }),
            Pair::Max => pairwise(a, b, |x, y| if x.is_nan() || x > y { x } else { y }),
            Pair::Min => pairwise(a, b, |x, y| if x.is_nan() || x < y { x } else { y }),
            Pair::Greater => pairwise(a, b, |x, y| is(x > y)),
            Pair::GreaterOrEqual => pairwise(a, b, |x, y| is(x >= y)),
            Pair::Less => pairwise(a, b, |x, y| is(x < y)),
            Pair::LessOrEqual => pairwise(a, b, |x, y| is(x <= y)),
            Pair::Equal => pairwise(a, b, |x, y| is(x == y)),
        }
    }
}

impl One {
    fn of(op: &str) -> Option<One> {
        Some(match op {
            "Sqrt" => One::Sqrt,
            "Exp" => One::Exp,
            "Neg" => One::Neg,
            "Abs" => One::Abs,
            "Reciprocal" => One::Reciprocal,
            "Sigmoid" => One::Sigmoid,
            "Tanh" => One::Tanh,
            "Relu" => One::Relu,
            "Erf" => One::Erf,
            "Identity" => One::Identity,
            _ => return None,
        })
    }

    fn eval(self, a: &Block) -> Block {
        let f = Format::F32;
        let by = |g: &dyn Fn(f32) -> f32| Block { dims: a.dims.clone(), data: a.data.iter().map(|&x| g(x)).collect() };
        match self {
            One::Sqrt => by(&libm::sqrtf),
            One::Exp => by(&|x| f.exp(x.into()) as f32),
            One::Neg => by(&|x| -x),
            One::Abs => by(&f32::abs),
            One::Reciprocal => by(&|x| 1.0 / x),
            One::Sigmoid => by(&|x| f.sigmoid(x.into()) as f32),
            One::Tanh => by(&|x| f.tanh(x.into()) as f32),
            One::Relu => by(&|x| if x > 0.0 { x } else { 0.0 }),
            One::Erf => by(&|x| f.erf(x.into()) as f32),
            One::Identity => a.clone(),
        }
    }
}

fn fold(a: &Block, how: Fold, axes: &[usize], keep: bool) -> Block {
    let kept: Vec<usize> = a.dims.iter().enumerate().map(|(k, &d)| if axes.contains(&k) { 1 } else { d }).collect();
    let mut sums = vec![0.0f64; kept.iter().product()];
    let last = a.dims.last().copied().unwrap_or(1);
    let along = axes.contains(&(a.dims.len().max(1) - 1));
    walk(&a.dims, &[&kept], |from, at| {
        let term = |v: f32| match how {
            Fold::SumSquare => f64::from(v) * f64::from(v),
            _ => f64::from(v),
        };
        for (k, &v) in a.data[from..from + last].iter().enumerate() {
            sums[at[0] + if along { 0 } else { k }] += term(v);
        }
    });
    let count: usize = axes.iter().map(|&k| a.dims[k]).product();
    let by = if how == Fold::Mean { count as f64 } else { 1.0 };
    let dims = if keep { kept } else { a.dims.iter().enumerate().filter(|(k, _)| !axes.contains(k)).map(|(_, &d)| d).collect() };
    Block { dims, data: sums.into_iter().map(|s| (s / by) as f32).collect() }
}

/// Everything but `Gather` and `Scatter`, on whole operands.
fn eval(kind: &Kind, a: &[&Block]) -> Block {
    match kind {
        Kind::Pair(p) => p.eval(a[0], a[1]),
        Kind::One(o) => o.eval(a[0]),
        Kind::Where => {
            // chosen from the first operand where it is not zero: x * c + y * (1 - c) would turn an infinity into NaN
            let some = broadcast(&a[1].dims, &a[2].dims).and_then(|d| broadcast(&d, &a[0].dims)).expect("checked");
            let full = |b: &Block| pairwise(b, &Block { dims: some.clone(), data: vec![0.0; some.iter().product()] }, |x, _| x);
            let (c, x, y) = (full(a[0]), full(a[1]), full(a[2]));
            Block { dims: some, data: c.data.iter().zip(x.data.iter().zip(&y.data)).map(|(&c, (&x, &y))| if c != 0.0 { x } else { y }).collect() }
        }
        Kind::Product { transposed, scale, offset } => {
            let mut out = product(a[0], a[1], *transposed);
            if *scale != 1.0 {
                out.data.iter_mut().for_each(|v| *v *= scale);
            }
            match a.get(2) {
                Some(c) => pairwise(&out, c, |x, y| x + offset * y),
                None => out,
            }
        }
        Kind::Join { axis } => {
            let mut dims = a[0].dims.clone();
            dims[*axis] = a.iter().map(|b| b.dims[*axis]).sum();
            let outer: usize = dims[..*axis].iter().product();
            let inner: Vec<usize> = a.iter().map(|b| b.dims[*axis..].iter().product()).collect();
            let mut data = Vec::with_capacity(dims.iter().product());
            for o in 0..outer {
                for (b, &w) in a.iter().zip(&inner) {
                    data.extend_from_slice(&b.data[o * w..(o + 1) * w]);
                }
            }
            Block { dims, data }
        }
        Kind::Fold { how, axes, keep } => fold(a[0], *how, axes, *keep),
        Kind::Normalise { epsilon } => {
            let last = [a[0].dims.len() - 1];
            let mean = fold(a[0], Fold::Mean, &last, true);
            let off = Pair::Sub.eval(a[0], &mean);
            let mut deviation = fold(&off, Fold::SumSquare, &last, true);
            let n = a[0].dims[last[0]] as f32;
            deviation.data.iter_mut().for_each(|v| *v = libm::sqrtf(*v / n + epsilon));
            let out = Pair::Mul.eval(&Pair::Div.eval(&off, &deviation), a[1]);
            match a.get(2) {
                Some(b) => Pair::Add.eval(&out, b),
                None => out,
            }
        }
        Kind::Shape { row } => {
            let mut dims = vec![a[0].dims[0]];
            dims.extend(row);
            Block { dims, data: a[0].data.clone() }
        }
        Kind::Gather { .. } | Kind::Scatter { .. } => unreachable!("done by the run"),
    }
}

/// Sets of rows found to be the same while the graph is read.
#[derive(Default)]
struct Union {
    parent: Vec<usize>,
    rows: Vec<usize>,
}

impl Union {
    fn new_set(&mut self, rows: usize) -> usize {
        self.parent.push(self.parent.len());
        self.rows.push(rows);
        self.parent.len() - 1
    }

    fn find(&self, mut k: usize) -> usize {
        while self.parent[k] != k {
            k = self.parent[k];
        }
        k
    }

    fn join(&mut self, a: usize, b: usize) -> bool {
        let (a, b) = (self.find(a), self.find(b));
        self.parent[a.max(b)] = a.min(b);
        self.rows[a] == self.rows[b]
    }
}

struct Reader {
    model: Model,
    /// Constants in 32 bits, by name, and those already in the program.
    held: BTreeMap<String, Block>,
    placed: BTreeMap<String, usize>,
    constants: Vec<Block>,
    values: BTreeMap<String, usize>,
    set: Vec<usize>,
    row: Vec<Vec<usize>>,
    union: Union,
    ops: Vec<Op>,
    lists: Vec<Arc<Vec<u32>>>,
}

fn block_of(t: &Tensor) -> Block {
    Block { dims: t.dims.clone(), data: t.data.iter().map(|&v| v as f32).collect() }
}

impl Reader {
    /// The constant `name`, if it is one.
    fn constant(&mut self, name: &str) -> Option<&Block> {
        if !self.held.contains_key(name) {
            let t = self.model.constants.remove(name)?;
            self.held.insert(name.to_string(), block_of(&t));
        }
        self.held.get(name)
    }

    fn whole(&mut self, at: &str, name: &str) -> SplitResult<Vec<i64>> {
        let c = self.constant(name).ok_or_else(|| bad(at, format!("{name:?} must be a constant")))?;
        Ok(c.data.iter().map(|&v| v as i64).collect())
    }

    /// A list of row numbers, the same allocation for equal lists. 32 bits hold every whole number to 2^24.
    fn list(&mut self, at: &str, name: &str, rows: usize) -> SplitResult<Arc<Vec<u32>>> {
        if rows > 1 << 24 {
            return Err(bad(at, "more than 2^24 vertices"));
        }
        let list: Option<Vec<u32>> = self.whole(at, name)?.into_iter().map(|v| u32::try_from(if v < 0 { v + rows as i64 } else { v }).ok().filter(|&v| (v as usize) < rows)).collect();
        let list = list.ok_or_else(|| SplitError::bad_input(at, "a row number is outside its set of vertices"))?;
        if let Some(same) = self.lists.iter().find(|l| ***l == list) {
            return Ok(same.clone());
        }
        self.lists.push(Arc::new(list));
        Ok(self.lists.last().expect("just added").clone())
    }

    fn add_constant(&mut self, name: &str) -> usize {
        if let Some(&k) = self.placed.get(name) {
            return k;
        }
        let mut block = self.constant(name).expect("a constant").clone();
        // zeros of which only the shape was kept
        block.data.resize(block.dims.iter().product(), 0.0);
        self.held.remove(name);
        self.constants.push(block.clone());
        self.placed.insert(name.to_string(), self.constants.len() - 1);
        // small ones may be read again as constants
        if block.data.len() <= 4096 {
            self.held.insert(name.to_string(), block);
        }
        self.constants.len() - 1
    }

    /// The shape of an operand: of a value with its rows, or of a constant.
    fn dims(&mut self, name: &str) -> Option<Vec<usize>> {
        if let Some(&v) = self.values.get(name) {
            let mut d = vec![self.union.rows[self.union.find(self.set[v])]];
            d.extend(&self.row[v]);
            return Some(d);
        }
        if let Some(&k) = self.placed.get(name) {
            return Some(self.constants[k].dims.clone());
        }
        self.constant(name).map(|c| c.dims.clone())
    }

    fn is_constant(&mut self, name: &str) -> bool {
        self.placed.contains_key(name) || self.constant(name).is_some()
    }
}

/// The axis `a` of a shape of `rank` axes, from the front.
fn axis(at: &str, a: i64, rank: usize) -> SplitResult<usize> {
    let k = if a < 0 { a + rank as i64 } else { a };
    usize::try_from(k).ok().filter(|&k| k < rank).ok_or_else(|| SplitError::bad_input(at, format!("axis {a} of a shape of {rank}")))
}

impl Program {
    /// Reads an ONNX file ([module description](self)). `E_MODE_UNSUPPORTED` names the node that does not fit;
    /// `E_UNSUPPORTED_DTYPE` for a model in 64-bit floating point.
    pub fn from_onnx(path: &Path) -> SplitResult<Program> {
        let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
        let mut files = vec![("model.onnx".to_string(), crate::sha256::sha256_hex(&bytes))];
        for name in crate::opgraph::OpGraph::external_files_of(path)? {
            let beside = path.parent().unwrap_or(Path::new(".")).join(&name);
            files.push((name, crate::sha256::sha256_hex(&std::fs::read(&beside).map_err(|e| SplitError::io(&beside, &e))?)));
        }
        let mut model = Model::parse_in(&bytes, path.parent())?;
        if model.constants.values().any(|t| t.dtype == Dtype::F64) || model.declared.values().any(|v| v.elem_type == 11) {
            return Err(SplitError::unsupported_dtype("DOUBLE", "a model whose weights are inherited (32-bit only)"));
        }
        let nodes = core::mem::take(&mut model.nodes);
        let (inputs, outputs) = (model.inputs.clone(), model.outputs.clone());
        let mut r = Reader {
            held: BTreeMap::new(),
            placed: BTreeMap::new(),
            constants: Vec::new(),
            values: BTreeMap::new(),
            set: Vec::new(),
            row: Vec::new(),
            union: Union::default(),
            ops: Vec::new(),
            lists: Vec::new(),
            model,
        };
        for name in &inputs {
            let shape = r.model.declared.get(name).and_then(|v| v.shape.clone()).and_then(|s| s.into_iter().map(|d| d.map(|d| d as usize)).collect::<Option<Vec<usize>>>());
            let shape = shape.ok_or_else(|| SplitError::dynamic_shape(name.clone()))?;
            if shape.len() < 2 {
                return Err(bad(name, "an input has one row per vertex on its first axis and values on its last"));
            }
            let set = r.union.new_set(shape[0]);
            r.values.insert(name.clone(), r.set.len());
            r.set.push(set);
            r.row.push(shape[1..].to_vec());
        }
        for n in &nodes {
            r.read(n)?;
        }
        Ok(Program { files, ..r.finish(inputs.len(), &outputs)? })
    }

    /// The vertex spaces, in the order in which the graph first names them.
    pub fn vertex_spaces(&self) -> Vec<usize> {
        (0..self.spaces.len()).filter(|&s| self.spaces[s].kind == Rows::Vertices).collect()
    }

    pub fn edge_spaces(&self) -> Vec<usize> {
        (0..self.spaces.len()).filter(|&s| self.spaces[s].kind != Rows::Vertices).collect()
    }

    /// The space and the shape of one row of an input or an output.
    pub fn shape_of(&self, value: usize) -> (usize, &[usize]) {
        (self.value_space[value], &self.value_row[value])
    }

    /// The rounds of message passing: how often edges are added up at vertices.
    pub fn rounds(&self) -> usize {
        self.ops.iter().filter(|o| matches!(o.kind, Kind::Scatter { .. })).count()
    }

    /// How many numbers an edge of space `e` reads in one run from the vertices it comes from: over all gatherings
    /// but those at the vertices the edges go to.
    pub fn read_width(&self, e: usize) -> u64 {
        let Rows::Edges { to, .. } = &self.spaces[e].kind else { return 0 };
        let width = |o: &Op| match (&o.kind, o.inputs[0]) {
            (Kind::Gather { list }, Operand::Value(v)) if self.value_space[o.out] == e && !Arc::ptr_eq(list, to) => self.value_row[v].iter().product::<usize>() as u64,
            _ => 0,
        };
        self.ops.iter().map(width).sum()
    }

    /// Numbers of every shared constant (the weights each small model holds).
    pub fn shared_numbers(&self) -> usize {
        let used: BTreeSet<usize> = self.ops.iter().flat_map(|o| &o.inputs).filter_map(|i| if let Operand::Shared(k) = i { Some(*k) } else { None }).collect();
        used.iter().map(|&k| self.constants[k].data.len()).sum()
    }

    /// The multiplications of all matrix products per row of every space, for the work of a vertex or an edge.
    pub fn work_per_row(&self) -> Vec<u64> {
        let mut work = vec![0u64; self.spaces.len()];
        for o in &self.ops {
            work[self.value_space[o.out]] += self.work_of(o);
        }
        work
    }

    /// The work of one operation for one row of its result.
    fn work_of(&self, o: &Op) -> u64 {
        match (&o.kind, &o.inputs[..]) {
            (Kind::Product { .. }, [_, Operand::Shared(w), ..]) => self.constants[*w].data.len() as u64,
            _ => self.value_row[o.out].iter().product::<usize>() as u64,
        }
    }

    /// The most numbers one row of a space holds at any time, over all values alive.
    pub fn held_per_row(&self) -> Vec<u64> {
        let mut now = vec![0u64; self.spaces.len()];
        let mut most = now.clone();
        let size = |v: usize| self.value_row[v].iter().product::<usize>() as u64;
        for v in 0..self.inputs {
            now[self.value_space[v]] += size(v);
        }
        for (o, dropped) in self.ops.iter().zip(&self.drop_after) {
            now[self.value_space[o.out]] += size(o.out);
            for (m, n) in most.iter_mut().zip(&now) {
                *m = (*m).max(*n);
            }
            for &v in dropped {
                now[self.value_space[v]] -= size(v);
            }
        }
        most
    }
}

impl Reader {
    fn read(&mut self, n: &Node) -> SplitResult<()> {
        let at = n.at();
        if n.outputs.len() != 1 && n.op != "LayerNormalization" {
            return Err(bad(&at, "an operator with several results"));
        }
        let names: Vec<String> = n.inputs.iter().filter(|i| !i.is_empty()).cloned().collect();
        let out = &n.outputs[0];
        // constants are computed once, here
        if let Some(c) = self.constant_result(n, &names)? {
            self.held.insert(out.clone(), c);
            return Ok(());
        }
        for name in &names {
            if self.dims(name).is_none() {
                return Err(SplitError::bad_input(&at, format!("reads {name:?}, which nothing gives")));
            }
        }
        match n.op.as_str() {
            "Gather" => {
                let (data, rank) = (&names[0], self.dims(&names[0]).expect("checked").len());
                if axis(&at, n.int("axis", 0)?, rank)? != 0 {
                    return Err(bad(&at, "it gathers along another axis than the rows"));
                }
                if self.dims(&names[1]).expect("checked").len() != 1 {
                    return Err(bad(&at, "the row numbers are not one list"));
                }
                let d = self.dims(data).expect("checked");
                let list = self.list(&at, &names[1], d[0])?;
                let operand = self.value(&at, data)?;
                let set = self.union.new_set(list.len());
                self.push(Kind::Gather { list }, vec![operand], out, set, d[1..].to_vec(), at);
            }
            "ScatterND" => {
                if !matches!(n.attrs.get("reduction"), Some(Attr::Str(s)) if s == "add") {
                    return Err(bad(&at, "only the sum (reduction \"add\") of the edges at a vertex is read"));
                }
                let base = self.constant(&names[0]).ok_or_else(|| bad(&at, "the sums must start from a constant"))?;
                if base.data.iter().any(|&v| v != 0.0) {
                    return Err(bad(&at, "the sums must start from zero"));
                }
                let dims = base.dims.clone();
                let (index, updates) = (self.dims(&names[1]).expect("checked"), self.dims(&names[2]).expect("checked"));
                if index.len() != 2 || index[1] != 1 || index[0] != updates[0] || updates[1..] != dims[1..] {
                    return Err(bad(&at, "the row numbers must be one vertex per edge"));
                }
                // only the shape of the zeros is needed from here on
                self.held.insert(names[0].clone(), Block { dims: dims.clone(), data: Vec::new() });
                let list = self.list(&at, &names[1], dims[0])?;
                let operand = self.value(&at, &names[2])?;
                let set = self.union.new_set(dims[0]);
                self.push(Kind::Scatter { list }, vec![operand], out, set, dims[1..].to_vec(), at);
            }
            _ => {
                let (kind, dims, used) = self.by_rows(n, &at, &names)?;
                // the rows of the result are the rows of its operands
                let mut set: Option<usize> = None;
                let mut operands = Vec::with_capacity(used);
                for (k, name) in names[..used].iter().enumerate() {
                    let weights = matches!(kind, Kind::Product { .. }) && k == 1;
                    if let Some(&v) = self.values.get(name) {
                        let d = self.dims(name).expect("checked");
                        if weights || d[0] != dims[0] || (d.len() != dims.len() && !matches!(kind, Kind::Shape { .. } | Kind::Fold { .. })) {
                            return Err(bad(&at, "the rows of an operand are not the rows of the result"));
                        }
                        if set.is_some_and(|s| !self.union.join(s, self.set[v])) {
                            return Err(bad(&at, "its operands have different rows"));
                        }
                        set = Some(self.set[v]);
                        operands.push(Operand::Value(v));
                    } else {
                        let d = self.dims(name).expect("checked");
                        let per_row = !weights && d.len() == dims.len() && d[0] == dims[0] && d[0] != 1;
                        let c = self.add_constant(name);
                        operands.push(if per_row { Operand::PerRow(c) } else { Operand::Shared(c) });
                    }
                }
                // from constants alone: rows of a set that is not known yet
                let set = set.unwrap_or_else(|| self.union.new_set(dims[0]));
                self.push(kind, operands, out, set, dims[1..].to_vec(), at);
            }
        }
        Ok(())
    }

    fn push(&mut self, kind: Kind, inputs: Vec<Operand>, out: &str, set: usize, row: Vec<usize>, at: String) {
        self.values.insert(out.to_string(), self.set.len());
        self.ops.push(Op { kind, inputs, out: self.set.len(), at });
        self.set.push(set);
        self.row.push(row);
    }

    /// An operand that must have rows; a constant is one with a row each.
    fn value(&mut self, at: &str, name: &str) -> SplitResult<Operand> {
        if let Some(&v) = self.values.get(name) {
            return Ok(Operand::Value(v));
        }
        if self.is_constant(name) {
            return Ok(Operand::PerRow(self.add_constant(name)));
        }
        Err(bad(at, format!("{name:?} is not a value with rows")))
    }

    /// The operation of a node that works row by row, the shape of its result, and how many of its inputs are
    /// operands.
    fn by_rows(&mut self, n: &Node, at: &str, names: &[String]) -> SplitResult<(Kind, Vec<usize>, usize)> {
        let shapes: Vec<Vec<usize>> = names.iter().map(|i| self.dims(i).expect("checked")).collect();
        let first = shapes.first().cloned().ok_or_else(|| bad(at, "an operator without an input"))?;
        let misfit = || SplitError::bad_input(at, format!("operands of the shapes {shapes:?}"));
        if let (Some(p), 2) = (Pair::of(&n.op), names.len()) {
            return Ok((Kind::Pair(p), broadcast(&shapes[0], &shapes[1]).ok_or_else(misfit)?, 2));
        }
        if let Some(o) = One::of(&n.op) {
            return Ok((Kind::One(o), first, 1));
        }
        let rank = first.len();
        let row_only = |k: usize| if k == 0 { Err(bad(at, "it works along the rows")) } else { Ok(k) };
        match n.op.as_str() {
            "Cast" if n.int("to", 1)? == 1 => Ok((Kind::One(One::Identity), first, 1)),
            "Max" | "Min" if names.len() == 1 => Ok((Kind::One(One::Identity), first, 1)),
            "Where" => {
                let dims = broadcast(&shapes[1], &shapes[2]).and_then(|d| broadcast(&d, &shapes[0])).ok_or_else(misfit)?;
                Ok((Kind::Where, dims, 3))
            }
            "MatMul" | "Gemm" => {
                let gemm = n.op == "Gemm";
                let transposed = gemm && n.int("transB", 0)? != 0;
                if (gemm && n.int("transA", 0)? != 0) || !self.is_constant(&names[1]) || shapes[1].len() != 2 || rank < 2 {
                    return Err(bad(at, "only a product of the rows with a constant matrix is read"));
                }
                let (k, m) = if transposed { (shapes[1][1], shapes[1][0]) } else { (shapes[1][0], shapes[1][1]) };
                if first[rank - 1] != k || k == 0 {
                    return Err(misfit());
                }
                let mut dims = first;
                dims[rank - 1] = m;
                if names.len() == 3 && broadcast(&dims, &shapes[2]).as_ref() != Some(&dims) {
                    return Err(misfit());
                }
                let (scale, offset) = if gemm { (n.float("alpha", 1.0)? as f32, n.float("beta", 1.0)? as f32) } else { (1.0, 1.0) };
                Ok((Kind::Product { transposed, scale, offset }, dims, names.len()))
            }
            "Concat" => {
                let k = row_only(axis(at, n.int("axis", 0)?, rank)?)?;
                let mut dims = first.clone();
                dims[k] = 0;
                for s in &shapes {
                    if s.len() != rank || (0..rank).any(|j| j != k && s[j] != first[j]) {
                        return Err(misfit());
                    }
                    dims[k] += s[k];
                }
                Ok((Kind::Join { axis: k }, dims, names.len()))
            }
            "ReduceSum" | "ReduceMean" | "ReduceSumSquare" => {
                let axes = match (names.get(1), n.attrs.get("axes")) {
                    (Some(a), _) => self.whole(at, a)?,
                    (None, Some(Attr::Ints(a))) => a.clone(),
                    _ => return Err(bad(at, "it works along the rows")),
                };
                let axes: Vec<usize> = axes.into_iter().map(|a| axis(at, a, rank).and_then(row_only)).collect::<SplitResult<_>>()?;
                let keep = n.int("keepdims", 1)? != 0;
                let how = match n.op.as_str() {
                    "ReduceSum" => Fold::Sum,
                    "ReduceMean" => Fold::Mean,
                    _ => Fold::SumSquare,
                };
                let dims = first.iter().enumerate().filter(|(k, _)| keep || !axes.contains(k)).map(|(k, &d)| if axes.contains(&k) { 1 } else { d }).collect();
                Ok((Kind::Fold { how, axes, keep }, dims, 1))
            }
            "LayerNormalization" => {
                if axis(at, n.int("axis", -1)?, rank)? != rank - 1 || n.outputs[1..].iter().any(|o| !o.is_empty()) {
                    return Err(bad(at, "only the normalisation over the last axis, with one result, is read"));
                }
                Ok((Kind::Normalise { epsilon: n.float("epsilon", 1e-5)? as f32 }, first, names.len()))
            }
            "Reshape" | "Squeeze" | "Unsqueeze" | "Flatten" => {
                let count: usize = first.iter().product();
                let dims: Vec<usize> = match n.op.as_str() {
                    "Reshape" => {
                        let want = self.whole(at, &names[1])?;
                        let mut dims: Vec<usize> = Vec::new();
                        for (k, &d) in want.iter().enumerate() {
                            dims.push(match d {
                                0 => *first.get(k).ok_or_else(misfit)?,
                                -1 => 0,
                                d => usize::try_from(d).map_err(|_| misfit())?,
                            });
                        }
                        let known: usize = dims.iter().zip(&want).filter(|(_, &w)| w != -1).map(|(&d, _)| d).product();
                        for (d, &w) in dims.iter_mut().zip(&want) {
                            if w == -1 {
                                *d = count / known.max(1);
                            }
                        }
                        dims
                    }
                    "Flatten" if n.int("axis", 1)? == 1 => vec![first[0], first[1..].iter().product()],
                    "Flatten" => return Err(bad(at, "it joins the rows")),
                    op => {
                        let axes = match (names.get(1), n.attrs.get("axes")) {
                            (Some(a), _) => self.whole(at, a)?,
                            (None, Some(Attr::Ints(a))) => a.clone(),
                            _ => return Err(bad(at, "its axes must be given")),
                        };
                        let new_rank = if op == "Squeeze" { rank } else { rank + axes.len() };
                        let axes: Vec<usize> = axes.into_iter().map(|a| axis(at, a, new_rank).and_then(row_only)).collect::<SplitResult<_>>()?;
                        if op == "Squeeze" {
                            first.iter().enumerate().filter(|(k, _)| !axes.contains(k)).map(|(_, &d)| d).collect()
                        } else {
                            let mut rest = first.iter();
                            (0..new_rank).map(|k| if axes.contains(&k) { 1 } else { *rest.next().expect("as many axes as before") }).collect()
                        }
                    }
                };
                if dims.first() != Some(&first[0]) || dims.iter().product::<usize>() != count {
                    return Err(bad(at, format!("the shape {first:?} becomes {dims:?}: the rows do not stay the rows")));
                }
                Ok((Kind::Shape { row: dims[1..].to_vec() }, dims, 1))
            }
            op => Err(bad(at, format!("the operator {op} is not read in a row-by-row model"))),
        }
    }

    /// The result of a node that reads constants only, unless it is large and has rows (then it stays in the
    /// program and every worker computes its own rows of it).
    fn constant_result(&mut self, n: &Node, names: &[String]) -> SplitResult<Option<Block>> {
        let at = n.at();
        if n.op == "Constant" {
            return match n.attrs.get("value") {
                Some(Attr::Tensor(t)) => Ok(Some(block_of(t))),
                _ => match (n.attrs.get("value_float"), n.attrs.get("value_int"), n.attrs.get("value_ints"), n.attrs.get("value_floats")) {
                    (Some(Attr::Float(v)), ..) => Ok(Some(Block { dims: vec![], data: vec![*v as f32] })),
                    (_, Some(Attr::Int(v)), ..) => Ok(Some(Block { dims: vec![], data: vec![*v as f32] })),
                    (_, _, Some(Attr::Ints(v)), _) => Ok(Some(Block { dims: vec![v.len()], data: v.iter().map(|&v| v as f32).collect() })),
                    (.., Some(Attr::Floats(v))) => Ok(Some(Block { dims: vec![v.len()], data: v.iter().map(|&v| v as f32).collect() })),
                    _ => Err(bad(&at, "a constant of another kind")),
                },
            };
        }
        for name in names {
            if !self.is_constant(name) {
                return Ok(None);
            }
        }
        if n.op == "ConstantOfShape" {
            let dims: Vec<usize> = self.whole(&at, &names[0])?.into_iter().map(|d| d as usize).collect();
            let v = match n.attrs.get("value") {
                Some(Attr::Tensor(t)) if t.data.len() == 1 => t.data[0] as f32,
                _ => 0.0,
            };
            let count = dims.iter().product();
            return Ok(Some(Block { dims, data: vec![v; count] }));
        }
        let shapes: Vec<Vec<usize>> = names.iter().map(|i| self.dims(i).expect("a constant")).collect();
        let large = |d: &Vec<usize>| d.len() >= 2 && d[0] > 1 && d.iter().product::<usize>() > 1 << 16;
        if matches!(n.op.as_str(), "Gather" | "ScatterND") || shapes.iter().any(large) {
            return Ok(None);
        }
        if n.op == "Unsqueeze" || n.op == "Reshape" {
            // small constants may gain axes in front
            let c = self.constant(&names[0]).expect("a constant").clone();
            let axes = if names.len() > 1 { self.whole(&at, &names[1])? } else if let Some(Attr::Ints(a)) = n.attrs.get("axes") { a.clone() } else { return Ok(None) };
            let count = c.data.len();
            let dims: Vec<usize> = if n.op == "Reshape" {
                let known: i64 = axes.iter().filter(|&&d| d > 0).product();
                axes.iter().enumerate().map(|(k, &d)| match d { 0 => c.dims.get(k).copied().unwrap_or(1), -1 => count / known.max(1) as usize, d => d as usize }).collect()
            } else {
                let rank = c.dims.len() + axes.len();
                let axes: Vec<usize> = axes.iter().map(|&a| axis(&at, a, rank)).collect::<SplitResult<_>>()?;
                let mut rest = c.dims.iter();
                (0..rank).map(|k| if axes.contains(&k) { 1 } else { *rest.next().expect("as many axes as before") }).collect()
            };
            if dims.iter().product::<usize>() != count {
                return Err(SplitError::bad_input(&at, format!("{count} numbers do not fill the shape {dims:?}")));
            }
            return Ok(Some(Block { dims, data: c.data }));
        }
        let (kind, _, used) = match self.by_rows(n, &at, names) {
            Ok(k) => k,
            Err(e) if n.op == "Cast" => {
                // whole numbers and truth values are kept as 32-bit numbers
                let to = n.int("to", 1)?;
                let c = self.constant(&names[0]).ok_or(e)?;
                let f = |v: f32| match to {
                    9 => f32::from(u8::from(v != 0.0)),
                    6 | 7 => libm::truncf(v),
                    _ => v,
                };
                return Ok(Some(Block { dims: c.dims.clone(), data: c.data.iter().map(|&v| f(v)).collect() }));
            }
            Err(e) => return Err(e),
        };
        let held: Vec<Block> = names[..used].iter().map(|i| self.placed.get(i).map(|&k| self.constants[k].clone()).or_else(|| self.held.get(i).cloned()).expect("a constant")).collect();
        Ok(Some(eval(&kind, &held.iter().collect::<Vec<_>>())))
    }

    /// Numbers the sets of rows and says what each stands for.
    fn finish(self, inputs: usize, outputs: &[String]) -> SplitResult<Program> {
        let Reader { values, set, row, union, ops, constants, .. } = self;
        let outputs: Vec<usize> = outputs.iter().map(|o| values.get(o).copied().ok_or_else(|| bad(o, "this output does not depend on the input"))).collect::<SplitResult<_>>()?;
        // only what an output needs
        let mut needed = vec![false; set.len()];
        outputs.iter().for_each(|&o| needed[o] = true);
        for o in ops.iter().rev() {
            if needed[o.out] {
                for i in &o.inputs {
                    if let Operand::Value(v) = i {
                        needed[*v] = true;
                    }
                }
            }
        }
        let ops: Vec<Op> = ops.into_iter().filter(|o| needed[o.out]).collect();
        let mut number: BTreeMap<usize, usize> = BTreeMap::new();
        let mut rows = Vec::new();
        let mut value_space = vec![usize::MAX; set.len()];
        // vertices of the inputs first, then in the order of the operations; the vertices a list reads before its edges
        for v in (0..inputs).chain(ops.iter().map(|o| o.out)) {
            let root = union.find(set[v]);
            value_space[v] = *number.entry(root).or_insert_with(|| {
                rows.push(union.rows[root]);
                rows.len() - 1
            });
        }
        let mut into: Vec<Option<(usize, Arc<Vec<u32>>)>> = vec![None; rows.len()];
        let mut reads: Vec<Vec<(usize, Arc<Vec<u32>>)>> = vec![Vec::new(); rows.len()];
        let (mut vertices, mut edges) = (vec![false; rows.len()], vec![false; rows.len()]);
        (0..inputs).chain(outputs.iter().copied()).for_each(|v| vertices[value_space[v]] = true);
        for o in &ops {
            match (&o.kind, &o.inputs[0]) {
                (Kind::Gather { list }, from) => {
                    let e = value_space[o.out];
                    edges[e] = true;
                    if let Operand::Value(v) = from {
                        let s = value_space[*v];
                        vertices[s] = true;
                        if !reads[e].iter().any(|(t, l)| *t == s && Arc::ptr_eq(l, list)) {
                            reads[e].push((s, list.clone()));
                        }
                    }
                }
                (Kind::Scatter { list }, Operand::Value(v)) => {
                    let (e, s) = (value_space[*v], value_space[o.out]);
                    edges[e] = true;
                    vertices[s] = true;
                    match &into[e] {
                        None => into[e] = Some((s, list.clone())),
                        Some((t, l)) if *t == s && Arc::ptr_eq(l, list) => {}
                        Some(_) => return Err(bad(&o.at, "the same edges are added up at two different lists of vertices")),
                    }
                }
                (Kind::Scatter { .. }, _) => return Err(bad(&o.at, "it adds up constants")),
                _ => {}
            }
        }
        let mut spaces = Vec::with_capacity(rows.len());
        for (s, &rows) in rows.iter().enumerate() {
            let kind = match (vertices[s], edges[s], into[s].take()) {
                (true, false, None) => Rows::Vertices,
                (false, _, Some((into, to))) => Rows::Edges { into, to, reads: core::mem::take(&mut reads[s]) },
                _ => return Err(bad("the graph", format!("a set of {rows} rows is neither one of vertices nor one of edges that are added up at vertices"))),
            };
            spaces.push(Space { rows, kind });
        }
        if ops.iter().all(|o| !matches!(o.kind, Kind::Scatter { .. })) {
            return Err(bad("the graph", "no edges are added up at vertices"));
        }
        // the last reader of every value
        let mut last: BTreeMap<usize, usize> = BTreeMap::new();
        for (k, o) in ops.iter().enumerate() {
            last.entry(o.out).or_insert(k);
            for i in &o.inputs {
                if let Operand::Value(v) = i {
                    last.insert(*v, k);
                }
            }
        }
        let mut drop_after = vec![Vec::new(); ops.len()];
        for (v, k) in last {
            if !outputs.contains(&v) {
                drop_after[k].push(v);
            }
        }
        Ok(Program { spaces, value_space, value_row: row, constants, ops, inputs, outputs, files: Vec::new(), drop_after })
    }
}

/// The rows one worker computes, per space, in increasing order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub rows: Vec<Vec<u32>>,
}

/// How the rows are divided: one share per small model, and the edges of the global model. Every vertex is in one
/// share; an edge is in the share of the vertex it goes to, or the global model's.
#[derive(Clone, Debug, PartialEq)]
pub struct Division {
    pub parts: Vec<Share>,
    /// The edges the global model computes, per space; it holds no vertex.
    pub global: Option<Share>,
    pub sending: Sending,
    /// The parts whose outputs a solver gives, each at most once.
    pub solved: Vec<Solved>,
}

/// A part whose outputs come from one step of a linear solver instead of the network. Its worker goes on computing the
/// network for those of its rows that the other workers' values depend on ([`strip`]), so what it sends them is what it would have
/// sent without the solver.
#[derive(Clone, Debug, PartialEq)]
pub struct Solved {
    pub part: usize,
    /// The set of vertices of the inputs and outputs: a vertex is a place of the solver.
    pub space: usize,
    /// Per value of a place the number of the model it is read from: `value = factor x number + offset`.
    pub reads: Vec<Number>,
    /// Per value of a place the number of the model it becomes, and whether that number is the value's change in the step
    /// (then it has no offset).
    pub writes: Vec<(Number, bool)>,
    /// Per vertex of the part, in the order of its rows, and per value: the constant and the terms `(vertex, value,
    /// coefficient)` of the solver's step.
    pub step: Vec<(f64, Vec<(u32, usize, f64)>)>,
}

/// A column of an input or an output of the model, and the units it is in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Number {
    /// The input's or the output's number, and the column in its rows.
    pub of: usize,
    pub column: usize,
    pub factor: f64,
    pub offset: f64,
}

impl Solved {
    /// The vertices outside the part that the solver reads, by the part that holds them.
    pub fn needs(&self, d: &Division) -> BTreeMap<usize, BTreeSet<u32>> {
        let own = &d.parts[self.part].rows[self.space];
        let mut out: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
        for v in self.step.iter().flat_map(|(_, terms)| terms).map(|t| t.0) {
            if own.binary_search(&v).is_err() {
                let holder = d.parts.iter().position(|s| s.rows[self.space].binary_search(&v).is_ok()).expect("every vertex is in a part");
                out.entry(holder).or_default().insert(v);
            }
        }
        out
    }

    /// The solver's values at some vertices, from the model's inputs.
    fn values(&self, inputs: &[Block], rows: impl Iterator<Item = u32>) -> Vec<f32> {
        rows.flat_map(|r| self.reads.iter().map(move |n| (r, n)))
            .map(|(r, n)| {
                let x = &inputs[n.of];
                (n.factor * f64::from(x.data[r as usize * x.width() + n.column]) + n.offset) as f32
            })
            .collect()
    }

    /// The model's outputs at the part's vertices `own`, from the solver's values at `vertices` (`values`, place by
    /// place).
    fn outputs(&self, p: &Program, own: &[u32], vertices: &BTreeMap<u32, usize>, values: &[f32]) -> Vec<Block> {
        let n = self.reads.len();
        let at = |v: u32, value: usize| f64::from(values[vertices[&v] * n + value]);
        let mut out: Vec<Block> = p
            .outputs
            .iter()
            .map(|&v| {
                let mut dims = vec![own.len()];
                dims.extend(&p.value_row[v]);
                Block { data: vec![0.0; dims.iter().product()], dims }
            })
            .collect();
        for (k, &v) in own.iter().enumerate() {
            for (value, (number, change)) in self.writes.iter().enumerate() {
                let (constant, terms) = &self.step[k * n + value];
                let next = terms.iter().fold(*constant, |sum, &(from, c, a)| sum + a * at(from, c));
                let y = if *change { (next - at(v, value)) / number.factor } else { (next - number.offset) / number.factor };
                let o = &mut out[number.of];
                let width = o.width();
                o.data[k * width + number.column] = y as f32;
            }
        }
        out
    }
}

/// The rows of every value that the worker of part `part` has to compute so that every other worker gets the values it
/// would get if the part computed the whole network: found backwards from what it sends. Without other rounds than those that
/// exchange ([`Sending::is_full`]).
pub fn strip(p: &Program, d: &Division, part: usize) -> SplitResult<Vec<Vec<u32>>> {
    Ok(strip_of(p, d, &exchanges(p, d)?, part))
}

fn strip_of(p: &Program, d: &Division, x: &BTreeMap<usize, Arc<Exchange>>, part: usize) -> Vec<Vec<u32>> {
    let share = &d.parts[part];
    let mut needed: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); p.value_space.len()];
    for (k, o) in p.ops.iter().enumerate().rev() {
        let rows = core::mem::take(&mut needed[o.out]);
        match (&o.kind, o.inputs[0]) {
            (Kind::Gather { list }, Operand::Value(v)) => {
                let own = &share.rows[p.value_space[v]];
                needed[v].extend(rows.iter().map(|&e| list[e as usize]).filter(|r| own.binary_search(r).is_ok()));
                // what the others read of it, with this gathering or a later one
                for (_, at) in x.get(&k).iter().flat_map(|x| &x.messages).filter(|((from, _), _)| *from == part) {
                    needed[v].extend(at.iter().map(|&a| own[a as usize]));
                }
            }
            (Kind::Scatter { list }, Operand::Value(v)) => needed[v].extend(share.rows[p.value_space[v]].iter().copied().filter(|&e| rows.contains(&list[e as usize]))),
            _ => {
                for i in &o.inputs {
                    if let Operand::Value(v) = i {
                        needed[*v].extend(rows.iter().copied());
                    }
                }
            }
        }
        needed[o.out] = rows;
    }
    needed.into_iter().map(|s| s.into_iter().collect()).collect()
}

/// The work of part `part` in the network when it computes `rows` of every value, and when it computes all of its own:
/// multiplications of matrix products and single results, as [`Program::work_per_row`] counts them.
pub fn strip_work(p: &Program, d: &Division, part: usize, rows: &[Vec<u32>]) -> (u64, u64) {
    p.ops.iter().fold((0, 0), |(some, all), o| {
        let work = p.work_of(o);
        (some + work * rows[o.out].len() as u64, all + work * d.parts[part].rows[p.value_space[o.out]].len() as u64)
    })
}

/// How often the workers send each other values in the rounds inside one set of vertices (on the mesh), and in which
/// format. The rounds are counted from 1, and every `n`-th exchanges in the rounds 1, 1 + n, 1 + 2n, ... In the others a
/// worker goes on with what it received last. Exchanges between two sets of vertices are never left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sending {
    /// The small models get their neighbours' vertices every so many rounds.
    pub neighbors: u64,
    /// The global model gets the vertices at its edges, and the small models its sums, every so many rounds. It computes
    /// its edges in every round.
    pub global: u64,
    /// Every number is sent in 16-bit floating point ([`crate::num::to_half`]) instead of 32 bits. A worker's own
    /// values are not rounded.
    pub half: bool,
}

impl Default for Sending {
    fn default() -> Self {
        Sending { neighbors: 1, global: 1, half: false }
    }
}

impl Sending {
    /// Whether the model is computed as it is, but for the order of the sums.
    pub fn is_full(&self) -> bool {
        *self == Sending::default()
    }

    /// Bytes of one number that is sent.
    pub fn number_bytes(&self) -> u64 {
        if self.half { 2 } else { 4 }
    }

    fn due(round: Option<&Round>, every: u64) -> bool {
        round.is_none_or(|r| (r.number - 1) % every == 0)
    }
}

/// What was sent in one run: `(from part, to part, numbers)` between small models, and per part the numbers sent to
/// the global model (summaries) and received from it (corrections).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sent {
    pub between: BTreeMap<(usize, usize), u64>,
    pub summaries: BTreeMap<usize, u64>,
    pub corrections: BTreeMap<usize, u64>,
    /// The numbers between small models by the edges they are for: the edge space.
    pub by_edges: BTreeMap<usize, u64>,
    /// The numbers that were beyond the range of the format they were sent in (counted by who sends them).
    pub clipped: u64,
}

impl Sent {
    fn add(&mut self, other: Sent) {
        fn all<K: Ord>(to: &mut BTreeMap<K, u64>, from: BTreeMap<K, u64>) {
            from.into_iter().for_each(|(k, n)| *to.entry(k).or_default() += n);
        }
        all(&mut self.between, other.between);
        all(&mut self.summaries, other.summaries);
        all(&mut self.corrections, other.corrections);
        all(&mut self.by_edges, other.by_edges);
        self.clipped += other.clipped;
    }
}

/// The rows of each worker that another worker reads at one gathering, in the order they are sent.
struct Exchange {
    /// The first of the edge spaces it is for.
    edges: usize,
    /// `(from, to)` and the positions in the sender's own rows.
    messages: Vec<((usize, usize), Vec<u32>)>,
    /// Per worker, the numbers of the rows it receives, in the order of the messages to it.
    received: Vec<Vec<u32>>,
}

impl Division {
    /// All rows in one share: the model on one device.
    pub fn single(p: &Program) -> Division {
        Division { parts: vec![Share { rows: p.spaces.iter().map(|s| (0..s.rows as u32).collect()).collect() }], global: None, sending: Sending::default(), solved: Vec::new() }
    }

    fn workers(&self) -> Vec<&Share> {
        self.parts.iter().chain(&self.global).collect()
    }
}

/// For every operation that is the first to gather a vertex value: what the workers send each other for it and
/// every later gathering of the same value.
fn exchanges(p: &Program, d: &Division) -> SplitResult<BTreeMap<usize, Arc<Exchange>>> {
    let workers = d.workers();
    // by value: the operation that gathers it first, and every list it is gathered with
    let mut by_value: BTreeMap<usize, (usize, Vec<(usize, Arc<Vec<u32>>)>)> = BTreeMap::new();
    for (k, o) in p.ops.iter().enumerate() {
        if let (Kind::Gather { list }, Operand::Value(v)) = (&o.kind, o.inputs[0]) {
            by_value.entry(v).or_insert_with(|| (k, Vec::new())).1.push((p.value_space[o.out], list.clone()));
        }
    }
    let mut holder: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
    type Lists = Vec<(usize, *const Vec<u32>)>;
    let mut made: Vec<(usize, Lists, Arc<Exchange>)> = Vec::new();
    let mut out = BTreeMap::new();
    for (v, (first, lists)) in by_value {
        let space = p.value_space[v];
        let key: Vec<(usize, *const Vec<u32>)> = lists.iter().map(|(e, l)| (*e, Arc::as_ptr(l))).collect();
        if let Some((.., same)) = made.iter().find(|(s, k, _)| *s == space && *k == key) {
            out.insert(first, same.clone());
            continue;
        }
        // which worker holds a vertex, and at which position
        let held = holder.entry(space).or_insert_with(|| {
            let mut h = vec![(u32::MAX, 0); p.spaces[space].rows];
            for (w, share) in workers.iter().enumerate() {
                for (at, &r) in share.rows[space].iter().enumerate() {
                    h[r as usize] = (w as u32, at as u32);
                }
            }
            h
        });
        if held.iter().any(|h| h.0 == u32::MAX) {
            return Err(SplitError::plan_invalid("REQ-SN-5", "parts", "a vertex is in no part"));
        }
        let mut x = Exchange { edges: lists[0].0, messages: Vec::new(), received: vec![Vec::new(); workers.len()] };
        for (to, share) in workers.iter().enumerate() {
            let mut need: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
            for (e, list) in &lists {
                for &edge in &share.rows[*e] {
                    let r = list[edge as usize];
                    let from = held[r as usize].0;
                    if from as usize != to {
                        need.entry(from).or_default().insert(r);
                    }
                }
            }
            for (from, rows) in need {
                x.messages.push(((from as usize, to), rows.iter().map(|&r| held[r as usize].1).collect()));
                x.received[to].extend(rows);
            }
        }
        let x = Arc::new(x);
        made.push((space, key, x.clone()));
        out.insert(first, x);
    }
    Ok(out)
}

/// A round of message passing inside one set of vertices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Round {
    /// The edge space with the same lists of vertices that comes first: rounds with rows of their own are rounds of
    /// the same edges.
    edges: usize,
    /// From 1.
    number: u64,
    /// The how manieth exchange of this round it is.
    at: usize,
}

/// The rounds inside sets of vertices, by the operations that gather a value first (`x`: [`exchanges`]) and those that add
/// up. Empty when every round exchanges. `E_MODE_UNSUPPORTED` when not every round is one exchange of the same values and one sum.
fn rounds_inside(p: &Program, d: &Division, x: &BTreeMap<usize, Arc<Exchange>>) -> SplitResult<BTreeMap<usize, Round>> {
    let mut out = BTreeMap::new();
    if d.sending.neighbors == 1 && d.sending.global == 1 {
        return Ok(out);
    }
    // the edges inside one set, by their lists
    type Lists<'a> = (usize, *const Vec<u32>, Vec<(usize, *const Vec<u32>)>);
    let mut first: Vec<(Lists<'_>, usize)> = Vec::new();
    let mut inside: BTreeMap<usize, usize> = BTreeMap::new();
    for e in p.edge_spaces() {
        let Rows::Edges { into, to, reads } = &p.spaces[e].kind else { unreachable!("an edge space") };
        if !reads.iter().any(|(r, l)| r == into && !Arc::ptr_eq(l, to)) || reads.iter().any(|(r, _)| r != into) {
            continue;
        }
        let key = (*into, Arc::as_ptr(to), reads.iter().map(|(v, l)| (*v, Arc::as_ptr(l))).collect());
        let known = first.iter().find(|(k, _)| *k == key).map(|k| k.1);
        inside.insert(e, known.unwrap_or(e));
        if known.is_none() {
            first.push((key, e));
        }
    }
    let unlike = |o: &Op| SplitError::mode_unsupported("exchange_every", format!("{}: with fewer exchanges every round on the mesh must read the same kind of values and add up once, so that the last ones can be used again", o.at));
    // per set of edges: the round, how many exchanges it has had, and what the first round exchanged and added up
    let mut state: BTreeMap<usize, (u64, usize)> = BTreeMap::new();
    let mut read: BTreeMap<usize, Vec<(&[usize], &[Vec<u32>])>> = BTreeMap::new();
    let mut summed: BTreeMap<usize, &[usize]> = BTreeMap::new();
    for (k, o) in p.ops.iter().enumerate() {
        match (&o.kind, o.inputs[0]) {
            (Kind::Gather { .. }, Operand::Value(v)) if x.contains_key(&k) => {
                // the sets of edges that read this value
                let readers: BTreeSet<Option<usize>> = p.ops.iter().filter(|o| matches!((&o.kind, o.inputs[0]), (Kind::Gather { .. }, Operand::Value(w)) if w == v)).map(|o| inside.get(&p.value_space[o.out]).copied()).collect();
                let (1, Some(Some(e))) = (readers.len(), readers.first()) else { continue };
                let (number, at) = state.entry(*e).or_insert((1, 0));
                let what = (&p.value_row[v][..], &x[&k].received[..]);
                let of_first = read.entry(*e).or_default();
                if *number == 1 {
                    of_first.push(what);
                } else if of_first.get(*at) != Some(&what) {
                    return Err(unlike(o));
                }
                out.insert(k, Round { edges: *e, number: *number, at: *at });
                *at += 1;
            }
            (Kind::Scatter { .. }, Operand::Value(v)) => {
                let Some(&e) = inside.get(&p.value_space[v]) else { continue };
                let (number, at) = state.entry(e).or_insert((1, 0));
                if *at == 0 || read.get(&e).map(Vec::len) != Some(*at) || **summed.entry(e).or_insert(&p.value_row[o.out]) != p.value_row[o.out] {
                    return Err(unlike(o));
                }
                out.insert(k, Round { edges: e, number: *number, at: 0 });
                (*number, *at) = (*number + 1, 0);
            }
            _ => {}
        }
    }
    Ok(out)
}

/// What [`run`] may leave out, to see what it does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// The small models take every correction as zero.
    pub without_corrections: bool,
}

/// Every pair of parts that exchange values, and every part that exchanges with the global model, with the numbers
/// of one run, without running.
pub fn planned(p: &Program, d: &Division) -> SplitResult<Sent> {
    let mut sent = Sent::default();
    let global = d.global.as_ref().map(|_| d.parts.len());
    let x = exchanges(p, d)?;
    let rounds = rounds_inside(p, d, &x)?;
    // the solvers' own values from their neighbours, once per use
    for s in &d.solved {
        for (from, rows) in s.needs(d) {
            *sent.between.entry((from, s.part)).or_default() += (rows.len() * s.reads.len()) as u64;
        }
    }
    for (k, o) in p.ops.iter().enumerate() {
        if let (Some(x), Operand::Value(v)) = (x.get(&k), o.inputs[0]) {
            let width = p.value_row[v].iter().product::<usize>() as u64;
            for ((from, to), rows) in &x.messages {
                let n = rows.len() as u64 * width;
                if Some(*to) == global {
                    if Sending::due(rounds.get(&k), d.sending.global) {
                        *sent.summaries.entry(*from).or_default() += n;
                    }
                } else if Sending::due(rounds.get(&k), d.sending.neighbors) {
                    *sent.between.entry((*from, *to)).or_default() += n;
                    *sent.by_edges.entry(x.edges).or_default() += n;
                }
            }
        }
        if let (Kind::Scatter { list }, Some(share), Operand::Value(v), true) = (&o.kind, &d.global, o.inputs[0], Sending::due(rounds.get(&k), d.sending.global)) {
            let width = p.value_row[o.out].iter().product::<usize>() as u64;
            for (part, rows) in corrected(p, d, share, list, p.value_space[v], p.value_space[o.out]) {
                *sent.corrections.entry(part).or_default() += rows.len() as u64 * width;
            }
        }
    }
    Ok(sent)
}

/// The vertices the global model's edges of one space go to, by the part that holds them.
fn corrected(p: &Program, d: &Division, share: &Share, list: &[u32], edges: usize, vertices: usize) -> Vec<(usize, Vec<u32>)> {
    let to: BTreeSet<u32> = share.rows[edges].iter().map(|&e| list[e as usize]).collect();
    if to.is_empty() {
        return Vec::new();
    }
    debug_assert!(p.spaces[vertices].kind == Rows::Vertices);
    d.parts.iter().enumerate().map(|(k, s)| (k, to.iter().copied().filter(|r| s.rows[vertices].binary_search(r).is_ok()).collect::<Vec<u32>>())).filter(|(_, l)| !l.is_empty()).collect()
}

/// Numbers on their way between two workers, in the format they are sent in.
enum Message {
    Single(Vec<f32>),
    Half(Vec<u16>),
}

impl Message {
    fn bytes(&self) -> u64 {
        match self {
            Message::Single(v) => core::mem::size_of_val(&v[..]) as u64,
            Message::Half(v) => core::mem::size_of_val(&v[..]) as u64,
        }
    }

    fn read(self) -> Vec<f32> {
        match self {
            Message::Single(v) => v,
            Message::Half(v) => v.into_iter().map(crate::num::from_half).collect(),
        }
    }
}
/// The two ends of a channel, by the worker at the other end.
type Outgoing = BTreeMap<usize, mpsc::Sender<Message>>;
type Incoming = BTreeMap<usize, mpsc::Receiver<Message>>;

/// Runs the program with the rows divided as `division` says: one thread per small model and one for the global
/// model, which hold their own rows and get everything else as messages. `inputs` are whole; the result holds the
/// whole outputs and what was sent.
pub fn run(p: &Program, division: &Division, inputs: &[Block], options: Options) -> SplitResult<(Vec<Block>, Sent)> {
    run_late(p, division, inputs, options, None)
}

/// [`run`] in which, with `late`, every worker goes on with the newest messages that have arrived
/// ([`crate::sn::mailbox`]); the global model is the last worker.
pub fn run_late(p: &Program, division: &Division, inputs: &[Block], options: Options, late: Option<&Mailboxes<f32>>) -> SplitResult<(Vec<Block>, Sent)> {
    if inputs.len() != p.inputs {
        return Err(SplitError::bad_input("input", format!("{} inputs; the model has {}", inputs.len(), p.inputs)));
    }
    for (v, x) in inputs.iter().enumerate() {
        if x.dims.first() != Some(&p.spaces[p.value_space[v]].rows) || x.dims[1..] != p.value_row[v][..] || x.data.len() != x.dims.iter().product::<usize>() {
            return Err(SplitError::bad_input("input", format!("input {v} has the shape {:?}; the model needs {} rows of {:?}", x.dims, p.spaces[p.value_space[v]].rows, p.value_row[v])));
        }
    }
    let x = exchanges(p, division)?;
    let rounds = rounds_inside(p, division, &x)?;
    let workers = division.workers();
    let count = workers.len();
    if !division.solved.is_empty() && !division.sending.is_full() {
        return Err(SplitError::mode_unsupported("a solver in place of a part", "a conversion that does not exchange everything in every round"));
    }
    let strips: BTreeMap<usize, Vec<Vec<u32>>> = division.solved.iter().map(|s| (s.part, strip_of(p, division, &x, s.part))).collect();
    let mut ends: Vec<(Outgoing, Incoming)> = (0..count).map(|_| (BTreeMap::new(), BTreeMap::new())).collect();
    for from in 0..count {
        for to in (0..count).filter(|&to| to != from) {
            let (tx, rx) = mpsc::channel();
            ends[from].0.insert(to, tx);
            ends[to].1.insert(from, rx);
        }
    }
    let results: Vec<SplitResult<(Vec<Block>, Sent)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ends
            .into_iter()
            .enumerate()
            .map(|(w, (out, inc))| {
                let (x, workers, rounds, some) = (&x, &workers, &rounds, strips.get(&w));
                scope.spawn(move || Worker { p, division, me: w, share: workers[w], some, x, rounds, out, inc, options, sent: Sent::default(), last: BTreeMap::new(), late, exchange: 0, numbers: BTreeMap::new() }.run(inputs))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(stopped()))).collect()
    });
    let mut whole: Vec<Block> = p
        .outputs
        .iter()
        .map(|&v| {
            let mut dims = vec![p.spaces[p.value_space[v]].rows];
            dims.extend(&p.value_row[v]);
            Block { data: vec![0.0; dims.iter().product()], dims }
        })
        .collect();
    let mut sent = Sent::default();
    // a worker that failed makes the others stop: its own error is the one to report
    let mut failed = None;
    for (w, r) in results.into_iter().enumerate() {
        match r {
            Ok((outputs, s)) => {
                for ((&v, all), own) in p.outputs.iter().zip(whole.iter_mut()).zip(&outputs) {
                    let width = own.width();
                    for (k, &r) in workers[w].rows[p.value_space[v]].iter().enumerate() {
                        all.data[r as usize * width..(r as usize + 1) * width].copy_from_slice(&own.data[k * width..(k + 1) * width]);
                    }
                }
                sent.add(s);
            }
            Err(e) if failed.as_ref().is_none_or(|f: &SplitError| *f == stopped()) => failed = Some(e),
            Err(_) => {}
        }
    }
    match failed {
        Some(e) => Err(e),
        None => Ok((whole, sent)),
    }
}

fn stopped() -> SplitError {
    SplitError::plan_invalid("REQ-EXC-2", "interfaces", "a part stopped before the run ended")
}

struct Worker<'a> {
    p: &'a Program,
    division: &'a Division,
    me: usize,
    share: &'a Share,
    /// The rows of every value that are computed, where it is not the whole share ([`strip`]).
    some: Option<&'a Vec<Vec<u32>>>,
    x: &'a BTreeMap<usize, Arc<Exchange>>,
    rounds: &'a BTreeMap<usize, Round>,
    out: Outgoing,
    inc: Incoming,
    options: Options,
    sent: Sent,
    /// What was received last, where a later round may use it again: by the edges, the exchange in the round (`None`: a
    /// correction) and the sender.
    last: BTreeMap<(usize, Option<usize>, usize), Vec<f32>>,
    late: Option<&'a Mailboxes<f32>>,
    /// How many exchanges this use has had so far, and how many messages came from every worker.
    exchange: u64,
    numbers: BTreeMap<usize, u32>,
}

impl<'a> Worker<'a> {
    fn is_global(&self) -> bool {
        self.me == self.division.parts.len()
    }

    fn send(&mut self, to: usize, numbers: Vec<f32>) -> SplitResult<()> {
        let message = if self.division.sending.half {
            let sent = &mut self.sent;
            Message::Half(
                numbers
                    .into_iter()
                    .map(|v| {
                        let (bits, clipped) = crate::num::to_half(v);
                        sent.clipped += u64::from(clipped);
                        bits
                    })
                    .collect(),
            )
        } else {
            Message::Single(numbers)
        };
        self.out[&to].send(message).map_err(|_| stopped())
    }

    /// The next `count` numbers from a worker.
    fn receive(&mut self, from: usize, count: usize) -> SplitResult<Vec<f32>> {
        let message = self.inc[&from].recv().map_err(|_| stopped())?;
        if message.bytes() != count as u64 * self.division.sending.number_bytes() {
            return Err(stopped());
        }
        if let Some(m) = self.late {
            let number = self.numbers.entry(from).or_default();
            let which = Which { number: *number, exchange: self.exchange };
            *number += 1;
            return Ok(m.exchange(from, self.me, which, message.read()));
        }
        Ok(message.read())
    }

    /// The numbers of [`Worker::receive`], or in a round without an exchange (`due` is `false`) those that came last.
    fn received(&mut self, round: Option<&Round>, at: Option<usize>, from: usize, count: usize, due: bool) -> SplitResult<Vec<f32>> {
        let key = round.map(|r| (r.edges, at, from));
        if !due {
            return key.and_then(|k| self.last.get(&k)).filter(|v| v.len() == count).cloned().ok_or_else(stopped);
        }
        let numbers = self.receive(from, count)?;
        if let Some(k) = key {
            self.last.insert(k, numbers.clone());
        }
        Ok(numbers)
    }

    /// Whether the values for (or from) a worker are exchanged in this round.
    fn due(&self, round: Option<&Round>, other: usize) -> bool {
        let (sending, global) = (&self.division.sending, self.division.parts.len());
        Sending::due(round, if other == global || self.is_global() { sending.global } else { sending.neighbors })
    }

    /// The rows of a value that this worker computes.
    fn rows(&self, value: usize) -> &'a [u32] {
        match self.some {
            Some(rows) => &rows[value],
            None => &self.share.rows[self.p.value_space[value]],
        }
    }

    /// Sends the solvers of neighbouring parts the physical values they read here, and gives the outputs of this part's own
    /// solver, if it has one.
    fn solve(&mut self, inputs: &[Block]) -> SplitResult<Option<Vec<Block>>> {
        let d = self.division;
        let mut out = None;
        for s in &d.solved {
            let needs = s.needs(d);
            if let Some(rows) = needs.get(&self.me) {
                self.send(s.part, s.values(inputs, rows.iter().copied()))?;
            }
            if s.part == self.me {
                let own = &self.share.rows[s.space];
                let mut vertices: BTreeMap<u32, usize> = own.iter().enumerate().map(|(k, &v)| (v, k)).collect();
                let mut values = s.values(inputs, own.iter().copied());
                for (from, rows) in needs {
                    let numbers = self.receive(from, rows.len() * s.reads.len())?;
                    *self.sent.between.entry((from, self.me)).or_default() += numbers.len() as u64;
                    values.extend(numbers);
                    let first = vertices.len();
                    vertices.extend(rows.into_iter().enumerate().map(|(k, v)| (v, first + k)));
                }
                out = Some(s.outputs(self.p, own, &vertices, &values));
            }
        }
        Ok(out)
    }

    fn run(mut self, inputs: &[Block]) -> SplitResult<(Vec<Block>, Sent)> {
        let p = self.p;
        let solved = self.solve(inputs)?;
        let mut values: Vec<Option<Block>> = vec![None; p.value_space.len()];
        for (v, x) in inputs.iter().enumerate() {
            values[v] = Some(x.rows(self.rows(v)));
        }
        // the rows of vertices received for a value: their numbers and values
        let mut halo: BTreeMap<usize, (Arc<Exchange>, Block)> = BTreeMap::new();
        for (k, o) in p.ops.iter().enumerate() {
            let own = self.rows(o.out);
            let result = match (&o.kind, o.inputs[0]) {
                (Kind::Gather { list }, Operand::PerRow(c)) => p.constants[c].rows(&own.iter().map(|&e| list[e as usize]).collect::<Vec<u32>>()),
                (Kind::Gather { list }, Operand::Value(v)) => {
                    if let Some(x) = self.x.get(&k) {
                        let received = self.exchange(x, self.rounds.get(&k), v, values[v].as_ref().expect("computed before"))?;
                        halo.insert(v, (x.clone(), received));
                    }
                    let mine = values[v].as_ref().expect("computed before");
                    let (x, others) = &halo[&v];
                    self.gather(own, list, self.rows(v), mine, &x.received[self.me], others)
                }
                (Kind::Scatter { list }, Operand::Value(v)) => self.scatter(o, self.rounds.get(&k), list, v, values[v].as_ref().expect("computed before"))?,
                (kind, _) => {
                    let sliced: Vec<Option<Block>> = o.inputs.iter().map(|i| match i {
                        Operand::PerRow(c) => Some(p.constants[*c].rows(own)),
                        // (in a strip a value can be there for more rows than this operation needs)
                        Operand::Value(v) if self.rows(*v).len() != own.len() => {
                            let all = self.rows(*v);
                            let at: Vec<u32> = own.iter().map(|r| all.binary_search(r).expect("what is read is computed") as u32).collect();
                            Some(values[*v].as_ref().expect("computed before").rows(&at))
                        }
                        _ => None,
                    }).collect();
                    let operands: Vec<&Block> = o
                        .inputs
                        .iter()
                        .zip(&sliced)
                        .map(|(i, s)| match (i, s) {
                            (_, Some(s)) => s,
                            (Operand::Value(v), None) => values[*v].as_ref().expect("computed before"),
                            (Operand::Shared(c), _) => &p.constants[*c],
                            (Operand::PerRow(_), None) => unreachable!("sliced"),
                        })
                        .collect();
                    eval(kind, &operands)
                }
            };
            values[o.out] = Some(result);
            for &v in &p.drop_after[k] {
                values[v] = None;
                halo.remove(&v);
            }
        }
        if let Some(outputs) = solved {
            return Ok((outputs, self.sent));
        }
        let outputs = p.outputs.iter().map(|&v| values[v].clone().expect("an output is kept")).collect();
        Ok((outputs, self.sent))
    }

    /// Sends the rows others read and receives the rows this worker reads.
    fn exchange(&mut self, x: &Exchange, round: Option<&Round>, value: usize, mine: &Block) -> SplitResult<Block> {
        let (width, me) = (mine.width(), self.me);
        self.exchange += 1;
        for ((_, to), at) in x.messages.iter().filter(|((from, _), _)| *from == me) {
            if self.due(round, *to) {
                let numbers = match self.some {
                    None => mine.rows(at).data,
                    // (the positions are those in the whole share)
                    Some(_) => {
                        let (all, some) = (&self.share.rows[self.p.value_space[value]], self.rows(value));
                        mine.rows(&at.iter().map(|&a| some.binary_search(&all[a as usize]).expect("what is sent is computed") as u32).collect::<Vec<u32>>()).data
                    }
                };
                self.send(*to, numbers)?;
            }
        }
        let mut data = Vec::with_capacity(x.received[self.me].len() * width);
        for ((from, _), at) in x.messages.iter().filter(|((_, to), _)| *to == me) {
            let due = self.due(round, *from);
            let numbers = self.received(round, round.map(|r| r.at), *from, at.len() * width, due)?;
            // counted by who receives: between small models, or a summary for the global model
            let n = numbers.len() as u64;
            if !due {
                // nothing was sent
            } else if self.is_global() {
                *self.sent.summaries.entry(*from).or_default() += n;
            } else {
                *self.sent.between.entry((*from, self.me)).or_default() += n;
                *self.sent.by_edges.entry(x.edges).or_default() += n;
            }
            data.extend(numbers);
        }
        let mut dims = mine.dims.clone();
        dims[0] = x.received[self.me].len();
        Ok(Block { dims, data })
    }

    fn gather(&self, edges: &[u32], list: &[u32], rows: &[u32], mine: &Block, received: &[u32], others: &Block) -> Block {
        let width = mine.width();
        let at: BTreeMap<u32, usize> = received.iter().enumerate().map(|(k, &r)| (r, k)).collect();
        let mut data = Vec::with_capacity(edges.len() * width);
        for &e in edges {
            let r = list[e as usize];
            data.extend_from_slice(match rows.binary_search(&r) {
                Ok(k) => &mine.data[k * width..(k + 1) * width],
                Err(_) => {
                    let k = at[&r];
                    &others.data[k * width..(k + 1) * width]
                }
            });
        }
        let mut dims = mine.dims.clone();
        dims[0] = edges.len();
        Block { dims, data }
    }

    /// The sums at this worker's vertices: its own edges in increasing order, then the correction. The global
    /// model sends its sums to the parts that hold the vertices and keeps nothing.
    fn scatter(&mut self, o: &Op, round: Option<&Round>, list: &[u32], from: usize, updates: &Block) -> SplitResult<Block> {
        let p = self.p;
        let (edges, vertices) = (p.value_space[from], p.value_space[o.out]);
        let width = updates.width();
        let mut dims = updates.dims.clone();
        let edges_here = self.rows(from);
        let add = |rows: &[u32]| -> SplitResult<Vec<f64>> {
            let mut sums = vec![0.0f64; rows.len() * width];
            for (k, &e) in edges_here.iter().enumerate() {
                let at = match rows.binary_search(&list[e as usize]) {
                    Ok(at) => at,
                    // (in a strip: the edge is kept for its own value, and this sum is not needed)
                    Err(_) if self.some.is_some() => continue,
                    Err(_) => return Err(SplitError::plan_invalid("REQ-SN-5", "parts", format!("edge {e} is not in the part of the vertex it goes to"))),
                };
                for (s, v) in sums[at * width..(at + 1) * width].iter_mut().zip(&updates.data[k * width..(k + 1) * width]) {
                    *s += f64::from(*v);
                }
            }
            Ok(sums)
        };
        let rounded = |sums: Vec<f64>| sums.into_iter().map(|v| v as f32).collect::<Vec<f32>>();
        let Some(global) = &self.division.global else {
            dims[0] = self.rows(o.out).len();
            return Ok(Block { data: rounded(add(self.rows(o.out))?), dims });
        };
        let targets = corrected(p, self.division, global, list, edges, vertices);
        self.exchange += 1;
        let due = Sending::due(round, self.division.sending.global);
        if self.is_global() {
            dims[0] = 0;
            if !due {
                return Ok(Block { dims, data: Vec::new() });
            }
            let mut all: Vec<u32> = targets.iter().flat_map(|(_, r)| r.iter().copied()).collect();
            all.sort_unstable();
            let sums = Block { dims: vec![all.len(), width], data: rounded(add(&all)?) };
            for (part, rows) in targets {
                let at: Vec<u32> = rows.iter().map(|r| all.binary_search(r).expect("collected above") as u32).collect();
                self.send(part, sums.rows(&at).data)?;
            }
            return Ok(Block { dims, data: Vec::new() });
        }
        let rows = self.rows(o.out);
        let mut sums = add(rows)?;
        if let Some((_, to)) = targets.iter().find(|(part, _)| *part == self.me) {
            let correction = self.received(round, None, self.division.parts.len(), to.len() * width, due)?;
            if due {
                *self.sent.corrections.entry(self.me).or_default() += correction.len() as u64;
            }
            if !self.options.without_corrections {
                for (r, c) in to.iter().zip(correction.chunks_exact(width)) {
                    // (a vertex that is not computed needs none)
                    let Ok(at) = rows.binary_search(r) else { continue };
                    sums[at * width..(at + 1) * width].iter_mut().zip(c).for_each(|(s, v)| *s += f64::from(*v));
                }
            }
        }
        dims[0] = rows.len();
        Ok(Block { dims, data: rounded(sums) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_is_the_sum_in_64_bits_rounded_once_with_or_without_wider_registers() {
        let mut rng = crate::sn::data::Rng(5);
        let mut draw = |dims: [usize; 2]| Block { dims: dims.to_vec(), data: (0..dims[0] * dims[1]).map(|_| rng.symmetric() as f32).collect() };
        let (a, w) = (draw([3, 11]), draw([11, 7]));
        let got = product(&a, &w, false);
        assert_eq!(got.dims, [3, 7]);
        // more columns than one panel holds, and every way it is compiled here
        let (b, v) = (draw([5, 14]), draw([14, 77]));
        let mut panels = vec![[0.0f64; LANES]; 3 * 14];
        (0..14 * 77).for_each(|at| panels[at % 77 / LANES * 14 + at / 77][at % 77 % LANES] = v.data[at].into());
        let mut plain = vec![0.0f32; 5 * 77];
        product_rows(&b.data, &panels, 14, 77, &mut plain);
        // the order of the terms: four rows of the matrix at a time
        let in_order: Vec<f32> = (0..5 * 77)
            .map(|at| {
                let t = |i: usize| f64::from(b.data[at / 77 * 14 + i]) * f64::from(v.data[i * 77 + at % 77]);
                let fours = (0..3).fold(0.0, |sum, q| sum + ((t(4 * q) + t(4 * q + 1)) + (t(4 * q + 2) + t(4 * q + 3))));
                (fours + t(12) + t(13)) as f32
            })
            .collect();
        assert_eq!((&plain, &product(&b, &v, false).data), (&in_order, &in_order));
        for r in 0..3 {
            for c in 0..7 {
                let exact: f64 = (0..11).map(|i| f64::from(a.data[r * 11 + i]) * f64::from(w.data[i * 7 + c])).sum();
                assert!((f64::from(got.data[r * 7 + c]) - exact).abs() <= exact.abs() * 6e-8 + 1e-15);
            }
        }
        let turned = Block { dims: vec![7, 11], data: (0..77).map(|k| w.data[k % 11 * 7 + k / 11]).collect() };
        assert_eq!(product(&a, &turned, true).data, got.data);
        // a large and a small term: 32-bit sums would lose the small ones
        let one = Block { dims: vec![1, 3], data: vec![1e8, 1.0, -1e8] };
        assert_eq!(product(&one, &Block { dims: vec![3, 1], data: vec![1.0; 3] }, false).data, [1.0]);
    }
}
