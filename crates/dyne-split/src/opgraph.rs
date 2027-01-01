//! A model as a graph of operators over tensors of fixed shapes, for splitting it element by element (issue #561).
//!
//! [`OpGraph`] is what an ONNX model becomes before it is split: every value has a fixed shape, every operator
//! that computes is a node whose output elements are each defined by the input elements they read
//! ([`crate::oprun`]), and every operator that only moves elements (`Reshape`, `Transpose`, `Flatten`, `Squeeze`,
//! `Unsqueeze`, `Slice`, `Concat`, `Gather` and `ScatterND` with constant indices, `Identity`, `Cast` between
//! floating-point types) is resolved when the model is read: its output is a *view*, a table saying which element
//! of which other value each of its elements is. Views make no node, hold no numbers and cost no arithmetic.
//!
//! **Points.** The elements that a split assigns to devices are the *points*: every element of a model input and
//! every output element of a node that reads several elements (a sum, a window, a row): `Conv`, `MatMul`/`Gemm`,
//! the pooling operators, `ReduceMean`/`ReduceSum`, `Softmax`, `Einsum`, `ScatterND` with addition.
//! [`OpGraph::point_ranges`] lists them in order. The output elements of element-by-element operators (`Relu`,
//! `Add`, `Mul`, ...) are not points: each is computed on the device of the element it is computed from (the first
//! operand that is not a constant). Where such a result reads stored numbers only (the fixed geometry of a mesh times a
//! weight), its stored operand is first taken over by points of its own, which hold the numbers unchanged.
//!
//! **Parameters.** The model's floating-point initializers are its parameters: the tensors a training step
//! updates ([`OpGraph::params`]), or those of them that a list names ([`OpGraph::train_only`]): an ONNX file does not say
//! which of its stored numbers were learned. Tensors of `Constant` nodes are constants. The mean and variance of a
//! `BatchNormalization` are constants too (the operator is read in its inference form).
//!
//! **`BatchNormalization`.** When it follows a `Conv` or a `Gemm`/`MatMul` whose result nothing else reads and
//! whose weights nothing else uses, it is folded into that layer when the model is read: with
//! `a = scale / sqrt(var + epsilon)` per channel, the weights become `W * a` and the bias `(b - mean) * a + B`,
//! computed in the model's number format in this order. Otherwise it stays an element-by-element node.
//!
//! **Operators taken apart.** `Gelu`, `LayerNormalization`, `Mish` and `ReduceSumSquare` are replaced, when the model is
//! read, by the basic operators ONNX defines them with (`Erf` or `Tanh` with `Mul`, `Add`, `Div`; `ReduceMean`,
//! `Sub`, `Mul`, `Sqrt`, `Div`; `Mul` and `ReduceSum`). The reference for one device is that graph.
//!
//! **Numbers.** One [`Format`] ([`crate::num`]) for the whole model: every single operation is done in it. A model
//! whose inputs and weights mix 32-bit and 64-bit floating point stops with `E_MODE_UNSUPPORTED`; a `Constant` or a
//! `Cast` inside it that asks for the other format is rounded to the model's, and named in
//! [`OpGraph::other_format`]. Whole numbers are computed with as 64-bit numbers whatever the format (exact up to
//! 53 bits) and have no gradient.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::boxed::Box;
use std::collections::BTreeMap;
use std::format;
use std::string::{String, ToString};
use std::vec;
use std::sync::Arc;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult, UnsupportedOp};
use crate::numbers::{Numbers, Reader};
use crate::onnx_ops;
use crate::onnx_run::{Attr, Dtype, Model, Node};

/// The index of a value in [`OpGraph::values`].
pub type ValueId = usize;

pub use crate::num::Format;

/// Short names for the operations of the format, each one rounded to it ([`crate::num`]).
pub(crate) trait Arith: Copy {
    fn r(self, v: f64) -> f64;
    fn a(self, x: f64, y: f64) -> f64;
    fn s(self, x: f64, y: f64) -> f64;
    fn m(self, x: f64, y: f64) -> f64;
    fn d(self, x: f64, y: f64) -> f64;
}

impl Arith for Format {
    #[inline]
    fn r(self, v: f64) -> f64 {
        self.round(v)
    }
    #[inline]
    fn a(self, x: f64, y: f64) -> f64 {
        self.add(x, y)
    }
    #[inline]
    fn s(self, x: f64, y: f64) -> f64 {
        self.sub(x, y)
    }
    #[inline]
    fn m(self, x: f64, y: f64) -> f64 {
        self.mul(x, y)
    }
    #[inline]
    fn d(self, x: f64, y: f64) -> f64 {
        self.div(x, y)
    }
}

/// One operator this module reads, and whether a split run of it is implemented for inference and for training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpSupport {
    pub op: &'static str,
    pub infer: bool,
    pub train: bool,
}

const fn both(op: &'static str) -> OpSupport {
    OpSupport { op, infer: true, train: true }
}

/// The ONNX operators (default domain) that [`OpGraph::from_onnx`] reads, sorted by name. `infer`: a model
/// using it runs split; `train`: a training step of such a model runs split too ([`crate::oprun`]).
pub const OPERATORS: &[OpSupport] = &[
    both("Add"),
    both("And"),
    both("AveragePool"),
    both("BatchNormalization"),
    both("Cast"),
    both("Clip"),
    both("Concat"),
    both("Constant"),
    both("ConstantOfShape"),
    both("Conv"),
    both("ConvTranspose"),
    both("Cos"),
    both("CumSum"),
    both("Div"),
    both("Einsum"),
    both("Elu"),
    both("Equal"),
    both("Erf"),
    both("Exp"),
    both("Expand"),
    both("Flatten"),
    both("Gather"),
    both("Gelu"),
    both("Gemm"),
    both("GlobalAveragePool"),
    both("Greater"),
    both("GreaterOrEqual"),
    both("Identity"),
    both("IsNaN"),
    both("LayerNormalization"),
    both("LeakyRelu"),
    both("LessOrEqual"),
    both("MatMul"),
    both("Max"),
    both("MaxPool"),
    both("Min"),
    both("Mish"),
    both("Mul"),
    both("Neg"),
    both("Pow"),
    both("Range"),
    both("Reciprocal"),
    both("ReduceMean"),
    both("ReduceMin"),
    both("ReduceSum"),
    both("ReduceSumSquare"),
    both("Relu"),
    both("Reshape"),
    both("Resize"),
    both("ScatterND"),
    both("Shape"),
    both("Sigmoid"),
    both("Sin"),
    both("Slice"),
    both("Softmax"),
    both("Softplus"),
    both("Split"),
    both("Sqrt"),
    both("Squeeze"),
    both("Sub"),
    both("Tan"),
    both("Tanh"),
    both("Transpose"),
    both("Unsqueeze"),
    both("Where"),
];

/// Whether [`OpGraph::from_onnx`] reads operator `op` of `domain` (the default domain is `""` or `ai.onnx`).
pub fn reads(domain: &str, op: &str) -> bool {
    (domain.is_empty() || domain == "ai.onnx") && OPERATORS.binary_search_by(|o| o.op.cmp(op)).is_ok()
}

/// Where a value's numbers come from.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// Given when the model is run.
    Input,
    /// Stored in the model. `param`: a training step updates it.
    Const { data: Numbers, param: bool },
    /// Computed by node `nodes[k]`.
    Node(usize),
    /// Every element is an element of another value, which is never itself a view.
    View(Elements),
}

/// Which element of which value every element of a view is.
#[derive(Clone, Debug, PartialEq)]
pub enum Elements {
    /// Element `e` is element `list[e].1` of value `list[e].0`.
    List(Vec<(u32, u32)>),
    /// The elements lie at even distances in one value: a transposed, reshaped, sliced or repeated value, without a
    /// list.
    Even(ValueId, Even),
    /// Whole rows of `row` elements of `of`, chosen by number (a `Gather`): element `e` is element
    /// `rows[e / row] * row + e % row` of `of`.
    Rows { of: Box<Elements>, row: usize, rows: Vec<u32> },
    /// Tensors joined along an axis (a `Concat`): each run of `width` elements holds, for every part in order, the
    /// next `n` elements of it, `(n, part)`.
    Parts { width: usize, parts: Vec<(usize, Elements)> },
    /// A transposed, sliced or repeated tensor that is no single value: element `e` is element `at.at(e)` of `of`, which
    /// every such view of one tensor shares. `roots`: the values the chosen elements are taken from.
    Chosen { of: Arc<Elements>, at: Even, roots: Vec<u32> },
    /// One of two tensors, element by element (a `Where` with a stored condition): bit `e` of `second` says that element
    /// `e` is that of the second one. `roots`: as in `Chosen`.
    Either { from: Box<[Elements; 2]>, second: Vec<u64>, roots: Vec<u32> },
}

/// What a view at even distances is a view of ([`Builder::even`]).
enum Base {
    Value(ValueId),
    Shared(Arc<Elements>),
}

/// From this many elements on, a `Gather` or a `Concat` is kept as rows or parts instead of a list.
const LONG_LIST: usize = 4096;

/// Elements at even distances in one value: element `e`, written as the index `(i0, i1, …)` into `dims` (the last
/// varies fastest), is element `first + i0 * steps[0] + i1 * steps[1] + …`. In the shortest form: no dimension of 1,
/// and no two neighbours that are one dimension. So a reshaped view is the same `Even`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Even {
    first: usize,
    dims: Vec<usize>,
    steps: Vec<isize>,
}

impl Even {
    pub(crate) fn new(first: usize, dims: &[usize], steps: &[isize]) -> Even {
        let mut out = Even { first, dims: Vec::new(), steps: Vec::new() };
        for (&d, &s) in dims.iter().zip(steps) {
            match (out.dims.last_mut(), out.steps.last_mut()) {
                _ if d == 1 => {}
                (Some(outer), Some(step)) if *step == s * d as isize => {
                    *outer *= d;
                    *step = s;
                }
                _ => {
                    out.dims.push(d);
                    out.steps.push(s);
                }
            }
        }
        out
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    /// Which element number `e` is.
    #[inline]
    pub fn at(&self, e: usize) -> usize {
        // the two cases of a stored matrix, plain and transposed, without the loop
        match (&self.dims[..], &self.steps[..]) {
            ([_], &[s]) => self.first.wrapping_add_signed(e as isize * s),
            ([], _) => self.first,
            (&[_, d], &[s0, s1]) => self.first.wrapping_add_signed((e / d) as isize * s0 + (e % d) as isize * s1),
            (dims, steps) => {
                let (mut rest, mut at) = (e, self.first);
                for (&d, &s) in dims.iter().zip(steps).rev() {
                    at = at.wrapping_add_signed((rest % d) as isize * s);
                    rest /= d;
                }
                at
            }
        }
    }

    /// [`Even::at`] of `e` and of those after it as far as they are at one distance: `(which, distance, how many)`.
    pub(crate) fn stretch(&self, e: usize) -> (usize, isize, usize) {
        match (self.dims.last(), self.steps.last()) {
            (Some(&d), Some(&s)) => (self.at(e), s, d - e % d),
            _ => (self.first, 0, 1),
        }
    }

    /// The elements `first`, `first + apart`, ... (`count` of them) if they are one column of a matrix with rows of `apart`:
    /// `(the first, distance)`.
    pub(crate) fn column(&self, first: usize, apart: usize, count: usize) -> Option<(usize, isize)> {
        match (&self.dims[..], &self.steps[..]) {
            (&[rows, cols], &[step, _]) if cols == apart && first / apart + count <= rows => Some((self.at(first), step)),
            _ => None,
        }
    }

    /// Whether these are all of `len` elements, each once, in some order of the dimensions: a tensor that is only
    /// transposed or reshaped.
    fn is_all_of(&self, len: usize) -> bool {
        let mut along: Vec<(isize, usize)> = self.steps.iter().copied().zip(self.dims.iter().copied()).collect();
        along.sort_unstable();
        self.first == 0 && self.len() == len && along.iter().try_fold(1usize, |next, &(step, d)| (step == next as isize).then_some(next * d)) == Some(len)
    }

    /// The distance between neighbours along each dimension of a tensor of shape `dims` whose elements, in
    /// order, are these; `None` if along some dimension they are not at one distance.
    fn steps_over(&self, dims: &[usize]) -> Option<Vec<isize>> {
        let mut out = vec![0isize; dims.len()];
        let mut mine = self.dims.iter().zip(&self.steps).rev();
        // what is left of the current dimension of `self`, and the distance between its remaining positions
        let (mut left, mut step) = (1usize, 0isize);
        for k in (0..dims.len()).rev() {
            if dims[k] == 1 {
                continue;
            }
            if left == 1 {
                let (&d, &s) = mine.next()?;
                (left, step) = (d, s);
            }
            if left % dims[k] != 0 {
                return None;
            }
            out[k] = step;
            left /= dims[k];
            step *= dims[k] as isize;
        }
        (left == 1).then_some(out)
    }
}

impl Elements {
    /// The value and the element of it that element `e` is.
    #[inline]
    pub fn get(&self, e: usize) -> (ValueId, usize) {
        match self {
            Elements::List(list) => (list[e].0 as usize, list[e].1 as usize),
            Elements::Even(root, v) => (*root, v.at(e)),
            Elements::Rows { of, row, rows } => of.get(rows[e / row] as usize * row + e % row),
            Elements::Parts { width, parts } => {
                let (run, mut at) = (e / width, e % width);
                for (n, part) in parts {
                    if at < *n {
                        return part.get(run * n + at);
                    }
                    at -= n;
                }
                unreachable!("the parts fill the width")
            }
            Elements::Chosen { of, at, .. } => of.get(at.at(e)),
            Elements::Either { from, second, .. } => from[(second[e / 64] >> (e % 64) & 1) as usize].get(e),
        }
    }

    /// [`Elements::get`] of `e` and of those after it as far as they are elements of one value at one distance:
    /// `(value, element, distance, how many)`.
    pub(crate) fn stretch(&self, e: usize) -> (ValueId, usize, isize, usize) {
        match self {
            Elements::List(list) => (list[e].0 as usize, list[e].1 as usize, 0, 1),
            Elements::Even(root, v) => {
                let (at, step, n) = v.stretch(e);
                (*root, at, step, n)
            }
            Elements::Rows { of, row, rows } => {
                let (v, at, step, n) = of.stretch(rows[e / row] as usize * row + e % row);
                (v, at, step, n.min(row - e % row))
            }
            Elements::Parts { width, parts } => {
                let (run, mut at) = (e / width, e % width);
                for (n, part) in parts {
                    if at < *n {
                        let (v, first, step, count) = part.stretch(run * n + at);
                        return (v, first, step, count.min(n - at));
                    }
                    at -= n;
                }
                unreachable!("the parts fill the width")
            }
            Elements::Chosen { of, at, .. } => of.stretch_of(at.stretch(e)),
            Elements::Either { from, second, .. } => {
                // as far as the word says the same
                let rest = second[e / 64] >> (e % 64);
                let same = if rest & 1 == 1 { rest.trailing_ones() } else { rest.trailing_zeros() } as usize;
                let (v, at, step, n) = from[(rest & 1) as usize].stretch(e);
                (v, at, step, n.min(same.min(64 - e % 64)))
            }
        }
    }

    /// [`Elements::stretch`] for the elements `places` names: `(the first, distance, how many)`.
    fn stretch_of(&self, places: (usize, isize, usize)) -> (ValueId, usize, isize, usize) {
        let (e, step, n) = places;
        if step == 1 {
            let (v, at, step, m) = self.stretch(e);
            (v, at, step, n.min(m))
        } else {
            let (v, at) = self.get(e);
            (v, at, 0, if step == 0 { n } else { 1 })
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Elements::List(list) => list.len(),
            Elements::Even(_, v) => v.len(),
            Elements::Rows { row, rows, .. } => row * rows.len(),
            Elements::Parts { width, parts } => parts.first().map_or(0, |(n, part)| part.len() / n * width),
            Elements::Chosen { at, .. } => at.len(),
            Elements::Either { from, .. } => from[0].len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values that elements are taken from (of chosen rows: that the rows are chosen from), each at least once.
    pub fn roots(&self) -> Box<dyn Iterator<Item = ValueId> + '_> {
        match self {
            // a list runs through one value for long stretches
            Elements::List(list) => Box::new(list.iter().enumerate().filter(move |&(e, &(r, _))| e == 0 || list[e - 1].0 != r).map(|(_, &(r, _))| r as usize)),
            Elements::Even(root, v) => Box::new((v.len() > 0).then_some(*root).into_iter()),
            Elements::Rows { of, .. } => of.roots(),
            Elements::Parts { parts, .. } => Box::new(parts.iter().flat_map(|p| p.1.roots())),
            Elements::Chosen { roots, .. } | Elements::Either { roots, .. } => Box::new(roots.iter().map(|&r| r as usize)),
        }
    }
}

/// Which elements an interpolated element is made of, and with what weights. They are kept per axis: a list for all
/// elements would be many times as long as the result.
#[derive(Clone, Debug, PartialEq)]
pub struct Taps {
    /// Per axis and position of the result: the positions of the operand and their weights.
    axes: Vec<Vec<Vec<(u32, f64)>>>,
    /// The operand's distance between neighbours along each axis.
    strides: Vec<usize>,
    format: Format,
}

impl Taps {
    /// Calls `visit(element, weight)` for the elements of the operand that result element `i` is made of: the corners in
    /// row-major order; a corner's weight is the product of its axes' weights.
    pub fn each(&self, i: usize, visit: &mut dyn FnMut(usize, f64)) {
        self.along(0, i, self.axes.iter().map(Vec::len).product(), 0, 1.0, visit);
    }

    fn along(&self, k: usize, i: usize, len: usize, element: usize, weight: f64, visit: &mut dyn FnMut(usize, f64)) {
        let Some(axis) = self.axes.get(k) else { return visit(element, self.format.r(weight)) };
        let inner = len / axis.len();
        for &(p, w) in &axis[i / inner] {
            self.along(k + 1, i % inner, inner, element + p as usize * self.strides[k], weight * w, visit);
        }
    }

    /// How many elements result element `i` is made of.
    pub fn count(&self, i: usize) -> usize {
        let mut rest = i;
        self.axes.iter().rev().map(|axis| { let at = rest % axis.len(); rest /= axis.len(); axis[at].len() }).product()
    }
}

/// A tensor of the graph.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    /// Its name in the ONNX file (made up for values this module adds).
    pub name: String,
    pub dims: Vec<usize>,
    /// Whether it holds whole numbers (indices), not numbers of the model's format.
    pub int: bool,
    /// Whole numbers that a node computes with 32 bits (INT32): a result beyond them stops the run.
    pub small: bool,
    pub kind: Kind,
}

impl Value {
    /// Whether `x` can be a result of arithmetic in this value: for whole numbers, one within 32 bits (`small`), or one
    /// below 2^53, up to which every whole number is held exactly.
    pub(crate) fn holds(&self, x: f64) -> bool {
        if !self.int {
            true
        } else if self.small {
            (-2147483648.0..=2147483647.0).contains(&x)
        } else {
            x.abs() < 9007199254740992.0
        }
    }

    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The sliding window of `Conv` and of the pooling operators, over up to three spatial dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    pub kernel: Vec<usize>,
    pub strides: Vec<usize>,
    /// The padding before the first element of each dimension.
    pub pads: Vec<usize>,
    pub dilations: Vec<usize>,
    pub in_spatial: Vec<usize>,
    pub out_spatial: Vec<usize>,
}

impl Window {
    /// The number of positions of the kernel.
    pub fn kernel_len(&self) -> usize {
        self.kernel.iter().product()
    }
    pub fn in_len(&self) -> usize {
        self.in_spatial.iter().product()
    }
    pub fn out_len(&self) -> usize {
        self.out_spatial.iter().product()
    }

    /// The other way round: calls `f(kernel position, output position)` for every pair whose tap is the input
    /// position `input`, in increasing kernel position (the order of a transposed convolution's sum).
    #[inline]
    pub fn sources(&self, input: usize, mut f: impl FnMut(usize, usize)) {
        let rank = self.kernel.len();
        let mut ic = [0usize; 3];
        let mut rest = input;
        for k in (0..rank).rev() {
            ic[k] = rest % self.in_spatial[k];
            rest /= self.in_spatial[k];
        }
        let mut kc = [0usize; 3];
        'positions: for kpos in 0..self.kernel_len() {
            let mut rest = kpos;
            for k in (0..rank).rev() {
                kc[k] = rest % self.kernel[k];
                rest /= self.kernel[k];
            }
            let mut flat = 0usize;
            for k in 0..rank {
                // out * stride + kernel * dilation - pad = input
                let reach = ic[k] + self.pads[k];
                let back = kc[k] * self.dilations[k];
                if reach < back || (reach - back) % self.strides[k] != 0 || (reach - back) / self.strides[k] >= self.out_spatial[k] {
                    continue 'positions;
                }
                flat = flat * self.out_spatial[k] + (reach - back) / self.strides[k];
            }
            f(kpos, flat);
        }
    }

    /// Calls `f(kernel position, input position)` for every position of the kernel that lies inside the input,
    /// for the output position `out` (all three are row-major indices), in increasing kernel position: the order
    /// of every sum over a window.
    #[inline]
    pub fn taps(&self, out: usize, mut f: impl FnMut(usize, usize)) {
        let rank = self.kernel.len();
        let mut oc = [0usize; 3];
        let mut rest = out;
        for k in (0..rank).rev() {
            oc[k] = rest % self.out_spatial[k];
            rest /= self.out_spatial[k];
        }
        let mut kc = [0usize; 3];
        'positions: for kpos in 0..self.kernel_len() {
            let mut rest = kpos;
            for k in (0..rank).rev() {
                kc[k] = rest % self.kernel[k];
                rest /= self.kernel[k];
            }
            let mut flat = 0usize;
            for k in 0..rank {
                let at = oc[k] * self.strides[k] + kc[k] * self.dilations[k];
                if at < self.pads[k] || at - self.pads[k] >= self.in_spatial[k] {
                    continue 'positions;
                }
                flat = flat * self.in_spatial[k] + (at - self.pads[k]);
            }
            f(kpos, flat);
        }
    }
}

/// An element-by-element operator of one operand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
    Relu,
    Tanh,
    Sigmoid,
    Elu(f64),
    LeakyRelu(f64),
    Erf,
    Sqrt,
    Clip(f64, f64),
    /// A whole number as a number of the model's format (`Cast` of computed whole numbers).
    Number,
    /// 1 where the number is not a number, else 0 (a condition).
    IsNaN,
    /// 1 where the number is not zero (also where it is not a number), else 0 (`Cast` to a condition).
    NotZero,
    /// A number without its fraction, as a whole number (`Cast` of floating point to whole numbers).
    Whole,
    /// The lowest 32 bits of a whole number, with their sign (`Cast` of INT64 to INT32).
    Low32,
    Neg,
    Reciprocal,
    Exp,
    /// `ln(1 + e^x)`.
    Softplus,
    Sin,
    Cos,
    Tan,
}

/// An element-by-element operator of two operands, with ONNX's broadcasting of shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    /// 1 where the two are equal, else 0 (a whole number: a condition).
    Equal,
    /// 1 where the first is greater, else 0 (a condition).
    Greater,
    /// Conditions: the first is at least, at most the second; both conditions hold.
    GreaterOrEqual,
    LessOrEqual,
    And,
    /// The larger, the smaller (the first of two equal ones); not a number if one of the two is not.
    Max,
    Min,
}

/// What a node computes. The definitions, element by element, are in [`crate::oprun`].
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// `x` is `[N, C, spatial...]`, `w` is `[M, C / group, kernel...]`, `b` is `[M]`.
    Conv { x: ValueId, w: ValueId, b: Option<ValueId>, group: usize, win: Window },
    /// `a` is `[batch a, rows, inner]`, `b` is `[batch b, inner, cols]`; output batch `t` reads batch `ba[t]` of
    /// `a` and `bb[t]` of `b`. Then `* alpha` (if not 1) and `+ beta * c[ci[i]]` (`Gemm`).
    MatMul { a: ValueId, b: ValueId, rows: usize, inner: usize, cols: usize, ba: Vec<u32>, bb: Vec<u32>, c: Option<(ValueId, Vec<u32>)>, alpha: f64, beta: f64 },
    /// `MaxPool` (`max`) or `AveragePool`/`GlobalAveragePool`; `include_pad`: an average divides by the size of
    /// the kernel, not by the number of positions inside the input (also for a last window that reaches beyond
    /// the padding because the output size was rounded up: what ONNX's own node cases expect).
    Pool { x: ValueId, max: bool, include_pad: bool, win: Window },
    /// `ReduceSum`, or `ReduceMean` (`mean`): output element `i` reads the elements `base[i] + offs[..]` of `x`.
    Reduce { x: ValueId, base: Vec<u32>, offs: Vec<u32>, mean: bool },
    /// Element `i` is in the row `base.at(i) + offs[..]` of `x`.
    Softmax { x: ValueId, base: Even, offs: Vec<u32> },
    /// `ScatterND` with `reduction = "add"`, by rows of `row` elements: to output row `r` of `data` the rows
    /// `list[start[r]..start[r + 1]]` of `updates` are added element by element, in this (increasing) order.
    ScatterAdd { data: ValueId, updates: ValueId, row: usize, start: Vec<u32>, list: Vec<u32> },
    /// `Gather` of a stored table by indices given at run time (an embedding): `table` is
    /// `[pre, dim, post]`-shaped, the output `[pre, indices..., post]`.
    Lookup { table: ValueId, indices: ValueId, dim: usize, post: usize },
    Unary { x: ValueId, f: Unary },
    /// Output element `i` reads `a[ia.at(i)]` and `b[ib.at(i)]`.
    Binary { a: ValueId, b: ValueId, f: Binary, ia: Even, ib: Even },
    /// `ConvTranspose`: `x` is `[N, C, spatial...]`, `w` is `[C, M / group, kernel...]`. `win` is the window of
    /// the convolution it is the transpose of: `win.in_spatial` is this operator's output, `win.out_spatial` its
    /// input.
    ConvTranspose { x: ValueId, w: ValueId, b: Option<ValueId>, group: usize, win: Window },
    /// `Resize` by interpolation: output element `i` is the sum of `weight * x[element]` over the taps of `i`; the weights
    /// are fixed when the model is read.
    Interpolate { x: ValueId, taps: Taps },
    /// Output number `output` of fallback block `block` ([`OpGraph::fallback`]): nodes without an implementation
    /// of Dyne's own, run as a whole by ONNX Runtime from the values `inputs` (the block's inputs, in its
    /// order). It has no backward computation.
    Fallback { block: usize, inputs: Vec<ValueId>, output: usize },
    /// Sums of chosen elements (`CumSum`): output element `i` is the sum of the elements
    /// `list[start[i]..start[i + 1]]` of `x`, in this order.
    Sums { x: ValueId, start: Vec<u32>, list: Vec<u32> },
    /// `ReduceMin` (or the largest, `max`): the first smallest element among `base[i] + offs[..]` of `x`.
    Extreme { x: ValueId, base: Vec<u32>, offs: Vec<u32>, max: bool },
    /// `Einsum`: output element `i` is the sum, over the positions `terms` of the summed labels in row-major
    /// order, of the product of one element of every operand: operand `k` reads element
    /// `out_part[k][i] + sum_part[k][t]`.
    Einsum { operands: Vec<ValueId>, out_part: Vec<Vec<u32>>, sum_part: Vec<Vec<u32>> },
    /// `Where`: output element `i` is `a[ia.at(i)]` where `c[ic.at(i)]` is not zero, else `b[ib.at(i)]`.
    Where { c: ValueId, a: ValueId, b: ValueId, ic: Even, ia: Even, ib: Even },
    /// `BatchNormalization` that could not be folded; `x` is `[N, C, ...]`, the others `[C]`.
    BatchNorm { x: ValueId, scale: ValueId, bias: ValueId, mean: ValueId, var: ValueId, eps: f64 },
}

impl Op {
    /// Whether every output element is computed from one element of the value before it (and constants): such
    /// elements are not points.
    pub fn is_elementwise(&self) -> bool {
        matches!(self, Op::Unary { .. } | Op::Binary { .. } | Op::BatchNorm { .. } | Op::Lookup { .. } | Op::Where { .. })
    }

    /// Makes an element-by-element operator read `to` where it reads `from`.
    fn replace_operand(&mut self, from: ValueId, to: ValueId) {
        let slots: Vec<&mut ValueId> = match self {
            Op::Unary { x, .. } | Op::BatchNorm { x, .. } => vec![x],
            Op::Binary { a, b, .. } | Op::Where { a, b, .. } => vec![a, b],
            _ => Vec::new(),
        };
        for v in slots {
            if *v == from {
                *v = to;
            }
        }
    }

    /// The values the node reads.
    pub fn operands(&self) -> Vec<ValueId> {
        match self {
            Op::Conv { x, w, b, .. } => [Some(*x), Some(*w), *b].into_iter().flatten().collect(),
            Op::MatMul { a, b, c, .. } => [Some(*a), Some(*b), c.as_ref().map(|c| c.0)].into_iter().flatten().collect(),
            Op::Pool { x, .. } | Op::Reduce { x, .. } | Op::Softmax { x, .. } | Op::Unary { x, .. } => vec![*x],
            Op::ScatterAdd { data, updates, .. } => vec![*data, *updates],
            Op::Lookup { table, indices, .. } => vec![*table, *indices],
            Op::Binary { a, b, .. } => vec![*a, *b],
            Op::Where { c, a, b, .. } => vec![*a, *b, *c],
            Op::Einsum { operands, .. } => operands.clone(),
            Op::ConvTranspose { x, w, b, .. } => [Some(*x), Some(*w), *b].into_iter().flatten().collect(),
            Op::Interpolate { x, .. } | Op::Sums { x, .. } | Op::Extreme { x, .. } => vec![*x],
            Op::Fallback { inputs, .. } => inputs.clone(),
            Op::BatchNorm { x, scale, bias, mean, var, .. } => vec![*x, *scale, *bias, *mean, *var],
        }
    }
}

/// A node: one operator and the value it computes.
#[derive(Clone, Debug, PartialEq)]
pub struct OpNode {
    /// The name of the ONNX node (empty if it has none).
    pub name: String,
    /// The ONNX operator it was read from.
    pub onnx_op: String,
    pub op: Op,
    pub out: ValueId,
}

/// A range of points: all elements of one value. See the module documentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointRange {
    pub value: ValueId,
    /// The node that computes the value; `None` for a model input.
    pub node: Option<usize>,
    /// The number of the range's first point.
    pub first: usize,
    pub len: usize,
}

/// A model ready to be run and split. See the module documentation.
#[derive(Clone, Debug, PartialEq)]
pub struct OpGraph {
    pub format: Format,
    pub values: Vec<Value>,
    /// In an order in which every node comes after the nodes it reads.
    pub nodes: Vec<OpNode>,
    /// The model's inputs, in the order of the file.
    pub inputs: Vec<ValueId>,
    /// The model's outputs, in the order of the file.
    pub outputs: Vec<ValueId>,
    /// The parameters: the constants a training step updates, in the order of the file.
    pub params: Vec<ValueId>,
    /// The fallback blocks the model was read with ([`OpGraph::from_onnx_with_fallback`]); empty otherwise.
    pub fallback: Vec<crate::fallback::FallbackBlock>,
    /// The nodes (`Constant`, `Cast`) that ask for the other floating-point format than the model's: a model whose
    /// inputs and weights are all of one format is computed in it as a whole, on one device and split.
    pub other_format: Vec<String>,
    /// Which of the stored tensors were chosen to be trained.
    pub trained: Trained,
}

/// The choice of the parameters ([`OpGraph::train_only`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trained {
    /// The names given; `None`: every stored tensor of floating-point numbers that a node reads is trained.
    pub list: Option<Vec<String>>,
    /// The biases a folded `BatchNormalization` made, each with the normalisation's own bias, whose name stands for it.
    pub folded: Vec<(ValueId, ValueId)>,
}

fn bad(at: &str, reason: impl Into<String>) -> SplitError {
    SplitError::bad_input(at, reason)
}

/// The different values of `values`, in the order in which they first appear.
fn distinct(values: impl Iterator<Item = ValueId>) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut last = usize::MAX;
    for v in values {
        if v != last && !out.contains(&(v as u32)) {
            out.push(v as u32);
        }
        last = v;
    }
    out
}

/// ONNX's numbers of element types.
const INT32: u64 = 6;
const INT64: u64 = 7;
const BOOL: u64 = 9;

/// The size from which [`OpGraph::from_onnx_file`] leaves a stored tensor in its file.
pub const LEAVE_BYTES: u64 = 1 << 20;

impl OpGraph {
    /// The value and element that element `e` of value `v` is (itself unless `v` is a view).
    #[inline]
    pub fn root(&self, v: ValueId, e: usize) -> (usize, usize) {
        match &self.values[v].kind {
            Kind::View(map) => map.get(e),
            _ => (v, e),
        }
    }

    /// What an element-by-element operator reads of its operand `v` for its output element `i` and those after it, `at`
    /// being its places in `v` (`None`: its own): `(value, element, distance, how many)`, as [`OpGraph::root`] gives
    /// them one by one.
    pub(crate) fn root_stretch(&self, v: ValueId, at: Option<&Even>, i: usize) -> (ValueId, usize, isize, usize) {
        let (e, step, n) = at.map_or_else(|| (i, 1, self.values[v].len() - i), |at| at.stretch(i));
        match &self.values[v].kind {
            Kind::View(map) => map.stretch_of((e, step, n)),
            _ => (v, e, step, n),
        }
    }

    /// The ranges of points, in order: the model's inputs, then the nodes that are not element by element.
    pub fn point_ranges(&self) -> Vec<PointRange> {
        let mut out = Vec::new();
        let mut first = 0;
        for &v in &self.inputs {
            let len = self.values[v].len();
            out.push(PointRange { value: v, node: None, first, len });
            first += len;
        }
        for (k, n) in self.nodes.iter().enumerate() {
            if !n.op.is_elementwise() {
                let len = self.values[n.out].len();
                out.push(PointRange { value: n.out, node: Some(k), first, len });
                first += len;
            }
        }
        out
    }

    /// The number of points.
    pub fn points(&self) -> usize {
        self.point_ranges().last().map_or(0, |r| r.first + r.len)
    }

    /// The numbers a device keeps per run for the backward pass of a training step, if it holds everything: one
    /// per element of every input and of every node's output.
    pub fn saved_values(&self) -> u64 {
        let inputs: usize = self.inputs.iter().map(|&v| self.values[v].len()).sum();
        let nodes: usize = self.nodes.iter().map(|n| self.values[n.out].len()).sum();
        (inputs + nodes) as u64
    }

    /// The number of parameters (single numbers).
    pub fn param_count(&self) -> u64 {
        self.params.iter().map(|&v| self.values[v].len() as u64).sum()
    }

    /// Per value: whether a training step computes the gradient of the loss by some of it. A parameter has one, and a computed
    /// value of the model's format that a parameter has a part in. What only inputs and constants go into has none: nothing
    /// would use it.
    pub fn graded(&self) -> Vec<bool> {
        let mut out: Vec<bool> = self.values.iter().map(|v| matches!(v.kind, Kind::Const { param: true, .. })).collect();
        let of = |out: &[bool], v: ValueId| match &self.values[v].kind {
            Kind::View(map) => map.roots().any(|r| out[r]),
            _ => out[v],
        };
        for node in &self.nodes {
            out[node.out] = !self.values[node.out].int && node.op.operands().into_iter().any(|v| of(&out, v));
        }
        for v in 0..out.len() {
            out[v] = of(&out, v);
        }
        out
    }

    /// Trains only the stored tensors named in `names`; the others keep their numbers. A name is an initializer's name in
    /// the ONNX file. One that is there and that no node reads by itself any more (a normalisation folded into the layer
    /// before it) is taken note of and changes nothing, except that a folded normalisation's bias stands for the bias that
    /// the layer got from it. `E_BAD_INPUT` for a name that the file does not have or that names whole numbers, for a name
    /// given twice, and if nothing would be trained.
    pub fn train_only(&mut self, names: &[String]) -> SplitResult<()> {
        let place = "list of parameters";
        let mut chosen: std::collections::BTreeSet<ValueId> = Default::default();
        let stored: BTreeMap<&str, ValueId> = self.values.iter().enumerate().filter(|(_, v)| matches!(v.kind, Kind::Const { .. }) && !v.name.is_empty()).map(|(k, v)| (v.name.as_str(), k)).rev().collect();
        for name in names {
            let &v = stored.get(name.as_str()).ok_or_else(|| bad(place, format!("the model has no stored tensor {name:?}")))?;
            if self.values[v].int {
                return Err(bad(place, format!("{name:?} holds whole numbers, which are not trained")));
            }
            if !chosen.insert(v) {
                return Err(bad(place, format!("{name:?} is there twice")));
            }
        }
        for &(made, bias) in &self.trained.folded {
            if chosen.contains(&bias) {
                chosen.insert(made);
            }
        }
        if !self.params.iter().any(|v| chosen.contains(v)) {
            return Err(bad(place, "none of the names is a tensor that a training step could update"));
        }
        self.params.retain(|v| chosen.contains(v));
        for (v, value) in self.values.iter_mut().enumerate() {
            if let Kind::Const { param, .. } = &mut value.kind {
                *param &= chosen.contains(&v);
            }
        }
        self.trained.list = Some(names.to_vec());
        Ok(())
    }

    /// Reads a model from the bytes of an ONNX file. `input_shapes` fixes the shape of inputs by name (the empty
    /// name stands for the model's first input); an input
    /// with an open dimension that is not fixed this way stops with `E_DYNAMIC_SHAPE`. Operators outside
    /// [`OPERATORS`] stop with `E_UNSUPPORTED_OP` (all listed); a form of a listed operator that is not read
    /// stops with `E_BAD_INPUT` naming the node; indices that are not constants where the graph's form depends
    /// on them (`Gather` and `ScatterND` of computed values, shapes, axes) stop with `E_DYNAMIC_SHAPE`.
    pub fn from_onnx(bytes: &[u8], input_shapes: &[(&str, &[usize])]) -> SplitResult<OpGraph> {
        OpGraph::from_onnx_in(bytes, None, input_shapes, &[], None)
    }

    /// [`OpGraph::from_onnx`] for a model with operators Dyne does not implement: `blocks` are its fallback
    /// blocks ([`crate::fallback::find`] or [`crate::fallback::require`] of the same bytes). Every output of a
    /// block becomes a node [`Op::Fallback`] whose elements are points; its shape is the one the file declares
    /// for it (`E_DYNAMIC_SHAPE` if it declares none). An operator that is neither read here nor in a block
    /// still stops with `E_UNSUPPORTED_OP`. `dir`: the model's directory, for weights in separate files.
    pub fn from_onnx_with_fallback(bytes: &[u8], dir: Option<&std::path::Path>, input_shapes: &[(&str, &[usize])], blocks: &[crate::fallback::FallbackBlock]) -> SplitResult<OpGraph> {
        OpGraph::from_onnx_in(bytes, dir, input_shapes, blocks, None)
    }

    fn from_onnx_in(bytes: &[u8], dir: Option<&std::path::Path>, input_shapes: &[(&str, &[usize])], blocks: &[crate::fallback::FallbackBlock], leave_from: Option<u64>) -> SplitResult<OpGraph> {
        let coverage = onnx_ops::scan_bytes(bytes)?;
        if blocks.is_empty() {
            let unsupported: Vec<UnsupportedOp> = coverage
                .ops
                .iter()
                .filter(|o| !reads("", &o.op))
                .map(|o| UnsupportedOp { op: o.op.clone(), count: o.count, first_node: o.first_node.clone(), first_node_index: o.first_node_index })
                .collect();
            if !unsupported.is_empty() {
                return Err(SplitError::unsupported_op(unsupported));
            }
        }
        let version = coverage.opset.unwrap_or(1);
        if !(onnx_ops::OPSET_MIN..=onnx_ops::OPSET_MAX).contains(&version) {
            return Err(SplitError::unsupported_opset(version, onnx_ops::OPSET_MIN, onnx_ops::OPSET_MAX));
        }
        let model = Model::parse_leaving(bytes, dir, leave_from)?;
        // one format for all floating-point numbers of the model
        let mut formats: Vec<Format> = Vec::new();
        let mut note = |f: Format| {
            if !formats.contains(&f) {
                formats.push(f);
            }
        };
        for v in &coverage.inputs {
            match v.elem_type {
                1 => note(Format::F32),
                11 => note(Format::F64),
                // whole numbers of 64 or 32 bits and conditions: given at run time as whole numbers
                6 | 7 | 9 => {}
                other => return Err(SplitError::unsupported_dtype(crate::onnx_run::onnx_type_name(other), format!("input {}", v.name))),
            }
        }
        for t in model.constants.values() {
            match t.dtype {
                Dtype::F32 => note(Format::F32),
                Dtype::F64 => note(Format::F64),
                Dtype::I64 => {}
            }
        }
        for t in model.left.values() {
            note(if t.dtype == Dtype::F32 { Format::F32 } else { Format::F64 });
        }
        // the numbers of Constant nodes decide only where no input and no weight does
        let inner = |n: &Node| match n.attrs.get("value") {
            Some(Attr::Tensor(t)) if t.dtype == Dtype::F32 => Some(Format::F32),
            Some(Attr::Tensor(t)) if t.dtype == Dtype::F64 => Some(Format::F64),
            _ => None,
        };
        if formats.is_empty() {
            for f in model.nodes.iter().filter_map(inner) {
                if !formats.contains(&f) {
                    formats.push(f);
                }
            }
        }
        let format = match formats[..] {
            [] => Format::F32,
            [f] => f,
            _ => return Err(SplitError::mode_unsupported("exact", "the model's inputs and weights mix 32-bit and 64-bit floating point: an exact split needs one number format on all devices")),
        };
        let other_format: Vec<String> = model
            .nodes
            .iter()
            .filter(|n| match n.op.as_str() {
                "Constant" => inner(n).is_some_and(|f| f != format),
                "Cast" => n.int("to", 0).is_ok_and(|to| to == if format == Format::F32 { 11 } else { 1 }),
                _ => false,
            })
            .map(|n| n.name.clone())
            .collect();
        let mut b = Builder { g: OpGraph { format, values: Vec::new(), nodes: Vec::new(), inputs: Vec::new(), outputs: Vec::new(), params: Vec::new(), fallback: Vec::new(), other_format, trained: Trained::default() }, names: BTreeMap::new(), types: BTreeMap::new(), small: false, readers: BTreeMap::new(), opset: version };
        for n in &model.nodes {
            for name in &n.inputs {
                *b.readers.entry(name.clone()).or_insert(0) += 1;
            }
        }
        for name in &model.outputs {
            *b.readers.entry(name.clone()).or_insert(0) += 1;
        }
        for name in &model.inputs {
            let info = coverage.inputs.iter().find(|v| &v.name == name).ok_or_else(|| bad("ONNX model", format!("input {name} is not declared")))?;
            // an empty name stands for the model's first input
            let first = b.g.inputs.is_empty();
            let dims: Vec<usize> = match input_shapes.iter().find(|(n, _)| n == name || (first && n.is_empty())) {
                Some((_, dims)) => dims.to_vec(),
                None => match &info.shape {
                    Some(dims) if dims.iter().all(|d| d.is_some()) => dims.iter().map(|d| d.unwrap() as usize).collect(),
                    _ => return Err(SplitError::dynamic_shape(name.clone())),
                },
            };
            if let Some(declared) = &info.shape {
                let fits = declared.len() == dims.len() && declared.iter().zip(&dims).all(|(d, &g)| d.map_or(true, |d| d as usize == g));
                if !fits {
                    return Err(bad(&format!("input {name}"), format!("the shape {dims:?} given for it does not fit the declared shape {declared:?}")));
                }
            }
            let v = b.push(name, dims, matches!(info.elem_type, 6 | 7 | 9), Kind::Input);
            b.g.inputs.push(v);
            b.types.insert(name.clone(), info.elem_type);
        }
        b.types.extend(coverage.constants.iter().map(|(name, t)| (name.clone(), *t)));
        // the constants in the order of the file (the map is sorted by name; the scan kept the order)
        let mut seen: Vec<&str> = Vec::new();
        for (name, _) in &coverage.constants {
            if seen.contains(&name.as_str()) {
                continue;
            }
            seen.push(name.as_str());
            if let Some(t) = model.left.get(name) {
                let v = b.push(name, t.dims.clone(), false, Kind::Const { data: t.numbers.clone(), param: true });
                b.g.params.push(v);
                continue;
            }
            let Some(t) = model.constants.get(name) else { continue };
            let int = t.dtype == Dtype::I64;
            let v = b.push(name, t.dims.clone(), int, Kind::Const { data: t.data.clone().into(), param: !int });
            if !int {
                b.g.params.push(v);
            }
        }
        // with blocks: a node outside every block that is not read here stops the model, all such listed
        let mut block_of: Vec<Option<usize>> = vec![None; model.nodes.len()];
        for (k, block) in blocks.iter().enumerate() {
            for &node in &block.nodes {
                *block_of.get_mut(node).ok_or_else(|| bad("fallback", format!("a block names node {node} and the model has {}", model.nodes.len())))? = Some(k);
            }
        }
        if !blocks.is_empty() {
            let mut unsupported: Vec<UnsupportedOp> = Vec::new();
            for (k, n) in model.nodes.iter().enumerate() {
                if block_of[k].is_none() && !reads("", &n.op) {
                    match unsupported.iter_mut().find(|u| u.op == n.op) {
                        Some(u) => u.count += 1,
                        None => unsupported.push(UnsupportedOp { op: n.op.clone(), count: 1, first_node: n.name.clone(), first_node_index: k as u64 }),
                    }
                }
            }
            if !unsupported.is_empty() {
                unsupported.sort_by(|a, b| a.op.cmp(&b.op));
                return Err(SplitError::unsupported_op(unsupported));
            }
            b.g.fallback = blocks.to_vec();
        }
        // the nodes in the order of the file, a block where its last node is; a node of Dyne's own may read a
        // block's output before the block's last node comes, so what cannot be read yet waits
        enum Item {
            Node(usize),
            Block(usize),
        }
        let mut waiting: Vec<Item> = Vec::new();
        for k in 0..model.nodes.len() {
            match block_of[k] {
                None => waiting.push(Item::Node(k)),
                Some(blk) if blocks[blk].nodes.iter().max() == Some(&k) => waiting.push(Item::Block(blk)),
                Some(_) => {}
            }
        }
        while !waiting.is_empty() {
            let mut later: Vec<Item> = Vec::new();
            let before = waiting.len();
            for item in waiting {
                let ready = |names: &[String]| names.iter().all(|s| s.is_empty() || b.names.contains_key(s));
                match item {
                    Item::Node(k) if blocks.is_empty() || ready(&model.nodes[k].inputs) => b.typed_node(&model.nodes[k])?,
                    Item::Block(blk) if ready(&blocks[blk].inputs) => {
                        let block = &blocks[blk];
                        let inputs: Vec<ValueId> = block.inputs.iter().map(|name| b.names[name]).collect();
                        // the shapes of the block's outputs, declared in the file or following from its inputs'
                        let float = if b.g.format == Format::F32 { 1 } else { 11 };
                        let known = block.inputs.iter().zip(&inputs).map(|(name, &v)| (name.clone(), (b.g.values[v].dims.clone(), if b.g.values[v].int { 7 } else { float }))).collect();
                        let typed = crate::fallback::size(&model, &mut b.g.fallback[blk], &known)?;
                        for (output, (name, (dims, elem_type))) in block.outputs.iter().zip(typed).enumerate() {
                            let int = match elem_type {
                                1 | 11 => false,
                                7 => true,
                                other => return Err(SplitError::unsupported_dtype(crate::onnx_run::onnx_type_name(other), format!("output {name} of a fallback block"))),
                            };
                            let out = b.push(name, dims, int, Kind::Node(b.g.nodes.len()));
                            b.g.nodes.push(OpNode { name: block.node_names.first().cloned().unwrap_or_default(), onnx_op: block.operators.join("+"), op: Op::Fallback { block: blk, inputs: inputs.clone(), output }, out });
                        }
                    }
                    other => later.push(other),
                }
            }
            if later.len() == before {
                return Err(bad("ONNX model", "some nodes read values that are never computed"));
            }
            waiting = later;
        }
        for name in &model.outputs {
            let v = *b.names.get(name).ok_or_else(|| bad("ONNX model", format!("the output {name} is not computed")))?;
            b.g.outputs.push(v);
        }
        // a parameter is a stored tensor that some node reads and that was not made a constant (the statistics
        // of a normalisation, an exponent); what a folded normalisation left behind is read by no node
        let g = &mut b.g;
        let mut read = vec![false; g.values.len()];
        for n in &g.nodes {
            for v in n.op.operands() {
                match &g.values[v].kind {
                    Kind::View(map) => map.roots().for_each(|r| read[r] = true),
                    _ => read[v] = true,
                }
            }
        }
        for (v, value) in g.values.iter_mut().enumerate() {
            if let Kind::Const { param, .. } = &mut value.kind {
                *param &= read[v];
            }
        }
        let values = &g.values;
        g.params.retain(|&v| matches!(values[v].kind, Kind::Const { param: true, .. }));
        Ok(b.g)
    }

    /// The files, relative to the model's directory, in which the model at `bytes` keeps weights (ONNX's
    /// external data), each once, in the order of the file. Empty for a model that holds all its numbers.
    pub fn external_files(bytes: &[u8]) -> SplitResult<Vec<String>> {
        crate::onnx_run::external_files(bytes)
    }

    /// [`OpGraph::external_files`] of a file; the weights inside it are skipped, not read.
    pub fn external_files_of(path: impl AsRef<std::path::Path>) -> SplitResult<Vec<String>> {
        let path = path.as_ref();
        let mut files = crate::onnx_run::external_files(&crate::numbers::leave_weights(path, LEAVE_BYTES)?)?;
        // the skipped weights refer to the model's own file
        files.retain(|f| Some(f.as_str()) != path.file_name().and_then(|n| n.to_str()));
        Ok(files)
    }

    /// [`OpGraph::from_onnx`] of a file. Weights the model keeps in separate files (ONNX's external data) are read
    /// from the model's directory. Stored floating-point tensors of [`LEAVE_BYTES`] or more, in the model's file or in
    /// a separate one, are not read into memory but left there ([`crate::numbers::Numbers::Stored`]); the files must
    /// stay as they are while the graph is used. A graph read this way gives the same bits as one in memory.
    pub fn from_onnx_file(path: impl AsRef<std::path::Path>, input_shapes: &[(&str, &[usize])]) -> SplitResult<OpGraph> {
        OpGraph::from_onnx_file_leaving(path, input_shapes, Some(LEAVE_BYTES))
    }

    /// [`OpGraph::from_onnx_file`] for a model with fallback blocks ([`OpGraph::from_onnx_with_fallback`]).
    pub fn from_onnx_file_with_fallback(path: impl AsRef<std::path::Path>, input_shapes: &[(&str, &[usize])], blocks: &[crate::fallback::FallbackBlock]) -> SplitResult<OpGraph> {
        let path = path.as_ref();
        OpGraph::from_onnx_in(&crate::numbers::leave_weights(path, LEAVE_BYTES)?, path.parent(), input_shapes, blocks, Some(LEAVE_BYTES))
    }

    /// [`OpGraph::from_onnx_file`] with the size from which a tensor is left in its file (`None`: all are read).
    pub fn from_onnx_file_leaving(path: impl AsRef<std::path::Path>, input_shapes: &[(&str, &[usize])], leave_from: Option<u64>) -> SplitResult<OpGraph> {
        let path = path.as_ref();
        let bytes = match leave_from {
            Some(limit) => crate::numbers::leave_weights(path, limit)?,
            None => std::fs::read(path).map_err(|e| SplitError::io(path, &e))?,
        };
        OpGraph::from_onnx_in(&bytes, path.parent(), input_shapes, &[], leave_from)
    }

    /// The stored tensor that `v` holds every element of exactly once: `v` itself, or the one it is a transposed or
    /// reshaped view of.
    pub fn whole_stored(&self, v: ValueId) -> Option<ValueId> {
        match &self.values[v].kind {
            Kind::Const { .. } => Some(v),
            Kind::View(Elements::Even(root, at)) if matches!(self.values[*root].kind, Kind::Const { .. }) => at.is_all_of(self.values[*root].len()).then_some(*root),
            _ => None,
        }
    }

    /// Whether any element of `v` is given at run time or computed (not stored in the model).
    pub fn is_variable(&self, v: ValueId) -> bool {
        match &self.values[v].kind {
            Kind::Input | Kind::Node(_) => true,
            Kind::Const { .. } => false,
            Kind::View(map) => map.roots().any(|r| !matches!(self.values[r].kind, Kind::Const { .. })),
        }
    }

    /// The numbers of `v` if all of them are stored in the model (read from their file if they were left there;
    /// `None` also if that fails, and a run then says why).
    pub fn stored(&self, v: ValueId) -> Option<Vec<f64>> {
        match &self.values[v].kind {
            Kind::Const { data, .. } => data.to_vec().ok(),
            Kind::View(_) if self.is_variable(v) => None,
            Kind::View(map) => {
                let mut readers: BTreeMap<ValueId, Reader<'_>> = BTreeMap::new();
                for r in map.roots() {
                    if let Kind::Const { data, .. } = &self.values[r].kind {
                        readers.entry(r).or_insert_with(|| data.reader(usize::MAX));
                    }
                }
                let out = (0..map.len())
                    .map(|e| {
                        let (r, re) = map.get(e);
                        readers.get_mut(&r).expect("a root").get(re)
                    })
                    .collect();
                readers.into_values().try_for_each(Reader::finish).ok().map(|()| out)
            }
            _ => None,
        }
    }

    /// Whether some stored numbers of the model are left in their file ([`OpGraph::from_onnx_file`]).
    pub fn leaves_weights(&self) -> bool {
        self.values.iter().any(|v| matches!(&v.kind, Kind::Const { data: Numbers::Stored(_), .. }))
    }
}

// ---- reading an ONNX model ----

struct Builder {
    g: OpGraph,
    names: BTreeMap<String, ValueId>,
    /// The ONNX type of the values by name, as far as they are whole numbers or conditions (others: not relied on).
    types: BTreeMap<String, u64>,
    /// Whether the node being read computes in INT32.
    small: bool,
    /// how many node inputs and model outputs name each value
    readers: BTreeMap<String, usize>,
    opset: i64,
}

fn strides_of(dims: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; dims.len()];
    for k in (0..dims.len().saturating_sub(1)).rev() {
        s[k] = s[k + 1] * dims[k + 1];
    }
    s
}

/// The shape two shapes broadcast to.
fn broadcast(at: &str, a: &[usize], b: &[usize]) -> SplitResult<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0; rank];
    for k in 0..rank {
        let da = if k + a.len() >= rank { a[k + a.len() - rank] } else { 1 };
        let db = if k + b.len() >= rank { b[k + b.len() - rank] } else { 1 };
        out[k] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return Err(bad(at, format!("shapes {a:?} and {b:?} do not broadcast"))),
        };
    }
    Ok(out)
}

/// For every element of the broadcast shape `out`, the element of a tensor of shape `dims` it reads: a repeated
/// dimension has distance 0.
fn broadcast_steps(dims: &[usize], out: &[usize], strides: &[isize]) -> Vec<isize> {
    let mut steps = vec![0; out.len() - dims.len()];
    steps.extend(dims.iter().zip(strides).map(|(&d, &s)| if d == 1 { 0 } else { s }));
    steps
}

fn strides_along(dims: &[usize]) -> Vec<isize> {
    strides_of(dims).into_iter().map(|s| s as isize).collect()
}

/// [`broadcast_steps`] of a tensor that holds its elements in order.
fn broadcast_even(dims: &[usize], out: &[usize]) -> Even {
    Even::new(0, out, &broadcast_steps(dims, out, &strides_along(dims)))
}

/// [`broadcast_even`] as a list.
fn broadcast_index(dims: &[usize], out: &[usize]) -> Vec<u32> {
    let total: usize = out.iter().product();
    let offset = out.len() - dims.len();
    let strides = strides_of(dims);
    let mut index = Vec::with_capacity(total);
    let mut counter = vec![0usize; out.len()];
    for _ in 0..total {
        let mut i = 0;
        for k in 0..dims.len() {
            if dims[k] != 1 {
                i += counter[k + offset] * strides[k];
            }
        }
        index.push(i as u32);
        for k in (0..out.len()).rev() {
            counter[k] += 1;
            if counter[k] < out[k] {
                break;
            }
            counter[k] = 0;
        }
    }
    index
}

/// For a tensor of shape `dims` and a sorted set of axes: the offsets of the elements of one row over these
/// axes (row-major), and for every element the first element of its row.
fn rows_over(dims: &[usize], axes: &[usize]) -> (Vec<u32>, Vec<u32>) {
    let strides = strides_of(dims);
    let mut offs = vec![0u32];
    for &a in axes {
        let mut next = Vec::with_capacity(offs.len() * dims[a]);
        for &o in &offs {
            for c in 0..dims[a] {
                next.push(o + (c * strides[a]) as u32);
            }
        }
        offs = next;
    }
    let total: usize = dims.iter().product();
    let mut base = Vec::with_capacity(total);
    for e in 0..total {
        let mut b = e;
        for &a in axes {
            b -= ((e / strides[a]) % dims[a]) * strides[a];
        }
        base.push(b as u32);
    }
    (offs, base)
}

fn axis_of(at: &str, axis: i64, rank: usize) -> SplitResult<usize> {
    let a = if axis < 0 { axis + rank as i64 } else { axis };
    if a < 0 || a >= rank.max(1) as i64 {
        return Err(bad(at, format!("axis {axis} for a tensor of {rank} dimensions")));
    }
    Ok(a as usize)
}

fn ints_attr(n: &Node, name: &str) -> SplitResult<Option<Vec<i64>>> {
    match n.attrs.get(name) {
        None => Ok(None),
        Some(Attr::Ints(v)) => Ok(Some(v.clone())),
        Some(_) => Err(bad(&n.at(), format!("attribute {name} is not a list of whole numbers"))),
    }
}

fn str_attr<'a>(n: &'a Node, name: &str, default: &'a str) -> SplitResult<&'a str> {
    match n.attrs.get(name) {
        None => Ok(default),
        Some(Attr::Str(s)) => Ok(s.as_str()),
        Some(_) => Err(bad(&n.at(), format!("attribute {name} is not a text"))),
    }
}

fn sizes(at: &str, what: &str, v: Vec<i64>, min: i64) -> SplitResult<Vec<usize>> {
    v.into_iter().map(|x| if x >= min { Ok(x as usize) } else { Err(bad(at, format!("{what} {x}"))) }).collect()
}

impl Builder {
    fn push(&mut self, name: &str, dims: Vec<usize>, int: bool, kind: Kind) -> ValueId {
        self.g.values.push(Value { name: name.to_string(), dims, int, small: int && self.small, kind });
        let v = self.g.values.len() - 1;
        if !name.is_empty() {
            self.names.insert(name.to_string(), v);
        }
        v
    }

    fn arg(&self, n: &Node, k: usize) -> SplitResult<ValueId> {
        let name = n.inputs.get(k).filter(|s| !s.is_empty()).ok_or_else(|| bad(&n.at(), format!("input {k} is missing")))?;
        self.names.get(name).copied().ok_or_else(|| bad(&n.at(), format!("its input {name} has no value yet")))
    }

    fn opt(&self, n: &Node, k: usize) -> SplitResult<Option<ValueId>> {
        match n.inputs.get(k) {
            Some(s) if !s.is_empty() => self.arg(n, k).map(Some),
            _ => Ok(None),
        }
    }

    fn dims(&self, v: ValueId) -> &[usize] {
        &self.g.values[v].dims
    }

    /// Whole numbers stored in the model (a shape, axes, indices); `E_DYNAMIC_SHAPE` if they are computed.
    fn ints(&self, v: ValueId) -> SplitResult<Vec<i64>> {
        let data = self.g.stored(v).ok_or_else(|| SplitError::dynamic_shape(self.g.values[v].name.clone()))?;
        Ok(data.iter().map(|&x| x as i64).collect())
    }

    fn float_arg(&self, n: &Node, k: usize) -> SplitResult<ValueId> {
        let v = self.arg(n, k)?;
        if self.g.values[v].int {
            return Err(SplitError::unsupported_dtype("INT64", n.at()));
        }
        Ok(v)
    }

    /// A value whose element `e` is element `src[e].1` of value `src[e].0`; `like` is a value of its type (there
    /// may be no element to take it from).
    fn view(&mut self, like: ValueId, name: &str, dims: Vec<usize>, src: Vec<(ValueId, usize)>) -> ValueId {
        debug_assert_eq!(dims.iter().product::<usize>(), src.len());
        let int = self.g.values[like].int;
        let map: Vec<(u32, u32)> = src
            .into_iter()
            .map(|(v, e)| {
                let (r, re) = self.g.root(v, e);
                (r as u32, re as u32)
            })
            .collect();
        self.push(name, dims, int, Kind::View(Elements::List(map)))
    }

    /// Where the elements of `v` are, if they lie at even distances in one value that is not a view, or in the elements of a
    /// long view: that value or view, the first element, and the distance between neighbours along each dimension of `v`.
    /// A transposed matrix then needs no list as long as the matrix.
    fn even(&mut self, v: ValueId) -> Option<(Base, usize, Vec<isize>)> {
        let value = &self.g.values[v];
        let along = match &value.kind {
            Kind::View(Elements::Even(root, x)) => x.steps_over(&value.dims).map(|steps| (Base::Value(*root), x.first, steps)),
            Kind::View(Elements::Chosen { of, at, .. }) => at.steps_over(&value.dims).map(|steps| (Base::Shared(of.clone()), at.first, steps)),
            Kind::View(_) => None,
            _ => Some((Base::Value(v), 0, strides_along(&value.dims))),
        };
        if along.is_some() || value.len() < LONG_LIST {
            return along;
        }
        let steps = strides_along(&value.dims);
        Some((Base::Shared(self.shared(v)), 0, steps))
    }

    /// The elements of the view `v`, held once for all views of them.
    fn shared(&mut self, v: ValueId) -> Arc<Elements> {
        let Kind::View(elements) = &mut self.g.values[v].kind else { unreachable!("a view") };
        let roots = distinct(elements.roots());
        let at = Even::new(0, &[elements.len()], &[1]);
        let of = Arc::new(std::mem::replace(elements, Elements::List(Vec::new())));
        *elements = Elements::Chosen { of: of.clone(), at, roots };
        of
    }

    /// A view of elements at even distances ([`Builder::even`]).
    fn even_view(&mut self, like: ValueId, name: &str, dims: Vec<usize>, first: usize, steps: &[isize], base: Base) -> ValueId {
        let int = self.g.values[like].int;
        let elements = Builder::at_even(base, first, &dims, steps);
        self.push(name, dims, int, Kind::View(elements))
    }

    fn at_even(base: Base, first: usize, dims: &[usize], steps: &[isize]) -> Elements {
        let at = Even::new(first, dims, steps);
        match base {
            Base::Value(root) => Elements::Even(root, at),
            Base::Shared(of) if at.len() < LONG_LIST => Elements::List((0..at.len()).map(|e| of.get(at.at(e))).map(|(r, e)| (r as u32, e as u32)).collect()),
            Base::Shared(of) => {
                let roots = distinct((0..at.len()).map(|e| of.get(at.at(e)).0));
                Elements::Chosen { of, at, roots }
            }
        }
    }

    /// The elements of a `Where` with a stored condition (`takes_a(i)`: element `i` is that of `a`), without a list of
    /// them; `None` if they are few, or `a` or `b` does not allow it.
    fn either(&mut self, a: ValueId, b: ValueId, dims: &[usize], takes_a: impl Fn(usize) -> bool) -> Option<Elements> {
        let len: usize = dims.iter().product();
        if len < LONG_LIST {
            return None;
        }
        let mut second = vec![0u64; len.div_ceil(64)];
        (0..len).filter(|&e| !takes_a(e)).for_each(|e| second[e / 64] |= 1 << (e % 64));
        let mut stretched = |v: ValueId| {
            let (base, first, steps) = self.even(v)?;
            Some(Builder::at_even(base, first, dims, &broadcast_steps(self.dims(v), dims, &steps)))
        };
        let from = Box::new([stretched(a)?, stretched(b)?]);
        let roots = distinct((0..len).map(|e| from[(second[e / 64] >> (e % 64) & 1) as usize].get(e).0));
        Some(Elements::Either { from, second, roots })
    }

    /// `v` repeated to the shape `dims`, which it broadcasts to.
    fn expanded(&mut self, v: ValueId, name: &str, dims: Vec<usize>) -> ValueId {
        if self.dims(v).iter().product::<usize>() == dims.iter().product() {
            return self.reshaped(name, v, dims);
        }
        if let Some((root, first, steps)) = self.even(v) {
            let steps = broadcast_steps(self.dims(v), &dims, &steps);
            return self.even_view(v, name, dims, first, &steps, root);
        }
        let index = broadcast_index(self.dims(v), &dims);
        self.view(v, name, dims, index.into_iter().map(|e| (v, e as usize)).collect())
    }

    /// Which elements `v` consists of.
    fn elements(&mut self, v: ValueId) -> Elements {
        if matches!(&self.g.values[v].kind, Kind::View(Elements::List(list)) if list.len() >= LONG_LIST) {
            self.shared(v);
        }
        match &self.g.values[v].kind {
            Kind::View(elements) => elements.clone(),
            _ => Elements::Even(v, Even::new(0, &[self.g.values[v].len()], &[1])),
        }
    }

    /// The same elements in the same order under another shape.
    fn reshaped(&mut self, name: &str, v: ValueId, dims: Vec<usize>) -> ValueId {
        let int = self.g.values[v].int;
        let elements = self.elements(v);
        self.push(name, dims, int, Kind::View(elements))
    }

    /// Adds a computing node; if all it reads is stored in the model and none of it is a parameter, its result
    /// is computed now and stored as a constant. A node that reads parameters only (an interpolated position
    /// embedding, the fixed geometry of a mesh) stays a node, so that a training step reaches the parameters.
    fn compute(&mut self, n: &Node, op: Op, dims: Vec<usize>) -> SplitResult<ValueId> {
        self.compute_as(n, &n.outputs[0], op, dims)
    }

    /// [`Builder::compute`] for a value named `name` (an extra output of the node, or a step inside it).
    fn compute_as(&mut self, n: &Node, name: &str, op: Op, dims: Vec<usize>) -> SplitResult<ValueId> {
        self.compute_typed(n, name, op, dims, false)
    }

    /// [`Builder::compute_as`]; `int`: the result is whole numbers.
    fn compute_typed(&mut self, n: &Node, name: &str, mut op: Op, dims: Vec<usize>, int: bool) -> SplitResult<ValueId> {
        let mut operands = op.operands();
        let mut variable = operands.iter().any(|&v| self.g.is_variable(v));
        let is_param = |g: &OpGraph, v: ValueId| matches!(g.values[v].kind, Kind::Const { param: true, .. }) && g.values[v].len() > 0;
        let param_in = |g: &OpGraph, v: ValueId| match &g.values[v].kind {
            Kind::View(map) => map.roots().any(|r| is_param(g, r)),
            _ => is_param(g, v),
        };
        if variable || operands.iter().any(|&v| param_in(&self.g, v)) {
            if let Some((x, needed)) = self.without_point(&op, dims.iter().product()) {
                let owned = self.owned(n, x, &needed);
                op.replace_operand(x, owned);
                operands = op.operands();
                variable = true;
            }
        }
        let out = self.push(name, dims, int, Kind::Node(self.g.nodes.len()));
        self.g.nodes.push(OpNode { name: n.name.clone(), onnx_op: n.op.clone(), op, out });
        if !variable {
            if operands.iter().any(|&v| param_in(&self.g, v)) {
                return Ok(out);
            }
            let data = crate::oprun::fold(&self.g, self.g.nodes.len() - 1)?;
            self.g.nodes.pop();
            self.g.values[out].kind = Kind::Const { data: data.into(), param: false };
        }
        Ok(out)
    }

    /// The output elements of an element-by-element operator that read stored numbers only have no point to belong
    /// to. If there are any: the widest floating-point operand, and which of its elements they read.
    fn without_point(&self, op: &Op, len: usize) -> Option<(ValueId, Vec<bool>)> {
        let same = Even::new(0, &[len], &[1]);
        let reads: Vec<(ValueId, &Even)> = match op {
            Op::Unary { x, .. } | Op::BatchNorm { x, .. } => vec![(*x, &same)],
            Op::Binary { a, b, ia, ib, .. } => vec![(*a, ia), (*b, ib)],
            Op::Where { c, a, b, ic, ia, ib } => vec![(*a, ia), (*b, ib), (*c, ic)],
            _ => return None,
        };
        // an operand without a stored number leaves none alone
        let some_stored = |v: ValueId| match &self.g.values[v].kind {
            Kind::View(map) => map.roots().any(|r| matches!(self.g.values[r].kind, Kind::Const { .. })),
            kind => matches!(kind, Kind::Const { .. }),
        };
        if !reads.iter().all(|r| some_stored(r.0)) {
            return None;
        }
        let stored = |v: ValueId, e: usize| matches!(self.g.values[self.g.root(v, e).0].kind, Kind::Const { .. });
        let alone: Vec<usize> = (0..len).filter(|&i| reads.iter().all(|r| stored(r.0, r.1.at(i)))).collect();
        if alone.is_empty() {
            return None;
        }
        let &(x, _) = reads.iter().filter(|r| !self.g.values[r.0].int).max_by_key(|r| self.g.values[r.0].len())?;
        let mut needed = vec![false; self.g.values[x].len()];
        for r in reads.iter().filter(|r| r.0 == x) {
            alone.iter().for_each(|&i| needed[r.1.at(i)] = true);
        }
        Some((x, needed))
    }

    /// The value `x` with its `needed` elements, stored numbers, taken over by points: a node gives each of them
    /// unchanged (the smallest of one element), so that what is computed from them has a device, and a training
    /// step reaches them.
    fn owned(&mut self, n: &Node, x: ValueId, needed: &[bool]) -> ValueId {
        let taken_from: Vec<(ValueId, usize)> = (0..needed.len()).filter(|&e| needed[e]).map(|e| (x, e)).collect();
        let count = taken_from.len();
        let from = self.view(x, "", vec![count], taken_from);
        let taken = self.push("", vec![count], false, Kind::Node(self.g.nodes.len()));
        let op = Op::Extreme { x: from, base: (0..count as u32).collect(), offs: vec![0], max: false };
        self.g.nodes.push(OpNode { name: n.name.clone(), onnx_op: n.op.clone(), op, out: taken });
        let mut next = 0..count;
        let src = needed.iter().enumerate().map(|(e, &t)| if t { (taken, next.next().expect("counted")) } else { (x, e) }).collect();
        let dims = self.dims(x).to_vec();
        self.view(x, "", dims, src)
    }

    fn window(&self, n: &Node, in_spatial: &[usize], kernel: Vec<usize>, pooling: bool) -> SplitResult<Window> {
        let at = n.at();
        let rank = in_spatial.len();
        if rank == 0 || rank > 3 || kernel.len() != rank {
            return Err(bad(&at, format!("a kernel of {} dimensions over {rank} spatial dimensions: one to three, the same number, are read", kernel.len())));
        }
        let strides = sizes(&at, "stride", ints_attr(n, "strides")?.unwrap_or_else(|| vec![1; rank]), 1)?;
        let dilations = sizes(&at, "dilation", ints_attr(n, "dilations")?.unwrap_or_else(|| vec![1; rank]), 1)?;
        if strides.len() != rank || dilations.len() != rank || kernel.iter().any(|&k| k == 0) {
            return Err(bad(&at, "strides, dilations and the kernel must have one positive entry per spatial dimension"));
        }
        let ceil = pooling && n.int("ceil_mode", 0)? != 0;
        let span: Vec<usize> = (0..rank).map(|k| dilations[k] * (kernel[k] - 1) + 1).collect();
        let (mut begin, mut end) = (vec![0usize; rank], vec![0usize; rank]);
        match str_attr(n, "auto_pad", "NOTSET")? {
            // ONNX Runtime pads as if the kernel were not dilated, ONNX's reference pads the dilated one
            "SAME_UPPER" | "SAME_LOWER" if pooling && dilations.iter().any(|&d| d > 1) => return Err(bad(&at, "auto_pad with dilations in a pooling: implementations differ, give pads")),
            "NOTSET" => {
                if let Some(p) = ints_attr(n, "pads")? {
                    let p = sizes(&at, "padding", p, 0)?;
                    if p.len() != 2 * rank {
                        return Err(bad(&at, "pads must have two entries per spatial dimension"));
                    }
                    begin = p[..rank].to_vec();
                    end = p[rank..].to_vec();
                }
            }
            "VALID" => {}
            mode @ ("SAME_UPPER" | "SAME_LOWER") => {
                for k in 0..rank {
                    let out = in_spatial[k].div_ceil(strides[k]);
                    let total = ((out - 1) * strides[k] + span[k]).saturating_sub(in_spatial[k]);
                    let small = total / 2;
                    (begin[k], end[k]) = if mode == "SAME_UPPER" { (small, total - small) } else { (total - small, small) };
                }
            }
            other => return Err(bad(&at, format!("auto_pad {other}"))),
        }
        let mut out_spatial = Vec::with_capacity(rank);
        for k in 0..rank {
            let padded = in_spatial[k] + begin[k] + end[k];
            if padded < span[k] {
                return Err(bad(&at, format!("a kernel spanning {} over {} elements with padding", span[k], in_spatial[k])));
            }
            let free = padded - span[k];
            let mut out = if ceil { free.div_ceil(strides[k]) + 1 } else { free / strides[k] + 1 };
            // with rounding up, the last window must start inside the input or its left padding
            if ceil && (out - 1) * strides[k] >= in_spatial[k] + begin[k] {
                out -= 1;
            }
            out_spatial.push(out);
        }
        Ok(Window { kernel, strides, pads: begin, dilations, in_spatial: in_spatial.to_vec(), out_spatial })
    }

    fn binary(&mut self, n: &Node, f: Binary) -> SplitResult<()> {
        let (a, b) = (self.arg(n, 0)?, self.arg(n, 1)?);
        if self.g.values[a].int && self.g.values[b].int && matches!(f, Binary::Add | Binary::Sub | Binary::Mul | Binary::Div) {
            return self.whole(n, &n.outputs[0], f, a, b).map(|_| ());
        }
        let (a, b) = (self.float_arg(n, 0)?, self.float_arg(n, 1)?);
        let dims = broadcast(&n.at(), self.dims(a), self.dims(b))?;
        let (ia, ib) = (broadcast_even(self.dims(a), &dims), broadcast_even(self.dims(b), &dims));
        self.compute(n, Op::Binary { a, b, f, ia, ib }, dims)?;
        Ok(())
    }

    /// `Add`, `Sub`, `Mul`, `Div` (toward zero), `Max`, `Min` of whole numbers stored in the model, as exporters write the
    /// arithmetic of shapes and indices: computed now, exactly. Numbers of more than 53 bits stop with
    /// `E_BAD_INPUT`. Of whole numbers given or computed at run time (positions counted from a mask) it is a node;
    /// their division is not read (`E_UNSUPPORTED_DTYPE`).
    fn whole(&mut self, n: &Node, name: &str, f: Binary, a: ValueId, b: ValueId) -> SplitResult<ValueId> {
        let at = n.at();
        let dims = broadcast(&at, self.dims(a), self.dims(b))?;
        let (ia, ib) = (broadcast_even(self.dims(a), &dims), broadcast_even(self.dims(b), &dims));
        let (Some(x), Some(y)) = (self.g.stored(a), self.g.stored(b)) else {
            if f == Binary::Div {
                return Err(SplitError::unsupported_dtype("INT64", at));
            }
            return self.compute_typed(n, name, Op::Binary { a, b, f, ia, ib }, dims, true);
        };
        let small = self.small;
        let exact = |v: Option<i64>| v.filter(|v| if small { i32::try_from(*v).is_ok() } else { v.unsigned_abs() < 1 << 53 });
        let mut data = Vec::with_capacity(ia.len());
        for i in 0..ia.len() {
            let (x, y) = (x[ia.at(i)] as i64, y[ib.at(i)] as i64);
            let r = exact(Some(x)).and(exact(Some(y))).and(match f {
                Binary::Add => x.checked_add(y),
                Binary::Sub => x.checked_sub(y),
                Binary::Mul => x.checked_mul(y),
                Binary::Max => Some(x.max(y)),
                Binary::Min => Some(x.min(y)),
                _ => x.checked_div(y),
            });
            data.push(exact(r).ok_or_else(|| bad(&at, format!("{} of the whole numbers {x} and {y}", n.op)))? as f64);
        }
        Ok(self.push(name, dims, true, Kind::Const { data: data.into(), param: false }))
    }

    /// An element-by-element node of two operands inside a decomposed operator; `name` names its result.
    fn binary_as(&mut self, n: &Node, name: &str, f: Binary, a: ValueId, b: ValueId) -> SplitResult<ValueId> {
        let dims = broadcast(&n.at(), self.dims(a), self.dims(b))?;
        let (ia, ib) = (broadcast_even(self.dims(a), &dims), broadcast_even(self.dims(b), &dims));
        self.compute_as(n, name, Op::Binary { a, b, f, ia, ib }, dims)
    }

    fn unary_as(&mut self, n: &Node, name: &str, f: Unary, x: ValueId) -> SplitResult<ValueId> {
        let dims = self.dims(x).to_vec();
        self.compute_as(n, name, Op::Unary { x, f }, dims)
    }

    /// A stored number of the model's format (a constant of a decomposed operator's formula).
    fn number(&mut self, v: f64) -> ValueId {
        let v = self.g.format.r(v);
        self.push("", vec![], false, Kind::Const { data: vec![v].into(), param: false })
    }

    /// `Gelu`, taken apart as ONNX defines it: `x * (0.5 * (1 + erf(x / sqrt(2))))`, or with `tanh`:
    /// `(0.5 * x) * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * ((x * x) * x))))`.
    fn gelu(&mut self, n: &Node, tanh: bool) -> SplitResult<()> {
        let x = self.float_arg(n, 0)?;
        let out = n.outputs[0].clone();
        let step = |s: &str| format!("{out}.{s}");
        let (half, one) = (self.number(0.5), self.number(1.0));
        if tanh {
            let (k, cubic) = (self.number(libm::sqrt(2.0 / core::f64::consts::PI)), self.number(0.044715));
            let x2 = self.binary_as(n, &step("square"), Binary::Mul, x, x)?;
            let x3 = self.binary_as(n, &step("cube"), Binary::Mul, x2, x)?;
            let a = self.binary_as(n, &step("cubic"), Binary::Mul, cubic, x3)?;
            let b = self.binary_as(n, &step("inner"), Binary::Add, x, a)?;
            let c = self.binary_as(n, &step("scaled"), Binary::Mul, k, b)?;
            let t = self.unary_as(n, &step("tanh"), Unary::Tanh, c)?;
            let p = self.binary_as(n, &step("one_plus"), Binary::Add, one, t)?;
            let hx = self.binary_as(n, &step("half"), Binary::Mul, half, x)?;
            self.binary_as(n, &out, Binary::Mul, hx, p)?;
        } else {
            let root = self.g.format.sqrt(2.0);
            let root = self.number(root);
            let t = self.binary_as(n, &step("scaled"), Binary::Div, x, root)?;
            let e = self.unary_as(n, &step("erf"), Unary::Erf, t)?;
            let p = self.binary_as(n, &step("one_plus"), Binary::Add, one, e)?;
            let hp = self.binary_as(n, &step("half"), Binary::Mul, half, p)?;
            self.binary_as(n, &out, Binary::Mul, x, hp)?;
        }
        Ok(())
    }

    /// `Mish`, taken apart as ONNX defines it: `x * tanh(softplus(x))`.
    fn mish(&mut self, n: &Node) -> SplitResult<()> {
        let x = self.float_arg(n, 0)?;
        let out = n.outputs[0].clone();
        let soft = self.unary_as(n, &format!("{out}.softplus"), Unary::Softplus, x)?;
        let t = self.unary_as(n, &format!("{out}.tanh"), Unary::Tanh, soft)?;
        self.binary_as(n, &out, Binary::Mul, x, t).map(|_| ())
    }

    /// `ReduceSum`, `ReduceMean` of `x` (also the sum inside `ReduceSumSquare`).
    fn reduce(&mut self, n: &Node, x: ValueId, mean: bool) -> SplitResult<()> {
        let at = n.at();
        let out_name = n.outputs[0].clone();
        let d = self.dims(x).to_vec();
        let axes = match ints_attr(n, "axes")? {
            Some(a) => Some(a),
            None => match self.opt(n, 1)? {
                Some(a) => Some(self.ints(a)?),
                None => None,
            },
        };
        let mut axes: Vec<usize> = match axes {
            Some(a) if !a.is_empty() => a.iter().map(|&v| axis_of(&at, v, d.len())).collect::<SplitResult<_>>()?,
            _ if n.int("noop_with_empty_axes", 0)? != 0 => {
                self.names.insert(out_name, x);
                return Ok(());
            }
            _ => (0..d.len()).collect(),
        };
        axes.sort_unstable();
        axes.dedup();
        let keep = n.int("keepdims", 1)? != 0;
        let dims: Vec<usize> = (0..d.len()).filter(|k| keep || !axes.contains(k)).map(|k| if axes.contains(&k) { 1 } else { d[k] }).collect();
        if d.iter().product::<usize>() == 0 {
            // a tensor without elements: a sum over nothing is 0; a mean over nothing has no value
            if mean && dims.iter().product::<usize>() > 0 {
                return Err(bad(&at, format!("the mean over no element (input of shape {d:?})")));
            }
            let count = dims.iter().product();
            let int = self.g.values[x].int;
            self.push(&out_name, dims, int, Kind::Const { data: vec![0.0; count].into(), param: false });
            return Ok(());
        }
        let (offs, all_base) = rows_over(&d, &axes);
        // the output elements in row-major order are the rows in increasing order of their first element
        let base: Vec<u32> = (0..all_base.len() as u32).filter(|&e| all_base[e as usize] == e).collect();
        let int = self.g.values[x].int;
        self.compute_typed(n, &out_name, Op::Reduce { x, base, offs, mean }, dims, int)?;
        Ok(())
    }

    fn unary(&mut self, n: &Node, f: Unary) -> SplitResult<()> {
        let x = self.float_arg(n, 0)?;
        let dims = self.dims(x).to_vec();
        self.compute(n, Op::Unary { x, f }, dims)?;
        Ok(())
    }

    /// `a` times `b` with ONNX's rules for vectors and for leading (batch) dimensions; then Gemm's scale and
    /// third operand.
    fn matmul(&mut self, n: &Node, a: ValueId, b: ValueId, c: Option<ValueId>, alpha: f64, beta: f64) -> SplitResult<()> {
        let at = n.at();
        let (ad, bd) = (self.dims(a).to_vec(), self.dims(b).to_vec());
        if ad.is_empty() || bd.is_empty() {
            return Err(bad(&at, "MatMul of a single number"));
        }
        // a vector on the left is a row, on the right a column; that dimension is dropped from the result
        let (a_batch, rows, inner) = match ad.len() {
            1 => (&ad[..0], 1, ad[0]),
            r => (&ad[..r - 2], ad[r - 2], ad[r - 1]),
        };
        let (b_batch, inner_b, cols) = match bd.len() {
            1 => (&bd[..0], bd[0], 1),
            r => (&bd[..r - 2], bd[r - 2], bd[r - 1]),
        };
        if inner != inner_b {
            return Err(bad(&at, format!("shapes {ad:?} and {bd:?} cannot be multiplied")));
        }
        let batch = broadcast(&at, a_batch, b_batch)?;
        let (ba, bb) = (broadcast_index(a_batch, &batch), broadcast_index(b_batch, &batch));
        let mut dims = batch.clone();
        if ad.len() >= 2 {
            dims.push(rows);
        }
        if bd.len() >= 2 {
            dims.push(cols);
        }
        let c = match c {
            None => None,
            Some(c) => {
                let full = [rows, cols];
                if broadcast(&at, self.dims(c), &full)? != full {
                    return Err(bad(&at, format!("its third input of shape {:?} does not broadcast to {full:?}", self.dims(c))));
                }
                Some((c, broadcast_index(self.dims(c), &full)))
            }
        };
        self.compute(n, Op::MatMul { a, b, rows, inner, cols, ba, bb, c, alpha, beta }, dims)?;
        Ok(())
    }

    fn transposed(&mut self, v: ValueId, perm: &[usize]) -> ValueId {
        let dims = self.dims(v).to_vec();
        let strides = strides_of(&dims);
        let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
        if let Some((root, first, steps)) = self.even(v) {
            let steps: Vec<isize> = perm.iter().map(|&p| steps[p]).collect();
            return self.even_view(v, "", out_dims, first, &steps, root);
        }
        let total: usize = dims.iter().product();
        let mut src = Vec::with_capacity(total);
        let mut counter = vec![0usize; dims.len()];
        for _ in 0..total {
            let e: usize = (0..perm.len()).map(|k| counter[k] * strides[perm[k]]).sum();
            src.push((v, e));
            for k in (0..out_dims.len()).rev() {
                counter[k] += 1;
                if counter[k] < out_dims[k] {
                    break;
                }
                counter[k] = 0;
            }
        }
        self.view(v, "", out_dims, src)
    }

    fn name_out(&mut self, n: &Node, v: ValueId) {
        self.names.insert(n.outputs[0].clone(), v);
    }

    /// The ONNX type of what node `n` computes, if it is whole numbers or conditions. [`Value`] holds them all alike; the
    /// width matters for a `Cast` and for arithmetic.
    fn type_of(&self, n: &Node) -> u64 {
        let input = |k: usize| n.inputs.get(k).and_then(|name| self.types.get(name)).copied().unwrap_or(INT64);
        match n.op.as_str() {
            "Cast" => n.int("to", 0).unwrap_or(0) as u64,
            "Constant" | "ConstantOfShape" if n.tensor_type != 0 => n.tensor_type,
            "Constant" | "ConstantOfShape" | "Shape" => INT64,
            "Equal" | "Greater" | "GreaterOrEqual" | "LessOrEqual" | "And" | "IsNaN" => BOOL,
            "Where" => input(1),
            _ => input(0),
        }
    }

    /// Reads one node, and notes the types of its results.
    fn typed_node(&mut self, n: &Node) -> SplitResult<()> {
        let t = self.type_of(n);
        self.small = t == INT32;
        let read = self.node(n);
        self.small = false;
        n.outputs.iter().for_each(|name| {
            self.types.insert(name.clone(), t);
        });
        read
    }

    fn node(&mut self, n: &Node) -> SplitResult<()> {
        let at = n.at();
        if n.outputs.first().map_or(true, |s| s.is_empty()) {
            return Err(bad(&at, "the node has no output"));
        }
        let out_name = n.outputs[0].clone();
        match n.op.as_str() {
            "Add" => self.binary(n, Binary::Add),
            "Sub" => self.binary(n, Binary::Sub),
            "Mul" => self.binary(n, Binary::Mul),
            "Div" => self.binary(n, Binary::Div),
            "Pow" => {
                // a stored exponent is a constant of the formula, not a weight: a training step leaves it
                let e = self.float_arg(n, 1)?;
                for k in 0..self.g.values[e].len() {
                    let (r, _) = self.g.root(e, k);
                    if let Kind::Const { param, .. } = &mut self.g.values[r].kind {
                        *param = false;
                    }
                }
                self.binary(n, Binary::Pow)
            }
            "Equal" => {
                // whole numbers or numbers of the format, the two of one kind; the result is a condition
                let (a, b) = (self.arg(n, 0)?, self.arg(n, 1)?);
                if self.g.values[a].int != self.g.values[b].int {
                    return Err(bad(&at, "Equal of whole numbers with floating-point numbers"));
                }
                let dims = broadcast(&at, self.dims(a), self.dims(b))?;
                let (ia, ib) = (broadcast_even(self.dims(a), &dims), broadcast_even(self.dims(b), &dims));
                let out = self.compute(n, Op::Binary { a, b, f: Binary::Equal, ia, ib }, dims)?;
                self.g.values[out].int = true;
                Ok(())
            }
            "Shape" => {
                let v = self.arg(n, 0)?;
                let rank = self.dims(v).len() as i64;
                let clamp = |x: i64| (if x < 0 { x + rank } else { x }).clamp(0, rank) as usize;
                let (start, end) = (clamp(n.int("start", 0)?), clamp(n.int("end", rank)?));
                let data: Vec<f64> = self.dims(v)[start..end.max(start)].iter().map(|&d| d as f64).collect();
                self.push(&out_name, vec![data.len()], true, Kind::Const { data: data.into(), param: false });
                Ok(())
            }
            "Expand" => {
                let v = self.arg(n, 0)?;
                let shape = sizes(&at, "size", self.ints(self.arg(n, 1)?)?, 0)?;
                let dims = broadcast(&at, self.dims(v), &shape)?;
                self.expanded(v, &out_name, dims);
                Ok(())
            }
            "Where" => {
                let (c, a, b) = (self.arg(n, 0)?, self.arg(n, 1)?, self.arg(n, 2)?);
                if !self.g.values[c].int {
                    return Err(bad(&at, "the condition of a Where must be a condition or whole numbers"));
                }
                let int = self.g.values[a].int;
                if int != self.g.values[b].int {
                    return Err(bad(&at, "Where between whole numbers and floating-point numbers"));
                }
                let dims = broadcast(&at, &broadcast(&at, self.dims(a), self.dims(b))?, self.dims(c))?;
                let (ic, ia, ib) = (broadcast_even(self.dims(c), &dims), broadcast_even(self.dims(a), &dims), broadcast_even(self.dims(b), &dims));
                let out = match self.g.stored(c) {
                    // a stored condition only chooses elements: no node
                    // the same everywhere (a test that every index of a list is in range): one of the two, repeated if
                    // it is smaller, without a list
                    Some(cond) if !cond.is_empty() && cond.iter().all(|&x| (x != 0.0) == (cond[0] != 0.0)) => {
                        let one = if cond[0] != 0.0 { a } else { b };
                        self.expanded(one, &out_name, dims)
                    }
                    Some(cond) => match self.either(a, b, &dims, |i| cond[ic.at(i)] != 0.0) {
                        Some(elements) => self.push(&out_name, dims, int, Kind::View(elements)),
                        None => {
                            let src = (0..ic.len()).map(|i| if cond[ic.at(i)] != 0.0 { (a, ia.at(i)) } else { (b, ib.at(i)) }).collect();
                            self.view(a, &out_name, dims, src)
                        }
                    },
                    None => self.compute(n, Op::Where { c, a, b, ic, ia, ib }, dims)?,
                };
                self.g.values[out].int = int;
                Ok(())
            }
            "Relu" => self.unary(n, Unary::Relu),
            "Neg" => self.unary(n, Unary::Neg),
            "Reciprocal" => self.unary(n, Unary::Reciprocal),
            "Exp" => self.unary(n, Unary::Exp),
            "Sin" => self.unary(n, Unary::Sin),
            "Cos" => self.unary(n, Unary::Cos),
            "Tan" => self.unary(n, Unary::Tan),
            "ConstantOfShape" => {
                let shape = sizes(&at, "size", self.ints(self.arg(n, 0)?)?, 0)?;
                let (int, value) = match n.attrs.get("value") {
                    None => (false, 0.0),
                    Some(Attr::Tensor(t)) if t.data.len() == 1 => (t.dtype == Dtype::I64, if t.dtype == Dtype::I64 { t.data[0] } else { self.g.format.r(t.data[0]) }),
                    Some(_) => return Err(bad(&at, "value must be a tensor of one element")),
                };
                let count = shape.iter().product();
                self.push(&out_name, shape, int, Kind::Const { data: vec![value; count].into(), param: false });
                Ok(())
            }
            "Range" => {
                let parts: Vec<ValueId> = (0..3).map(|k| self.arg(n, k)).collect::<SplitResult<_>>()?;
                let int = self.g.values[parts[0]].int;
                let mut numbers = [0.0f64; 3];
                for (k, &v) in parts.iter().enumerate() {
                    // the length of the result depends on them: they must be stored
                    let data = self.g.stored(v).ok_or_else(|| SplitError::dynamic_shape(self.g.values[v].name.clone()))?;
                    if data.len() != 1 || self.g.values[v].int != int {
                        return Err(bad(&at, "start, limit and delta must be single numbers of one type"));
                    }
                    numbers[k] = data[0];
                }
                let [start, limit, delta] = numbers;
                if delta == 0.0 {
                    return Err(bad(&at, "a delta of 0"));
                }
                let count = ((limit - start) / delta).ceil().max(0.0) as usize;
                let f = self.g.format;
                let data: Vec<f64> = (0..count).map(|k| if int { start + k as f64 * delta } else { f.a(start, f.m(k as f64, delta)) }).collect();
                self.push(&out_name, vec![count], int, Kind::Const { data: data.into(), param: false });
                Ok(())
            }
            "Split" => {
                let v = self.arg(n, 0)?;
                let d = self.dims(v).to_vec();
                let axis = axis_of(&at, n.int("axis", 0)?, d.len())?;
                let given = match ints_attr(n, "split")? {
                    Some(sp) => Some(sp),
                    None => match self.opt(n, 1)? {
                        Some(sp) => Some(self.ints(sp)?),
                        None => None,
                    },
                };
                let parts: Vec<usize> = match given {
                    Some(sp) => sizes(&at, "size", sp, 0)?,
                    None => {
                        // equal parts, the last one smaller if the axis does not divide
                        let count = match n.int("num_outputs", 0)? {
                            0 => n.outputs.len(),
                            c => c as usize,
                        };
                        let size = d[axis].div_ceil(count.max(1));
                        (0..count).map(|k| size.min(d[axis].saturating_sub(k * size))).collect()
                    }
                };
                if parts.iter().sum::<usize>() != d[axis] || parts.len() != n.outputs.len() {
                    return Err(bad(&at, format!("parts {parts:?} for {} outputs along an axis of {}", n.outputs.len(), d[axis])));
                }
                let outer: usize = d[..axis].iter().product();
                let inner: usize = d[axis + 1..].iter().product();
                let mut first = 0;
                for (k, &size) in parts.iter().enumerate() {
                    let mut dims = d.clone();
                    dims[axis] = size;
                    if let Some((root, at, steps)) = self.even(v).filter(|_| size > 0) {
                        if !n.outputs[k].is_empty() {
                            self.even_view(v, &n.outputs[k].clone(), dims, at.wrapping_add_signed(first as isize * steps[axis]), &steps, root);
                        }
                        first += size;
                        continue;
                    }
                    let mut src = Vec::with_capacity(outer * size * inner);
                    for o in 0..outer {
                        src.extend((0..size * inner).map(|e| (v, (o * d[axis] + first) * inner + e)));
                    }
                    first += size;
                    if !n.outputs[k].is_empty() {
                        self.view(v, &n.outputs[k].clone(), dims, src);
                    }
                }
                Ok(())
            }
            "Einsum" => self.einsum(n),
            "ConvTranspose" => {
                let (x, w) = (self.float_arg(n, 0)?, self.float_arg(n, 1)?);
                let b = match self.opt(n, 2)? {
                    Some(_) => Some(self.float_arg(n, 2)?),
                    None => None,
                };
                let (xd, wd) = (self.dims(x).to_vec(), self.dims(w).to_vec());
                let group = n.int("group", 1)?;
                if xd.len() < 3 || wd.len() != xd.len() || xd.len() > 5 || group < 1 || xd[1] != wd[0] || wd[0] % group as usize != 0 {
                    return Err(bad(&at, format!("ConvTranspose of an input of shape {xd:?} with weights of shape {wd:?} and group {group}")));
                }
                let rank = xd.len() - 2;
                let kernel = wd[2..].to_vec();
                let get = |name: &str, default: i64, min: i64| -> SplitResult<Vec<usize>> { sizes(&at, name, ints_attr(n, name)?.unwrap_or_else(|| vec![default; rank]), min) };
                let (strides, dilations, extra) = (get("strides", 1, 1)?, get("dilations", 1, 1)?, get("output_padding", 0, 0)?);
                if str_attr(n, "auto_pad", "NOTSET")? != "NOTSET" || n.attrs.contains_key("output_shape") {
                    return Err(bad(&at, "auto_pad and output_shape of a ConvTranspose are not read: give pads"));
                }
                let pads = sizes(&at, "padding", ints_attr(n, "pads")?.unwrap_or_else(|| vec![0; 2 * rank]), 0)?;
                if [strides.len(), dilations.len(), extra.len()].iter().any(|&l| l != rank) || pads.len() != 2 * rank {
                    return Err(bad(&at, "strides, dilations, output_padding and pads must have one entry per spatial dimension (pads two)"));
                }
                let mut out_spatial = Vec::with_capacity(rank);
                for k in 0..rank {
                    let full = strides[k] * (xd[2 + k] - 1) + extra[k] + (kernel[k] - 1) * dilations[k] + 1;
                    if full <= pads[k] + pads[rank + k] {
                        return Err(bad(&at, "the padding takes all of the output"));
                    }
                    out_spatial.push(full - pads[k] - pads[rank + k]);
                }
                let m = wd[1] * group as usize;
                if let Some(b) = b {
                    if self.dims(b) != [m] {
                        return Err(bad(&at, format!("a bias of shape {:?} for {m} output channels", self.dims(b))));
                    }
                }
                let mut dims = vec![xd[0], m];
                dims.extend_from_slice(&out_spatial);
                let win = Window { kernel, strides, pads: pads[..rank].to_vec(), dilations, in_spatial: out_spatial, out_spatial: xd[2..].to_vec() };
                self.compute(n, Op::ConvTranspose { x, w, b, group: group as usize, win }, dims)?;
                Ok(())
            }
            "Resize" => self.resize(n),
            "Tanh" => self.unary(n, Unary::Tanh),
            "Sigmoid" => self.unary(n, Unary::Sigmoid),
            "Softplus" => self.unary(n, Unary::Softplus),
            "Mish" => self.mish(n),
            "Erf" => self.unary(n, Unary::Erf),
            "Sqrt" => self.unary(n, Unary::Sqrt),
            "Elu" => self.unary(n, Unary::Elu(n.float("alpha", 1.0)?)),
            "LeakyRelu" => self.unary(n, Unary::LeakyRelu(n.float("alpha", f64::from(0.01f32))?)),
            "Gelu" => match str_attr(n, "approximate", "none")? {
                "none" => self.gelu(n, false),
                "tanh" => self.gelu(n, true),
                other => Err(bad(&at, format!("approximate = {other}"))),
            },
            "Clip" => {
                let mut lo = n.float("min", f64::NEG_INFINITY)?;
                let mut hi = n.float("max", f64::INFINITY)?;
                for (k, limit) in [(1, &mut lo), (2, &mut hi)] {
                    if let Some(v) = self.opt(n, k)? {
                        let data = self.g.stored(v).ok_or_else(|| bad(&at, "a limit of Clip must be a constant"))?;
                        if data.len() != 1 {
                            return Err(bad(&at, "a limit of Clip must be one number"));
                        }
                        *limit = data[0];
                    }
                }
                self.unary(n, Unary::Clip(lo, hi))
            }
            "Identity" => {
                let v = self.arg(n, 0)?;
                self.name_out(n, v);
                Ok(())
            }
            "Cast" => {
                let v = self.arg(n, 0)?;
                let to = n.int("to", 0)?;
                let int = self.g.values[v].int;
                match (to, int) {
                    // between floating-point types: the model has one number format, so nothing changes
                    (1 | 11, false) => self.name_out(n, v),
                    // whole numbers stay whole numbers, unless they may not fit; a condition is 0 or 1
                    (6 | 7 | 9, true) => {
                        let from = self.types.get(&n.inputs[0]).copied().unwrap_or(INT64);
                        let f = match to as u64 {
                            BOOL if from != BOOL => Unary::NotZero,
                            INT32 if from == INT64 => Unary::Low32,
                            _ => {
                                self.name_out(n, v);
                                return Ok(());
                            }
                        };
                        let dims = self.dims(v).to_vec();
                        self.compute_typed(n, &out_name, Op::Unary { x: v, f }, dims, true)?;
                    }
                    (6 | 7 | 9, false) => {
                        let dims = self.dims(v).to_vec();
                        let f = if to as u64 == BOOL { Unary::NotZero } else { Unary::Whole };
                        self.compute_typed(n, &out_name, Op::Unary { x: v, f }, dims, true)?;
                    }
                    (1 | 11, true) if self.g.stored(v).is_none() => {
                        let dims = self.dims(v).to_vec();
                        self.compute(n, Op::Unary { x: v, f: Unary::Number }, dims)?;
                    }
                    (1 | 11, true) => {
                        // stored whole numbers become constants of the model's format
                        let data = self.g.stored(v).ok_or_else(|| bad(&at, "a Cast of whole numbers to floating point is read for constants only"))?;
                        let f = self.g.format;
                        let dims = self.dims(v).to_vec();
                        self.push(&out_name, dims, false, Kind::Const { data: data.iter().map(|&x| f.r(x)).collect::<Vec<f64>>().into(), param: false });
                    }
                    _ => return Err(SplitError::unsupported_dtype(crate::onnx_run::onnx_type_name(to as u64), at)),
                }
                Ok(())
            }
            "Constant" => {
                let f = self.g.format;
                let (dims, int, data) = match (n.attrs.get("value"), n.attrs.get("value_float"), n.attrs.get("value_floats"), n.attrs.get("value_int"), n.attrs.get("value_ints")) {
                    (Some(Attr::Tensor(t)), None, None, None, None) if t.dtype == Dtype::I64 => (t.dims.clone(), true, t.data.clone()),
                    (Some(Attr::Tensor(t)), None, None, None, None) => (t.dims.clone(), false, t.data.iter().map(|&x| f.r(x)).collect()),
                    (None, Some(Attr::Float(v)), None, None, None) => (vec![], false, vec![f.r(*v)]),
                    (None, None, Some(Attr::Floats(v)), None, None) => (vec![v.len()], false, v.iter().map(|&x| f.r(x)).collect()),
                    (None, None, None, Some(Attr::Int(v)), None) => (vec![], true, vec![*v as f64]),
                    (None, None, None, None, Some(Attr::Ints(v))) => (vec![v.len()], true, v.iter().map(|&x| x as f64).collect()),
                    _ => return Err(bad(&at, "a Constant must have exactly one of value, value_float, value_floats, value_int, value_ints")),
                };
                self.push(&out_name, dims, int, Kind::Const { data: data.into(), param: false });
                Ok(())
            }
            "Flatten" => {
                let v = self.arg(n, 0)?;
                let rank = self.dims(v).len() as i64;
                let axis = n.int("axis", 1)?;
                let axis = if axis < 0 { axis + rank } else { axis };
                if axis < 0 || axis > rank {
                    return Err(bad(&at, format!("axis {axis} for a tensor of {rank} dimensions")));
                }
                let d = self.dims(v);
                let dims = vec![d[..axis as usize].iter().product(), d[axis as usize..].iter().product()];
                self.reshaped(&out_name, v, dims);
                Ok(())
            }
            "Reshape" => {
                let v = self.arg(n, 0)?;
                let shape = self.ints(self.arg(n, 1)?)?;
                let allow_zero = n.int("allowzero", 0)? != 0;
                let total = self.g.values[v].len();
                let mut dims = Vec::with_capacity(shape.len());
                let (mut known, mut open) = (1usize, None);
                for (k, &d) in shape.iter().enumerate() {
                    let size = match d {
                        -1 if open.is_none() => {
                            open = Some(k);
                            1
                        }
                        0 if !allow_zero => *self.dims(v).get(k).ok_or_else(|| bad(&at, "a 0 in the target shape has no dimension to copy"))?,
                        d if d >= 0 => d as usize,
                        _ => return Err(bad(&at, format!("target shape {shape:?}"))),
                    };
                    dims.push(size);
                    if open != Some(k) {
                        known *= size;
                    }
                }
                if let Some(k) = open {
                    if known == 0 || total % known != 0 {
                        return Err(bad(&at, format!("{total} elements do not fit the target shape {shape:?}")));
                    }
                    dims[k] = total / known;
                }
                if dims.iter().product::<usize>() != total {
                    return Err(bad(&at, format!("{total} elements do not fit the target shape {shape:?}")));
                }
                self.reshaped(&out_name, v, dims);
                Ok(())
            }
            "Squeeze" | "Unsqueeze" => {
                let v = self.arg(n, 0)?;
                let axes = match ints_attr(n, "axes")? {
                    Some(a) => Some(a),
                    None => match self.opt(n, 1)? {
                        Some(a) => Some(self.ints(a)?),
                        None => None,
                    },
                };
                let d = self.dims(v).to_vec();
                let dims = if n.op == "Squeeze" {
                    let drop: Vec<usize> = match axes {
                        Some(a) => a.iter().map(|&x| axis_of(&at, x, d.len())).collect::<SplitResult<_>>()?,
                        None => (0..d.len()).filter(|&k| d[k] == 1).collect(),
                    };
                    if drop.iter().any(|&k| d[k] != 1) {
                        return Err(bad(&at, "Squeeze of a dimension that is not 1"));
                    }
                    (0..d.len()).filter(|k| !drop.contains(k)).map(|k| d[k]).collect()
                } else {
                    let axes = axes.ok_or_else(|| bad(&at, "Unsqueeze needs axes"))?;
                    let rank = d.len() + axes.len();
                    let at_axes: Vec<usize> = axes.iter().map(|&x| axis_of(&at, x, rank)).collect::<SplitResult<_>>()?;
                    let mut rest = d.iter();
                    (0..rank).map(|k| if at_axes.contains(&k) { 1 } else { *rest.next().unwrap_or(&1) }).collect()
                };
                self.reshaped(&out_name, v, dims);
                Ok(())
            }
            "Transpose" => {
                let v = self.arg(n, 0)?;
                let rank = self.dims(v).len();
                let perm: Vec<usize> = match ints_attr(n, "perm")? {
                    Some(p) => sizes(&at, "perm entry", p, 0)?,
                    None => (0..rank).rev().collect(),
                };
                let mut sorted = perm.clone();
                sorted.sort_unstable();
                if sorted != (0..rank).collect::<Vec<_>>() {
                    return Err(bad(&at, format!("perm {perm:?} for a tensor of {rank} dimensions")));
                }
                let t = self.transposed(v, &perm);
                self.name_out(n, t);
                Ok(())
            }
            "Concat" => {
                let parts: Vec<ValueId> = (0..n.inputs.len()).map(|k| self.arg(n, k)).collect::<SplitResult<_>>()?;
                let first = *parts.first().ok_or_else(|| bad(&at, "Concat of nothing"))?;
                let rank = self.dims(first).len();
                let axis = axis_of(&at, n.int("axis", 0)?, rank)?;
                let mut dims = self.dims(first).to_vec();
                dims[axis] = 0;
                for &p in &parts {
                    let d = self.dims(p);
                    if d.len() != rank || (0..rank).any(|k| k != axis && d[k] != self.dims(first)[k]) || self.g.values[p].int != self.g.values[first].int {
                        return Err(bad(&at, "the parts of a Concat must agree in type and in every dimension but the axis"));
                    }
                    dims[axis] += d[axis];
                }
                let outer: usize = dims[..axis].iter().product();
                let inner: usize = dims[axis + 1..].iter().product();
                if dims.iter().product::<usize>() >= LONG_LIST {
                    let filled: Vec<ValueId> = parts.iter().copied().filter(|&p| self.dims(p)[axis] > 0).collect();
                    let joined = filled.iter().map(|&p| (self.dims(p)[axis] * inner, self.elements(p))).collect();
                    let int = self.g.values[first].int;
                    self.push(&out_name, dims.clone(), int, Kind::View(Elements::Parts { width: dims[axis] * inner, parts: joined }));
                    return Ok(());
                }
                let mut src = Vec::with_capacity(dims.iter().product());
                for o in 0..outer {
                    for &p in &parts {
                        let chunk = self.dims(p)[axis] * inner;
                        src.extend((0..chunk).map(|e| (p, o * chunk + e)));
                    }
                }
                self.view(first, &out_name, dims, src);
                Ok(())
            }
            "Slice" => {
                let v = self.arg(n, 0)?;
                let d = self.dims(v).to_vec();
                let rank = d.len();
                let from_input = |b: &Builder, k: usize| -> SplitResult<Option<Vec<i64>>> {
                    match b.opt(n, k)? {
                        Some(x) => b.ints(x).map(Some),
                        None => Ok(None),
                    }
                };
                let pick = |attr: Option<Vec<i64>>, input: Option<Vec<i64>>| attr.or(input);
                let starts = pick(ints_attr(n, "starts")?, from_input(self, 1)?).ok_or_else(|| bad(&at, "Slice needs starts"))?;
                let ends = pick(ints_attr(n, "ends")?, from_input(self, 2)?).ok_or_else(|| bad(&at, "Slice needs ends"))?;
                let axes = pick(ints_attr(n, "axes")?, from_input(self, 3)?).unwrap_or_else(|| (0..starts.len() as i64).collect());
                let steps = from_input(self, 4)?.unwrap_or_else(|| vec![1; starts.len()]);
                if ends.len() != starts.len() || axes.len() != starts.len() || steps.len() != starts.len() {
                    return Err(bad(&at, "starts, ends, axes and steps must have the same length"));
                }
                // per dimension: the first index, the step and the count
                let mut range: Vec<(i64, i64, usize)> = d.iter().map(|&s| (0, 1, s)).collect();
                for k in 0..starts.len() {
                    let a = axis_of(&at, axes[k], rank)?;
                    let (size, step) = (d[a] as i64, steps[k]);
                    if step == 0 {
                        return Err(bad(&at, "a step of 0"));
                    }
                    let clamp = |x: i64, lo: i64, hi: i64| (if x < 0 { x + size } else { x }).clamp(lo, hi);
                    let (start, end) = if step > 0 { (clamp(starts[k], 0, size), clamp(ends[k], 0, size)) } else { (clamp(starts[k], 0, size - 1), clamp(ends[k], -1, size - 1)) };
                    // an end far below zero with a negative step means "through the first element"
                    let end = if step < 0 && ends[k] < -size { -1 } else { end };
                    let count = if step > 0 { (end - start + step - 1).div_euclid(step).max(0) } else { (start - end - step - 1).div_euclid(-step).max(0) };
                    range[a] = (start, step, count as usize);
                }
                let dims: Vec<usize> = range.iter().map(|r| r.2).collect();
                if let Some((root, first, along)) = self.even(v).filter(|_| dims.iter().all(|&c| c > 0)) {
                    let first = range.iter().zip(&along).fold(first, |at, (r, &s)| at.wrapping_add_signed(r.0 as isize * s));
                    let along: Vec<isize> = range.iter().zip(&along).map(|(r, &s)| r.1 as isize * s).collect();
                    self.even_view(v, &out_name, dims, first, &along, root);
                    return Ok(());
                }
                let strides = strides_of(&d);
                let total: usize = dims.iter().product();
                let mut src = Vec::with_capacity(total);
                let mut counter = vec![0usize; rank];
                for _ in 0..total {
                    let e: i64 = (0..rank).map(|k| (range[k].0 + range[k].1 * counter[k] as i64) * strides[k] as i64).sum();
                    src.push((v, e as usize));
                    for k in (0..rank).rev() {
                        counter[k] += 1;
                        if counter[k] < dims[k] {
                            break;
                        }
                        counter[k] = 0;
                    }
                }
                self.view(v, &out_name, dims, src);
                Ok(())
            }
            "Gather" => {
                let (data, idx) = (self.arg(n, 0)?, self.arg(n, 1)?);
                let d = self.dims(data).to_vec();
                let axis = axis_of(&at, n.int("axis", 0)?, d.len())?;
                let pre: usize = d[..axis].iter().product();
                let post: usize = d[axis + 1..].iter().product();
                let mut dims = d[..axis].to_vec();
                dims.extend_from_slice(self.dims(idx));
                dims.extend_from_slice(&d[axis + 1..]);
                if !self.g.values[idx].int {
                    return Err(bad(&at, "the indices of a Gather must be whole numbers"));
                }
                match self.g.stored(idx) {
                    Some(indices) => {
                        let mut rows = Vec::with_capacity(pre * indices.len());
                        for p in 0..pre {
                            for &i in &indices {
                                let i = if i < 0.0 { i as i64 + d[axis] as i64 } else { i as i64 };
                                if i < 0 || i >= d[axis] as i64 {
                                    return Err(bad(&at, format!("index {i} into a dimension of {}", d[axis])));
                                }
                                rows.push((p * d[axis] + i as usize) as u32);
                            }
                        }
                        // rows of a tensor that is partly stored are listed: a view says which values it is taken from
                        let mut stored = self.elements(data).roots().map(|r| matches!(self.g.values[r].kind, Kind::Const { .. })).collect::<Vec<_>>();
                        stored.dedup();
                        if rows.len() * post >= LONG_LIST && stored.len() == 1 {
                            let int = self.g.values[data].int;
                            let of = Box::new(self.elements(data));
                            self.push(&out_name, dims, int, Kind::View(Elements::Rows { of, row: post, rows }));
                            return Ok(());
                        }
                        let src = rows.iter().flat_map(|&r| (0..post).map(move |q| (data, r as usize * post + q))).collect();
                        self.view(data, &out_name, dims, src);
                    }
                    // indices given at run time: only into a stored table (an embedding); the edges of a graph
                    // network must be constants
                    None if !self.g.is_variable(data) && !self.g.values[data].int => {
                        self.compute(n, Op::Lookup { table: data, indices: idx, dim: d[axis], post }, dims)?;
                    }
                    None => return Err(SplitError::dynamic_shape(self.g.values[idx].name.clone())),
                }
                Ok(())
            }
            "ScatterND" => {
                let (data, idx, upd) = (self.arg(n, 0)?, self.arg(n, 1)?, self.arg(n, 2)?);
                let indices = self.ints(idx)?;
                let d = self.dims(data).to_vec();
                let id = self.dims(idx).to_vec();
                let q = *id.last().ok_or_else(|| bad(&at, "the indices of a ScatterND need a last dimension"))?;
                if q == 0 || q > d.len() {
                    return Err(bad(&at, format!("index tuples of {q} entries into a tensor of {} dimensions", d.len())));
                }
                let slices: usize = id[..id.len() - 1].iter().product();
                let tail: usize = d[q..].iter().product();
                let mut want = id[..id.len() - 1].to_vec();
                want.extend_from_slice(&d[q..]);
                if self.dims(upd) != want {
                    return Err(bad(&at, format!("updates of shape {:?} where {want:?} is needed", self.dims(upd))));
                }
                // the number of the slice each tuple addresses
                let mut first = Vec::with_capacity(slices);
                for s in 0..slices {
                    let mut e = 0usize;
                    for k in 0..q {
                        let i = indices[s * q + k];
                        let i = if i < 0 { i + d[k] as i64 } else { i };
                        if i < 0 || i >= d[k] as i64 {
                            return Err(bad(&at, format!("index {i} into a dimension of {}", d[k])));
                        }
                        e = e * d[k] + i as usize;
                    }
                    first.push(e);
                }
                let total: usize = d.iter().product();
                match str_attr(n, "reduction", "none")? {
                    "none" => {
                        // a later update of the same element replaces an earlier one
                        let mut src: Vec<(ValueId, usize)> = (0..total).map(|e| (data, e)).collect();
                        for (s, &f) in first.iter().enumerate() {
                            for t in 0..tail {
                                src[f * tail + t] = (upd, s * tail + t);
                            }
                        }
                        self.view(data, &out_name, d, src);
                    }
                    "add" => {
                        if self.g.values[data].int || self.g.values[upd].int {
                            return Err(SplitError::unsupported_dtype("INT64", at));
                        }
                        // for every output row, the rows of the updates added to it, in increasing order
                        let rows = d[..q].iter().product::<usize>();
                        let mut count = vec![0u32; rows + 1];
                        first.iter().for_each(|&f| count[f + 1] += 1);
                        for e in 0..rows {
                            count[e + 1] += count[e];
                        }
                        let start = count.clone();
                        let mut list = vec![0u32; slices];
                        for (s, &f) in first.iter().enumerate() {
                            list[count[f] as usize] = s as u32;
                            count[f] += 1;
                        }
                        self.compute(n, Op::ScatterAdd { data, updates: upd, row: tail, start, list }, d)?;
                    }
                    other => return Err(bad(&at, format!("reduction = {other}: none and add are read"))),
                }
                Ok(())
            }
            "MatMul" => {
                let (a, b) = (self.float_arg(n, 0)?, self.float_arg(n, 1)?);
                self.matmul(n, a, b, None, 1.0, 1.0)
            }
            "Gemm" => {
                let (mut a, mut b) = (self.float_arg(n, 0)?, self.float_arg(n, 1)?);
                if self.dims(a).len() != 2 || self.dims(b).len() != 2 {
                    return Err(bad(&at, format!("Gemm of shapes {:?} and {:?}: two dimensions each", self.dims(a), self.dims(b))));
                }
                if n.int("transA", 0)? != 0 {
                    a = self.transposed(a, &[1, 0]);
                }
                if n.int("transB", 0)? != 0 {
                    b = self.transposed(b, &[1, 0]);
                }
                let c = match self.opt(n, 2)? {
                    Some(_) => Some(self.float_arg(n, 2)?),
                    None => None,
                };
                self.matmul(n, a, b, c, n.float("alpha", 1.0)?, n.float("beta", 1.0)?)
            }
            "Conv" => {
                let (x, w) = (self.float_arg(n, 0)?, self.float_arg(n, 1)?);
                let b = match self.opt(n, 2)? {
                    Some(_) => Some(self.float_arg(n, 2)?),
                    None => None,
                };
                let (xd, wd) = (self.dims(x).to_vec(), self.dims(w).to_vec());
                if xd.len() < 3 || wd.len() != xd.len() {
                    return Err(bad(&at, format!("Conv of an input of shape {xd:?} with weights of shape {wd:?}")));
                }
                let group = n.int("group", 1)?;
                if group < 1 || wd[0] % group as usize != 0 || xd[1] != wd[1] * group as usize {
                    return Err(bad(&at, format!("{} input channels, weights of shape {wd:?} and group {group} do not fit", xd[1])));
                }
                if let Some(k) = ints_attr(n, "kernel_shape")? {
                    if sizes(&at, "kernel size", k, 1)? != wd[2..] {
                        return Err(bad(&at, "kernel_shape differs from the shape of the weights"));
                    }
                }
                if let Some(b) = b {
                    if self.dims(b) != [wd[0]] {
                        return Err(bad(&at, format!("a bias of shape {:?} for {} output channels", self.dims(b), wd[0])));
                    }
                }
                let win = self.window(n, &xd[2..], wd[2..].to_vec(), false)?;
                let mut dims = vec![xd[0], wd[0]];
                dims.extend_from_slice(&win.out_spatial);
                self.compute(n, Op::Conv { x, w, b, group: group as usize, win }, dims)?;
                Ok(())
            }
            "MaxPool" | "AveragePool" | "GlobalAveragePool" => {
                let x = self.float_arg(n, 0)?;
                let xd = self.dims(x).to_vec();
                if xd.len() < 3 {
                    return Err(bad(&at, format!("pooling of an input of shape {xd:?}")));
                }
                let win = if n.op == "GlobalAveragePool" {
                    let rank = xd.len() - 2;
                    if rank > 3 {
                        return Err(bad(&at, "more than three spatial dimensions"));
                    }
                    Window { kernel: xd[2..].to_vec(), strides: vec![1; rank], pads: vec![0; rank], dilations: vec![1; rank], in_spatial: xd[2..].to_vec(), out_spatial: vec![1; rank] }
                } else {
                    let kernel = sizes(&at, "kernel size", ints_attr(n, "kernel_shape")?.ok_or_else(|| bad(&at, "pooling needs kernel_shape"))?, 1)?;
                    self.window(n, &xd[2..], kernel, true)?
                };
                if n.outputs.len() > 1 && !n.outputs[1].is_empty() {
                    return Err(bad(&at, "the second output of MaxPool (the positions) is not read"));
                }
                let mut dims = vec![xd[0], xd[1]];
                dims.extend_from_slice(&win.out_spatial);
                let include_pad = n.op == "AveragePool" && n.int("count_include_pad", 0)? != 0;
                self.compute(n, Op::Pool { x, max: n.op == "MaxPool", include_pad, win }, dims)?;
                Ok(())
            }
            "ReduceMean" | "ReduceSum" => {
                let mean = n.op == "ReduceMean";
                let x = if mean { self.float_arg(n, 0)? } else { self.arg(n, 0)? };
                self.reduce(n, x, mean)
            }
            // taken apart as ONNX defines it: the sum of x * x
            "ReduceSumSquare" => {
                let x = self.float_arg(n, 0)?;
                let square = self.binary_as(n, &format!("{out_name}.square"), Binary::Mul, x, x)?;
                self.reduce(n, square, false)
            }
            "Greater" | "GreaterOrEqual" | "LessOrEqual" | "And" => {
                let (a, b) = (self.arg(n, 0)?, self.arg(n, 1)?);
                if self.g.values[a].int != self.g.values[b].int || (n.op == "And" && !self.g.values[a].int) {
                    return Err(bad(&at, format!("{} of operands of these types", n.op)));
                }
                let f = match n.op.as_str() {
                    "Greater" => Binary::Greater,
                    "GreaterOrEqual" => Binary::GreaterOrEqual,
                    "LessOrEqual" => Binary::LessOrEqual,
                    _ => Binary::And,
                };
                let out = self.binary_as(n, &out_name, f, a, b)?;
                self.g.values[out].int = true;
                Ok(())
            }
            "IsNaN" => {
                let x = self.float_arg(n, 0)?;
                let out = self.unary_as(n, &out_name, Unary::IsNaN, x)?;
                self.g.values[out].int = true;
                Ok(())
            }
            "ReduceMin" => {
                let x = self.arg(n, 0)?;
                let d = self.dims(x).to_vec();
                let axes = match ints_attr(n, "axes")? {
                    Some(a) => Some(a),
                    None => match self.opt(n, 1)? {
                        Some(a) => Some(self.ints(a)?),
                        None => None,
                    },
                };
                let mut axes: Vec<usize> = match axes {
                    Some(a) if !a.is_empty() => a.iter().map(|&v| axis_of(&at, v, d.len())).collect::<SplitResult<_>>()?,
                    _ if n.int("noop_with_empty_axes", 0)? != 0 => {
                        self.name_out(n, x);
                        return Ok(());
                    }
                    _ => (0..d.len()).collect(),
                };
                axes.sort_unstable();
                axes.dedup();
                if d.iter().product::<usize>() == 0 {
                    return Err(bad(&at, format!("the smallest of no element (input of shape {d:?})")));
                }
                let keep = n.int("keepdims", 1)? != 0;
                let dims: Vec<usize> = (0..d.len()).filter(|k| keep || !axes.contains(k)).map(|k| if axes.contains(&k) { 1 } else { d[k] }).collect();
                let (offs, all_base) = rows_over(&d, &axes);
                let base: Vec<u32> = (0..all_base.len() as u32).filter(|&e| all_base[e as usize] == e).collect();
                let int = self.g.values[x].int;
                self.compute_typed(n, &out_name, Op::Extreme { x, base, offs, max: false }, dims, int)?;
                Ok(())
            }
            "CumSum" => {
                let x = self.arg(n, 0)?;
                let d = self.dims(x).to_vec();
                let given = self.arg(n, 1)?;
                if !self.g.values[given].int || self.g.values[given].len() != 1 {
                    return Err(bad(&at, "the axis of a CumSum must be one whole number"));
                }
                // which elements are added depends on the axis, so it must be stored (`E_DYNAMIC_SHAPE`), except
                // for a tensor with one axis: there is no other
                let axis = if d.len() == 1 && self.g.stored(given).is_none() { 0 } else { axis_of(&at, self.ints(given)?[0], d.len())? };
                let (exclusive, reverse) = (n.int("exclusive", 0)? != 0, n.int("reverse", 0)? != 0);
                let stride: usize = d[axis + 1..].iter().product();
                let total: usize = d.iter().product();
                let (mut start, mut list) = (Vec::with_capacity(total + 1), Vec::new());
                for e in 0..total {
                    start.push(list.len() as u32);
                    let at_axis = e / stride % d[axis];
                    let first = e - at_axis * stride;
                    // the elements before it (or after it, `reverse`) along the axis, itself unless `exclusive`,
                    // always in increasing index
                    let range = match (reverse, exclusive) {
                        (false, false) => 0..at_axis + 1,
                        (false, true) => 0..at_axis,
                        (true, false) => at_axis..d[axis],
                        (true, true) => at_axis + 1..d[axis],
                    };
                    list.extend(range.map(|c| (first + c * stride) as u32));
                }
                start.push(list.len() as u32);
                let int = self.g.values[x].int;
                self.compute_typed(n, &out_name, Op::Sums { x, start, list }, d, int)?;
                Ok(())
            }
            "Max" | "Min" => {
                // of several operands: from the left, two at a time
                let f = if n.op == "Max" { Binary::Max } else { Binary::Min };
                let whole = self.arg(n, 0).is_ok_and(|v| self.g.values[v].int);
                let operand = |b: &Builder, k: usize| if whole { b.arg(n, k).and_then(|v| if b.g.values[v].int { Ok(v) } else { Err(bad(&at, "whole numbers with floating-point numbers")) }) } else { b.float_arg(n, k) };
                let mut acc = operand(self, 0)?;
                if n.inputs.len() == 1 {
                    self.name_out(n, acc);
                }
                for k in 1..n.inputs.len() {
                    let next = operand(self, k)?;
                    let name = if k + 1 == n.inputs.len() { out_name.clone() } else { format!("{out_name}.{k}") };
                    acc = if whole { self.whole(n, &name, f, acc, next)? } else { self.binary_as(n, &name, f, acc, next)? };
                }
                Ok(())
            }
            "Softmax" => {
                let x = self.float_arg(n, 0)?;
                let d = self.dims(x).to_vec();
                // before version 13 the row is everything from the axis on
                let axes: Vec<usize> = if self.opset >= 13 {
                    vec![axis_of(&at, n.int("axis", -1)?, d.len())?]
                } else {
                    (axis_of(&at, n.int("axis", 1)?, d.len())?..d.len()).collect()
                };
                let (offs, _) = rows_over(&d, &axes);
                let steps: Vec<isize> = strides_along(&d).into_iter().enumerate().map(|(k, s)| if axes.contains(&k) { 0 } else { s }).collect();
                self.compute(n, Op::Softmax { x, base: Even::new(0, &d, &steps), offs }, d)?;
                Ok(())
            }
            // taken apart as ONNX defines it: the mean of every row, the differences, the mean of their squares,
            // (x - mean) / sqrt(variance + epsilon) * scale + bias
            "LayerNormalization" => {
                let (x, scale) = (self.float_arg(n, 0)?, self.float_arg(n, 1)?);
                let bias = match self.opt(n, 2)? {
                    Some(_) => Some(self.float_arg(n, 2)?),
                    None => None,
                };
                let d = self.dims(x).to_vec();
                let axis = axis_of(&at, n.int("axis", -1)?, d.len())?;
                let axes: Vec<usize> = (axis..d.len()).collect();
                if broadcast(&at, self.dims(scale), &d)? != d {
                    return Err(bad(&at, format!("a scale of shape {:?} for an input of shape {d:?}", self.dims(scale))));
                }
                if let Some(b) = bias {
                    if self.dims(b) != self.dims(scale) {
                        return Err(bad(&at, "the bias must have the shape of the scale"));
                    }
                }
                let eps = n.float("epsilon", f64::from(1e-5f32))?;
                let (offs, all_base) = rows_over(&d, &axes);
                let base: Vec<u32> = (0..all_base.len() as u32).filter(|&e| all_base[e as usize] == e).collect();
                let kept: Vec<usize> = (0..d.len()).map(|k| if k >= axis { 1 } else { d[k] }).collect();
                let extra = |k: usize| n.outputs.get(k).filter(|s| !s.is_empty()).cloned();
                let step = |s: &str| format!("{out_name}.{s}");
                let mean = self.compute_as(n, &extra(1).unwrap_or_else(|| step("mean")), Op::Reduce { x, base: base.clone(), offs: offs.clone(), mean: true }, kept.clone())?;
                let diff = self.binary_as(n, &step("difference"), Binary::Sub, x, mean)?;
                let square = self.binary_as(n, &step("square"), Binary::Mul, diff, diff)?;
                let var = self.compute_as(n, &step("variance"), Op::Reduce { x: square, base, offs, mean: true }, kept)?;
                let eps = self.number(eps);
                let shifted = self.binary_as(n, &step("shifted"), Binary::Add, var, eps)?;
                let sd = self.unary_as(n, &step("deviation"), Unary::Sqrt, shifted)?;
                if let Some(name) = extra(2) {
                    self.unary_as(n, &name, Unary::Reciprocal, sd)?;
                }
                let normal = self.binary_as(n, &step("normal"), Binary::Div, diff, sd)?;
                match bias {
                    Some(b) => {
                        let scaled = self.binary_as(n, &step("scaled"), Binary::Mul, normal, scale)?;
                        self.binary_as(n, &out_name, Binary::Add, scaled, b)?;
                    }
                    None => {
                        self.binary_as(n, &out_name, Binary::Mul, normal, scale)?;
                    }
                }
                Ok(())
            }
            "BatchNormalization" => self.batch_norm(n),
            // from_onnx has refused every other operator
            other => Err(bad(&at, format!("operator {other} is not read"))),
        }
    }

    /// `Resize`: `nearest` only renumbers elements; `linear` and `cubic` are a node whose weights are fixed here.
    fn resize(&mut self, n: &Node) -> SplitResult<()> {
        let at = n.at();
        let x = self.float_arg(n, 0)?;
        let d = self.dims(x).to_vec();
        let rank = d.len();
        let stored = |b: &Builder, k: usize| -> SplitResult<Option<Vec<f64>>> {
            match b.opt(n, k)? {
                Some(v) if b.g.values[v].len() > 0 => b.g.stored(v).map(Some).ok_or_else(|| SplitError::dynamic_shape(b.g.values[v].name.clone())),
                _ => Ok(None),
            }
        };
        let (scales, sizes_in) = (stored(self, 2)?, stored(self, 3)?);
        if n.attrs.contains_key("axes") || n.int("antialias", 0)? != 0 || str_attr(n, "keep_aspect_ratio_policy", "stretch")? != "stretch" {
            return Err(bad(&at, "axes, antialias and keep_aspect_ratio_policy of a Resize are not read"));
        }
        // the output's size, and the scale of every axis
        let (out, scale): (Vec<usize>, Vec<f64>) = match (scales, sizes_in) {
            (Some(sc), None) if sc.len() == rank => ((0..rank).map(|k| (d[k] as f64 * sc[k]).floor() as usize).collect(), sc),
            (None, Some(sz)) if sz.len() == rank => (sz.iter().map(|&v| v as usize).collect(), (0..rank).map(|k| sz[k] / d[k] as f64).collect()),
            _ => return Err(bad(&at, "a Resize needs either scales or sizes, one entry per axis")),
        };
        if out.iter().any(|&o| o == 0) {
            return Err(bad(&at, format!("an output of shape {out:?}")));
        }
        let transform = str_attr(n, "coordinate_transformation_mode", "half_pixel")?;
        // the position in the input that an output position stands for
        let mode = str_attr(n, "mode", "nearest")?;
        let nearest = mode == "nearest";
        let source = |k: usize, o: usize| -> SplitResult<f64> {
            // `nearest` picks by where the position is rounded to: it is computed in 32 bits, as ONNX Runtime does
            let r = |x: f64| if nearest { f64::from(x as f32) } else { x };
            let (o, size_in, size_out, scale) = (o as f64, d[k] as f64, out[k] as f64, r(scale[k]));
            let half_pixel = || r(r(r(o + 0.5) / scale) - 0.5);
            Ok(match transform {
                "half_pixel" => half_pixel(),
                "pytorch_half_pixel" => {
                    if out[k] > 1 {
                        half_pixel()
                    } else {
                        0.0
                    }
                }
                "align_corners" => {
                    if out[k] > 1 {
                        r(r(o * (size_in - 1.0)) / (size_out - 1.0))
                    } else {
                        0.0
                    }
                }
                "asymmetric" => r(o / scale),
                other => return Err(bad(&at, format!("coordinate_transformation_mode {other}"))),
            })
        };
        let strides = strides_of(&d);
        let total: usize = out.iter().product();
        let nearest_mode = str_attr(n, "nearest_mode", "round_prefer_floor")?;
        let cubic_a = n.float("cubic_coeff_a", -0.75)?;
        let exclude_outside = n.int("exclude_outside", 0)? != 0;
        // per axis and output position: the input positions read and their weights
        let mut per_axis: Vec<Vec<Vec<(usize, f64)>>> = Vec::with_capacity(rank);
        for k in 0..rank {
            let mut column = Vec::with_capacity(out[k]);
            for o in 0..out[k] {
                // (the same size is not enough: 16 * 1.05 is 16 too, and the positions move)
                if scale[k] == 1.0 {
                    column.push(vec![(o, 1.0)]);
                    continue;
                }
                let at_in = source(k, o)?;
                let last = d[k] as f64 - 1.0;
                column.push(match mode {
                    "nearest" => {
                        let picked = match nearest_mode {
                            "round_prefer_floor" => {
                                if at_in.fract() == 0.5 {
                                    at_in.floor()
                                } else {
                                    at_in.round()
                                }
                            }
                            "round_prefer_ceil" => at_in.round(),
                            "floor" => at_in.floor(),
                            "ceil" => at_in.ceil(),
                            other => return Err(bad(&at, format!("nearest_mode {other}"))),
                        };
                        vec![(picked.clamp(0.0, last) as usize, 1.0)]
                    }
                    "linear" => {
                        let clamped = at_in.clamp(0.0, last);
                        let low = clamped.floor();
                        let high = (low + 1.0).min(last);
                        let part = clamped - low;
                        if part == 0.0 || high == low {
                            vec![(low as usize, 1.0)]
                        } else {
                            vec![(low as usize, 1.0 - part), (high as usize, part)]
                        }
                    }
                    // Keys' cubic over the four nearest positions; one outside the input is the border's
                    // element, or, with exclude_outside, is left out and the others are scaled to a sum of 1
                    "cubic" => {
                        let low = at_in.floor();
                        let part = at_in - low;
                        let weight = |t: f64| {
                            let t = t.abs();
                            if t <= 1.0 {
                                ((cubic_a + 2.0) * t - (cubic_a + 3.0)) * t * t + 1.0
                            } else {
                                ((cubic_a * t - 5.0 * cubic_a) * t + 8.0 * cubic_a) * t - 4.0 * cubic_a
                            }
                        };
                        let mut taps: Vec<(usize, f64)> = Vec::with_capacity(4);
                        for q in -1..=2 {
                            let p = low + f64::from(q);
                            let w = weight(f64::from(q) - part);
                            if w == 0.0 || (exclude_outside && !(0.0..=last).contains(&p)) {
                                continue;
                            }
                            let p = p.clamp(0.0, last) as usize;
                            match taps.last_mut() {
                                Some(t) if t.0 == p => t.1 += w,
                                _ => taps.push((p, w)),
                            }
                        }
                        if exclude_outside {
                            let sum: f64 = taps.iter().map(|t| t.1).sum();
                            taps.iter_mut().for_each(|t| t.1 /= sum);
                        }
                        taps
                    }
                    other => return Err(bad(&at, format!("mode {other}: nearest, linear and cubic are read"))),
                });
            }
            per_axis.push(column);
        }
        let axes = per_axis.into_iter().map(|axis| axis.into_iter().map(|taps| taps.into_iter().map(|(p, w)| (p as u32, w)).collect()).collect()).collect();
        let taps = Taps { axes, strides, format: self.g.format };
        if mode == "nearest" {
            let mut src = Vec::with_capacity(total);
            (0..total).for_each(|i| taps.each(i, &mut |e, _| src.push((x, e))));
            self.view(x, &n.outputs[0], out, src);
        } else {
            self.compute(n, Op::Interpolate { x, taps }, out)?;
        }
        Ok(())
    }

    /// `Einsum` with an explicit or implicit output and without `...`.
    fn einsum(&mut self, n: &Node) -> SplitResult<()> {
        let at = n.at();
        let equation: String = str_attr(n, "equation", "")?.chars().filter(|c| !c.is_whitespace()).collect();
        if equation.contains('.') {
            return Err(bad(&at, "an equation with ... is not read"));
        }
        let (left, right) = match equation.split_once("->") {
            Some((l, r)) => (l, Some(r)),
            None => (equation.as_str(), None),
        };
        let terms: Vec<&str> = left.split(',').collect();
        let operands: Vec<ValueId> = (0..n.inputs.len()).map(|k| self.float_arg(n, k)).collect::<SplitResult<_>>()?;
        if terms.len() != operands.len() || left.is_empty() || !equation.chars().all(|c| c.is_ascii_alphabetic() || c == ',' || c == '-' || c == '>') {
            return Err(bad(&at, format!("equation {equation:?} for {} operands", operands.len())));
        }
        // every label's size, in the order of first appearance
        let mut labels: Vec<(char, usize)> = Vec::new();
        for (term, &v) in terms.iter().zip(&operands) {
            let d = self.dims(v);
            if term.chars().count() != d.len() {
                return Err(bad(&at, format!("the term {term:?} for an operand of shape {d:?}")));
            }
            for (c, &size) in term.chars().zip(d) {
                match labels.iter().find(|l| l.0 == c) {
                    Some(l) if l.1 != size => return Err(bad(&at, format!("label {c} has the sizes {} and {size}", l.1))),
                    Some(_) => {}
                    None => labels.push((c, size)),
                }
            }
        }
        // without "->": the labels that appear once, in alphabetical order
        let out_labels: Vec<char> = match right {
            Some(r) => r.chars().collect(),
            None => {
                let mut once: Vec<char> = labels.iter().map(|l| l.0).filter(|&c| left.chars().filter(|&x| x == c).count() == 1).collect();
                once.sort_unstable();
                once
            }
        };
        let size_of = |c: char| labels.iter().find(|l| l.0 == c).map(|l| l.1);
        let mut dims = Vec::new();
        for (k, &c) in out_labels.iter().enumerate() {
            if out_labels[..k].contains(&c) {
                return Err(bad(&at, format!("label {c} twice in the output")));
            }
            dims.push(size_of(c).ok_or_else(|| bad(&at, format!("label {c} of the output is in no operand")))?);
        }
        // the summed labels in the order of first appearance: the order of the sum
        let sum_labels: Vec<(char, usize)> = labels.iter().copied().filter(|l| !out_labels.contains(&l.0)).collect();
        let offsets = |b: &Builder, over: &[(char, usize)], term: &str, v: ValueId| -> Vec<u32> {
            let strides = strides_of(b.dims(v));
            let total: usize = over.iter().map(|l| l.1).product();
            let mut out = Vec::with_capacity(total);
            let mut counter = vec![0usize; over.len()];
            for _ in 0..total {
                let e: usize = term.chars().enumerate().map(|(axis, c)| over.iter().position(|l| l.0 == c).map_or(0, |k| counter[k] * strides[axis])).sum();
                out.push(e as u32);
                for k in (0..over.len()).rev() {
                    counter[k] += 1;
                    if counter[k] < over[k].1 {
                        break;
                    }
                    counter[k] = 0;
                }
            }
            out
        };
        let out_sized: Vec<(char, usize)> = out_labels.iter().zip(&dims).map(|(&c, &s)| (c, s)).collect();
        let out_part: Vec<Vec<u32>> = terms.iter().zip(&operands).map(|(t, &v)| offsets(self, &out_sized, t, v)).collect();
        let sum_part: Vec<Vec<u32>> = terms.iter().zip(&operands).map(|(t, &v)| offsets(self, &sum_labels, t, v)).collect();
        self.compute(n, Op::Einsum { operands, out_part, sum_part }, dims)?;
        Ok(())
    }

    /// The parameter tensor that is all of `v` (directly or through a view), if nothing else reads it.
    fn own_param(&self, v: ValueId) -> Option<ValueId> {
        let root = match &self.g.values[v].kind {
            Kind::Const { param: true, .. } => v,
            Kind::View(map) => {
                let r = map.roots().next()?;
                let whole = map.len() == self.g.values[r].len() && map.roots().all(|x| x == r);
                if !whole || !matches!(self.g.values[r].kind, Kind::Const { param: true, .. }) {
                    return None;
                }
                r
            }
            _ => return None,
        };
        (self.readers.get(&self.g.values[root].name).copied() == Some(1)).then_some(root)
    }

    fn batch_norm(&mut self, n: &Node) -> SplitResult<()> {
        let at = n.at();
        let x = self.float_arg(n, 0)?;
        let (scale, bias, mean, var) = (self.float_arg(n, 1)?, self.float_arg(n, 2)?, self.float_arg(n, 3)?, self.float_arg(n, 4)?);
        if n.int("training_mode", 0)? != 0 || n.outputs.len() > 1 && n.outputs[1..].iter().any(|s| !s.is_empty()) {
            return Err(bad(&at, "BatchNormalization is read in its inference form only"));
        }
        let xd = self.dims(x).to_vec();
        if xd.len() < 2 || [scale, bias, mean, var].iter().any(|&v| self.dims(v) != [xd[1]]) {
            return Err(bad(&at, format!("an input of shape {xd:?} needs scale, bias, mean and variance of {} values each", xd.get(1).copied().unwrap_or(0))));
        }
        let f = self.g.format;
        let eps = f.r(n.float("epsilon", f64::from(1e-5f32))?);
        // the statistics are constants, not parameters
        for v in [mean, var] {
            if let Kind::Const { param, .. } = &mut self.g.values[v].kind {
                *param = false;
            }
        }
        let stored = (self.g.stored(scale), self.g.stored(bias), self.g.stored(mean), self.g.stored(var));
        let layer = match self.g.values[x].kind {
            Kind::Node(k) if self.readers.get(&self.g.values[x].name).copied() == Some(1) => Some(k),
            _ => None,
        };
        if let (Some(k), (Some(sc), Some(bi), Some(me), Some(va))) = (layer, &stored) {
            let a: Vec<f64> = (0..xd[1]).map(|c| f.d(sc[c], f.sqrt(f.a(va[c], eps)))).collect();
            let new_bias = |old: Option<&[f64]>| -> Vec<f64> { (0..xd[1]).map(|c| f.a(f.m(f.s(old.map_or(0.0, |b| b[c]), me[c]), a[c]), bi[c])).collect() };
            let folded_bias_name = format!("{}.folded_bias", self.g.values[x].name);
            match self.g.nodes[k].op.clone() {
                Op::Conv { w, b, .. } => {
                    let own_b = match b {
                        None => Some(None),
                        Some(b) => self.own_param(b).filter(|&r| r == b).map(Some),
                    };
                    if let (Some(wr), Some(own_b)) = (self.own_param(w).filter(|&r| r == w), own_b) {
                        let per_channel = self.g.values[wr].len() / xd[1];
                        if let Kind::Const { data, .. } = &mut self.g.values[wr].kind {
                            for (e, v) in data.held_mut()?.iter_mut().enumerate() {
                                *v = f.m(*v, a[e / per_channel]);
                            }
                        }
                        let b_new = match own_b {
                            Some(b) => {
                                let old = self.g.stored(b).expect("a parameter");
                                self.g.values[b].kind = Kind::Const { data: new_bias(Some(&old)).into(), param: true };
                                b
                            }
                            None => {
                                let v = self.push(&folded_bias_name, vec![xd[1]], false, Kind::Const { data: new_bias(None).into(), param: true });
                                self.g.params.push(v);
                                self.g.trained.folded.push((v, bias));
                                v
                            }
                        };
                        if let Op::Conv { b, .. } = &mut self.g.nodes[k].op {
                            *b = Some(b_new);
                        }
                        self.name_out(n, x);
                        return Ok(());
                    }
                }
                Op::MatMul { b: wv, c, cols, rows, alpha, beta, .. } if xd.len() == 2 && alpha == 1.0 && beta == 1.0 => {
                    let own_c = match &c {
                        None => Some(None),
                        Some((c, _)) => self.own_param(*c).filter(|r| r == c && self.dims(*r) == [cols]).map(Some),
                    };
                    if let (Some(wr), Some(own_c)) = (self.own_param(wv), own_c) {
                        // element (k, j) of the matrix is scaled by channel j, wherever it is stored
                        let places: Vec<(usize, usize)> = (0..self.g.values[wv].len()).map(|e| (self.g.root(wv, e).1, e % cols)).collect();
                        if let Kind::Const { data, .. } = &mut self.g.values[wr].kind {
                            let data = data.held_mut()?;
                            for (re, ch) in places {
                                data[re] = f.m(data[re], a[ch]);
                            }
                        }
                        let c_new = match own_c {
                            Some(c) => {
                                let old = self.g.stored(c).expect("a parameter");
                                self.g.values[c].kind = Kind::Const { data: new_bias(Some(&old)).into(), param: true };
                                c
                            }
                            None => {
                                let v = self.push(&folded_bias_name, vec![cols], false, Kind::Const { data: new_bias(None).into(), param: true });
                                self.g.params.push(v);
                                self.g.trained.folded.push((v, bias));
                                v
                            }
                        };
                        if let Op::MatMul { c, .. } = &mut self.g.nodes[k].op {
                            *c = Some((c_new, (0..rows * cols).map(|i| (i % cols) as u32).collect()));
                        }
                        self.name_out(n, x);
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        self.compute(n, Op::BatchNorm { x, scale, bias, mean, var, eps }, xd)?;
        Ok(())
    }
}

/// The result of one node for given operands: what [`crate::onnx_run::Model::run`] calls for the operators it
/// does not evaluate itself, so that an operator has one definition. Operands of whole numbers are taken as
/// stored (axes, shapes, indices); the others as given at run time.
pub(crate) fn eval_single(n: &Node, args: &[Option<&crate::onnx_run::Tensor>], opset: i64) -> SplitResult<Vec<crate::onnx_run::Tensor>> {
    use crate::onnx_run::Tensor;
    // a Cast of values given at run time, between the number types read here: the same numbers in the other
    // type (to 32 bits: rounded; to whole numbers: towards zero). Inside a split model there is one format, so
    // there a Cast between the floating-point types changes nothing (see `Builder::node`).
    if n.op == "Cast" {
        if let Some(Some(t)) = args.first() {
            let (dtype, data): (Dtype, Vec<f64>) = match n.int("to", 0)? {
                1 => (Dtype::F32, t.data.iter().map(|&v| Format::F32.round(v)).collect()),
                11 => (Dtype::F64, t.data.clone()),
                7 => (Dtype::I64, t.data.iter().map(|v| v.trunc()).collect()),
                other => return Err(SplitError::unsupported_dtype(crate::onnx_run::onnx_type_name(other as u64), n.at())),
            };
            return Ok(vec![Tensor::new(dtype, t.dims.clone(), data)?]);
        }
    }
    let format = match args.iter().flatten().find(|t| t.dtype != Dtype::I64).map(|t| t.dtype) {
        Some(Dtype::F64) => Format::F64,
        _ => Format::F32,
    };
    // `all_stored`: every operand is taken as stored. For a single node that is no loss, and it lets an
    // operator whose output's shape depends on an operand's values (Range) be evaluated.
    let build = |all_stored: bool| -> SplitResult<(Builder, Vec<Tensor>)> {
        let mut b = Builder { g: OpGraph { format, values: Vec::new(), nodes: Vec::new(), inputs: Vec::new(), outputs: Vec::new(), params: Vec::new(), fallback: Vec::new(), other_format: Vec::new(), trained: Trained::default() }, names: BTreeMap::new(), types: BTreeMap::new(), small: false, readers: BTreeMap::new(), opset };
        let mut given: Vec<Tensor> = Vec::new();
        for (name, t) in n.inputs.iter().zip(args) {
            let Some(t) = t else { continue };
            if b.names.contains_key(name) {
                continue;
            }
            if t.dtype == Dtype::I64 || all_stored {
                let data = if t.dtype == Dtype::I64 { t.data.clone() } else { t.data.iter().map(|&v| format.round(v)).collect() };
                b.push(name, t.dims.clone(), t.dtype == Dtype::I64, Kind::Const { data: data.into(), param: false });
            } else {
                let v = b.push(name, t.dims.clone(), false, Kind::Input);
                b.g.inputs.push(v);
                given.push((*t).clone());
            }
        }
        b.typed_node(n)?;
        Ok((b, given))
    };
    let (mut b, given) = match build(false) {
        Err(e) if e.code == crate::error::ErrorCode::DynamicShape => build(true)?,
        other => other?,
    };
    // every named output, in the node's order (the first is required)
    for name in n.outputs.iter().filter(|s| !s.is_empty()) {
        let out = *b.names.get(name).ok_or_else(|| bad(&n.at(), format!("its output {name} is not computed")))?;
        b.g.outputs.push(out);
    }
    crate::oprun::infer(&b.g, &given)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stretch of a view is the elements one by one, in every form a view has, and is as long as its rows allow.
    #[test]
    fn stretches_are_the_elements_one_by_one() {
        // 6 x 8 elements of value 3, and the forms made of them
        let plain = || Elements::Even(3, Even::new(0, &[6, 8], &[8, 1]));
        let turned = || Elements::Even(3, Even::new(0, &[8, 6], &[1, 8]));
        let joined = || Elements::Parts { width: 10, parts: vec![(8, plain()), (2, Elements::Even(5, Even::new(1, &[6, 2], &[0, 0])))] };
        let list = Elements::List((0..48).map(|e| (e % 5, e / 2)).collect());
        let forms = [
            (plain(), 8),
            (turned(), 6),
            (Elements::Even(3, Even::new(47, &[48], &[-1])), 48),
            (Elements::Rows { of: Box::new(plain()), row: 16, rows: vec![2, 0, 1, 1] }, 16),
            (joined(), 8),
            (Elements::Chosen { of: Arc::new(joined()), at: Even::new(3, &[4, 5, 3], &[10, 0, 1]), roots: vec![3, 5] }, 3),
            (Elements::Chosen { of: Arc::new(joined()), at: Even::new(59, &[60], &[-1]), roots: vec![3, 5] }, 1),
            (Elements::Either { from: Box::new([plain(), list.clone()]), second: vec![0x0000_00ff_0f00_0000], roots: vec![0, 1, 2, 3, 4] }, 8),
            (list, 1),
        ];
        for (k, (form, longest)) in forms.iter().enumerate() {
            let mut most = 0;
            for e in 0..form.len() {
                let (v, at, step, n) = form.stretch(e);
                assert!(n >= 1 && e + n <= form.len(), "form {k}, element {e}: {n}");
                assert!((0..n).all(|i| form.get(e + i) == (v, at.wrapping_add_signed(i as isize * step))), "form {k}, element {e}");
                most = most.max(n);
            }
            assert!(most >= *longest, "form {k}: {most}");
        }
    }
}
