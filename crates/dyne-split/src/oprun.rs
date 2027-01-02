//! Running an [`OpGraph`] on one device and split over several: inference and one training step (issue #561).
//!
//! Every operator is defined once, element by element: what one output element reads and in which order it adds
//! (the forward computation), and which term it gives back to each element it read (the backward computation).
//! A run on one device and a run split over devices use the same definitions, so they give the same bits; what a
//! split adds is who computes each element and what has to be sent for it.
//!
//! **Forward.** Sums start from 0 and add one term at a time, in increasing index along ONNX's axes:
//!
//! - `Conv`: over (input channel, kernel position in row-major order), skipping positions in the padding; then
//!   the bias.
//! - `MatMul`, `Gemm`: over the inner index; `Gemm` then multiplies by `alpha` (if not 1) and adds `beta * C`.
//! - `AveragePool`, `GlobalAveragePool`, `ReduceMean`, `ReduceSum`: over the window or the reduced axes in
//!   row-major order, then one division (an average by the elements inside the input, or, if it counts the
//!   padding, by the size of the kernel). `MaxPool`: the first largest element of the window.
//! - `Softmax`: `exp(x - max)` divided by the sum of these over the row.
//! - `Gelu`, `LayerNormalization`, `Mish` and `ReduceSumSquare` are taken apart into the operators above when a model is
//!   read ([`crate::opgraph`]): what is computed is that graph, in these orders.
//! - `ScatterND` with addition: the data element, then its updates in increasing position of the update.
//!
//! No sum is reordered and no product is fused with an addition. `exp`, `tanh`, `erf` and `sigmoid` are Dyne's
//! own ([`crate::num`]), the same on every device. Every single operation is done in the model's [`Format`].
//!
//! **Backward.** The loss is the mean of the squared errors over all elements of all outputs; output element
//! `o` starts with `2 * (y - target) / count`. The nodes are visited from the last to the first, the output
//! elements of a node in increasing order. Each output element, with its gradient `g` complete, gives one term
//! to every element it read (`w * g` to an input of a `Conv`, `g * x` to the weight, and so on, in the order it
//! read them). An element's gradient is the sum of the terms given to it, added in the order they are produced.
//! A parameter's gradient is such a sum too. Then `p -= rate * gradient` for every parameter.
//!
//! **A split.** Each point ([`OpGraph::point_ranges`]) has a device; an element-by-element result is computed
//! where its operand is. Forward, a device that computes an element needs the elements it reads: each is sent
//! once to each other device that reads it. Backward, the device of an output element computes the terms (it kept
//! what it read) and sends each term whose receiving element is on another device; that device does the
//! additions, in the order above, so no sum is ever divided between devices. A parameter element is kept by every
//! device that reads it; its gradient is added on the device that reads it first in the forward order (its home),
//! which receives the other devices' terms and, after the update, sends the new value to the others.
//!
//! **Sums instead of terms.** That is [`TrainGuarantee::BitExact`], and every term is a number sent: where a matrix is
//! split by its rows, a device gives a parameter as many terms as it has rows. Under
//! [`TrainGuarantee::Deterministic`] ([`sgd_step_split_in`]) a device adds up its own terms for an element it does not
//! have, from 0 and in the order above, and sends one number. The device that has the element adds the terms it computed
//! itself in the order above, then the sums of the others in the order of their numbers. The same assignment and inputs
//! give the same bits every time; another assignment rounds differently.
//!
//! The functions here run the devices one after another in one process and count what would be sent; they show
//! what each device computes and sends, not how long it takes.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::borrow::Cow;
use std::boxed::Box;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
use crate::numbers::{Numbers, Reader};
use crate::onnx_run::{Dtype, Tensor};
use crate::opgraph::{Arith, Binary, Even, Format, Kind, Op, OpGraph, Unary, OPERATORS};
use crate::fallback::Runner;
use crate::ops::{Operator, Values};
use crate::lanes::{self, Function, Number, Operation};
use crate::products::{add_products, Real};
use crate::run_list::RunList;
use crate::train::TrainGuarantee;

/// For devices that compute by themselves: whether message number `.2` (counted from 0 for every pair) from device `.0` to device `.1` arrives in the
/// end. The devices ask it at the same time, so it has to go by these numbers, and not by the order of the calls. A receiver has nothing of a message
/// that did not arrive, and the run stops with an error.
pub type Deliver<'a> = &'a (dyn Fn(usize, usize, u64) -> SplitResult<bool> + Sync);

pub mod apart;
pub mod turns;

const FREE: u32 = u32::MAX;
/// 2 / sqrt(pi)
const TWO_OVER_SQRT_PI: f64 = core::f64::consts::FRAC_2_SQRT_PI;

fn bad(at: &str, reason: impl Into<std::string::String>) -> SplitError {
    SplitError::bad_input(at, reason)
}

/// Whether node `k` computes whole numbers that may not fit into the 32 bits, or the 53, they are held in. An operator
/// that only chooses among its operands' numbers does not.
fn has_whole_arithmetic(g: &OpGraph, k: usize) -> bool {
    let node = &g.nodes[k];
    g.values[node.out].int && matches!(node.op, Op::Binary { f: Binary::Add | Binary::Sub | Binary::Mul, .. } | Op::Unary { f: Unary::Whole, .. } | Op::Reduce { .. } | Op::Sums { .. })
}

fn too_large(g: &OpGraph, k: usize) -> SplitError {
    let bits = if g.values[g.nodes[k].out].small { "32 bits" } else { "53 bits, up to which every whole number is held exactly" };
    bad(&format!("node {}", g.nodes[k].name), format!("{} gives a whole number beyond {bits}", g.nodes[k].onnx_op))
}

fn unary_forward(f: Format, kind: Unary, x: f64) -> f64 {
    match kind {
        Unary::Relu => {
            if x > 0.0 || x.is_nan() {
                x
            } else {
                0.0
            }
        }
        Unary::Tanh => f.tanh(x),
        Unary::Sigmoid => f.sigmoid(x),
        Unary::Elu(alpha) => {
            if x < 0.0 {
                f.m(alpha, f.s(f.exp(x), 1.0))
            } else {
                x
            }
        }
        Unary::LeakyRelu(alpha) => {
            if x < 0.0 {
                f.m(alpha, x)
            } else {
                x
            }
        }
        Unary::Erf => f.erf(x),
        Unary::Sqrt => f.sqrt(x),
        Unary::Number => f.r(x),
        Unary::IsNaN => {
            if x.is_nan() {
                1.0
            } else {
                0.0
            }
        }
        Unary::NotZero => f64::from(u8::from(x != 0.0)),
        Unary::Whole => x.trunc(),
        Unary::Low32 => f64::from(x as i64 as i32),
        Unary::Neg => f.r(-x),
        Unary::Reciprocal => f.d(1.0, x),
        Unary::Exp => f.exp(x),
        // without overflow for a large x and without losing a small e^x; the logarithm is libm's
        Unary::Softplus => {
            let x = f.r(x);
            f.r(if x > 0.0 { x + libm::log1p(crate::num::exp(-x)) } else { libm::log1p(crate::num::exp(x)) })
        }
        // sine, cosine and tangent are libm's (pure Rust: the same bits on every platform)
        Unary::Sin => f.r(libm::sin(x)),
        Unary::Cos => f.r(libm::cos(x)),
        Unary::Tan => f.r(libm::tan(x)),
        // as ONNX defines it: min(max(x, lo), hi)
        Unary::Clip(lo, hi) => {
            if x < lo {
                lo.min(hi)
            } else if x > hi {
                hi
            } else {
                x
            }
        }
    }
}

/// Whether [`unary_term`] reads the operand.
fn reads_operand(kind: Unary) -> bool {
    !matches!(kind, Unary::Tanh | Unary::Sigmoid | Unary::Sqrt | Unary::Number | Unary::IsNaN | Unary::NotZero | Unary::Whole | Unary::Low32 | Unary::Neg | Unary::Reciprocal | Unary::Exp | Unary::Tan)
}

/// Whether the backward computation of an operator of two operands reads the first and the second one, `to_a` and `to_b`
/// saying which of them takes terms.
fn binary_reads(kind: Binary, to_a: bool, to_b: bool) -> (bool, bool) {
    match kind {
        Binary::Mul => (to_b, to_a),
        Binary::Div => (false, true),
        Binary::Pow | Binary::Max | Binary::Min => (true, true),
        Binary::Add | Binary::Sub | Binary::Equal | Binary::Greater | Binary::GreaterOrEqual | Binary::LessOrEqual | Binary::And => (false, false),
    }
}

/// The values whose numbers the backward computation of node `k` reads: some of its operands, its own result, or both.
/// `graded`: [`OpGraph::graded`].
pub(crate) fn backward_reads(g: &OpGraph, graded: &[bool], k: usize) -> Vec<usize> {
    let node = &g.nodes[k];
    match &node.op {
        Op::Reduce { .. } | Op::Sums { .. } | Op::ScatterAdd { .. } | Op::Interpolate { .. } | Op::Fallback { .. } | Op::Pool { max: false, .. } => Vec::new(),
        Op::Softmax { .. } => vec![node.out],
        Op::Lookup { indices, .. } => vec![*indices],
        Op::Where { c, .. } => vec![*c],
        Op::Unary { x, f } => {
            let of_result = matches!(f, Unary::Tanh | Unary::Sigmoid | Unary::Elu(_) | Unary::Sqrt | Unary::Reciprocal | Unary::Exp | Unary::Tan);
            reads_operand(*f).then_some(*x).into_iter().chain(of_result.then_some(node.out)).collect()
        }
        Op::Binary { a, b, f, .. } => {
            let (to_a, to_b) = (graded[*a], graded[*b]);
            let (reads_a, reads_b) = binary_reads(*f, to_a, to_b);
            let of_result = matches!(f, Binary::Div | Binary::Pow) && to_b;
            reads_a.then_some(*a).into_iter().chain(reads_b.then_some(*b)).chain(of_result.then_some(node.out)).collect()
        }
        op => op.operands(),
    }
}

/// The term an element-by-element result with gradient `g` gives to its operand `x` (`y` is the result).
fn unary_term(f: Format, kind: Unary, x: f64, y: f64, g: f64) -> f64 {
    match kind {
        // at exactly 0 the slope of the negative side, as in `crate::train`
        Unary::Relu => {
            if x > 0.0 {
                g
            } else {
                0.0
            }
        }
        Unary::Tanh => f.m(g, f.s(1.0, f.m(y, y))),
        Unary::Sigmoid => f.m(g, f.m(y, f.s(1.0, y))),
        // for x <= 0 the value is alpha * (exp(x) - 1), whose slope alpha * exp(x) is the value plus alpha
        Unary::Elu(alpha) => {
            if x > 0.0 {
                g
            } else {
                f.m(g, f.a(y, alpha))
            }
        }
        Unary::LeakyRelu(alpha) => {
            if x > 0.0 {
                g
            } else {
                f.m(g, alpha)
            }
        }
        Unary::Erf => f.m(g, f.m(f.r(TWO_OVER_SQRT_PI), f.exp(f.r(-f.m(x, x))))),
        Unary::Sqrt => f.d(g, f.m(2.0, y)),
        // a whole number has no gradient
        Unary::Number => 0.0,
        Unary::IsNaN | Unary::NotZero | Unary::Whole | Unary::Low32 => 0.0,
        Unary::Neg => f.r(-g),
        Unary::Reciprocal => f.r(-f.m(g, f.m(y, y))),
        Unary::Exp => f.m(g, y),
        Unary::Softplus => f.m(g, f.sigmoid(x)),
        Unary::Sin => f.m(g, f.r(libm::cos(x))),
        Unary::Cos => f.r(-f.m(g, f.r(libm::sin(x)))),
        Unary::Tan => f.m(g, f.a(1.0, f.m(y, y))),
        // at a limit itself the slope inside, as PyTorch's clamp has it
        Unary::Clip(lo, hi) => {
            if x >= lo && x <= hi {
                g
            } else {
                0.0
            }
        }
    }
}

fn binary_forward(f: Format, kind: Binary, a: f64, b: f64) -> f64 {
    match kind {
        Binary::Add => f.a(a, b),
        Binary::Sub => f.s(a, b),
        Binary::Mul => f.m(a, b),
        Binary::Div => f.d(a, b),
        Binary::Pow => f.r(libm::pow(a, b)),
        Binary::Equal => {
            if a == b {
                1.0
            } else {
                0.0
            }
        }
        Binary::Greater => {
            if a > b {
                1.0
            } else {
                0.0
            }
        }
        Binary::GreaterOrEqual => f64::from(u8::from(a >= b)),
        Binary::LessOrEqual => f64::from(u8::from(a <= b)),
        Binary::And => f64::from(u8::from(a != 0.0 && b != 0.0)),
        Binary::Max => {
            if b > a || b.is_nan() {
                b
            } else {
                a
            }
        }
        Binary::Min => {
            if b < a || b.is_nan() {
                b
            } else {
                a
            }
        }
    }
}

/// The elements of a stored tensor in one mark: a device that has read all of them needs no bit per element.
const MARKED: usize = 4096;

/// Which of [`MARKED`] neighbouring elements of a stored tensor one device has read.
#[derive(Clone)]
enum Mark {
    None,
    Some(Box<[u64; MARKED / 64]>, u32),
    All,
}

/// The devices that add the gradients of [`MARKED`] neighbouring numbers of a parameter: of each the device that read it
/// first.
#[derive(Clone)]
enum Home {
    None,
    /// Of every number of the block that anyone has read this device was the first: those it has read ([`Marks`]).
    One(u32),
    Several(Box<[u32; MARKED]>),
}

/// Which elements of a stored tensor every device has read. A device mostly reads whole rows, so nearly all marks are
/// `None` or `All`, a few bytes for 4096 elements; at worst it is one bit per element and device.
#[derive(Clone, Default)]
struct Marks {
    len: usize,
    per_device: usize,
    marks: Vec<Mark>,
}

impl Marks {
    fn new(len: usize, devices: usize) -> Marks {
        let per_device = len.div_ceil(MARKED);
        Marks { len, per_device, marks: vec![Mark::None; per_device * devices] }
    }

    /// Marks element `e` as read by device `d`; whether it was not before.
    #[inline]
    fn set(&mut self, d: u32, e: usize) -> bool {
        let (m, at) = (e / MARKED, e % MARKED);
        let size = MARKED.min(self.len - m * MARKED) as u32;
        let mark = &mut self.marks[d as usize * self.per_device + m];
        if let Mark::None = mark {
            *mark = Mark::Some(Box::new([0; MARKED / 64]), 0);
        }
        let Mark::Some(bits, count) = mark else { return false };
        let (word, bit) = (at / 64, 1u64 << (at % 64));
        if bits[word] & bit != 0 {
            return false;
        }
        bits[word] |= bit;
        *count += 1;
        if *count == size {
            *mark = Mark::All;
        }
        true
    }

    fn has(&self, d: usize, e: usize) -> bool {
        match &self.marks[d * self.per_device + e / MARKED] {
            Mark::None => false,
            Mark::Some(bits, _) => bits[e % MARKED / 64] & 1 << (e % 64) != 0,
            Mark::All => true,
        }
    }

    /// How many elements device `d` has read.
    fn count(&self, d: usize) -> u64 {
        let of_device = &self.marks[d * self.per_device..(d + 1) * self.per_device];
        let size = |m: usize| MARKED.min(self.len - m * MARKED) as u64;
        of_device.iter().enumerate().map(|(m, mark)| match mark { Mark::None => 0, Mark::Some(_, n) => u64::from(*n), Mark::All => size(m) }).sum()
    }
}

/// The device of every point ([`OpGraph::point_ranges`]): one entry a point, or as runs, which a large model needs.
#[derive(Clone, Copy, Debug)]
pub enum Devices<'a> {
    List(&'a [usize]),
    Runs(&'a RunList<usize>),
}

impl Devices<'_> {
    fn len(&self) -> usize {
        match self {
            Devices::List(list) => list.len(),
            Devices::Runs(runs) => runs.len(),
        }
    }

    /// Calls `f(device, how many)` for the points of `range`, in order.
    fn each_run(&self, range: std::ops::Range<usize>, mut f: impl FnMut(usize, usize)) {
        match self {
            Devices::List(list) => list[range].chunk_by(|a, b| a == b).for_each(|c| f(c[0], c.len())),
            Devices::Runs(runs) => runs.runs_in(range).for_each(|(&d, n)| f(d, n)),
        }
    }
}

impl<'a> From<&'a [usize]> for Devices<'a> {
    fn from(list: &'a [usize]) -> Self {
        Devices::List(list)
    }
}

impl<'a> From<&'a Vec<usize>> for Devices<'a> {
    fn from(list: &'a Vec<usize>) -> Self {
        Devices::List(list)
    }
}

impl<'a, const N: usize> From<&'a [usize; N]> for Devices<'a> {
    fn from(list: &'a [usize; N]) -> Self {
        Devices::List(list)
    }
}

impl<'a> From<&'a RunList<usize>> for Devices<'a> {
    fn from(runs: &'a RunList<usize>) -> Self {
        Devices::Runs(runs)
    }
}

/// What the devices of a split hold and have sent.
struct Split<'g> {
    nd: usize,
    /// the device of every point, and per value the first of its points
    device_of_point: Devices<'g>,
    points: Vec<Option<usize>>,
    /// bytes of one element of each value
    bytes: Vec<u64>,
    /// per value given or computed: the device of each element (empty before it is computed and after its last
    /// reader, then counted in `kept`)
    owner: Vec<Vec<u32>>,
    /// per value given or computed: for each element, one bit per device that holds a copy without owning it (bit
    /// `element * nd + device`; empty until there is a copy)
    held: Vec<Vec<u64>>,
    /// `owner` and `held` of the values that the node being computed has nothing to do with: as runs, since neighbours
    /// mostly belong to one device ([`Split::pack`], [`State::attend`]). The two are here or there, not in both places
    packed: Vec<(RunList<u32>, RunList<u64>)>,
    /// per stored value: the elements every device has read
    marks: Vec<Marks>,
    /// per parameter: who adds its numbers' gradients, by blocks ([`Split::home_of`])
    home: Vec<Vec<Home>>,
    forward: Vec<u64>,
    backward: Vec<u64>,
    /// per device: the bytes it kept of the values already given back
    kept: Vec<u64>,
    /// per value and device: the bytes of it held now; per device: of all values, and the most there was
    now: Vec<Vec<u64>>,
    held_now: Vec<u64>,
    most: Vec<u64>,
    /// per device: the bytes of error terms held now, and the most there were
    errors_now: Vec<u64>,
    most_errors: Vec<u64>,
}

impl Split<'_> {
    /// After a node: what the devices hold now of the values it computed or read (`values`, no stored ones).
    fn weigh(&mut self, values: impl IntoIterator<Item = usize>) {
        for v in values {
            let mut now = vec![0; self.nd];
            self.count(v, &mut now);
            let before = std::mem::replace(&mut self.now[v], now);
            for d in 0..self.nd {
                self.held_now[d] += self.now[v][d];
                self.held_now[d] -= before.get(d).copied().unwrap_or(0);
            }
        }
        self.look();
    }

    /// Notes the most held so far, values and error terms together.
    fn look(&mut self) {
        for d in 0..self.nd {
            self.most[d] = self.most[d].max(self.held_now[d] + self.errors_now[d]);
        }
    }

    /// The numbers of value `v` are given back.
    fn gone(&mut self, v: usize) {
        for (d, bytes) in std::mem::take(&mut self.now[v]).into_iter().enumerate() {
            self.held_now[d] -= bytes;
        }
    }

    /// Value `v` is held by the devices with a copy only.
    fn weigh_copies(&mut self, v: usize) {
        let mut now = vec![0; self.nd];
        self.count_copies(v, &mut now);
        for (held, bytes) in self.held_now.iter_mut().zip(&now) {
            *held += bytes;
        }
        self.now[v] = now;
    }

    /// Before value `v` of `len` elements is given or computed: who computes its elements, and that nobody else has
    /// them.
    fn open(&mut self, v: usize, len: usize) {
        self.owner[v] = match self.points[v] {
            Some(first) => {
                let mut of = Vec::with_capacity(len);
                self.device_of_point.each_run(first..first + len, |d, n| of.resize(of.len() + n, d as u32));
                of
            }
            None => vec![FREE; len],
        };
        self.held[v] = Vec::new();
    }

    /// The error terms of value `v` are there from now on: each on the device that computed the element.
    fn open_errors(&mut self, v: usize) {
        for &o in self.owner[v].iter().filter(|o| **o != FREE) {
            self.errors_now[o as usize] += self.bytes[v];
        }
        self.look_errors();
    }

    /// Notes the most error terms held so far, and [`Split::look`].
    fn look_errors(&mut self) {
        for (most, now) in self.most_errors.iter_mut().zip(&self.errors_now) {
            *most = (*most).max(*now);
        }
        self.look();
    }

    /// Keeps who has value `v` in little memory until [`Split::unpack`].
    /// (A list that would not be shorter as runs stays as it is: a run takes 16 bytes.)
    fn pack(&mut self, v: usize) {
        let (owner, held) = (&mut self.owner[v], &mut self.held[v]);
        if let Some(runs) = RunList::of_slice(owner, owner.len() / 8).filter(|r| !r.is_empty()) {
            (self.packed[v].0, *owner) = (runs, Vec::new());
        }
        if let Some(runs) = RunList::of_slice(held, held.len() / 4).filter(|r| !r.is_empty()) {
            (self.packed[v].1, *held) = (runs, Vec::new());
        }
    }

    fn unpack(&mut self, v: usize) {
        let (owner, held) = std::mem::take(&mut self.packed[v]);
        if !owner.is_empty() {
            self.owner[v] = owner.to_vec();
        }
        if !held.is_empty() {
            self.held[v] = held.to_vec();
        }
    }

    /// The error terms of value `v` have been used.
    fn close_errors(&mut self, v: usize) {
        for &o in self.owner[v].iter().filter(|o| **o != FREE) {
            self.errors_now[o as usize] -= self.bytes[v];
        }
    }

    /// The device that adds the gradient terms of element `re` of value `rv`: the one that computed it, or a parameter's home.
    #[inline]
    fn takes_terms(&self, rv: usize, re: usize) -> u32 {
        match self.owner[rv].get(re) {
            Some(&o) => o,
            None => self.home_of(rv, re),
        }
    }

    /// The device that adds the gradient of number `e` of parameter `v`; `FREE` if none has read it, or `v` is none.
    #[inline]
    fn home_of(&self, v: usize, e: usize) -> u32 {
        match self.home[v].get(e / MARKED) {
            Some(Home::One(d)) if self.marks[v].has(*d as usize, e) => *d,
            Some(Home::Several(each)) => each[e % MARKED],
            _ => FREE,
        }
    }

    /// Device `d` has just read number `e` of stored tensor `v` for the first time (it is marked): it adds the gradient if
    /// `v` is a parameter and nobody read the number before.
    fn settle(&mut self, d: u32, v: usize, e: usize) {
        let block = e / MARKED;
        let Some(home) = self.home[v].get_mut(block) else { return };
        match home {
            Home::None => *home = Home::One(d),
            Home::One(h) if *h == d || self.marks[v].has(*h as usize, e) => {}
            Home::One(h) => {
                let (h, first) = (*h, block * MARKED);
                let mut each = Box::new([FREE; MARKED]);
                for (k, of) in each.iter_mut().enumerate().take(self.marks[v].len - first) {
                    if self.marks[v].has(h as usize, first + k) {
                        *of = h;
                    }
                }
                each[e - first] = d;
                *home = Home::Several(each);
            }
            Home::Several(each) => {
                let of = &mut each[e - block * MARKED];
                if *of == FREE {
                    *of = d;
                }
            }
        }
    }

    /// Adds to `out` the bytes every device keeps of value `v`.
    fn count(&self, v: usize, out: &mut [u64]) {
        for &o in &self.owner[v] {
            if o != FREE {
                out[o as usize] += self.bytes[v];
            }
        }
        self.packed[v].0.runs().filter(|r| *r.0 != FREE).for_each(|(&o, n)| out[o as usize] += n as u64 * self.bytes[v]);
        if self.marks[v].len > 0 {
            for (d, bytes) in out.iter_mut().enumerate() {
                *bytes += self.marks[v].count(d) * self.bytes[v];
            }
        }
        self.count_copies(v, out);
    }

    /// Adds to `out` the bytes of the elements of `v` that every device holds without owning them.
    fn count_copies(&self, v: usize, out: &mut [u64]) {
        self.count_marks(self.held[v].iter().chain(self.packed[v].1.iter()).copied(), v, out);
    }

    /// [`Split::count_copies`] with the marks written out (as [`Split::held`] has them).
    fn count_marks(&self, marks: impl Iterator<Item = u64>, v: usize, out: &mut [u64]) {
        for (w, word) in marks.enumerate() {
            let mut bits = word;
            while bits != 0 {
                let d = (w * 64 + bits.trailing_zeros() as usize) % self.nd;
                out[d] += self.bytes[v];
                bits &= bits - 1;
            }
        }
    }

    /// After the last reader of value `v`.
    fn close(&mut self, v: usize) {
        self.gone(v);
        let mut kept = std::mem::take(&mut self.kept);
        self.count(v, &mut kept);
        self.kept = kept;
        (self.owner[v], self.held[v], self.packed[v]) = (Vec::new(), Vec::new(), Default::default());
    }

    #[inline]
    fn read(&mut self, d: u32, rv: usize, re: usize) {
        if d == FREE {
            return;
        }
        if self.marks[rv].len > 0 {
            // a stored number is nobody's: every device that reads it keeps it; in training the first one that
            // reads a parameter adds its gradient
            if self.marks[rv].set(d, re) {
                self.settle(d, rv, re);
            }
            return;
        }
        let owner = self.owner[rv].get(re).copied().unwrap_or(FREE);
        if owner == d {
            return;
        }
        let at = re * self.nd + d as usize;
        if self.held[rv].is_empty() {
            self.held[rv] = vec![0; (self.owner[rv].len() * self.nd).div_ceil(64)];
        }
        let (word, bit) = (&mut self.held[rv][at / 64], 1u64 << (at % 64));
        if *word & bit != 0 {
            return;
        }
        *word |= bit;
        if owner != FREE {
            self.forward[owner as usize * self.nd + d as usize] += self.bytes[rv];
        }
    }
}

/// The operands of one node given from outside, for [`NodeOperator`]: element `e` of the node's operand number
/// `k` is `x.get(k, e)`; reads and terms are reported instead of being looked up or added.
struct Outside<'g> {
    operands: Vec<usize>,
    x: &'g dyn Values,
    visit: Option<&'g mut dyn FnMut(usize, usize)>,
    emit: Option<&'g mut dyn FnMut(usize, usize, f64)>,
}

/// The terms one device gives to elements of one value that another device has, added up where they are computed: per
/// element the sum, and one bit for whether there is a term. For [`TrainGuarantee::Deterministic`].
struct Given {
    /// by blocks of [`MARKED`] numbers, those with a term: of a large table only a few rows may have any
    sums: Vec<Held<'static>>,
    any: Vec<u64>,
}

impl Given {
    fn new(len: usize) -> Given {
        Given { sums: vec![Held::NONE; len.div_ceil(MARKED)], any: vec![0; len.div_ceil(64)] }
    }

    #[inline]
    fn get(&self, e: usize) -> f64 {
        let block = &self.sums[e / MARKED];
        if block.len() == 0 { 0.0 } else { block.get(e % MARKED) }
    }

    /// The sum of element `e`, which has a term ([`State::note_given`]), becomes `x`; of another one nothing is kept.
    #[inline]
    fn set(&mut self, e: usize, x: f64) {
        let block = &mut self.sums[e / MARKED];
        if block.len() > 0 {
            block.set(e % MARKED, x);
        }
    }
}

struct State<'g> {
    g: &'g OpGraph,
    f: Format,
    val: Vec<Held<'g>>,
    /// per value: how to read its numbers if they were left in their file (`val` is empty then)
    stored: Vec<Option<RefCell<Reader<'g>>>>,
    grad: Vec<Held<'g>>,
    /// per value, if the devices send sums of terms ([`TrainGuarantee::Deterministic`]): by device, what it has added up for
    /// elements of others and not sent yet. `None`: every term is sent and added by itself, in the order of one device
    given: Option<Vec<BTreeMap<u32, Given>>>,
    split: Option<Split<'g>>,
    /// The values whose tables in `split` are written out ([`State::attend`]).
    near: BTreeSet<usize>,
    /// a training step
    train: bool,
    /// in a training step, per value whether it takes error terms ([`OpGraph::graded`])
    graded: Vec<bool>,
    /// in a training step that keeps its parameters on disk ([`Storage`]), per node: the parameters (their places in
    /// [`OpGraph::params`]) that no node after it in the backward pass reads. Empty: all of them stay to the end
    last_of: Vec<Vec<usize>>,
    /// in a training step, per position ([`crate::optrain::Schedule`]): the values given back after it, and whether each is
    /// computed again later
    release: Vec<Vec<(usize, bool)>>,
    tasks: Vec<crate::optrain::Task>,
    /// whether the first, and the second, operand of the node in the backward computation takes error terms: if one does
    /// not, the other's numbers may be gone
    takes: (bool, bool),
    /// compute products and `Softmax` element by element too (what the faster ways are tested against)
    by_element: bool,
    /// only who reads what is noted and no number is there: every number reads as 0 ([`turns::trace`])
    only_reads: bool,
    /// with `only_reads`, by stored matrix and device: the columns it reads, as stretches, once per product
    columns: BTreeMap<(usize, usize), Vec<Vec<turns::Stretch>>>,
    /// how much of a right side is copied at one time, in bytes ([`PIECE_BYTES`])
    piece: usize,
    /// What an element holds that the device neither computed nor was sent (0; in tests a mark, [`turns::Hooks::mark_missing`]).
    unsent: f64,
    outside: Option<Outside<'g>>,
    /// what runs fallback blocks, and which blocks have been run
    runner: Option<&'g dyn Runner>,
    ran: Vec<bool>,
    /// two numbers of the row last computed for (node, first element of the row, device)
    row: Option<((usize, usize, u32), (f64, f64))>,
    err: Option<SplitError>,
    /// in a step of devices that are apart: what becomes of the terms ([`apart`])
    sink: Option<Box<apart::Sink>>,
}

/// How much of one stored tensor left in its file a run keeps in memory while a node reads it. A matrix read by its
/// columns is read once from the file as long as it fits; a larger one is still read right, and slowly.
pub(crate) const KEPT_BYTES: usize = 256 << 20;

/// How much of the right side of a matrix product is copied at one time.
const PIECE_BYTES: usize = if cfg!(test) { 64 } else { 64 << 20 };

/// The numbers of one value in a run: those of a 32-bit model in 32 bits, as a device holds them; whole numbers, and stored
/// tensors in inference, in 64 bits.
#[derive(Clone)]
enum Held<'g> {
    Wide(Cow<'g, [f64]>),
    Narrow(Cow<'g, [f32]>),
    /// Some columns of a stored matrix, the only ones a device reads: of every `period` numbers those from `first` on,
    /// `width` of them ([`turns`]). They are not written.
    Columns { numbers: Box<Held<'g>>, period: usize, first: usize, width: usize },
}

impl<'g> Held<'g> {
    const NONE: Held<'static> = Held::Wide(Cow::Borrowed(&[]));

    /// Whether the numbers of `value`, given, computed or trained in a model of format `f`, are held in 32 bits.
    fn narrow(f: Format, value: &crate::opgraph::Value) -> bool {
        f == Format::F32 && !value.int
    }

    /// `x` as the numbers of `value`, rounded to the format.
    fn of(f: Format, value: &crate::opgraph::Value, x: &[f64]) -> Held<'g> {
        if Held::narrow(f, value) {
            Held::Narrow(Cow::Owned(x.iter().map(|&x| x as f32).collect()))
        } else {
            Held::Wide(Cow::Owned(if value.int { x.to_vec() } else { x.iter().map(|&x| f.r(x)).collect() }))
        }
    }

    /// Every element is `x`; for a mark that is not a number, whole numbers are one that is no index of anything.
    #[cold]
    fn filled(f: Format, value: &crate::opgraph::Value, x: f64) -> Held<'g> {
        if x == 0.0 {
            Held::zeros(f, value)
        } else if Held::narrow(f, value) {
            Held::Narrow(Cow::Owned(vec![x as f32; value.len()]))
        } else {
            Held::Wide(Cow::Owned(vec![if value.int && x.is_nan() { 9007199254740991.0 } else { x }; value.len()]))
        }
    }

    fn zeros(f: Format, value: &crate::opgraph::Value) -> Held<'g> {
        if Held::narrow(f, value) {
            Held::Narrow(Cow::Owned(vec![0.0; value.len()]))
        } else {
            Held::Wide(Cow::Owned(vec![0.0; value.len()]))
        }
    }

    #[inline]
    fn get(&self, e: usize) -> f64 {
        match self {
            Held::Wide(x) => x[e],
            Held::Narrow(x) => f64::from(x[e]),
            Held::Columns { numbers, period, first, width } => {
                let c = e % period;
                assert!(c >= *first && c < first + width, "a column that is not here");
                numbers.get(e / period * width + c - first)
            }
        }
    }

    /// `x` is a number of the format.
    #[inline]
    fn set(&mut self, e: usize, x: f64) {
        match self {
            Held::Wide(all) => all.to_mut()[e] = x,
            Held::Narrow(all) => all.to_mut()[e] = x as f32,
            Held::Columns { .. } => unreachable!("stored numbers are not written"),
        }
    }

    fn len(&self) -> usize {
        match self {
            Held::Wide(x) => x.len(),
            Held::Narrow(x) => x.len(),
            Held::Columns { numbers, period, width, .. } => numbers.len() / width * period,
        }
    }
}

/// The parts of the input a convolution's outputs read: per output position, the kernel positions inside the input and the
/// input positions under them ([`crate::opgraph::Window::taps`]).
struct Patches {
    taps: Vec<Vec<(u32, u32)>>,
}

impl Patches {
    fn of(win: &crate::opgraph::Window) -> Patches {
        let taps = (0..win.out_len())
            .map(|sp| {
                let mut of = Vec::new();
                win.taps(sp, |kp, at| of.push((kp as u32, at as u32)));
                of
            })
            .collect();
        Patches { taps }
    }

    /// The input's numbers under the kernel for the `width` output positions from `s0` on, zero outside the input: a row per
    /// (input channel, kernel position) and a column per output position, or the other way round (`turned`).
    fn fill<T: Real>(&self, into: &mut Vec<T>, input: &[T], (channels, isz, ksz): (usize, usize, usize), positions: &[usize], turned: bool) {
        let width = positions.len();
        let line = channels * ksz;
        into.clear();
        into.resize(line * width, T::default());
        if !turned {
            // one kernel position after another, each along the output positions: the numbers of a line of `into` are
            // next to each other, and nearly so those it takes from the input
            let mut of_position: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ksz];
            for (s, &position) in positions.iter().enumerate() {
                self.taps[position].iter().for_each(|&(kp, at)| of_position[kp as usize].push((s as u32, at)));
            }
            for (c, lines) in into.chunks_exact_mut((ksz * width).max(1)).enumerate() {
                let input = &input[c * isz..(c + 1) * isz];
                for (to, taps) in lines.chunks_exact_mut(width).zip(&of_position) {
                    taps.iter().for_each(|&(s, at)| to[s as usize] = input[at as usize]);
                }
            }
            return;
        }
        for (s, &position) in positions.iter().enumerate() {
            let taps = &self.taps[position];
            for c in 0..channels {
                for &(kp, at) in taps {
                    let q = c * ksz + kp as usize;
                    into[s * line + q] = input[c * isz + at as usize];
                }
            }
        }
    }

    /// `count` rows of output positions with their taps: (row, (position, taps)...).
    #[allow(clippy::type_complexity)]
    fn rows(&self, count: usize) -> impl Iterator<Item = (usize, std::iter::Enumerate<std::slice::Iter<'_, Vec<(u32, u32)>>>)> {
        (0..count).map(|row| (row, self.taps.iter().enumerate()))
    }
}

impl<'g> State<'g> {
    /// Element `re` of value `rv`, which is not a view.
    #[inline]
    fn number(&self, rv: usize, re: usize) -> f64 {
        if self.only_reads {
            return 0.0;
        }
        match self.stored.get(rv) {
            Some(Some(r)) => r.borrow_mut().get(re),
            _ => self.val[rv].get(re),
        }
    }

    /// Gives back what was kept of the stored tensors node `k` reads, and stops if one could not be read.
    fn close_stored(&self, k: usize) -> SplitResult<()> {
        let close = |rv: usize| match self.stored.get(rv) {
            Some(Some(r)) => {
                r.borrow_mut().forget();
                r.borrow().check()
            }
            _ => Ok(()),
        };
        for v in self.g.nodes[k].op.operands() {
            match &self.g.values[v].kind {
                Kind::View(map) => map.roots().try_for_each(close)?,
                _ => close(v)?,
            }
        }
        Ok(())
    }

    #[inline]
    fn rd(&mut self, d: u32, v: usize, e: usize) -> f64 {
        if let Some(o) = &mut self.outside {
            let k = o.operands.iter().position(|&x| x == v).expect("an operand");
            if let Some(visit) = &mut o.visit {
                visit(k, e);
            }
            return o.x.get(k, e);
        }
        let (rv, re) = self.g.root(v, e);
        if let Some(s) = &mut self.split {
            s.read(d, rv, re);
        }
        self.number(rv, re)
    }

    #[inline]
    fn pk(&self, v: usize, e: usize) -> f64 {
        if let Some(o) = &self.outside {
            return o.x.get(o.operands.iter().position(|&x| x == v).expect("an operand"), e);
        }
        let (rv, re) = self.g.root(v, e);
        self.number(rv, re)
    }

    /// Adds elements `first..first + count` of value `v` at the end of `into`, without noting a reading: the numbers of
    /// [`State::pk`], copied in stretches. `None` if one is not a number of the format `T`, or is not there.
    fn copy<T: Real>(&self, v: usize, first: usize, count: usize, into: &mut Vec<T>) -> Option<()> {
        self.copy_at(v, None, first, count, into)
    }

    /// [`State::copy`] of what an element-by-element operator reads of `v` for its output elements `first..first + count`,
    /// `places` being its places in `v` (`None`: its own).
    fn copy_at<T: Real>(&self, v: usize, places: Option<&Even>, first: usize, count: usize, into: &mut Vec<T>) -> Option<()> {
        into.reserve(count);
        if self.outside.is_some() || self.only_reads {
            return (first..first + count).try_for_each(|e| T::of(self.pk(v, places.map_or(e, |p| p.at(e)))).map(|x| into.push(x)));
        }
        let (mut e, end) = (first, first + count);
        while e < end {
            let (rv, re, step, n) = self.g.root_stretch(v, places, e);
            let n = n.min(end - e);
            let at = |i: usize| re.wrapping_add_signed(i as isize * step);
            let one_by_one = |x: &Held<'_>, into: &mut Vec<T>, at: &dyn Fn(usize) -> usize| (0..n).all(|i| T::of(x.get(at(i))).map(|x| into.push(x)).is_some());
            let done = match (self.stored.get(rv), &self.val[rv]) {
                (Some(Some(r)), _) => r.borrow_mut().extend(into, re, step, n),
                (_, held) if held.len() <= re.max(at(n - 1)) => false,
                (_, Held::Narrow(x)) => {
                    if step == 1 {
                        T::narrow(&x[re..re + n], into);
                    } else {
                        T::extend_narrow(into, (0..n).map(|i| x[at(i)]));
                    }
                    true
                }
                (_, Held::Columns { numbers, period, first, width }) if step == 1 && re % period >= *first && re % period + n <= first + width => {
                    let from = re / period * width + re % period - first;
                    match &**numbers {
                        Held::Narrow(x) => {
                            T::narrow(&x[from..from + n], into);
                            true
                        }
                        x => one_by_one(x, into, &|i| from + i),
                    }
                }
                (_, x) => one_by_one(x, into, &at),
            };
            if !done {
                return None;
            }
            e += n;
        }
        Some(())
    }

    /// Makes room for the error terms of the computed values (and of parameters kept on disk) that `v` is or shows, where
    /// there is none yet. A value
    /// nothing gives a term to before its own node has zeros.
    fn open_errors(&mut self, v: usize) {
        let g = self.g;
        let mut open = |r: usize| {
            let value = &g.values[r];
            let of_param = !self.last_of.is_empty() && matches!(value.kind, Kind::Const { param: true, .. });
            if (of_param || matches!(value.kind, Kind::Node(_)) && self.graded[r]) && self.grad[r].len() != value.len() {
                self.grad[r] = Held::zeros(self.f, value);
                if let (Some(s), false) = (&mut self.split, of_param) {
                    s.unpack(r);
                    s.open_errors(r);
                }
            }
        };
        match &g.values[v].kind {
            Kind::View(map) => map.roots().for_each(open),
            _ => open(v),
        }
    }

    /// Gives term `t`, computed on device `d`, to element `e` of value `v`.
    #[inline]
    fn put(&mut self, d: u32, v: usize, e: usize, t: f64) {
        if let Some(o) = &mut self.outside {
            let k = o.operands.iter().position(|&x| x == v).expect("an operand");
            if let Some(emit) = &mut o.emit {
                emit(k, e, t);
            }
            return;
        }
        let (rv, re) = self.g.root(v, e);
        if self.grad[rv].len() == 0 {
            return;
        }
        if self.sink.as_mut().is_some_and(|s| s.takes(rv, re, t)) {
            return;
        }
        if self.given.is_some() && self.elsewhere(d, rv, re) {
            self.note_given(d, rv, re);
            let f = self.f;
            let own = self.given_sum(d, rv).expect("just made");
            own.set(re, f.a(own.get(re), t));
            return;
        }
        let sum = self.f.a(self.grad[rv].get(re), t);
        self.grad[rv].set(re, sum);
        if let Some(s) = &mut self.split {
            let to = s.takes_terms(rv, re);
            if d != FREE && to != FREE && to != d {
                s.backward[d as usize * s.nd + to as usize] += s.bytes[rv];
            }
        }
    }

    /// Whether device `d` adds up its terms for stored or computed element `(rv, re)` for another device.
    fn elsewhere(&self, d: u32, rv: usize, re: usize) -> bool {
        self.split.as_ref().is_some_and(|s| {
            let to = s.takes_terms(rv, re);
            d != FREE && to != FREE && to != d
        })
    }

    fn given_sum(&mut self, d: u32, rv: usize) -> Option<&mut Given> {
        self.given.as_mut()?[rv].get_mut(&d)
    }

    /// Device `d` has a sum for element `(rv, re)` of another device, from now on until [`State::gather`].
    fn note_given(&mut self, d: u32, rv: usize, re: usize) {
        let (f, value) = (self.f, &self.g.values[rv]);
        let Some(given) = &mut self.given else { return };
        let own = given[rv].entry(d).or_insert_with(|| Given::new(value.len()));
        let block = &mut own.sums[re / MARKED];
        if block.len() == 0 {
            *block = if Held::narrow(f, value) { Held::Narrow(Cow::Owned(vec![0.0; MARKED])) } else { Held::Wide(Cow::Owned(vec![0.0; MARKED])) };
        }
        let (word, bit) = (&mut own.any[re / 64], 1u64 << (re % 64));
        if *word & bit == 0 {
            *word |= bit;
            // (room for the gradient of a stored number is counted with the number)
            if let (Some(s), Kind::Node(_)) = (&mut self.split, &value.kind) {
                s.errors_now[d as usize] += s.bytes[rv];
            }
        }
    }

    /// Every device sends its sums for value `rv` to the devices that have the elements, which add them in the order of
    /// the devices.
    fn gather(&mut self, rv: usize) {
        let f = self.f;
        for (d, own) in self.given.as_mut().map_or(BTreeMap::new(), |given| std::mem::take(&mut given[rv])) {
            let s = self.split.as_mut().expect("sums are of a split");
            let mut sent = 0;
            for (w, &word) in own.any.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let e = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let to = s.takes_terms(rv, e) as usize;
                    s.backward[d as usize * s.nd + to] += s.bytes[rv];
                    sent += s.bytes[rv];
                    let sum = f.a(self.grad[rv].get(e), own.get(e));
                    self.grad[rv].set(e, sum);
                }
            }
            if let Kind::Node(_) = &self.g.values[rv].kind {
                s.errors_now[d as usize] -= sent;
            }
        }
    }

    /// The devices whose terms are added up apart, for the elements `of` of node result `out`: `None` stands for all of
    /// them together, in the order of one device.
    fn givers(&self, out: usize, of: impl Iterator<Item = usize>) -> Vec<Option<u32>> {
        match (&self.split, &self.given) {
            (Some(s), Some(_)) => {
                let (mut all, mut last) = (BTreeSet::new(), None);
                for d in of.map(|e| s.owner[out][e]) {
                    // (neighbours mostly are on one device)
                    if last.replace(d) != Some(d) {
                        all.insert(d);
                    }
                }
                all.into_iter().map(Some).collect()
            }
            _ => vec![None],
        }
    }

    /// Whether the terms of element `i` of node result `out` are those of `giver` ([`State::givers`]).
    #[inline]
    fn gives(&self, giver: Option<u32>, out: usize, i: usize) -> bool {
        giver.is_none_or(|d| self.split.as_ref().is_some_and(|s| s.owner[out][i] == d))
    }

    /// Whether every number of `v` is finite: then a term with a factor of zero changes no sum.
    fn all_finite(&self, v: usize) -> bool {
        // a piece at a time, in the order of the elements
        const PIECE: usize = 1 << 14;
        let mut some: Vec<f64> = Vec::new();
        let len = self.g.values[v].len();
        (0..len).step_by(PIECE).all(|first| {
            some.clear();
            self.copy(v, first, PIECE.min(len - first), &mut some).is_some() && some.iter().all(|x| x.is_finite())
        })
    }

    fn owner_of(&self, v: usize, e: usize) -> u32 {
        let (rv, re) = self.g.root(v, e);
        match &self.split {
            Some(s) => s.owner[rv].get(re).copied().unwrap_or(FREE),
            None => 0,
        }
    }

    /// The largest element of a row and the sum of `exp(x - largest)` over it, for `Softmax`.
    fn soft_row(&mut self, k: usize, d: u32, x: usize, b: usize, offs: &[u32]) -> (f64, f64) {
        if let Some((key, numbers)) = self.row {
            if key == (k, b, d) {
                return numbers;
            }
        }
        let f = self.f;
        let mut largest = f64::NEG_INFINITY;
        for &o in offs {
            let v = self.rd(d, x, b + o as usize);
            if v > largest {
                largest = v;
            }
        }
        let mut sum = 0.0;
        for &o in offs {
            let v = self.rd(d, x, b + o as usize);
            sum = f.a(sum, f.exp(f.s(v, largest)));
        }
        self.row = Some(((k, b, d), (largest, sum)));
        (largest, sum)
    }

    /// The table element a `Lookup` output element reads.
    fn lookup(&mut self, k: usize, d: u32, i: usize, read: bool) -> Option<usize> {
        let g = self.g;
        let Op::Lookup { indices, dim, post, .. } = &g.nodes[k].op else { return None };
        let count = g.values[*indices].len();
        let (pre, which, q) = (i / (count * post), (i / post) % count, i % post);
        let raw = if read { self.rd(d, *indices, which) } else { self.pk(*indices, which) } as i64;
        let index = if raw < 0 { raw + *dim as i64 } else { raw };
        if index < 0 || index >= *dim as i64 {
            if self.err.is_none() {
                self.err = Some(bad(&format!("node {}", g.nodes[k].name), format!("index {raw} into a dimension of {dim}")));
            }
            return None;
        }
        Some((pre * dim + index as usize) * post + q)
    }

    /// Output element `i` of node `k`, computed on device `d`.
    fn forward(&mut self, k: usize, i: usize, d: u32) -> f64 {
        let g = self.g;
        // whole numbers are computed with exactly, whatever the model's format
        let f = if g.values[g.nodes[k].out].int { Format::F64 } else { self.f };
        match &g.nodes[k].op {
            Op::Conv { x, w, b, group, win } => {
                let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
                let (m, cg) = (wd[0], wd[1]);
                let (osz, isz, ksz) = (win.out_len(), win.in_len(), win.kernel_len());
                let (n, o, sp) = (i / (m * osz), (i / osz) % m, i % osz);
                let first_channel = o / (m / group) * cg;
                let mut acc = 0.0;
                for c in 0..cg {
                    let xb = (n * xd[1] + first_channel + c) * isz;
                    let wb = (o * cg + c) * ksz;
                    win.taps(sp, |kp, at| {
                        let p = f.m(self.rd(d, *w, wb + kp), self.rd(d, *x, xb + at));
                        acc = f.a(acc, p);
                    });
                }
                if let Some(b) = b {
                    acc = f.a(acc, self.rd(d, *b, o));
                }
                acc
            }
            Op::MatMul { a, b, rows, inner, cols, ba, bb, c, alpha, beta } => {
                let (t, r, col) = (i / (rows * cols), (i / cols) % rows, i % cols);
                let a0 = (ba[t] as usize * rows + r) * inner;
                let b0 = bb[t] as usize * inner * cols + col;
                let mut acc = 0.0;
                for q in 0..*inner {
                    let p = f.m(self.rd(d, *a, a0 + q), self.rd(d, *b, b0 + q * cols));
                    acc = f.a(acc, p);
                }
                if *alpha != 1.0 {
                    acc = f.m(acc, *alpha);
                }
                if let Some((c, ci)) = c {
                    let cv = self.rd(d, *c, ci[i % ci.len()] as usize);
                    acc = f.a(acc, if *beta == 1.0 { cv } else { f.m(*beta, cv) });
                }
                acc
            }
            Op::Pool { x, max, include_pad, win } => {
                let (osz, isz) = (win.out_len(), win.in_len());
                let (xb, sp) = (i / osz * isz, i % osz);
                if *max {
                    let (mut best, mut first) = (f64::NAN, true);
                    win.taps(sp, |_, at| {
                        let v = self.rd(d, *x, xb + at);
                        if first || v > best || v.is_nan() {
                            best = v;
                            first = false;
                        }
                    });
                    best
                } else {
                    let (mut acc, mut count) = (0.0, 0usize);
                    win.taps(sp, |_, at| {
                        acc = f.a(acc, self.rd(d, *x, xb + at));
                        count += 1;
                    });
                    f.d(acc, if *include_pad { win.kernel_len() } else { count } as f64)
                }
            }
            Op::Reduce { x, base, offs, mean } => {
                let b = base[i] as usize;
                let mut acc = 0.0;
                for &o in offs {
                    acc = f.a(acc, self.rd(d, *x, b + o as usize));
                }
                if *mean {
                    f.d(acc, offs.len() as f64)
                } else {
                    acc
                }
            }
            Op::Softmax { x, base, offs } => {
                let (largest, sum) = self.soft_row(k, d, *x, base.at(i), offs);
                f.d(f.exp(f.s(self.rd(d, *x, i), largest)), sum)
            }
            Op::ScatterAdd { data, updates, row, start, list } => {
                let mut acc = self.rd(d, *data, i);
                let r = i / row;
                for &from in &list[start[r] as usize..start[r + 1] as usize] {
                    acc = f.a(acc, self.rd(d, *updates, from as usize * row + i % row));
                }
                acc
            }
            Op::Lookup { table, .. } => match self.lookup(k, d, i, true) {
                Some(e) => self.rd(d, *table, e),
                None => f64::NAN,
            },
            Op::Unary { x, f: kind } => {
                let xv = self.rd(d, *x, i);
                unary_forward(f, *kind, xv)
            }
            Op::Binary { a, b, f: kind, ia, ib } => {
                let (av, bv) = (self.rd(d, *a, ia.at(i)), self.rd(d, *b, ib.at(i)));
                binary_forward(f, *kind, av, bv)
            }
            Op::ConvTranspose { x, w, b, group, win } => {
                // the input elements whose window (of the convolution this is the transpose of) holds this
                // output element, over (input channel, kernel position in row-major order)
                let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
                let (mg, cg) = (wd[1], wd[0] / group);
                let (osz, isz, ksz) = (win.in_len(), win.out_len(), win.kernel_len());
                let (n, o, sp) = (i / (mg * group * osz), (i / osz) % (mg * group), i % osz);
                let (grp, og) = (o / mg, o % mg);
                let mut acc = 0.0;
                for c in 0..cg {
                    let ch = grp * cg + c;
                    let xb = (n * xd[1] + ch) * isz;
                    let wb = (ch * mg + og) * ksz;
                    win.sources(sp, |kp, at| {
                        let p = f.m(self.rd(d, *w, wb + kp), self.rd(d, *x, xb + at));
                        acc = f.a(acc, p);
                    });
                }
                if let Some(b) = b {
                    acc = f.a(acc, self.rd(d, *b, o));
                }
                acc
            }
            Op::Interpolate { x, taps } => {
                let mut acc = 0.0;
                taps.each(i, &mut |e, weight| acc = f.a(acc, f.m(weight, self.rd(d, *x, e))));
                acc
            }
            // a block is run as a whole (`run_forward`); here it only says what an output element reads:
            // everything the block is given
            Op::Fallback { inputs, .. } => {
                for &v in inputs {
                    for e in 0..g.values[v].len() {
                        self.rd(d, v, e);
                    }
                }
                f64::NAN
            }
            Op::Sums { x, start, list } => {
                let mut acc = 0.0;
                for &e in &list[start[i] as usize..start[i + 1] as usize] {
                    acc = f.a(acc, self.rd(d, *x, e as usize));
                }
                acc
            }
            Op::Extreme { x, base, offs, max } => {
                let b = base[i] as usize;
                let (mut best, mut first) = (f64::NAN, true);
                for &o in offs {
                    let v = self.rd(d, *x, b + o as usize);
                    if first || (*max && v > best) || (!*max && v < best) || v.is_nan() {
                        best = v;
                        first = false;
                    }
                }
                best
            }
            Op::Einsum { operands, out_part, sum_part } => {
                let mut acc = 0.0;
                for t in 0..sum_part[0].len() {
                    let mut product = self.rd(d, operands[0], (out_part[0][i] + sum_part[0][t]) as usize);
                    for k in 1..operands.len() {
                        product = f.m(product, self.rd(d, operands[k], (out_part[k][i] + sum_part[k][t]) as usize));
                    }
                    acc = f.a(acc, product);
                }
                acc
            }
            Op::Where { c, a, b, ic, ia, ib } => {
                // all three are read, so that what is read does not depend on the values
                let (av, bv) = (self.rd(d, *a, ia.at(i)), self.rd(d, *b, ib.at(i)));
                if self.rd(d, *c, ic.at(i)) != 0.0 {
                    av
                } else {
                    bv
                }
            }
            Op::BatchNorm { x, scale, bias, mean, var, eps } => {
                let xd = &g.values[*x].dims;
                let c = i / xd[2..].iter().product::<usize>() % xd[1];
                let sd = f.sqrt(f.a(self.rd(d, *var, c), *eps));
                let y = f.m(f.d(f.s(self.rd(d, *x, i), self.rd(d, *mean, c)), sd), self.rd(d, *scale, c));
                f.a(y, self.rd(d, *bias, c))
            }
        }
    }

    /// Output element `i` of node `k`, on device `d`, gives its terms to what it read; `y` is its value and `gi`
    /// its gradient.
    fn backward(&mut self, k: usize, i: usize, d: u32, y: f64, gi: f64) {
        let g = self.g;
        let f = self.f;
        match &g.nodes[k].op {
            Op::Conv { x, w, b, group, win } => {
                let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
                let (m, cg) = (wd[0], wd[1]);
                let (osz, isz, ksz) = (win.out_len(), win.in_len(), win.kernel_len());
                let (n, o, sp) = (i / (m * osz), (i / osz) % m, i % osz);
                let first_channel = o / (m / group) * cg;
                for c in 0..cg {
                    let xb = (n * xd[1] + first_channel + c) * isz;
                    let wb = (o * cg + c) * ksz;
                    win.taps(sp, |kp, at| {
                        let (wv, xv) = (self.pk(*w, wb + kp), self.pk(*x, xb + at));
                        self.put(d, *w, wb + kp, f.m(gi, xv));
                        self.put(d, *x, xb + at, f.m(wv, gi));
                    });
                }
                if let Some(b) = b {
                    self.put(d, *b, o, gi);
                }
            }
            Op::MatMul { a, b, rows, inner, cols, ba, bb, c, alpha, beta } => {
                let (t, r, col) = (i / (rows * cols), (i / cols) % rows, i % cols);
                let a0 = (ba[t] as usize * rows + r) * inner;
                let b0 = bb[t] as usize * inner * cols + col;
                let gs = if *alpha != 1.0 { f.m(gi, *alpha) } else { gi };
                for q in 0..*inner {
                    let (av, bv) = (self.pk(*a, a0 + q), self.pk(*b, b0 + q * cols));
                    self.put(d, *b, b0 + q * cols, f.m(gs, av));
                    self.put(d, *a, a0 + q, f.m(bv, gs));
                }
                if let Some((c, ci)) = c {
                    self.put(d, *c, ci[i % ci.len()] as usize, if *beta == 1.0 { gi } else { f.m(*beta, gi) });
                }
            }
            Op::Pool { x, max, include_pad, win } => {
                let (osz, isz) = (win.out_len(), win.in_len());
                let (xb, sp) = (i / osz * isz, i % osz);
                if *max {
                    let (mut best, mut at_best) = (f64::NAN, None);
                    win.taps(sp, |_, at| {
                        let v = self.pk(*x, xb + at);
                        if at_best.is_none() || v > best || v.is_nan() {
                            best = v;
                            at_best = Some(at);
                        }
                    });
                    if let Some(at) = at_best {
                        self.put(d, *x, xb + at, gi);
                    }
                } else {
                    let mut count = 0usize;
                    win.taps(sp, |_, _| count += 1);
                    let t = f.d(gi, if *include_pad { win.kernel_len() } else { count } as f64);
                    win.taps(sp, |_, at| self.put(d, *x, xb + at, t));
                }
            }
            Op::Reduce { x, base, offs, mean } => {
                let b = base[i] as usize;
                let t = if *mean { f.d(gi, offs.len() as f64) } else { gi };
                for &o in offs {
                    self.put(d, *x, b + o as usize, t);
                }
            }
            Op::Softmax { x, base, offs } => {
                // the slope of result i by input j is y[i] * ((i == j) - y[j]); the device computes y[j] again
                // from the row it read, which gives the bits of the forward computation (here they are looked up, unless the
                // devices are apart and the results of others are not there)
                let b = base.at(i);
                let again = if self.outside.is_some() || self.sink.is_some() { Some(self.soft_row(k, d, *x, b, offs)) } else { None };
                for &o in offs {
                    let j = b + o as usize;
                    let yj = match again {
                        Some((largest, sum)) => f.d(f.exp(f.s(self.pk(*x, j), largest)), sum),
                        None => self.val[g.nodes[k].out].get(j),
                    };
                    let same = if j == i { 1.0 } else { 0.0 };
                    let t = f.m(gi, f.m(y, f.s(same, yj)));
                    self.put(d, *x, j, t);
                }
            }
            Op::ScatterAdd { data, updates, row, start, list } => {
                self.put(d, *data, i, gi);
                let r = i / row;
                for &from in &list[start[r] as usize..start[r + 1] as usize] {
                    self.put(d, *updates, from as usize * row + i % row, gi);
                }
            }
            Op::Lookup { table, .. } => {
                if let Some(e) = self.lookup(k, d, i, false) {
                    self.put(d, *table, e, gi);
                }
            }
            Op::Unary { x, f: kind } => {
                let xv = if reads_operand(*kind) { self.pk(*x, i) } else { f64::NAN };
                let t = unary_term(f, *kind, xv, y, gi);
                self.put(d, *x, i, t);
            }
            Op::Binary { a, b, f: kind, ia, ib } => {
                let (ae, be) = (ia.at(i), ib.at(i));
                let (to_a, to_b) = self.takes;
                let (reads_a, reads_b) = binary_reads(*kind, to_a, to_b);
                let av = if reads_a { self.pk(*a, ae) } else { f64::NAN };
                let bv = if reads_b { self.pk(*b, be) } else { f64::NAN };
                let (ta, tb) = match kind {
                    Binary::Add => (gi, gi),
                    Binary::Sub => (gi, f.r(-gi)),
                    Binary::Mul => (f.m(gi, bv), f.m(gi, av)),
                    Binary::Div => (f.d(gi, bv), f.r(-f.d(f.m(gi, y), bv))),
                    Binary::Pow => (f.m(gi, f.m(bv, f.r(libm::pow(av, f.s(bv, 1.0))))), f.m(gi, f.m(y, f.r(libm::log(av))))),
                    // a condition has no gradient
                    Binary::Equal | Binary::Greater | Binary::GreaterOrEqual | Binary::LessOrEqual | Binary::And => return,
                    // the gradient goes to the one that was taken (the first of two equal ones)
                    Binary::Max => {
                        if bv > av || bv.is_nan() {
                            (0.0, gi)
                        } else {
                            (gi, 0.0)
                        }
                    }
                    Binary::Min => {
                        if bv < av || bv.is_nan() {
                            (0.0, gi)
                        } else {
                            (gi, 0.0)
                        }
                    }
                };
                self.put(d, *a, ae, ta);
                self.put(d, *b, be, tb);
            }
            Op::ConvTranspose { x, w, b, group, win } => {
                let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
                let (mg, cg) = (wd[1], wd[0] / group);
                let (osz, isz, ksz) = (win.in_len(), win.out_len(), win.kernel_len());
                let (n, o, sp) = (i / (mg * group * osz), (i / osz) % (mg * group), i % osz);
                let (grp, og) = (o / mg, o % mg);
                for c in 0..cg {
                    let ch = grp * cg + c;
                    let xb = (n * xd[1] + ch) * isz;
                    let wb = (ch * mg + og) * ksz;
                    win.sources(sp, |kp, at| {
                        let (wv, xv) = (self.pk(*w, wb + kp), self.pk(*x, xb + at));
                        self.put(d, *w, wb + kp, f.m(gi, xv));
                        self.put(d, *x, xb + at, f.m(wv, gi));
                    });
                }
                if let Some(b) = b {
                    self.put(d, *b, o, gi);
                }
            }
            Op::Interpolate { x, taps } => taps.each(i, &mut |e, weight| self.put(d, *x, e, f.m(weight, gi))),
            // a training step with a block is refused before it starts
            Op::Fallback { .. } => {}
            Op::Sums { x, start, list } => {
                for &e in &list[start[i] as usize..start[i + 1] as usize] {
                    self.put(d, *x, e as usize, gi);
                }
            }
            Op::Extreme { x, base, offs, max } => {
                // to the first smallest (largest) element
                let b = base[i] as usize;
                let (mut best, mut at_best) = (f64::NAN, None);
                for &o in offs {
                    let v = self.pk(*x, b + o as usize);
                    if at_best.is_none() || (*max && v > best) || (!*max && v < best) || v.is_nan() {
                        best = v;
                        at_best = Some(b + o as usize);
                    }
                }
                if let Some(e) = at_best {
                    self.put(d, *x, e, gi);
                }
            }
            Op::Einsum { operands, out_part, sum_part } => {
                // each operand's element gets the gradient times the product of the other operands' elements,
                // multiplied from the left
                for t in 0..sum_part[0].len() {
                    let at = |k: usize| (out_part[k][i] + sum_part[k][t]) as usize;
                    for k in 0..operands.len() {
                        let mut term = gi;
                        for other in (0..operands.len()).filter(|&o| o != k) {
                            term = f.m(term, self.pk(operands[other], at(other)));
                        }
                        self.put(d, operands[k], at(k), term);
                    }
                }
            }
            Op::Where { c, a, b, ic, ia, ib } => {
                if self.pk(*c, ic.at(i)) != 0.0 {
                    self.put(d, *a, ia.at(i), gi);
                } else {
                    self.put(d, *b, ib.at(i), gi);
                }
            }
            Op::BatchNorm { x, scale, bias, mean, var, eps } => {
                let xd = &g.values[*x].dims;
                let c = i / xd[2..].iter().product::<usize>() % xd[1];
                let sd = f.sqrt(f.a(self.pk(*var, c), *eps));
                let normal = f.d(f.s(self.pk(*x, i), self.pk(*mean, c)), sd);
                let sv = self.pk(*scale, c);
                self.put(d, *scale, c, f.m(gi, normal));
                self.put(d, *bias, c, gi);
                self.put(d, *x, i, f.d(f.m(gi, sv), sd));
            }
        }
    }

    /// The device an element-by-element result is computed on: that of its first operand that is not stored in
    /// the model.
    fn elementwise_device(&mut self, k: usize, i: usize) -> u32 {
        let g = self.g;
        match &g.nodes[k].op {
            Op::Unary { x, .. } | Op::BatchNorm { x, .. } => self.owner_of(*x, i),
            Op::Binary { a, b, ia, ib, .. } => match self.owner_of(*a, ia.at(i)) {
                FREE => self.owner_of(*b, ib.at(i)),
                o => o,
            },
            Op::Lookup { indices, post, .. } => {
                let count = g.values[*indices].len();
                self.owner_of(*indices, (i / post) % count)
            }
            Op::Where { c, a, b, ic, ia, ib } => [self.owner_of(*a, ia.at(i)), self.owner_of(*b, ib.at(i)), self.owner_of(*c, ic.at(i))].into_iter().find(|&o| o != FREE).unwrap_or(FREE),
            _ => FREE,
        }
    }

    fn run_forward(&mut self) -> SplitResult<()> {
        let g = self.g;
        let done = last_readers(g);
        if let Some(s) = self.split.as_mut() {
            s.weigh(g.inputs.iter().copied());
        }
        for k in 0..g.nodes.len() {
            self.attend(self.of_node(k));
            self.compute(k, true)?;
            self.weigh();
            self.give_back(&done[k]);
        }
        Ok(())
    }

    /// Computes the result of node `k`; `first`: not for the second time in this step.
    fn compute(&mut self, k: usize, first: bool) -> SplitResult<()> {
        let g = self.g;
        let node = &g.nodes[k];
        let out = node.out;
        let elementwise = node.op.is_elementwise();
        if let Some(s) = self.split.as_mut() {
            if first {
                s.open(out, g.values[out].len());
            } else {
                s.unpack(out);
            }
        }
        if let Op::Fallback { block, inputs, .. } = &node.op {
            self.run_block(*block, inputs)?;
            // every element of a block's outputs reads all of the block's inputs: what is sent for it
            if self.split.is_some() {
                for i in 0..g.values[out].len() {
                    let d = self.split.as_ref().expect("a split").owner[out][i];
                    self.forward(k, i, d);
                }
            }
            return Ok(());
        }
        if self.products(k) || self.convolution(k) {
            return self.close_stored(k);
        }
        if self.side_by_side(k) {
            return self.close_stored(k);
        }
        self.val[out] = Held::zeros(self.f, &g.values[out]);
        let checked = has_whole_arithmetic(g, k);
        for i in 0..g.values[out].len() {
            let d = match &self.split {
                None => 0,
                Some(_) if elementwise => {
                    let d = self.elementwise_device(k, i);
                    self.split.as_mut().expect("a split").owner[out][i] = d;
                    d
                }
                Some(s) => s.owner[out][i],
            };
            let y = self.forward(k, i, d);
            if checked && !g.values[out].holds(y) {
                return Err(too_large(g, k));
            }
            self.val[out].set(i, y);
        }
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        self.close_stored(k)
    }

    /// The values that are given or computed and that `values` are or show.
    fn computed(&self, values: impl IntoIterator<Item = usize>) -> BTreeSet<usize> {
        let g = self.g;
        let mut out = BTreeSet::new();
        for v in values {
            match &g.values[v].kind {
                Kind::View(map) => out.extend(map.roots()),
                _ => {
                    out.insert(v);
                }
            }
        }
        out.retain(|&v| !matches!(g.values[v].kind, Kind::Const { .. }));
        out
    }

    /// Before something that reads or computes elements of `values` only: who has them is written out, and packed for the
    /// values before ([`Split::pack`]). Written out for all values these tables would take more than the numbers.
    fn attend(&mut self, values: impl IntoIterator<Item = usize>) {
        if self.split.is_none() {
            return;
        }
        let values = self.computed(values);
        let before = std::mem::replace(&mut self.near, values);
        let Some(s) = self.split.as_mut() else { return };
        before.difference(&self.near).for_each(|&v| s.pack(v));
        self.near.iter().for_each(|&v| s.unpack(v));
    }

    /// The result and the operands of node `k`.
    fn of_node(&self, k: usize) -> Vec<usize> {
        let node = &self.g.nodes[k];
        node.op.operands().into_iter().chain([node.out]).collect()
    }

    /// What the devices hold after a node ([`Split::weigh`]), which had to do with the values `near` only.
    fn weigh(&mut self) {
        if let Some(s) = self.split.as_mut() {
            s.weigh(self.near.iter().copied());
        }
    }

    /// Gives back the numbers last used at position `at` of a training step. (Who has them stays known: their error terms
    /// go to the devices that computed them.)
    fn release(&mut self, at: usize) {
        for (v, later) in std::mem::take(&mut self.release[at]) {
            self.val[v] = Held::NONE;
            if let Some(s) = &mut self.split {
                s.gone(v);
                if later {
                    // the device that computed it will do so again; a copy on another one is not sent twice, but kept
                    s.weigh_copies(v);
                }
                if self.grad[v].len() == 0 {
                    s.pack(v);
                }
            }
        }
    }

    /// Gives back the memory of values that nothing reads any more.
    fn give_back(&mut self, values: &[usize]) {
        for &v in values {
            self.val[v] = Held::NONE;
            if let Some(s) = &mut self.split {
                s.close(v);
            }
        }
    }

    /// Computes node `k`, if it is one of the operators of [`crate::lanes`] on floating-point numbers, many elements at once,
    /// with the bits and, on a split, the readings of [`State::forward`] for every element. `false`: the node is to be
    /// computed element by element.
    fn side_by_side(&mut self, k: usize) -> bool {
        let g = self.g;
        let node = &g.nodes[k];
        let all = [(0, g.values[node.out].len())];
        let Some(out) = self.side_by_side_of(k, &all) else { return false };
        if self.split.is_some() {
            self.note_readings(k);
        }
        self.val[node.out] = out;
        true
    }

    /// The elements `own` of node `k`, one stretch after another, as [`State::side_by_side`] computes them.
    fn side_by_side_of(&self, k: usize, own: &[(usize, usize)]) -> Option<Held<'g>> {
        let g = self.g;
        let node = &g.nodes[k];
        if self.by_element || self.outside.is_some() || self.only_reads || node.op.operands().iter().chain([&node.out]).any(|&v| g.values[v].int) && !matches!(node.op, Op::Lookup { .. }) || g.values[node.out].int {
            return None;
        }
        let out = match self.f {
            Format::F32 => Held::Narrow(Cow::Owned(self.side_by_side_in::<f32>(k, own)?)),
            Format::F64 => Held::Wide(Cow::Owned(self.side_by_side_in::<f64>(k, own)?)),
        };
        debug_assert_eq!(out.len(), own.iter().map(|s| s.1 - s.0).sum::<usize>());
        Some(out)
    }

    /// The numbers of [`State::side_by_side_of`]; `None` if the node is none for it or a number is not one of the format `T`.
    fn side_by_side_in<T: Number>(&self, k: usize, own: &[(usize, usize)]) -> Option<Vec<T>> {
        /// Elements handled at one time: they stay in the processor's first cache.
        const PIECE: usize = 2048;
        let g = self.g;
        let node = &g.nodes[k];
        let len = g.values[node.out].len();
        let pieces = || own.iter().flat_map(|&(from, to)| (from..to).step_by(PIECE).map(move |i| (i, PIECE.min(to - i))));
        let mut out: Vec<T> = Vec::new();
        let (mut x, mut y, mut less): (Vec<T>, Vec<T>, Vec<T>) = (Vec::new(), Vec::new(), Vec::new());
        match &node.op {
            Op::Unary { x: of, f } => {
                let f = match f {
                    Unary::Exp => Function::Exp,
                    Unary::Tanh => Function::Tanh,
                    Unary::Sigmoid => Function::Sigmoid,
                    Unary::Erf => Function::Erf,
                    Unary::Sqrt => Function::Sqrt,
                    Unary::Neg => Function::Neg,
                    Unary::Reciprocal => Function::Reciprocal,
                    _ => return None,
                };
                out.reserve_exact(own.iter().map(|s| s.1 - s.0).sum());
                for (i, n) in pieces() {
                    x.clear();
                    self.copy(*of, i, n, &mut x)?;
                    lanes::apply(f, &x, &mut out);
                }
            }
            Op::Binary { a, b, f, ia, ib } => {
                let f = match f {
                    Binary::Add => Operation::Add,
                    Binary::Sub => Operation::Sub,
                    Binary::Mul => Operation::Mul,
                    Binary::Div => Operation::Div,
                    _ => return None,
                };
                out.reserve_exact(own.iter().map(|s| s.1 - s.0).sum());
                for (i, n) in pieces() {
                    x.clear();
                    y.clear();
                    self.copy_at(*a, Some(ia), i, n, &mut x)?;
                    self.copy_at(*b, Some(ib), i, n, &mut y)?;
                    lanes::combine(f, &x, &y, &mut out);
                }
            }
            // a row whose elements are one after the other
            Op::Softmax { x: of, base, offs } => {
                let n = offs.len();
                let in_line = |i: usize| base.at(i) == i && base.at(i + n - 1) == i;
                if n == 0 || len % n != 0 || !offs.iter().enumerate().all(|(j, &o)| j == o as usize) || !(0..len).step_by(n).all(in_line) {
                    return None;
                }
                out.reserve_exact(own.iter().map(|s| s.1 - s.0).sum());
                let mut row: Vec<T> = Vec::new();
                for &(from, to) in own.iter().filter(|s| s.0 < s.1) {
                    for i in (from / n * n..to).step_by(n) {
                        x.clear();
                        self.copy(*of, i, n, &mut x)?;
                        row.clear();
                        lanes::softmax(&x, &mut y, &mut less, &mut row);
                        out.extend_from_slice(&row[from.max(i) - i..to.min(i + n) - i]);
                    }
                }
            }
            Op::Reduce { x: of, base, offs, mean } => {
                let n = offs.len();
                if n == 0 || !offs.iter().enumerate().all(|(j, &o)| j == o as usize) {
                    return None;
                }
                out.reserve_exact(own.iter().map(|s| s.1 - s.0).sum());
                for some in own.iter().flat_map(|s| base[s.0..s.1].chunks((PIECE / n).max(16))) {
                    x.clear();
                    some.iter().try_for_each(|&b| self.copy(*of, b as usize, n, &mut x))?;
                    lanes::row_sums(&x, n, &mut out);
                }
                if *mean {
                    let n = T::rounded(n as f64);
                    out.iter_mut().for_each(|y| *y = *y / n);
                }
            }
            // whole rows of the table; who reads which is noted element by element on a split
            Op::Lookup { table, indices, dim, post } if self.split.is_none() && *post > 0 => {
                let count = g.values[*indices].len();
                out.reserve_exact(own.iter().map(|s| s.1 - s.0).sum());
                let rows = own.iter().filter(|s| s.0 < s.1).flat_map(|&(from, to)| (from / post..=(to - 1) / post).map(move |row| (row, from.max(row * post) - row * post, to.min((row + 1) * post) - row * post)));
                for (row, from, to) in rows {
                    let raw = self.pk(*indices, row % count) as i64;
                    let index = if raw < 0 { raw + *dim as i64 } else { raw };
                    // (the general path says what is wrong)
                    if index < 0 || index >= *dim as i64 {
                        return None;
                    }
                    self.copy(*table, (row / count * dim + index as usize) * post + from, to - from, &mut out)?;
                }
            }
            _ => return None,
        }
        Some(out)
    }

    /// Notes on a split who computes the elements of node `k` and what each reads, as [`State::compute`] and
    /// [`State::forward`] do element after element, for the operators of [`State::side_by_side_in`].
    fn note_readings(&mut self, k: usize) {
        let g = self.g;
        let node = &g.nodes[k];
        let elementwise = node.op.is_elementwise();
        let mut row = None;
        for i in 0..g.values[node.out].len() {
            let d = if elementwise {
                let d = self.elementwise_device(k, i);
                self.split.as_mut().expect("a split").owner[node.out][i] = d;
                d
            } else {
                self.split.as_ref().expect("a split").owner[node.out][i]
            };
            let split = self.split.as_mut().expect("a split");
            let mut read = |v: usize, e: usize| {
                let (rv, re) = g.root(v, e);
                split.read(d, rv, re);
            };
            match &node.op {
                Op::Unary { x, .. } => read(*x, i),
                Op::Binary { a, b, ia, ib, .. } => {
                    read(*a, ia.at(i));
                    read(*b, ib.at(i));
                }
                Op::Softmax { x, base, offs } => {
                    let b = base.at(i);
                    if row.replace((b, d)) != Some((b, d)) {
                        offs.iter().for_each(|&o| read(*x, b + o as usize));
                    }
                    read(*x, i);
                }
                Op::Reduce { x, base, offs, .. } => offs.iter().for_each(|&o| read(*x, base[i] as usize + o as usize)),
                _ => unreachable!("an operator of `side_by_side_in`"),
            }
        }
    }

    /// Computes the matrix product of node `k` by rows ([`crate::products`]), with the bits and, on a split, the
    /// readings of [`State::forward`] for every element. `false`: the node is to be computed element by element.
    fn products(&mut self, k: usize) -> bool {
        let g = self.g;
        let node = &g.nodes[k];
        let Op::MatMul { a, b, .. } = &node.op else { return false };
        if self.by_element || [*a, *b, node.out].iter().any(|&v| g.values[v].int) {
            return false;
        }
        // the first device that reads a parameter keeps its gradient: the readings below give the same first one as those
        // of element after element, unless both sides hold the same parameter
        if self.train && self.split.is_some() && self.roots(*a).iter().any(|r| self.roots(*b).contains(r)) {
            return false;
        }
        let Some(mut out) = (match self.f {
            Format::F32 => self.products_in::<f32>(k).map(|x| Held::Narrow(Cow::Owned(x))),
            Format::F64 => self.products_in::<f64>(k).map(|x| Held::Wide(Cow::Owned(x))),
        }) else {
            return false;
        };
        let Op::MatMul { c, alpha, beta, .. } = &node.op else { return false };
        let f = self.f;
        self.read_products(k);
        if *alpha != 1.0 || c.is_some() {
            for i in 0..out.len() {
                let mut acc = out.get(i);
                if *alpha != 1.0 {
                    acc = f.m(acc, *alpha);
                }
                if let Some((c, ci)) = c {
                    let d = self.split.as_ref().map_or(0, |s| s.owner[node.out][i]);
                    let cv = self.rd(d, *c, ci[i % ci.len()] as usize);
                    acc = f.a(acc, if *beta == 1.0 { cv } else { f.m(*beta, cv) });
                }
                out.set(i, acc);
            }
        }
        self.val[node.out] = out;
        true
    }

    /// On a split: notes what every device reads for its elements of matrix product `k`.
    fn read_products(&mut self, k: usize) {
        let g = self.g;
        let node = &g.nodes[k];
        let Op::MatMul { a, b, rows, inner, cols, ba, bb, .. } = &node.op else { return };
        if self.split.is_none() {
            return;
        }
        // every device reads the rows of `a` and the columns of `b` its elements are computed from, once
        // (one bit per line and device that has read it: a weight is the right side of every batch, and reading a line
        // again changes nothing)
        let words = self.split.as_ref().map_or(0, |s| s.nd.div_ceil(64));
        let bits = |batches: &[u32], lines: usize| vec![0u64; batches.iter().max().map_or(0, |&m| m as usize + 1) * lines * words];
        let mut seen = [bits(ba, *rows), bits(bb, *cols)];
        let mut readers: Vec<u32> = Vec::new();
        for t in 0..ba.len() {
            let owner = |s: &Self, r: usize, col: usize| s.split.as_ref().map_or(FREE, |x| x.owner[node.out][(t * rows + r) * cols + col]);
            for (lines, across, by_row) in [(*rows, *cols, true), (*cols, *rows, false)] {
                // (of a stored matrix a device reads whole columns: noted as such, and not number by number)
                // (where a parameter's first reader counts, number by number)
                if let (true, false, Some(root)) = (self.only_reads && self.split.as_ref().is_some_and(|s| s.home.iter().all(Vec::is_empty)), by_row, g.whole_stored(*b).filter(|_| g.values[*b].len() == inner * cols)) {
                    self.read_columns(k, t, root);
                    continue;
                }
                let (seen, matrix) = if by_row { (&mut seen[0], ba[t]) } else { (&mut seen[1], bb[t]) };
                for l in 0..lines {
                    let seen = &mut seen[(matrix as usize * lines + l) * words..][..words];
                    readers.clear();
                    for m in 0..across {
                        let d = if by_row { owner(self, l, m) } else { owner(self, m, l) };
                        if d != FREE && seen[d as usize / 64] & 1 << (d % 64) == 0 {
                            seen[d as usize / 64] |= 1 << (d % 64);
                            readers.push(d);
                        }
                    }
                    for q in 0..if readers.is_empty() { 0 } else { *inner } {
                        let (rv, re) = if by_row { g.root(*a, (ba[t] as usize * rows + l) * inner + q) } else { g.root(*b, (bb[t] as usize * inner + q) * cols + l) };
                        for &d in &readers {
                            self.split.as_mut().expect("a split").read(d, rv, re);
                        }
                    }
                }
            }
        }
    }

    /// Adds the elements `first`, `first + apart`, ... of value `v`, `count` of them, to `into`.
    fn column<T: Real>(&self, v: usize, first: usize, apart: usize, count: usize, into: &mut Vec<T>) -> Option<()> {
        if count > 1 && self.outside.is_none() && !self.only_reads {
            if let Kind::View(crate::opgraph::Elements::Even(root, at)) = &self.g.values[v].kind {
                // (the columns of a transposed matrix are the rows of the matrix)
                if let Some((a, 1)) = at.column(first, apart, count) {
                    return self.copy(*root, a, count, into);
                }
            }
        }
        (0..count).try_for_each(|q| {
            into.push(T::of(self.pk(v, first + q * apart))?);
            Some(())
        })
    }

    /// The elements `first..first + count` of value `v` where they are, if they are in memory one after another and in the
    /// format `T`.
    fn in_place<T: Real>(&self, v: usize, first: usize, count: usize) -> Option<&[T]> {
        if count == 0 || self.outside.is_some() || self.only_reads {
            return None;
        }
        let (rv, re, step, n) = self.g.root_stretch(v, None, first);
        if step != 1 || n < count || matches!(self.stored.get(rv), Some(Some(_))) {
            return None;
        }
        match &self.val[rv] {
            Held::Narrow(x) => T::same32(&x[re..re + count]),
            Held::Wide(x) => T::same64(&x[re..re + count]),
            Held::Columns { .. } => None,
        }
    }

    /// The columns `some` of a matrix of `lines` x `cols` elements from element `first` of value `v` on, where they are:
    /// if `v` holds these columns and no others.
    fn columns_in_place<T: Real>(&self, v: usize, first: usize, lines: usize, cols: usize, some: (usize, usize)) -> Option<&[T]> {
        if lines == 0 || self.outside.is_some() || self.only_reads {
            return None;
        }
        let (rv, re, step, n) = self.g.root_stretch(v, None, first);
        let Held::Columns { numbers, period, first: from, width } = &self.val[rv] else { return None };
        if step != 1 || n < lines * cols || *period != cols || re % cols != 0 || (*from, from + width) != some {
            return None;
        }
        let at = re / cols * width..(re / cols + lines) * width;
        match &**numbers {
            Held::Narrow(x) => T::same32(x.get(at)?),
            Held::Wide(x) => T::same64(x.get(at)?),
            _ => None,
        }
    }

    /// [`State::in_place`], or else a copy in `room`.
    fn numbers<'a, T: Real>(&'a self, v: usize, first: usize, count: usize, room: &'a mut Vec<T>) -> Option<&'a [T]> {
        if let Some(x) = self.in_place(v, first, count) {
            return Some(x);
        }
        room.clear();
        self.copy(v, first, count, room)?;
        Some(room)
    }

    /// The sums of [`State::products`], before `alpha` and `c`; `None` if a number is not one of the format `T`.
    /// Whether the matrix of `inner` x `cols` elements from element `first` of value `v` on lies column after column.
    fn lies_turned(&self, v: usize, first: usize, inner: usize, cols: usize) -> bool {
        let at = |q: usize, c: usize| self.g.root(v, first + q * cols + c).1;
        inner > 1 && cols > 1 && at(0, 0).abs_diff(at(1, 0)) < at(0, 0).abs_diff(at(0, 1))
    }

    /// `some` columns of a matrix of `inner` x `cols` elements that lies column after column, as `inner` lines of `some`
    /// numbers in `piece`; `first` is the first element of the first of them.
    fn turned_piece<T: Real>(&self, v: usize, first: usize, (inner, cols): (usize, usize), some: usize, piece: &mut Vec<T>) -> Option<()> {
        piece.clear();
        piece.resize(inner * some, T::default());
        // blocks of 16 columns are turned at a time: a column's numbers are next to each other
        let mut line: Vec<T> = Vec::new();
        for l1 in (0..some).step_by(16) {
            let now = 16.min(some - l1);
            line.clear();
            for l in l1..l1 + now {
                self.column(v, first + l, cols, inner, &mut line)?;
            }
            for q in 0..inner {
                for (l, x) in piece[q * some + l1..q * some + l1 + now].iter_mut().enumerate() {
                    *x = line[l * inner + q];
                }
            }
        }
        Some(())
    }

    fn products_in<T: Real>(&self, k: usize) -> Option<Vec<T>> {
        let g = self.g;
        let Op::MatMul { a, b, rows, inner, cols, ba, bb, .. } = &g.nodes[k].op else { return None };
        let (rows, inner, cols) = (*rows, *inner, *cols);
        let mut out = Vec::with_capacity(ba.len() * rows * cols);
        // `b` is taken in pieces along the direction its numbers lie in, so that a stored matrix is read once, in
        // the order of the file: columns of a transposed one, else rows
        let turned = !ba.is_empty() && self.lies_turned(*b, bb.first().map_or(0, |&m| m as usize) * inner * cols, inner, cols);
        let most = (self.piece / core::mem::size_of::<T>()).max(1);
        let (across, along) = if turned { (inner, cols) } else { (cols, inner) };
        let step = (most / across.max(1)).clamp(1, along.max(1));
        // the piece of `b` that was read last: batch and first line
        let (mut have, mut piece): (Option<(u32, usize)>, Vec<T>) = (None, Vec::new());
        let mut left_room: Vec<T> = Vec::new();
        for (&ma, &mb) in ba.iter().zip(bb) {
            let left = self.numbers(*a, ma as usize * rows * inner, rows * inner, &mut left_room)?;
            let mut sum = vec![T::default(); rows * cols];
            let first_b = mb as usize * inner * cols;
            if let Some(right) = self.in_place(*b, first_b, inner * cols) {
                add_products(left, inner, 0, right, cols, &mut sum, cols, 0);
                out.extend(sum);
                continue;
            }
            for l0 in (0..along).step_by(step) {
                let lines = step.min(along - l0);
                let width = if turned { lines } else { cols };
                if have != Some((mb, l0)) {
                    if turned {
                        self.turned_piece(*b, first_b + l0, (inner, cols), lines, &mut piece)?;
                    } else {
                        piece.clear();
                        self.copy(*b, first_b + l0 * cols, lines * cols, &mut piece)?;
                    }
                    have = Some((mb, l0));
                }
                let (first, first_col) = if turned { (0, l0) } else { (l0, 0) };
                add_products(left, inner, first, &piece, width, &mut sum, cols, first_col);
            }
            out.extend(sum);
        }
        Some(out)
    }

    fn roots(&self, v: usize) -> Vec<usize> {
        match &self.g.values[v].kind {
            Kind::View(map) => {
                let mut out: Vec<usize> = Vec::new();
                map.roots().for_each(|r| {
                    if !out.contains(&r) {
                        out.push(r);
                    }
                });
                out
            }
            _ => vec![v],
        }
    }

    /// Whether every element of `v` is an element of its own (no element shows twice, as in a stretched tensor).
    fn each_once(&self, v: usize) -> bool {
        let value = &self.g.values[v];
        let Kind::View(map) = &value.kind else { return true };
        let mut seen: std::collections::BTreeMap<usize, Vec<u64>> = std::collections::BTreeMap::new();
        for r in self.roots(v) {
            seen.insert(r, vec![0; self.g.values[r].len().div_ceil(64)]);
        }
        (0..value.len()).all(|e| {
            let (r, re) = map.get(e);
            let word = &mut seen.get_mut(&r).expect("a root")[re / 64];
            std::mem::replace(word, *word | 1 << (re % 64)) >> (re % 64) & 1 == 0
        })
    }

    /// Whether no element shows twice in one line of `line` elements of `v`; in different lines it may.
    fn once_in_lines(&self, v: usize, line: usize) -> bool {
        let len = self.g.values[v].len();
        let mut of_line: Vec<(usize, usize, usize)> = Vec::new();
        (0..len).step_by(line.max(1)).all(|first| {
            let end = (first + line).min(len);
            of_line.clear();
            let mut at = first;
            while at < end {
                let (r, e, step, n) = self.g.root_stretch(v, None, at);
                let n = if step == 1 { n.min(end - at) } else { 1 };
                of_line.push((r, e, e + n));
                at += n;
            }
            of_line.sort_unstable();
            of_line.windows(2).all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1)
        })
    }

    /// The bytes of the terms that `count[d]` elements of every device `d` give to element `e` of value `v`, one term each.
    fn count_terms(&mut self, count: &[u64], v: usize, e: usize) {
        let (rv, re) = self.g.root(v, e);
        if self.grad[rv].len() == 0 {
            return;
        }
        if self.given.is_some() {
            for (d, _) in count.iter().enumerate().filter(|x| *x.1 > 0) {
                if self.elsewhere(d as u32, rv, re) {
                    self.note_given(d as u32, rv, re);
                }
            }
            return;
        }
        let Some(s) = &mut self.split else { return };
        let to = s.takes_terms(rv, re);
        if to != FREE {
            for (d, &n) in count.iter().enumerate().filter(|&(d, &n)| n > 0 && d != to as usize) {
                s.backward[d * s.nd + to as usize] += n * s.bytes[rv];
            }
        }
    }

    /// The gradient of element `e` of `v` so far, where `giver` ([`State::givers`]) adds its terms to it; zero if it takes
    /// none.
    fn error_at(&self, giver: Option<u32>, v: usize, e: usize) -> f64 {
        let (rv, re) = self.g.root(v, e);
        if self.grad[rv].len() == 0 {
            return 0.0;
        }
        match giver.filter(|&d| self.elsewhere(d, rv, re)) {
            Some(d) => self.given.as_ref().and_then(|given| given[rv].get(&d)).map_or(0.0, |own| own.get(re)),
            None => self.grad[rv].get(re),
        }
    }

    /// The gradient of element `e` of `v` becomes `x` where `giver` adds its terms, if it takes one.
    fn set_error(&mut self, giver: Option<u32>, v: usize, e: usize, x: f64) {
        let (rv, re) = self.g.root(v, e);
        if self.grad[rv].len() == 0 {
            return;
        }
        match giver.filter(|&d| self.elsewhere(d, rv, re)) {
            // (no terms, no sum: the element was noted before if there are any)
            Some(d) => {
                if let Some(own) = self.given_sum(d, rv) {
                    own.set(re, x);
                }
            }
            None => self.grad[rv].set(re, x),
        }
    }

    /// How many of the `of` elements of node result `out` from `first` on, `step` apart, each device has.
    fn counted(&self, out: usize, first: usize, step: usize, of: usize) -> Vec<u64> {
        let Some(s) = &self.split else { return Vec::new() };
        let mut count = vec![0; s.nd];
        for m in 0..of {
            let d = s.owner[out][first + m * step];
            if d != FREE {
                count[d as usize] += 1;
            }
        }
        count
    }

    /// The backward computation of matrix product `k` by blocks, with the bits and the messages of
    /// [`State::backward`] for one element after another: every sum has the same terms in the same order. `false`: the
    /// node is to be computed element by element.
    fn products_back(&mut self, k: usize) -> bool {
        match self.f {
            Format::F32 => self.products_back_in::<f32>(k),
            Format::F64 => self.products_back_in::<f64>(k),
        }
    }

    fn products_back_in<T: Real>(&mut self, k: usize) -> bool {
        let g = self.g;
        let out = g.nodes[k].out;
        let Op::MatMul { a, b, rows, inner, cols, ba, bb, c, alpha, beta } = &g.nodes[k].op else { return false };
        let (a, b, rows, inner, cols) = (*a, *b, *rows, *inner, *cols);
        // each sum is one side's or the other's
        let (ra, rb) = (self.roots(a), self.roots(b));
        let rc = c.as_ref().map_or(Vec::new(), |c| self.roots(c.0));
        if [a, b].iter().any(|&v| g.values[v].int) || ra.iter().any(|r| rb.contains(r)) || rc.iter().any(|r| ra.contains(r) || rb.contains(r)) || !self.each_once(b) {
            return false;
        }
        // a row of `a` may stand there several times (a node read by several edges): then row after row takes its terms
        let apart = self.each_once(a);
        if !apart && !self.once_in_lines(a, inner) {
            return false;
        }
        let takes = |st: &Self, roots: &[usize]| roots.iter().any(|&r| st.grad[r].len() > 0);
        let (to_a, to_b) = (takes(self, &ra), takes(self, &rb));
        // terms of other devices count as zeros below
        if self.given.is_some() && !(self.all_finite(a) && self.all_finite(b)) {
            return false;
        }
        let f = self.f;
        // batches one after the other that multiply matrices of `a` one after the other by one matrix of `b` are one product
        // with the rows of all: the sums of `b` have the same terms in the same order, and are read and written once (as
        // many rows at a time as fit in a piece)
        let most = (PIECE_BYTES / core::mem::size_of::<T>() / (rows * inner.max(cols)).max(1)).max(1);
        let (one, mut next) = (rows, 0);
        while next < ba.len() {
            let t = next;
            next += (t..ba.len()).take(most).take_while(|&u| bb[u] == bb[t] && ba[u] as usize == ba[t] as usize + (u - t)).count();
            let (a0, b0, i0) = (ba[t] as usize * one * inner, bb[t] as usize * inner * cols, t * one * cols);
            let rows = one * (next - t);
            let error = |st: &Self, i: usize| {
                let gi = st.grad[out].get(i0 + i);
                T::of(if *alpha != 1.0 { f.m(gi, *alpha) } else { gi }).expect("a number of the format")
            };
            if self.split.is_some() {
                for r in 0..rows {
                    let count = self.counted(out, i0 + r * cols, 1, cols);
                    (0..inner).for_each(|q| self.count_terms(&count, a, a0 + r * inner + q));
                }
                for col in 0..cols {
                    let count = self.counted(out, i0 + col, cols, rows);
                    (0..inner).for_each(|q| self.count_terms(&count, b, b0 + q * cols + col));
                }
            }
            for giver in self.givers(out, i0..i0 + rows * cols) {
                // the rows and columns with a result of the device; another device's among them counts as an error of zero
                let gives = |st: &Self, i: usize| st.gives(giver, out, i0 + i);
                let of_rows: Vec<usize> = (0..rows).filter(|r| giver.is_none() || (0..cols).any(|c| gives(self, r * cols + c))).collect();
                let of_cols: Vec<usize> = (0..cols).filter(|c| giver.is_none() || of_rows.iter().any(|r| gives(self, r * cols + c))).collect();
                let (nr, nc) = (of_rows.len(), of_cols.len());
                let errors: Vec<T> = of_rows.iter().flat_map(|r| of_cols.iter().map(move |c| r * cols + c)).map(|i| if gives(self, i) { error(self, i) } else { T::default() }).collect();
                // the numbers of both sides before either's sums change
                if to_b {
                    // row q, column c of `b` sums over the rows r: error[r, c] * a[r, q]
                    let at = |e: usize| b0 + e / nc * cols + of_cols[e % nc];
                    let left: Vec<T> = (0..inner * nr).map(|e| T::of(self.pk(a, a0 + of_rows[e % nr] * inner + e / nr)).expect("a number of the format")).collect();
                    let mut sums: Vec<T> = (0..inner * nc).map(|e| T::of(self.error_at(giver, b, at(e))).expect("a number of the format")).collect();
                    add_products(&left, nr, 0, &errors, nc, &mut sums, nc, 0);
                    sums.into_iter().enumerate().for_each(|(e, x)| self.set_error(giver, b, at(e), x.into()));
                }
                if to_a {
                    // row r, column q of `a` sums over the columns c: b[q, c] * error[r, c]
                    // (rows that share no element at once)
                    let right: Vec<T> = (0..nc * inner).map(|e| T::of(self.pk(b, b0 + e % inner * cols + of_cols[e / inner])).expect("a number of the format")).collect();
                    let step = if apart { nr } else { 1 }.max(1);
                    let mut sums: Vec<T> = Vec::new();
                    for (of_rows, errors) in of_rows.chunks(step).zip(errors.chunks(step * nc.max(1))) {
                        let at = |e: usize| a0 + of_rows[e / inner] * inner + e % inner;
                        sums.clear();
                        sums.extend((0..of_rows.len() * inner).map(|e| T::of(self.error_at(giver, a, at(e))).expect("a number of the format")));
                        add_products(errors, nc, 0, &right, inner, &mut sums, inner, 0);
                        sums.iter().enumerate().for_each(|(e, &x)| self.set_error(giver, a, at(e), x.into()));
                    }
                }
            }
        }
        if let Some((c, ci)) = c {
            for i in 0..g.values[out].len() {
                let gi = self.grad[out].get(i);
                let d = self.split.as_ref().map_or(0, |s| s.owner[out][i]);
                self.put(d, *c, ci[i % ci.len()] as usize, if *beta == 1.0 { gi } else { f.m(*beta, gi) });
            }
        }
        true
    }

    /// What convolution `k` needs to be computed by blocks; `None` if it is to be computed element by element.
    fn patches(&self, k: usize) -> Option<Patches> {
        let g = self.g;
        let Op::Conv { x, w, b, win, .. } = &g.nodes[k].op else { return None };
        if self.by_element || self.outside.is_some() || g.values[g.nodes[k].out].int {
            return None;
        }
        // each sum is one operand's, and of one element of it
        let (rx, rw) = (self.roots(*x), self.roots(*w));
        let rb = b.map_or(Vec::new(), |b| self.roots(b));
        if rx.iter().any(|r| rw.contains(r)) || rb.iter().any(|r| rx.contains(r) || rw.contains(r)) || !self.each_once(*x) || !self.each_once(*w) {
            return None;
        }
        // a position of the kernel over the padding counts as a zero in the products below, which leaves a sum as it is
        // (no sum is -0, since each begins at +0) unless it is multiplied by a number that is not finite
        if !self.all_finite(*w) {
            return None;
        }
        Some(Patches::of(win))
    }

    /// Computes convolution `k` as products of its kernels with patches of the input, with the bits and, on a split, the
    /// readings of [`State::forward`]. `false`: the node is to be computed element by element.
    fn convolution(&mut self, k: usize) -> bool {
        let Some(patches) = self.patches(k) else { return false };
        let done = match self.f {
            Format::F32 => self.convolution_in::<f32>(k, &patches).map(|x| Held::Narrow(Cow::Owned(x))),
            Format::F64 => self.convolution_in::<f64>(k, &patches).map(|x| Held::Wide(Cow::Owned(x))),
        };
        let Some(out) = done else { return false };
        self.val[self.g.nodes[k].out] = out;
        true
    }

    fn convolution_in<T: Real>(&mut self, k: usize, patches: &Patches) -> Option<Vec<T>> {
        let g = self.g;
        let out = g.nodes[k].out;
        let Op::Conv { x, w, b, group, win } = &g.nodes[k].op else { return None };
        let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
        let (m, cg, per_group) = (wd[0], wd[1], wd[0] / group);
        let (osz, isz, ksz) = (win.out_len(), win.in_len(), win.kernel_len());
        let line = cg * ksz;
        let mut result = vec![T::default(); g.values[out].len()];
        let step = (self.piece.min(PIECE_BYTES / 8) / core::mem::size_of::<T>() / line.max(1)).clamp(1, osz.max(1));
        let mut patch: Vec<T> = Vec::new();
        let positions: Vec<usize> = (0..osz).collect();
        for gi in 0..*group {
            let mut kernels: Vec<T> = Vec::with_capacity(per_group * line);
            self.copy(*w, gi * per_group * line, per_group * line, &mut kernels)?;
            for n in 0..xd[0] {
                let mut input: Vec<T> = Vec::with_capacity(cg * isz);
                self.copy(*x, (n * xd[1] + gi * cg) * isz, cg * isz, &mut input)?;
                let first = (n * m + gi * per_group) * osz;
                for s0 in (0..osz).step_by(step) {
                    let width = step.min(osz - s0);
                    // row (channel, kernel position), column (output position)
                    patches.fill(&mut patch, &input, (cg, isz, ksz), &positions[s0..s0 + width], false);
                    add_products(&kernels, line, 0, &patch, width, &mut result[first..first + per_group * osz], osz, s0);
                }
            }
        }
        self.read_convolution(k, patches);
        if let Some(b) = b {
            for (i, y) in result.iter_mut().enumerate() {
                let d = self.split.as_ref().map_or(0, |s| s.owner[out][i]);
                *y = *y + T::of(self.rd(d, *b, i / osz % m))?;
            }
        }
        Some(result)
    }

    /// On a split: notes what every device reads of the input and the kernels for its elements of convolution `k`.
    fn read_convolution(&mut self, k: usize, patches: &Patches) {
        let g = self.g;
        let out = g.nodes[k].out;
        let Op::Conv { x, w, group, win, .. } = &g.nodes[k].op else { return };
        let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
        let (m, cg, per_group) = (wd[0], wd[1], wd[0] / group);
        let (osz, isz, ksz) = (win.out_len(), win.in_len(), win.kernel_len());
        if self.split.is_none() {
            return;
        }
        let nd = self.split.as_ref().map_or(0, |s| s.nd);
        let mut by_input = vec![usize::MAX; nd * isz];
        let mut by_kernel = vec![usize::MAX; nd * ksz];
        for (row, of_row) in patches.rows(xd[0] * m) {
            let (n, o) = (row / m, row % m);
            let (gi, set) = (o / per_group, n * group + o / per_group);
            for (sp, taps) in of_row {
                let d = self.split.as_ref().map_or(FREE, |s| s.owner[out][row * osz + sp]);
                if d == FREE {
                    continue;
                }
                for &(kp, at) in taps {
                    let (kp, at) = (kp as usize, at as usize);
                    if std::mem::replace(&mut by_kernel[d as usize * ksz + kp], row) != row {
                        for c in 0..cg {
                            let (rv, re) = g.root(*w, (o * cg + c) * ksz + kp);
                            self.split.as_mut().expect("a split").read(d, rv, re);
                        }
                    }
                    if std::mem::replace(&mut by_input[d as usize * isz + at], set) != set {
                        for c in 0..cg {
                            let (rv, re) = g.root(*x, (n * xd[1] + gi * cg + c) * isz + at);
                            self.split.as_mut().expect("a split").read(d, rv, re);
                        }
                    }
                }
            }
        }
    }

    /// The backward computation of convolution `k` by blocks, as [`State::products_back`] for products.
    fn convolution_back(&mut self, k: usize) -> bool {
        let out = self.g.nodes[k].out;
        // (a term of an error that is not finite: see [`State::patches`])
        if !matches!(self.g.nodes[k].op, Op::Conv { .. }) || !(0..self.grad[out].len()).all(|e| self.grad[out].get(e).is_finite()) {
            return false;
        }
        let Some(patches) = self.patches(k) else { return false };
        let Op::Conv { x, .. } = &self.g.nodes[k].op else { return false };
        if self.given.is_some() && !self.all_finite(*x) {
            return false;
        }
        match self.f {
            Format::F32 => self.convolution_back_in::<f32>(k, &patches),
            Format::F64 => self.convolution_back_in::<f64>(k, &patches),
        }
        true
    }

    fn convolution_back_in<T: Real>(&mut self, k: usize, patches: &Patches) {
        let g = self.g;
        let out = g.nodes[k].out;
        let Op::Conv { x, w, b, group, win } = &g.nodes[k].op else { return };
        let (wd, xd) = (&g.values[*w].dims, &g.values[*x].dims);
        let (m, cg, per_group) = (wd[0], wd[1], wd[0] / group);
        let (osz, isz, ksz) = (win.out_len(), win.in_len(), win.kernel_len());
        let line = cg * ksz;
        let of = |x: f64| T::of(x).expect("a number of the format");
        let takes = |st: &Self, v: usize| st.roots(v).iter().any(|&r| st.grad[r].len() > 0);
        let (to_w, to_x) = (takes(self, *w), takes(self, *x));
        if self.split.is_none() {
            if let Some(b) = b {
                (0..g.values[out].len()).for_each(|i| self.put(0, *b, i / osz % m, self.grad[out].get(i)));
            }
        }
        if let Some(nd) = self.split.as_ref().map(|s| s.nd) {
            // the terms every device gives: to a kernel's number per output channel, to an input's number per group
            let mut to_kernel = vec![0u64; nd * ksz];
            let mut to_input = vec![0u64; nd * isz];
            for (row, of_row) in patches.rows(xd[0] * m) {
                let (n, o) = (row / m, row % m);
                let gi = o / per_group;
                for (sp, taps) in of_row {
                    let i = row * osz + sp;
                    let d = self.split.as_ref().map_or(FREE, |s| s.owner[out][i]);
                    if let Some(b) = b {
                        self.put(d, *b, o, self.grad[out].get(i));
                    }
                    if d == FREE {
                        continue;
                    }
                    for &(kp, at) in taps {
                        to_kernel[kp as usize * nd + d as usize] += 1;
                        to_input[at as usize * nd + d as usize] += 1;
                    }
                }
                for (kp, count) in to_kernel.chunks_exact(nd).enumerate() {
                    (0..cg).for_each(|c| self.count_terms(count, *w, (o * cg + c) * ksz + kp));
                }
                to_kernel.fill(0);
                if (o + 1) % per_group == 0 {
                    for (at, count) in to_input.chunks_exact(nd).enumerate() {
                        (0..cg).for_each(|c| self.count_terms(count, *x, (n * xd[1] + gi * cg + c) * isz + at));
                    }
                    to_input.fill(0);
                }
            }
        }
        let step = (PIECE_BYTES / 8 / core::mem::size_of::<T>() / line.max(1)).clamp(1, osz.max(1));
        let mut patch: Vec<T> = Vec::new();
        let positions: Vec<usize> = (0..osz).collect();
        for n in 0..xd[0] {
            for gi in 0..*group {
                let (w0, x0, first) = (gi * per_group * line, (n * xd[1] + gi * cg) * isz, (n * m + gi * per_group) * osz);
                for giver in self.givers(out, first..first + per_group * osz) {
                    // the output channels with a result of the device, and from which to which position there is one; another
                    // device's among them counts as an error of zero
                    let gives = |st: &Self, o: usize, sp: usize| st.gives(giver, out, first + o * osz + sp);
                    let of_rows: Vec<usize> = (0..per_group).filter(|&o| giver.is_none() || (0..osz).any(|sp| gives(self, o, sp))).collect();
                    let used = |sp: &usize| giver.is_none() || of_rows.iter().any(|&o| gives(self, o, *sp));
                    let (s_first, s_end) = ((0..osz).find(used).unwrap_or(0), (0..osz).rev().find(used).map_or(0, |sp| sp + 1));
                    let errors: Vec<T> = of_rows.iter().flat_map(|&o| (0..osz).map(move |sp| (o, sp))).map(|(o, sp)| if gives(self, o, sp) { of(self.grad[out].get(first + o * osz + sp)) } else { T::default() }).collect();
                    if to_w {
                        // a kernel's number sums over the output positions: error * input
                        let at = |e: usize| w0 + of_rows[e / line] * line + e % line;
                        let input: Vec<T> = (0..cg * isz).map(|e| of(self.pk(*x, x0 + e))).collect();
                        let mut sums: Vec<T> = (0..of_rows.len() * line).map(|e| of(self.error_at(giver, *w, at(e)))).collect();
                        for s0 in (s_first..s_end).step_by(step) {
                            patches.fill(&mut patch, &input, (cg, isz, ksz), &positions[s0..s_end.min(s0 + step)], true);
                            add_products(&errors, osz, s0, &patch, line, &mut sums, line, 0);
                        }
                        sums.into_iter().enumerate().for_each(|(e, v)| self.set_error(giver, *w, at(e), v.into()));
                    }
                    if to_x {
                        // an input's number sums over the output channels, then over the output positions: kernel * error; all
                        // input channels at one position at the same time
                        let kernels: Vec<T> = (0..of_rows.len() * line).map(|e| (of_rows[e / line], e % line)).map(|(o, e)| of(self.pk(*w, w0 + (o * cg + e % cg) * ksz + e / cg))).collect();
                        let mut sums: Vec<T> = (0..cg * isz).map(|e| of(self.error_at(giver, *x, x0 + e % cg * isz + e / cg))).collect();
                        for ((kernel, errors), &o) in kernels.chunks_exact(line.max(1)).zip(errors.chunks_exact(osz.max(1))).zip(&of_rows) {
                            for (_, (taps, &error)) in patches.taps.iter().zip(errors).enumerate().filter(|x| gives(self, o, x.0)) {
                                for &(kp, at) in taps {
                                    let (kp, at) = (kp as usize * cg, at as usize * cg);
                                    for (s, &w) in sums[at..at + cg].iter_mut().zip(&kernel[kp..kp + cg]) {
                                        *s = *s + w * error;
                                    }
                                }
                            }
                        }
                        sums.into_iter().enumerate().for_each(|(e, v)| self.set_error(giver, *x, x0 + e % cg * isz + e / cg, v.into()));
                    }
                }
            }
        }
    }

    /// The backward computation of `Softmax` node `k` row by row, as [`State::products_back`] for products.
    fn softmax_back(&mut self, k: usize) -> bool {
        match self.f {
            Format::F32 => self.softmax_back_in::<f32>(k),
            Format::F64 => self.softmax_back_in::<f64>(k),
        }
    }

    fn softmax_back_in<T: Real + std::ops::Sub<Output = T>>(&mut self, k: usize) -> bool {
        let g = self.g;
        let out = g.nodes[k].out;
        let Op::Softmax { x, base, offs } = &g.nodes[k].op else { return false };
        if !self.each_once(*x) || offs.is_empty() {
            return false;
        }
        let of = |x: f64| T::of(x).expect("a number of the format");
        let one = of(1.0);
        // a row begins at the element that is its own first one
        for first in (0..g.values[out].len()).filter(|&i| base.at(i) + offs[0] as usize == i) {
            let row: Vec<usize> = offs.iter().map(|&o| base.at(first) + o as usize).collect();
            if let Some(s) = &self.split {
                let mut count = vec![0; s.nd];
                row.iter().map(|&i| s.owner[out][i]).filter(|&d| d != FREE).for_each(|d| count[d as usize] += 1);
                row.iter().for_each(|&j| self.count_terms(&count, *x, j));
            }
            let y: Vec<T> = row.iter().map(|&j| of(self.val[out].get(j))).collect();
            for giver in self.givers(out, row.iter().copied()) {
                let mut sums: Vec<T> = row.iter().map(|&j| of(self.error_at(giver, *x, j))).collect();
                for (i, &at) in row.iter().enumerate().filter(|x| self.gives(giver, out, *x.1)) {
                    let (gi, yi) = (of(self.grad[out].get(at)), y[i]);
                    // the slope of result i by input j is y[i] * ((i == j) - y[j])
                    let zero = T::default();
                    for (s, &yj) in sums[..i].iter_mut().zip(&y[..i]) {
                        *s = *s + gi * (yi * (zero - yj));
                    }
                    sums[i] = sums[i] + gi * (yi * (one - yi));
                    for (s, &yj) in sums[i + 1..].iter_mut().zip(&y[i + 1..]) {
                        *s = *s + gi * (yi * (zero - yj));
                    }
                }
                row.iter().zip(sums).for_each(|(&j, s)| self.set_error(giver, *x, j, s.into()));
            }
        }
        true
    }

    /// Runs fallback block `block` once, from the values `inputs`, and stores all of its outputs.
    fn run_block(&mut self, block: usize, inputs: &[usize]) -> SplitResult<()> {
        let g = self.g;
        if self.ran.get(block).copied().unwrap_or(false) {
            return Ok(());
        }
        let description = &g.fallback[block];
        let given: Vec<Tensor> = inputs.iter().map(|&v| self.tensor_of(v)).collect();
        let results = match self.runner {
            Some(r) => r.run(description, &given)?,
            None => crate::fallback::NoRunner.run(description, &given)?,
        };
        if results.len() != description.outputs.len() {
            return Err(bad("fallback", format!("the runner gave {} values for a block of {} outputs", results.len(), description.outputs.len())));
        }
        for node in &g.nodes {
            let Op::Fallback { block: b, output, .. } = &node.op else { continue };
            if *b != block {
                continue;
            }
            let (t, value) = (&results[*output], &g.values[node.out]);
            if t.dims != value.dims || (t.dtype == Dtype::I64) != value.int {
                return Err(bad("fallback", format!("output {} of a block has shape {:?} ({:?}) and the model declares {:?}", value.name, t.dims, t.dtype, value.dims)));
            }
            self.val[node.out] = Held::of(self.f, value, &t.data);
        }
        if self.ran.len() <= block {
            self.ran.resize(block + 1, false);
        }
        self.ran[block] = true;
        Ok(())
    }

    fn tensor_of(&self, v: usize) -> Tensor {
        let value = &self.g.values[v];
        let dtype = match (value.int, self.f) {
            (true, _) => Dtype::I64,
            (false, Format::F32) => Dtype::F32,
            (false, Format::F64) => Dtype::F64,
        };
        Tensor { name: value.name.clone(), dtype, dims: value.dims.clone(), data: (0..value.len()).map(|e| self.pk(v, e)).collect() }
    }

    fn outputs(&self) -> Vec<Tensor> {
        let g = self.g;
        let dtype = |int: bool| match (int, self.f) {
            (true, _) => Dtype::I64,
            (false, Format::F32) => Dtype::F32,
            (false, Format::F64) => Dtype::F64,
        };
        g.outputs
            .iter()
            .map(|&v| {
                let value = &g.values[v];
                let data = (0..value.len()).map(|e| self.pk(v, e)).collect();
                Tensor { name: value.name.clone(), dtype: dtype(value.int), dims: value.dims.clone(), data }
            })
            .collect()
    }
}

/// Per node: the given and computed values that no later node reads and that are not outputs of the model.
fn last_readers(g: &OpGraph) -> Vec<Vec<usize>> {
    let mut last: Vec<Option<usize>> = vec![None; g.values.len()];
    let roots = |v: usize, f: &mut dyn FnMut(usize)| match &g.values[v].kind {
        Kind::View(map) => map.roots().for_each(f),
        _ => f(v),
    };
    for (k, node) in g.nodes.iter().enumerate() {
        last[node.out] = Some(k);
        for v in node.op.operands() {
            roots(v, &mut |r| last[r] = Some(k));
        }
    }
    for &v in &g.outputs {
        roots(v, &mut |r| last[r] = None);
    }
    let mut out = vec![Vec::new(); g.nodes.len()];
    for (v, k) in last.into_iter().enumerate() {
        if let (Some(k), Kind::Node(_) | Kind::Input) = (k, &g.values[v].kind) {
            out[k].push(v);
        }
    }
    out
}

/// What a run starts from. `step`: a training step, in that many segments ([`crate::optrain::schedule`]).
fn prepare<'g>(g: &'g OpGraph, inputs: &[Tensor], device_of_point: Option<Devices<'g>>, step: Option<usize>, on_disk: bool) -> SplitResult<State<'g>> {
    if inputs.len() != g.inputs.len() {
        return Err(bad("inputs", format!("the model has {} inputs and {} were given", g.inputs.len(), inputs.len())));
    }
    let f = g.format;
    let train = step.is_some();
    let mut val: Vec<Held<'g>> = Vec::with_capacity(g.values.len());
    let mut stored: Vec<Option<RefCell<Reader<'g>>>> = Vec::with_capacity(g.values.len());
    for value in &g.values {
        // (a training step has every number in memory, unless it is to keep them on disk)
        stored.push(match &value.kind {
            Kind::Const { data, .. } if data.stored_type().is_some() && (!train || on_disk) => Some(RefCell::new(data.reader(KEPT_BYTES))),
            _ => None,
        });
        val.push(match &value.kind {
            Kind::Const { .. } if stored.last().is_some_and(Option::is_some) => Held::NONE,
            // (a model's 32-bit numbers read from its file are not held twice as large to be trained)
            // (without a copy where they are 32-bit numbers in memory)
            Kind::Const { data, .. } if (train || matches!(data, Numbers::Narrow(_))) && Held::narrow(f, value) => Held::Narrow(data.narrow()?),
            Kind::Const { data, .. } => Held::Wide(data.slice()?),
            // a computed value takes memory from its node to its last reader
            Kind::Node(_) | Kind::Input | Kind::View(_) => Held::NONE,
        });
    }
    for (&v, t) in g.inputs.iter().zip(inputs) {
        let value = &g.values[v];
        if t.dims != value.dims || (t.dtype == Dtype::I64) != value.int {
            return Err(bad(&format!("input {}", value.name), format!("a tensor of shape {:?} ({:?}) where shape {:?} of {} is needed", t.dims, t.dtype, value.dims, if value.int { "whole numbers" } else { "floating point" })));
        }
        if value.int && t.data.iter().any(|x| x.abs() >= 9007199254740992.0) {
            return Err(bad(&format!("input {}", value.name), "a whole number beyond 53 bits, up to which every whole number is held exactly"));
        }
        val[v] = Held::of(f, value, &t.data);
    }
    let mut grad: Vec<Held<'g>> = vec![Held::NONE; g.values.len()];
    if train && !on_disk {
        for (v, value) in g.values.iter().enumerate() {
            // (those of computed values are there only while they are used: [`State::open_errors`])
            if !value.int && matches!(value.kind, Kind::Const { param: true, .. }) {
                grad[v] = Held::zeros(f, value);
            }
        }
    }
    let split = match device_of_point {
        None => None,
        Some(devices) => {
            let ranges = g.point_ranges();
            let points = ranges.last().map_or(0, |r| r.first + r.len);
            if devices.len() != points {
                return Err(bad("device_of_point", format!("{} entries for a model of {points} points", devices.len())));
            }
            let mut nd = 1;
            devices.each_run(0..points, |d, _| nd = nd.max(d + 1));
            if nd > u32::MAX as usize / 2 {
                return Err(bad("device_of_point", "a device number is too large"));
            }
            let mut points = vec![None; g.values.len()];
            for r in &ranges {
                points[r.value] = Some(r.first);
            }
            let marks = g.values.iter().map(|value| if matches!(value.kind, Kind::Const { .. }) { Marks::new(value.len(), nd) } else { Marks::default() }).collect();
            let home = g.values.iter().map(|value| if train && matches!(value.kind, Kind::Const { param: true, .. }) { vec![Home::None; value.len().div_ceil(MARKED)] } else { Vec::new() }).collect();
            let bytes = g.values.iter().map(|value| if value.int { 8 } else { f.bytes() }).collect();
            let empty = g.values.len();
            let mut split = Split { nd, device_of_point: devices, points, bytes, owner: vec![Vec::new(); empty], held: vec![Vec::new(); empty], packed: vec![Default::default(); empty], marks, home, forward: vec![0; nd * nd], backward: vec![0; nd * nd], kept: vec![0; nd], now: vec![Vec::new(); empty], held_now: vec![0; nd], most: vec![0; nd], errors_now: vec![0; nd], most_errors: vec![0; nd] };
            g.inputs.iter().for_each(|&v| split.open(v, g.values[v].len()));
            Some(split)
        }
    };
    let (mut release, mut tasks) = (Vec::new(), Vec::new());
    if let Some(segments) = step {
        let step = crate::optrain::schedule(g, segments);
        release = vec![Vec::new(); step.tasks.len() + 1];
        for (v, spans) in step.values.iter().enumerate() {
            for (j, at) in spans.iter().enumerate() {
                release[at.1 as usize].push((v, j + 1 < spans.len()));
            }
        }
        tasks = step.tasks;
    }
    // the backward pass goes from the last node to the first
    let mut last_of = Vec::new();
    if on_disk {
        last_of = vec![Vec::new(); g.nodes.len()];
        let mut first_reader: Vec<Option<usize>> = vec![None; g.values.len()];
        for (k, node) in g.nodes.iter().enumerate() {
            for v in node.op.operands() {
                match &g.values[v].kind {
                    Kind::View(map) => map.roots().for_each(|r| {
                        first_reader[r].get_or_insert(k);
                    }),
                    _ => {
                        first_reader[v].get_or_insert(k);
                    }
                }
            }
        }
        for (j, &v) in g.params.iter().enumerate() {
            last_of[first_reader[v].expect("a parameter is read by a node")].push(j);
        }
    }
    Ok(State { g, f, val, stored, grad, given: None, split, near: g.inputs.iter().copied().collect(), train, graded: if train { g.graded() } else { Vec::new() }, last_of, release, tasks, takes: (true, true), by_element: false, only_reads: false, columns: BTreeMap::new(), piece: PIECE_BYTES, unsent: 0.0, outside: None, runner: None, ran: Vec::new(), row: None, err: None, sink: None })
}

/// The output of node `k` of `g`, all of whose operands are stored in the model (used when a model is read).
pub(crate) fn fold(g: &OpGraph, k: usize) -> SplitResult<Vec<f64>> {
    let mut val: Vec<Held<'_>> = vec![Held::NONE; g.values.len()];
    let out = g.nodes[k].out;
    for v in g.nodes[k].op.operands() {
        for e in 0..g.values[v].len() {
            let (rv, _) = g.root(v, e);
            if let Kind::Const { data, .. } = &g.values[rv].kind {
                if val[rv].len() == 0 {
                    val[rv] = Held::Wide(data.slice()?);
                }
            }
        }
    }
    let mut st = State { g, f: g.format, val, stored: Vec::new(), grad: Vec::new(), given: None, split: None, near: BTreeSet::new(), train: false, graded: Vec::new(), last_of: Vec::new(), release: Vec::new(), tasks: Vec::new(), takes: (true, true), by_element: false, only_reads: false, columns: BTreeMap::new(), piece: PIECE_BYTES, unsent: 0.0, outside: None, runner: None, ran: Vec::new(), row: None, err: None, sink: None };
    let data: Vec<f64> = (0..g.values[out].len()).map(|i| st.forward(k, i, 0)).collect();
    match st.err {
        Some(e) => Err(e),
        None if has_whole_arithmetic(g, k) && !data.iter().all(|&y| g.values[out].holds(y)) => Err(too_large(g, k)),
        None => Ok(data),
    }
}

/// Runs the model on one device: one tensor per model output.
pub fn infer(g: &OpGraph, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
    infer_with(g, inputs, &crate::fallback::NoRunner)
}

/// [`infer`] of a model with fallback blocks ([`OpGraph::from_onnx_with_fallback`]): `runner` runs them.
pub fn infer_with(g: &OpGraph, inputs: &[Tensor], runner: &dyn Runner) -> SplitResult<Vec<Tensor>> {
    let mut st = prepare(g, inputs, None, None, false)?;
    st.runner = Some(runner);
    st.run_forward()?;
    Ok(st.outputs())
}

/// What a run says before it compares a split with one device, where both are one computation: [`infer_split`] and the
/// training step go through the model once and count what every device would hold and send (issue #636).
pub const ONE_COMPUTATION: &str = "one computation stood for all parts: what follows holds by construction and was not measured by a divided run\n";

/// The result of [`infer_split`].
#[derive(Clone, Debug, PartialEq)]
pub struct SplitRun {
    pub outputs: Vec<Tensor>,
    /// The number of devices: one more than the largest device number of the assignment.
    pub devices: usize,
    /// `bytes[a * devices + b]`: bytes of values device `a` sent to device `b` (each element once to each other
    /// device that reads it; a number of the model's format takes [`Format::bytes`], an index 8).
    pub bytes: Vec<u64>,
    /// `memory_bytes[d]`: what device `d` keeps: the elements it owns, the elements it received, and the stored
    /// numbers (weights, constants) it reads.
    pub memory_bytes: Vec<u64>,
    /// `most_held_bytes[d]`: the most bytes of given, computed and received values device `d` held at one time. A value is
    /// given back after the last node that reads it. The stored numbers are not in it.
    pub most_held_bytes: Vec<u64>,
}

fn memory(g: &OpGraph, s: &Split<'_>) -> Vec<u64> {
    let mut out = s.kept.clone();
    for v in 0..g.values.len() {
        s.count(v, &mut out);
    }
    out
}

/// Runs the model with its points spread over devices: `device_of_point[p]` is the device of point `p`
/// ([`OpGraph::point_ranges`]). The outputs have the bits of [`infer`] for every assignment, by construction: it is one
/// computation that counts what the devices would hold and send. [`turns::run_apart`] runs them apart.
pub fn infer_split<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor]) -> SplitResult<SplitRun> {
    infer_split_with(g, device_of_point, inputs, &crate::fallback::NoRunner)
}

/// [`infer_split`] of a model with fallback blocks: `runner` runs them. All points of one block must be on one
/// device (a block is not cut); with a block the result equals one device as far as the runner repeats itself,
/// not by construction.
pub fn infer_split_with<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], runner: &dyn Runner) -> SplitResult<SplitRun> {
    let mut st = prepare(g, inputs, Some(device_of_point.into()), None, false)?;
    st.runner = Some(runner);
    if let Some(s) = &st.split {
        let mut device_of_block: Vec<Option<usize>> = vec![None; g.fallback.len()];
        for node in &g.nodes {
            if let Op::Fallback { block, .. } = &node.op {
                let first = s.points[node.out].expect("a block's outputs are points");
                let mut cut = false;
                s.device_of_point.each_run(first..first + g.values[node.out].len(), |d, _| cut |= *device_of_block[*block].get_or_insert(d) != d);
                if cut {
                    return Err(bad("device_of_point", format!("the points of fallback block {block} are on several devices: a block is not cut")));
                }
            }
        }
    }
    st.run_forward()?;
    let outputs = st.outputs();
    let s = st.split.expect("a split");
    let memory_bytes = memory(g, &s);
    Ok(SplitRun { outputs, devices: s.nd, bytes: s.forward, memory_bytes, most_held_bytes: s.most })
}

/// The result of one training step.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The gradient of the loss by every parameter, one tensor per entry of [`OpGraph::params`].
    pub gradients: Vec<Tensor>,
    /// The parameters after `p -= rate * gradient`, in the same order.
    pub updated: Vec<Tensor>,
    /// The loss before the step: the mean of the squared errors.
    pub loss: f64,
}

impl Step {
    /// The model with the updated parameters.
    pub fn apply(&self, g: &OpGraph) -> OpGraph {
        let mut out = g.clone();
        for (&v, t) in g.params.iter().zip(&self.updated) {
            out.values[v].kind = Kind::Const { data: t.data.clone().into(), param: true };
        }
        out
    }

    /// Whether every gradient, every updated parameter and the loss have the same bits as in `other`.
    pub fn same_bits(&self, other: &Step) -> bool {
        let same = |a: &[Tensor], b: &[Tensor]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.dims == y.dims && x.data.iter().zip(&y.data).all(|(p, q)| p.to_bits() == q.to_bits()));
        same(&self.gradients, &other.gradients) && same(&self.updated, &other.updated) && self.loss.to_bits() == other.loss.to_bits()
    }
}

/// The number of output elements of a model that can be trained against `targets`, or why it cannot.
fn checked_targets(g: &OpGraph, targets: &[Tensor]) -> SplitResult<usize> {
    if targets.len() != g.outputs.len() {
        return Err(bad("targets", format!("the model has {} outputs and {} targets were given", g.outputs.len(), targets.len())));
    }
    for (&v, t) in g.outputs.iter().zip(targets) {
        if t.dims != g.values[v].dims || g.values[v].int {
            return Err(bad(&format!("target of {}", g.values[v].name), format!("a tensor of shape {:?} for a floating-point output of shape {:?}", t.dims, g.values[v].dims)));
        }
    }
    let count: usize = g.outputs.iter().map(|&v| g.values[v].len()).sum();
    if count == 0 {
        return Err(bad("outputs", "the model has no output element"));
    }
    // a part run by ONNX Runtime cannot be trained
    if let Some(block) = g.fallback.first() {
        return Err(crate::fallback::no_device(block, "the model is to be trained, and a part run by ONNX Runtime cannot be trained"));
    }
    Ok(count)
}

/// The forward and the backward computation of a training step; returns the loss. `done` is called for the parameters of
/// [`State::last_of`], by their place in [`OpGraph::params`], as soon as their gradient is complete.
fn run_backward<'g>(st: &mut State<'g>, targets: &[Tensor], rate: f64, done: &mut dyn FnMut(&mut State<'g>, usize) -> SplitResult<()>) -> SplitResult<f64> {
    let g = st.g;
    let f = st.f;
    if !rate.is_finite() {
        return Err(bad("rate", "the learning rate must be a finite number"));
    }
    let count = checked_targets(g, targets)?;
    if let Some(s) = st.split.as_mut() {
        s.weigh(g.inputs.iter().copied());
    }
    let mut loss = None;
    for (at, task) in std::mem::take(&mut st.tasks).into_iter().enumerate() {
        let (crate::optrain::Task::Forward(k) | crate::optrain::Task::Again(k) | crate::optrain::Task::Backward(k)) = task;
        let of_loss = if loss.is_none() && matches!(task, crate::optrain::Task::Backward(_)) { &g.outputs[..] } else { &[] };
        st.attend(st.of_node(k).into_iter().chain(of_loss.iter().copied()));
        match task {
            crate::optrain::Task::Forward(k) | crate::optrain::Task::Again(k) => {
                st.compute(k, matches!(task, crate::optrain::Task::Forward(_)))?;
                st.weigh();
            }
            crate::optrain::Task::Backward(k) => {
                loss.get_or_insert_with(|| start_backward(st, targets, count));
                node_backward(st, k);
                st.close_stored(k)?;
                for j in st.last_of.get(k).cloned().unwrap_or_default() {
                    st.gather(g.params[j]);
                    done(st, j)?;
                }
            }
        }
        st.release(at + 1);
    }
    g.params.iter().for_each(|&v| st.gather(v));
    Ok(f.d(loss.unwrap_or(0.0), count as f64))
}

/// The error terms of the model's outputs; returns the sum of the squared errors.
fn start_backward(st: &mut State<'_>, targets: &[Tensor], count: usize) -> f64 {
    let (g, f) = (st.g, st.f);
    let mut loss = 0.0;
    g.outputs.iter().for_each(|&v| st.open_errors(v));
    for (&v, t) in g.outputs.iter().zip(targets) {
        for e in 0..g.values[v].len() {
            let diff = f.s(st.pk(v, e), f.r(t.data[e]));
            loss = f.a(loss, f.m(diff, diff));
            // the error of an output is computed where the output is
            let d = st.owner_of(v, e);
            st.put(d, v, e, f.d(f.m(2.0, diff), count as f64));
        }
    }
    loss
}

/// The backward computation of node `k`: its error terms are complete, and are gone afterwards.
fn node_backward(st: &mut State<'_>, k: usize) {
    let g = st.g;
    let node = &g.nodes[k];
    let out = node.out;
    // whole numbers and conditions have no gradient, nor has what no parameter has a part in
    if !st.graded[out] {
        return;
    }
    st.open_errors(out);
    st.gather(out);
    node.op.operands().into_iter().for_each(|v| st.open_errors(v));
    st.takes = st.takes_of(k);
    st.terms_of(k);
    // nothing reads them again
    st.grad[out] = Held::NONE;
    if let Some(s) = &mut st.split {
        s.look_errors();
        s.close_errors(out);
        if st.val[out].len() == 0 {
            s.pack(out);
        }
    }
}

impl State<'_> {
    /// [`State::takes`] for node `k`.
    fn takes_of(&self, k: usize) -> (bool, bool) {
        let operands = self.g.nodes[k].op.operands();
        let takes = |v: Option<&usize>| v.is_some_and(|&v| self.graded[v]);
        (takes(operands.first()), takes(operands.get(1)))
    }

    /// Gives the error terms of all results of node `k`, whose own are complete, by blocks where there is a way.
    fn terms_of(&mut self, k: usize) {
        let out = self.g.nodes[k].out;
        let by_blocks = !self.by_element && (self.products_back(k) || self.convolution_back(k) || self.softmax_back(k));
        for i in 0..if by_blocks { 0 } else { self.g.values[out].len() } {
            // (a result its own backward computation does not read may be gone)
            let (y, gi) = (if self.val[out].len() > 0 { self.val[out].get(i) } else { f64::NAN }, self.grad[out].get(i));
            let d = match &self.split {
                None => 0,
                Some(s) => s.owner[out][i],
            };
            self.backward(k, i, d, y, gi);
        }
    }
}

/// The gradients and the updated parameters of the step that [`run_backward`] has computed with `loss`.
fn finish(st: &mut State<'_>, rate: f64, loss: f64) -> Step {
    let (g, f) = (st.g, st.f);
    let dtype = if f == Format::F32 { Dtype::F32 } else { Dtype::F64 };
    let (mut gradients, mut updated) = (Vec::with_capacity(g.params.len()), Vec::with_capacity(g.params.len()));
    for &v in &g.params {
        let value = &g.values[v];
        // the last use of both: the gradient moves out, and the old numbers go as soon as the new ones are there
        let (gradient, old) = (std::mem::replace(&mut st.grad[v], Held::NONE), std::mem::replace(&mut st.val[v], Held::NONE));
        let new: Vec<f64> = (0..old.len()).map(|e| f.s(old.get(e), f.m(f.r(rate), gradient.get(e)))).collect();
        drop(old);
        let gradient = match gradient {
            Held::Wide(x) => x.into_owned(),
            Held::Narrow(x) => x.iter().map(|&x| f64::from(x)).collect(),
            Held::Columns { .. } => unreachable!("stored numbers only"),
        };
        gradients.push(Tensor { name: value.name.clone(), dtype, dims: value.dims.clone(), data: gradient });
        updated.push(Tensor { name: value.name.clone(), dtype, dims: value.dims.clone(), data: new });
    }
    Step { gradients, updated, loss }
}

/// A training step that keeps no gradients: the updated parameters take their place, in the model's number format, so that
/// the step needs no more memory than [`crate::optrain::training_memory`] counts for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Advance {
    /// The loss before the step, as [`Step::loss`].
    pub loss: f64,
    /// The parameters after the step, one entry per entry of [`OpGraph::params`]: those of [`Step::updated`].
    pub updated: Vec<crate::numbers::Numbers>,
    /// A SHA-256 of all gradients in that order: equal for two steps whose gradients have the same bits.
    pub gradients_sha256: String,
    /// The same of the updated parameters, with what the optimizer keeps for them.
    pub updated_sha256: String,
    /// Whether every gradient, and every updated parameter, is finite.
    pub gradients_finite: bool,
    pub updated_finite: bool,
    /// How far the updated parameters are from given ones: the sums of the squares of the differences and of these
    /// parameters ([`Storage`]).
    pub(crate) off: (f64, f64),
}

impl Advance {
    /// Whether every gradient, every updated parameter, the optimizer's state and the loss have the same bits as in `other`
    /// (by their hashes).
    pub fn same_bits(&self, other: &Advance) -> bool {
        self.loss.to_bits() == other.loss.to_bits() && self.gradients_sha256 == other.gradients_sha256 && self.updated_sha256 == other.updated_sha256
    }
}

/// What an optimizer keeps between the steps of [`advance`], in the model's number format: per parameter its velocity
/// (momentum) or the mean of its gradients and of their squares (Adam).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Kept {
    pub optimizer: crate::train::Optimizer,
    pub powers: (f64, f64),
    pub first: Vec<crate::numbers::Numbers>,
    pub second: Vec<crate::numbers::Numbers>,
}

impl Kept {
    /// Before the first step: zeros, which an empty entry stands for.
    pub fn new(g: &OpGraph, optimizer: crate::train::Optimizer) -> Kept {
        let zeros = |yes: bool| vec![crate::numbers::Numbers::Held(Vec::new()); if yes { g.params.len() } else { 0 }];
        let n = optimizer.state_per_weight();
        Kept { optimizer, powers: (1.0, 1.0), first: zeros(n >= 1), second: zeros(n >= 2) }
    }
}

/// Where a training step has its parameters, and leaves the updated ones with the optimizer's state.
pub(crate) enum Storage<'f> {
    /// In memory, from the beginning to the end.
    Memory,
    /// On disk: a parameter is read while a node needs it, and as soon as its gradient is complete it is updated, written and
    /// both are forgotten. The file has the updated parameters in the order of [`OpGraph::params`], each followed by its
    /// state ([`Storage::numbers`]).
    File(&'f mut crate::numbers::NumbersFile),
    /// As `File`, and the updated numbers are not kept: only their hash, and how far they are from given ones.
    Nowhere,
}

impl Storage<'_> {
    /// How many numbers the file must have.
    pub fn numbers(g: &OpGraph, optimizer: crate::train::Optimizer) -> usize {
        g.params.iter().map(|&v| g.values[v].len()).sum::<usize>() * (1 + optimizer.state_per_weight() as usize)
    }
}

/// How many numbers of a parameter are updated at one time.
const UPDATED: usize = 1 << 15;

/// One parameter after its update.
struct One {
    updated: crate::numbers::Numbers,
    gradient_sha256: String,
    updated_sha256: String,
    finite: (bool, bool),
    off: (f64, f64),
}

/// The end of a training step: parameter by parameter the update, wherever the numbers are.
struct Ending<'a, 'f> {
    rule: crate::train::Rule,
    kept: &'a mut Kept,
    to: Storage<'f>,
    /// parameters to compare the updated ones with
    against: Option<&'a [crate::numbers::Numbers]>,
    /// per parameter: its first number in the file
    first: Vec<usize>,
    all: Vec<Option<One>>,
}

impl Ending<'_, '_> {
    /// Parameter `j`, whose gradient is complete.
    fn one(&mut self, st: &mut State<'_>, j: usize) -> SplitResult<()> {
        use crate::numbers::{put_numbers, Numbers, BLOCK_BYTES};
        let (v, f) = (st.g.params[j], st.f);
        let len = st.g.values[v].len();
        let gradient = std::mem::replace(&mut st.grad[v], Held::NONE);
        let states = self.kept.optimizer.state_per_weight() as usize;
        let (mut hash, mut hash_updated) = (crate::sha256::Sha256::new(), crate::sha256::Sha256::new());
        let (mut finite, mut off) = ((true, true), (0.0f64, 0.0f64));
        let mut bytes = Vec::new();
        // the new numbers, and per number of the state its new one
        let mut new: Vec<Vec<f64>> = vec![Vec::new(); 1 + states];
        let mut in_memory: Vec<Held<'static>> = vec![Held::NONE; if matches!(self.to, Storage::Memory) { 1 + states } else { 0 }];
        in_memory.iter_mut().for_each(|x| *x = Held::zeros(f, &st.g.values[v]));
        {
            let state: Vec<&Numbers> = [&self.kept.first, &self.kept.second].into_iter().take(states).map(|x| &x[j]).collect();
            let mut state: Vec<_> = state.into_iter().map(|x| (x.len() > 0).then(|| x.reader(BLOCK_BYTES))).collect();
            let mut against = self.against.map(|x| x[j].reader(BLOCK_BYTES));
            for first in (0..len).step_by(UPDATED) {
                let block = first..len.min(first + UPDATED);
                new.iter_mut().for_each(Vec::clear);
                bytes.clear();
                for e in block.clone() {
                    let g = gradient.get(e);
                    let mut of = |k: usize| state.get_mut(k).and_then(Option::as_mut).map_or(0.0, |r| r.get(e));
                    let (mut one, mut two) = (of(0), of(1));
                    let x = self.rule.each(st.number(v, e), g, &mut one, &mut two);
                    finite = (finite.0 && g.is_finite(), finite.1 && x.is_finite());
                    for (all, x) in new.iter_mut().zip([x, one, two]) {
                        all.push(x);
                    }
                    if let Some(r) = &mut against {
                        let d = r.get(e) - x;
                        // (a difference whose square vanishes is still one)
                        let square = if d != 0.0 && d * d == 0.0 { f64::from_bits(1) } else { d * d };
                        off = (off.0 + square, off.1 + x * x);
                    }
                    put_numbers(f, &[g], &mut bytes);
                }
                hash.update(&bytes);
                for (k, all) in new.iter().enumerate() {
                    bytes.clear();
                    put_numbers(f, all, &mut bytes);
                    hash_updated.update(&bytes);
                    match &mut self.to {
                        Storage::Memory => all.iter().zip(block.clone()).for_each(|(&x, e)| in_memory[k].set(e, x)),
                        Storage::File(file) => file.write(self.first[j] + k * len + first, all)?,
                        Storage::Nowhere => {}
                    }
                }
            }
            state.into_iter().flatten().chain(against).try_for_each(|r| r.finish())?;
        }
        // the old numbers go
        st.val[v] = Held::NONE;
        if let Some(Some(r)) = st.stored.get(v) {
            r.borrow_mut().forget();
            r.borrow().check()?;
        }
        let mut numbers: Vec<Numbers> = match &self.to {
            Storage::Memory => in_memory.into_iter().map(|x| match x {
                Held::Wide(x) => Numbers::Held(x.into_owned()),
                Held::Narrow(x) => Numbers::Narrow(x.into_owned()),
                Held::Columns { .. } => unreachable!("a training step has whole tensors"),
            }).collect(),
            Storage::File(file) => (0..=states).map(|k| file.numbers(self.first[j] + k * len, len)).collect(),
            Storage::Nowhere => vec![Numbers::Held(Vec::new()); 1 + states],
        };
        for (k, x) in numbers.drain(1..).enumerate() {
            let all = if k == 0 { &mut self.kept.first } else { &mut self.kept.second };
            all[j] = x;
        }
        self.all[j] = Some(One { updated: numbers.remove(0), gradient_sha256: hash.finish_hex(), updated_sha256: hash_updated.finish_hex(), finite, off });
        Ok(())
    }

    fn end(&mut self, st: &mut State<'_>, loss: f64) -> SplitResult<Advance> {
        for j in 0..self.all.len() {
            if self.all[j].is_none() {
                self.one(st, j)?;
            }
        }
        let (mut hash, mut hash_updated) = (crate::sha256::Sha256::new(), crate::sha256::Sha256::new());
        let mut out = Advance { loss, updated: Vec::with_capacity(self.all.len()), gradients_sha256: String::new(), updated_sha256: String::new(), gradients_finite: true, updated_finite: true, off: (0.0, 0.0) };
        for one in self.all.drain(..).flatten() {
            hash.update(one.gradient_sha256.as_bytes());
            hash_updated.update(one.updated_sha256.as_bytes());
            out.gradients_finite &= one.finite.0;
            out.updated_finite &= one.finite.1;
            out.off = (out.off.0 + one.off.0, out.off.1 + one.off.1);
            out.updated.push(one.updated);
        }
        (out.gradients_sha256, out.updated_sha256) = (hash.finish_hex(), hash_updated.finish_hex());
        Ok(out)
    }
}

/// One training step with the optimizer of `kept`, which moves on: on one device, or with the points spread over
/// `devices` under `guarantee`; then the second value is what they sent and held, with an empty [`SplitStep::step`]. The bits
/// do not depend on `to`; `against`: parameters to compare the updated ones with ([`Advance::off`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance<'a>(g: &'a OpGraph, devices: Option<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64, hyper: &crate::train::Hyper, kept: &mut Kept, segments: usize, guarantee: TrainGuarantee, to: Storage<'_>, against: Option<&[crate::numbers::Numbers]>) -> SplitResult<(Advance, Option<SplitStep>)> {
    let (rule, powers) = crate::train::Rule::new(kept.optimizer, g.format, rate, hyper, kept.powers)?;
    kept.powers = powers;
    let on_disk = !matches!(to, Storage::Memory);
    let per_number = 1 + kept.optimizer.state_per_weight() as usize;
    let first = g.params.iter().scan(0, |at, &v| Some(std::mem::replace(at, *at + g.values[v].len() * per_number))).collect();
    let ending = RefCell::new(Ending { rule, kept, to, against, first, all: g.params.iter().map(|_| None).collect() });
    let mut done = |st: &mut State<'a>, j: usize| ending.borrow_mut().one(st, j);
    match devices {
        None => {
            let mut st = prepare(g, inputs, None, Some(segments), on_disk)?;
            let loss = run_backward(&mut st, targets, rate, &mut done)?;
            Ok((ending.borrow_mut().end(&mut st, loss)?, None))
        }
        Some(devices) => {
            let end = |st: &mut State<'a>, _: f64, loss: f64| ending.borrow_mut().end(st, loss);
            let (step, sent) = split_step_with(g, devices, inputs, targets, rate, segments, guarantee, on_disk, &mut |_| {}, &mut done, end)?;
            Ok((step?, Some(sent)))
        }
    }
}

/// One step of stochastic gradient descent on one device, for the batch the inputs hold: the loss is the mean of
/// the squared errors against `targets` (one tensor per model output), `rate` the learning rate. The order of the
/// operations is in the module documentation.
pub fn sgd_step(g: &OpGraph, inputs: &[Tensor], targets: &[Tensor], rate: f64) -> SplitResult<Step> {
    let mut st = prepare(g, inputs, None, Some(0), false)?;
    let loss = run_backward(&mut st, targets, rate, &mut |_, _| Ok(()))?;
    Ok(finish(&mut st, rate, loss))
}

/// [`sgd_advance`], or with `devices` [`sgd_advance_split`], of a step in `segments` segments
/// ([`crate::optrain::schedule`]): the same bits and messages, in less memory and with more work.
pub fn sgd_advance_in<'a>(g: &'a OpGraph, devices: Option<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64, segments: usize) -> SplitResult<(Advance, Option<SplitStep>)> {
    let mut none = Kept::new(g, crate::train::Optimizer::Sgd);
    advance(g, devices, inputs, targets, rate, &crate::train::Hyper::default(), &mut none, segments, TrainGuarantee::BitExact, Storage::Memory, None)
}

/// [`sgd_step`] without its gradients, in less memory.
pub fn sgd_advance(g: &OpGraph, inputs: &[Tensor], targets: &[Tensor], rate: f64) -> SplitResult<Advance> {
    let mut none = Kept::new(g, crate::train::Optimizer::Sgd);
    advance(g, None, inputs, targets, rate, &crate::train::Hyper::default(), &mut none, 0, TrainGuarantee::BitExact, Storage::Memory, None).map(|x| x.0)
}

/// The result of one training step of a split model.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitStep {
    pub step: Step,
    /// The number of devices: one more than the largest device number of the assignment.
    pub devices: usize,
    /// `forward_bytes[a * devices + b]`: bytes of values device `a` sent to device `b`, as in [`SplitRun::bytes`].
    pub forward_bytes: Vec<u64>,
    /// `backward_bytes[a * devices + b]`: bytes of gradient terms device `a` sent to device `b` (one number per term
    /// whose receiving element, or whose parameter's home, is on another device; under
    /// [`TrainGuarantee::Deterministic`] one per such element, the sum of the device's terms). No term is sent towards the
    /// model's inputs.
    pub backward_bytes: Vec<u64>,
    /// `update_bytes[a * devices + b]`: bytes of updated parameters device `a` (their home) sent to device `b`
    /// (which reads them too).
    pub update_bytes: Vec<u64>,
    /// As [`SplitRun::memory_bytes`]: what each device keeps of values and parameters (not counting gradients).
    pub memory_bytes: Vec<u64>,
    /// `most_error_bytes[d]`: the most bytes of error terms (gradients of the loss by computed values, and under
    /// [`TrainGuarantee::Deterministic`] its sums for those of other devices) device `d` held at one time. The terms of a value are dropped once its own node has used them.
    pub most_error_bytes: Vec<u64>,
    /// `most_held_bytes[d]`: the most bytes of values (computed, given and received) and error terms together device `d`
    /// held at one time.
    pub most_held_bytes: Vec<u64>,
    /// `stored_bytes[d]`: the stored numbers device `d` reads, without gradients.
    pub stored_bytes: Vec<u64>,
}

/// The same step as [`sgd_step`] with the points spread over devices. Gradients, updated parameters and the loss
/// have the bits of [`sgd_step`] for every assignment.
pub fn sgd_step_split<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64) -> SplitResult<SplitStep> {
    sgd_step_split_in(g, device_of_point, inputs, targets, rate, 0, TrainGuarantee::BitExact)
}

/// [`sgd_step_split`] in `segments` segments ([`crate::optrain::schedule`]) and under `guarantee`: with
/// [`TrainGuarantee::Deterministic`] every device adds up its terms for an element and sends one number, so the bits are
/// those of the assignment, not of one device, and far fewer bytes go back.
pub fn sgd_step_split_in<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64, segments: usize, guarantee: TrainGuarantee) -> SplitResult<SplitStep> {
    split_step_with(g, device_of_point.into(), inputs, targets, rate, segments, guarantee, false, &mut |_| {}, &mut |_, _| Ok(()), finish).map(|(step, sent)| SplitStep { step, ..sent })
}

/// [`sgd_step_split`] without its gradients, in less memory. The second value is what the devices sent and held, with an
/// empty [`SplitStep::step`].
pub fn sgd_advance_split<'a>(g: &'a OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64) -> SplitResult<(Advance, SplitStep)> {
    let mut none = Kept::new(g, crate::train::Optimizer::Sgd);
    advance(g, Some(device_of_point.into()), inputs, targets, rate, &crate::train::Hyper::default(), &mut none, 0, TrainGuarantee::BitExact, Storage::Memory, None).map(|x| (x.0, x.1.expect("a split")))
}

/// [`sgd_step_split_in`] in no segments with every product and `Softmax` computed element by element, which is slow: the definition the
/// computation by blocks is tested against.
#[doc(hidden)]
pub fn sgd_step_split_by_element<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64, guarantee: TrainGuarantee) -> SplitResult<SplitStep> {
    let mut by_element = |st: &mut State<'_>| st.by_element = true;
    split_step_with(g, device_of_point.into(), inputs, targets, rate, 0, guarantee, false, &mut by_element, &mut |_, _| Ok(()), finish).map(|(step, sent)| SplitStep { step, ..sent })
}

#[allow(clippy::too_many_arguments)]
fn split_step_with<'a, T>(g: &'a OpGraph, device_of_point: Devices<'a>, inputs: &[Tensor], targets: &[Tensor], rate: f64, segments: usize, guarantee: TrainGuarantee, on_disk: bool, set: &mut dyn FnMut(&mut State<'_>), done: &mut dyn FnMut(&mut State<'a>, usize) -> SplitResult<()>, finish: impl FnOnce(&mut State<'a>, f64, f64) -> T) -> SplitResult<(T, SplitStep)> {
    let mut st = prepare(g, inputs, Some(device_of_point), Some(segments), on_disk)?;
    if guarantee == TrainGuarantee::Deterministic {
        st.given = Some((0..g.values.len()).map(|_| BTreeMap::new()).collect());
    }
    set(&mut st);
    let loss = run_backward(&mut st, targets, rate, done)?;
    let result = finish(&mut st, rate, loss);
    let s = st.split.expect("a split");
    let mut update_bytes = vec![0u64; s.nd * s.nd];
    for &v in &g.params {
        for e in 0..g.values[v].len() {
            let h = s.home_of(v, e);
            if h == FREE {
                continue;
            }
            for d in (0..s.nd).filter(|&d| d != h as usize && s.marks[v].has(d, e)) {
                update_bytes[h as usize * s.nd + d] += s.bytes[v];
            }
        }
    }
    let memory_bytes = memory(g, &s);
    let mut stored_bytes = vec![0; s.nd];
    (0..g.values.len()).filter(|&v| s.marks[v].len > 0).for_each(|v| s.count(v, &mut stored_bytes));
    let none = Step { gradients: Vec::new(), updated: Vec::new(), loss };
    Ok((result, SplitStep { step: none, devices: s.nd, forward_bytes: s.forward, backward_bytes: s.backward, update_bytes, memory_bytes, most_error_bytes: s.most_errors, most_held_bytes: s.most, stored_bytes }))
}

pub(crate) struct Zeros;

impl Values for Zeros {
    fn get(&self, _input: usize, _element: usize) -> f64 {
        0.0
    }
}

/// One node of a graph as an [`Operator`] ([`crate::ops`]): its inputs are the node's operands
/// ([`Op::operands`], in that order, each in its own shape), its output the node's value. The forward and the
/// backward computation are the ones the runs of this module use.
pub struct NodeOperator<'g> {
    pub graph: &'g OpGraph,
    /// The node's index in [`OpGraph::nodes`].
    pub node: usize,
}

impl NodeOperator<'_> {
    /// Calls `visit(input, element)` for everything output element `out` reads, in the order it reads, an
    /// element as often as it is read (for a `Conv` and a `MatMul`: the two factors of each product in turn).
    pub fn reads_in_order(&self, out: usize, visit: &mut dyn FnMut(usize, usize)) {
        let lookup = matches!(self.graph.nodes[self.node].op, Op::Lookup { .. });
        let mut all = |k: usize, e: usize| {
            if !(lookup && k == 0) {
                visit(k, e);
            }
        };
        let mut st = self.state(self.graph.format, &Zeros, Some(&mut all), None);
        st.forward(self.node, out, 0);
    }

    fn state<'a>(&'a self, n: Format, x: &'a dyn Values, visit: Option<&'a mut dyn FnMut(usize, usize)>, emit: Option<&'a mut dyn FnMut(usize, usize, f64)>) -> State<'a> {
        let outside = Outside { operands: self.graph.nodes[self.node].op.operands(), x, visit, emit };
        State { g: self.graph, f: n, val: Vec::new(), stored: Vec::new(), grad: Vec::new(), given: None, split: None, near: BTreeSet::new(), train: false, graded: Vec::new(), last_of: Vec::new(), release: Vec::new(), tasks: Vec::new(), takes: (true, true), by_element: false, only_reads: false, columns: BTreeMap::new(), piece: PIECE_BYTES, unsent: 0.0, outside: Some(outside), runner: None, ran: Vec::new(), row: None, err: None, sink: None }
    }
}

impl Operator for NodeOperator<'_> {
    fn op_type(&self) -> &'static str {
        let name = &self.graph.nodes[self.node].onnx_op;
        OPERATORS.iter().find(|o| o.op == name).map_or("", |o| o.op)
    }

    fn output_shape(&self, shapes: &[&[usize]]) -> SplitResult<Vec<usize>> {
        let node = &self.graph.nodes[self.node];
        let operands = node.op.operands();
        if shapes.len() != operands.len() || operands.iter().zip(shapes).any(|(&v, s)| self.graph.values[v].dims != *s) {
            return Err(bad(&format!("node {}", node.name), format!("shapes {shapes:?} are not the shapes of its operands")));
        }
        Ok(self.graph.values[node.out].dims.clone())
    }

    /// For a `Gather` by indices given at run time, only the index is named: which element of the table is read
    /// depends on its value.
    fn reads(&self, _shapes: &[&[usize]], out: usize, visit: &mut dyn FnMut(usize, usize)) {
        let mut seen: Vec<(usize, usize)> = Vec::new();
        let lookup = matches!(self.graph.nodes[self.node].op, Op::Lookup { .. });
        let mut once = |k: usize, e: usize| {
            if !seen.contains(&(k, e)) && !(lookup && k == 0) {
                seen.push((k, e));
                visit(k, e);
            }
        };
        let mut st = self.state(self.graph.format, &Zeros, Some(&mut once), None);
        st.forward(self.node, out, 0);
    }

    fn forward(&self, n: Format, _shapes: &[&[usize]], out: usize, x: &dyn Values) -> f64 {
        self.state(n, x, None, None).forward(self.node, out, 0)
    }

    fn backward(&self, n: Format, _shapes: &[&[usize]], out: usize, y: f64, g: f64, x: &dyn Values, emit: &mut dyn FnMut(usize, usize, f64)) {
        self.state(n, x, None, Some(emit)).backward(self.node, out, 0, y, g);
    }

    fn cost(&self, _shapes: &[&[usize]], out: usize) -> (u64, u64) {
        cost(self.graph, self.node, out)
    }
}

/// The elements output element `i` of node `k` reads, each once, in the order it reads them, as
/// (value, element) of values that are not views ([`OpGraph::root`]).
pub fn reads(g: &OpGraph, k: usize, i: usize) -> Vec<(usize, usize)> {
    let operands = g.nodes[k].op.operands();
    let mut out = Vec::new();
    NodeOperator { graph: g, node: k }.reads(&[], i, &mut |input, e| {
        let r = g.root(operands[input], e);
        if !out.contains(&r) {
            out.push(r);
        }
    });
    out
}

/// The work of output element `i` of node `k`: `(forward, backward)`, counting one multiply-add 2, one other
/// operation on an element 1 and one function (`exp`, `tanh`, `erf`, `sigmoid`, a power) 20.
pub fn cost(g: &OpGraph, k: usize, i: usize) -> (u64, u64) {
    let (forward, backward) = cost_of_numbers(g, k, i);
    (forward, if g.values[g.nodes[k].out].int { 0 } else { backward })
}

fn cost_of_numbers(g: &OpGraph, k: usize, i: usize) -> (u64, u64) {
    match &g.nodes[k].op {
        Op::Conv { w, b, win, .. } => {
            let mut taps = 0u64;
            win.taps(i % win.out_len(), |_, _| taps += 1);
            let terms = taps * g.values[*w].dims[1] as u64;
            let bias = u64::from(b.is_some());
            (2 * terms + bias, 4 * terms + bias)
        }
        Op::MatMul { inner, c, alpha, beta, .. } => {
            let extra = u64::from(*alpha != 1.0) + c.as_ref().map_or(0, |_| 1 + u64::from(*beta != 1.0));
            (2 * *inner as u64 + extra, 4 * *inner as u64 + extra)
        }
        Op::Pool { max, win, .. } => {
            let mut taps = 0u64;
            win.taps(i % win.out_len(), |_, _| taps += 1);
            if *max {
                (taps, taps + 1)
            } else {
                (taps + 1, taps + 1)
            }
        }
        Op::Reduce { offs, mean, .. } => (offs.len() as u64 + u64::from(*mean), offs.len() as u64 + u64::from(*mean)),
        // per element: the largest of the row, exp(x - largest) of every element added, its own exp and a division
        Op::Softmax { offs, .. } => {
            let n = offs.len() as u64;
            (n + 22 * n + 22, n * (22 + 4))
        }
        Op::ScatterAdd { row, start, .. } => {
            let n = u64::from(start[i / row + 1] - start[i / row]);
            (n, n + 1)
        }
        Op::Lookup { .. } => (0, 1),
        Op::Unary { f, .. } => match f {
            Unary::Relu | Unary::Clip(..) | Unary::LeakyRelu(_) | Unary::Sqrt => (1, 2),
            Unary::Number | Unary::IsNaN | Unary::NotZero | Unary::Whole | Unary::Low32 => (1, 0),
            Unary::Neg | Unary::Reciprocal => (1, 3),
            Unary::Exp => (20, 1),
            Unary::Softplus => (40, 22),
            Unary::Sin | Unary::Cos | Unary::Tan => (20, 22),
            Unary::Tanh | Unary::Sigmoid => (20, 4),
            Unary::Elu(_) => (22, 3),
            Unary::Erf => (20, 25),
        },
        Op::Binary { f, .. } => match f {
            Binary::Add | Binary::Sub => (1, 2),
            Binary::Mul => (1, 4),
            Binary::Div => (1, 5),
            Binary::Pow => (20, 46),
            Binary::Equal | Binary::Greater | Binary::GreaterOrEqual | Binary::LessOrEqual | Binary::And => (1, 0),
            Binary::Max | Binary::Min => (1, 2),
        },
        Op::Where { .. } => (1, 1),
        Op::Sums { start, .. } => {
            let n = u64::from(start[i + 1] - start[i]);
            (n, n)
        }
        Op::Extreme { offs, .. } => (offs.len() as u64, offs.len() as u64 + 1),
        // counted for the block as a whole (`crate::opcoupling`)
        Op::Fallback { .. } => (0, 0),
        Op::ConvTranspose { w, b, group, win, .. } => {
            let mut taps = 0u64;
            win.sources(i % win.in_len(), |_, _| taps += 1);
            let terms = taps * (g.values[*w].dims[0] / group) as u64;
            let bias = u64::from(b.is_some());
            (2 * terms + bias, 4 * terms + bias)
        }
        Op::Interpolate { taps, .. } => {
            let n = taps.count(i) as u64;
            (2 * n, 2 * n)
        }
        Op::Einsum { operands, sum_part, .. } => {
            let (terms, factors) = (sum_part[0].len() as u64, operands.len() as u64);
            (terms * factors, terms * factors * factors)
        }
        Op::BatchNorm { .. } => (6, 9),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opgraph::{Even, OpNode, Value};
    use std::string::String;

    /// `count` numbers of both signs in the format, among them a zero of each sign and one that is not finite.
    fn numbers(f: Format, seed: u64, count: usize) -> Vec<f64> {
        let mut s = seed;
        let draw = |k: usize| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            match k % 97 {
                13 => 0.0,
                29 => -0.0,
                41 if seed % 2 == 0 => f64::INFINITY,
                _ => f.r((s >> 40) as f64 / 65536.0 - 128.0) / if k % 5 == 0 { 1e30 } else { 3.0 },
            }
        };
        (0..count).map(draw).map(|x| f.r(x)).collect()
    }

    /// Products by rows, in pieces of 64 bytes, against the definition element by element: the same bits, and on a
    /// split the same bytes sent and kept. The right side is given, plain and turned, and the batches repeat.
    #[test]
    fn a_product_by_rows_has_the_bits_and_the_readings_of_its_elements() {
        for f in [Format::F32, Format::F64] {
            for (turned, rows, inner, cols) in [(false, 5, 11, 7), (true, 5, 11, 7), (false, 1, 70, 3), (true, 3, 1, 530), (false, 4, 9, 1)] {
                let value = |dims: Vec<usize>, kind: Kind| Value { name: String::new(), dims, int: false, small: false, kind };
                let b_view = if turned { Even::new(0, &[2, inner, cols], &[(inner * cols) as isize, 1, inner as isize]) } else { Even::new(0, &[2 * inner * cols], &[1]) };
                let (ba, bb) = (vec![0, 1, 2, 0], vec![1, 1, 0, 0]);
                let ci: Vec<u32> = (0..cols as u32).collect();
                let g = OpGraph {
                    format: f,
                    values: vec![
                        value(vec![3, rows, inner], Kind::Input),
                        value(vec![2 * inner * cols], Kind::Input),
                        value(vec![2, inner, cols], Kind::View(crate::opgraph::Elements::Even(1, b_view))),
                        value(vec![cols], Kind::Const { data: numbers(f, 5, cols).into(), param: false }),
                        value(vec![4, rows, cols], Kind::Node(0)),
                    ],
                    nodes: vec![OpNode { name: String::new(), onnx_op: String::new(), op: Op::MatMul { a: 0, b: 2, rows, inner, cols, ba, bb, c: Some((3, ci)), alpha: 0.5, beta: 1.0 }, out: 4 }],
                    inputs: vec![0, 1],
                    outputs: vec![4],
                    params: Vec::new(),
                    fallback: Vec::new(),
                    other_format: Vec::new(),
                    trained: Default::default(),
                };
                let x: Vec<Tensor> = [(0usize, 3u64), (1, 4)].map(|(v, seed)| Tensor { name: String::new(), dtype: Dtype::F32, dims: g.values[v].dims.clone(), data: numbers(f, seed, g.values[v].len()) }).into();
                let len = g.values[4].len();
                let devices: Vec<usize> = (0..g.points()).map(|p| p * p % 7 % 3).collect();
                for split in [None, Some(Devices::from(&devices))] {
                    let mut by_element = prepare(&g, &x, split, None, false).unwrap();
                    let mut by_rows = prepare(&g, &x, split, None, false).unwrap();
                    for st in [&mut by_element, &mut by_rows] {
                        if let Some(s) = &mut st.split {
                            s.open(4, len);
                        }
                    }
                    let want: Vec<f64> = (0..len).map(|i| { let d = by_element.split.as_ref().map_or(0, |s| s.owner[4][i]); by_element.forward(0, i, d) }).collect();
                    assert!(by_rows.products(0));
                    assert!((0..len).map(|e| by_rows.val[4].get(e)).zip(&want).all(|(a, b)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan()));
                    if let (Some(a), Some(b)) = (&by_element.split, &by_rows.split) {
                        assert_eq!((&a.forward, memory(&g, a)), (&b.forward, memory(&g, b)));
                        assert!(a.forward.iter().any(|&n| n > 0));
                    }
                }
            }
        }
    }

    /// Softmax, a mean of rows, functions, and operations with broadcasting and a transposed operand, on one device and on
    /// three: the same numbers, messages and memory side by side as element by element.
    #[test]
    fn operators_side_by_side_have_the_bits_and_the_readings_of_their_elements() {
        let (rows, cols) = (5, 37);
        let len = rows * cols;
        for f in [Format::F32, Format::F64] {
            let value = |dims: &[usize], kind: Kind| Value { name: String::new(), dims: dims.to_vec(), int: false, small: false, kind };
            let all = |dims: &[usize]| Even::new(0, dims, &(0..dims.len()).map(|k| dims[k + 1..].iter().product::<usize>() as isize).collect::<Vec<_>>());
            let of_row = Even::new(0, &[rows, cols], &[1, 0]);
            let base: Vec<u32> = (0..rows as u32).map(|r| r * cols as u32).collect();
            let offs: Vec<u32> = (0..cols as u32).collect();
            let full = [rows, cols];
            let binary = |a, b, f, ib| Op::Binary { a, b, f, ia: all(&full), ib };
            let ops = vec![
                (Op::Softmax { x: 0, base: Even::new(0, &full, &[cols as isize, 0]), offs: offs.clone() }, &full[..]),
                (Op::Reduce { x: 3, base, offs, mean: true }, &full[..1]),
                (binary(3, 4, Binary::Div, of_row.clone()), &full[..]),
                (binary(5, 2, Binary::Sub, all(&full)), &full[..]),
                (Op::Unary { x: 6, f: Unary::Erf }, &full[..]),
                (Op::Unary { x: 7, f: Unary::Tanh }, &full[..]),
                (binary(8, 1, Binary::Mul, Even::new(0, &full, &[0, 1])), &full[..]),
            ];
            let mut values = vec![
                value(&full, Kind::Input),
                value(&[cols], Kind::Const { data: numbers(f, 5, cols).into(), param: false }),
                // the input with its columns along its rows
                value(&full, Kind::View(crate::opgraph::Elements::Even(0, Even::new(len - 1, &[len], &[-1])))),
            ];
            values.extend(ops.iter().enumerate().map(|(k, (_, dims))| value(dims, Kind::Node(k))));
            let g = OpGraph {
                format: f,
                outputs: vec![values.len() - 1],
                values,
                nodes: ops.into_iter().enumerate().map(|(k, (op, _))| OpNode { name: String::new(), onnx_op: String::new(), op, out: 3 + k }).collect(),
                inputs: vec![0],
                params: Vec::new(),
                fallback: Vec::new(),
                other_format: Vec::new(),
                trained: Default::default(),
            };
            let x = [Tensor { name: String::new(), dtype: Dtype::F32, dims: full.to_vec(), data: numbers(f, 3, len) }];
            let devices: Vec<usize> = (0..g.points()).map(|p| p * p % 7 % 3).collect();
            for split in [None, Some(Devices::from(&devices))] {
                let mut by_element = prepare(&g, &x, split, None, false).unwrap();
                let mut together = prepare(&g, &x, split, None, false).unwrap();
                by_element.by_element = true;
                for k in 0..g.nodes.len() {
                    for st in [&mut by_element, &mut together] {
                        st.attend(st.of_node(k));
                        st.compute(k, true).unwrap();
                        st.weigh();
                    }
                    assert!(together.side_by_side(k), "node {k}");
                    // some stretches of it, as a device computes its own elements only
                    let n = g.values[g.nodes[k].out].len();
                    let own: Vec<(usize, usize)> = [(0, 1), (2, n / 3), (n / 2, n / 2), (n / 2, n)].into_iter().filter(|s| s.0 <= s.1).collect();
                    let some = together.side_by_side_of(k, &own).expect("these operators");
                    assert!(own.iter().flat_map(|s| s.0..s.1).enumerate().all(|(at, e)| some.get(at).to_bits() == together.val[g.nodes[k].out].get(e).to_bits()), "node {k}, stretches");
                    let out = g.nodes[k].out;
                    assert!((0..g.values[out].len()).all(|e| by_element.val[out].get(e).to_bits() == together.val[out].get(e).to_bits()), "node {k} in {}", f.name());
                }
                if let (Some(a), Some(b)) = (&by_element.split, &together.split) {
                    assert_eq!((&a.forward, memory(&g, a), &a.most), (&b.forward, memory(&g, b), &b.most));
                    assert!(a.forward.iter().any(|&n| n > 0));
                }
            }
        }
    }
}
