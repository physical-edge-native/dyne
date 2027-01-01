//! Converted models in the real-time mode: nobody waits for a late message, and the run measures what that costs
//! (issue #590; `docs/design/2027-01-01-converted-models-in-realtime.md`).
//!
//! `dyne run out/` of a conversion made with `--mode realtime` uses the model once per step and, beside it, the same
//! converted model in the synchronous mode on the same inputs. Where a message is late or lost, the device goes on with the
//! newest one it has ([`crate::sn::mailbox`]). The **error** of a step is the relative L2 distance between the two outputs,
//! `|y_late - y_sync| / |y_sync|` over all outputs. It says what late messages cost; how far the converted model is from the original
//! is another number, which the plan has.
//!
//! **What the model is given.** A model that reads its own output (a problem, or one converted with `--recurrent` or
//! `--allow-unverified`) starts from the first input, and each of the two runs goes on with its own output. Any other model gets
//! a series of inputs: the folders of `--inputs` in the order of their names, or, without them, inputs that move in a straight
//! line from one drawn input to the next in [`MOVES`] steps. (With an input that never changes, a late message would cost nothing.)
//!
//! **Delays** are those of the device map: the sender's computation and the latency of the way. `message_delay_s` of the
//! runtime file is added to every way, and `drop_rate` and `seed` say which messages are lost. All of it is simulated in
//! one process.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::prelude::v1::*;
use std::vec;

use crate::error::{SplitError, SplitResult};
use crate::sn::mailbox::{Counts, Mailboxes, Way};
use crate::sn::rows::{self, Block, Division, Options, Program};
use crate::sn::run::Loaded;

/// In how many steps a drawn input moves to the next one.
pub const MOVES: u64 = 8;

/// The numbers of every tensor of an input or an output, in the order of the model's.
pub type Numbers = Vec<Vec<f64>>;

/// A converted model that is ready to be used.
pub trait Model {
    /// What its messages are made of.
    type Number: Clone;
    /// The small models, and the global model if there is one.
    fn workers(&self) -> usize;
    /// One use in which every message is in time (`late`: `None`), or one with the mailboxes.
    fn run(&self, x: &Numbers, late: Option<&Mailboxes<Self::Number>>) -> SplitResult<Numbers>;
}

/// What a run is given.
pub enum Given<'a> {
    /// The first input of a model that reads its own output.
    First(Numbers),
    /// The input of every step.
    Series(&'a dyn Fn(u64) -> SplitResult<Numbers>),
}

/// What a run gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// The error of every step; the first step is a synchronous one and has none.
    pub errors: Vec<f64>,
    /// Whether every message used in the step was the one of the step.
    pub in_time: Vec<bool>,
    /// The outputs of the last step, late and synchronous.
    pub last: Numbers,
    pub last_sync: Numbers,
    pub counts: Counts,
}

impl Series {
    /// The mean and the largest error over the steps after the first; zeros if there is none.
    pub fn mean_and_most(&self) -> (f64, f64) {
        let e = &self.errors[1.min(self.errors.len())..];
        (e.iter().sum::<f64>() / e.len().max(1) as f64, e.iter().fold(0.0, |m: f64, &x| if x > m || x.is_nan() { x } else { m }))
    }
}

/// `|a - b| / |b|` over all numbers; 0 when both are zero.
pub fn distance(a: &Numbers, b: &Numbers) -> f64 {
    let (mut above, mut below) = (0.0, 0.0);
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        above += (x - y) * (x - y);
        below += y * y;
    }
    if above == 0.0 { 0.0 } else { (above / below).sqrt() }
}

/// Uses `model` `steps` times with messages that take `ways`, of which the share `loss` is lost.
/// `each(step, late, synchronous)` sees the outputs of every step.
pub fn series<M: Model>(model: &M, given: &Given<'_>, steps: u64, ways: Vec<Vec<Option<Way>>>, loss: f64, seed: u64, each: &mut dyn FnMut(u64, &Numbers, &Numbers)) -> SplitResult<Series> {
    let mut boxes = Mailboxes::new(ways, loss, seed);
    let mut out = Series { errors: Vec::new(), in_time: Vec::new(), last: Vec::new(), last_sync: Vec::new(), counts: Counts::default() };
    for step in 0..steps {
        let (x, x_sync) = match given {
            Given::First(first) if step == 0 => (first.clone(), None),
            Given::First(_) => (core::mem::take(&mut out.last), Some(core::mem::take(&mut out.last_sync))),
            Given::Series(of) => (of(step)?, None),
        };
        let before = boxes.counts();
        out.last = model.run(&x, Some(&boxes))?;
        out.last_sync = model.run(x_sync.as_ref().unwrap_or(&x), None)?;
        out.errors.push(distance(&out.last, &out.last_sync));
        out.in_time.push(boxes.all_in_time_since(&before));
        each(step, &out.last, &out.last_sync);
        boxes.next_step();
    }
    out.counts = boxes.counts();
    Ok(out)
}

/// Inputs that move in a straight line from one drawn input to the next in [`MOVES`] steps: tensors of `sizes` numbers in `[-1, 1)`.
pub fn moving(sizes: &[usize], seed: u64, step: u64) -> Numbers {
    let drawn = |k: u64| -> Numbers {
        let mut rng = crate::sn::data::Rng(seed.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        sizes.iter().map(|&n| (0..n).map(|_| rng.symmetric()).collect()).collect()
    };
    let (from, to, at) = (drawn(step / MOVES), drawn(step / MOVES + 1), (step % MOVES) as f64 / MOVES as f64);
    from.iter().zip(&to).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + (b - a) * at).collect()).collect()
}

impl Model for Loaded {
    type Number = f64;
    fn workers(&self) -> usize {
        self.parts.len() + usize::from(self.global.is_some())
    }
    fn run(&self, x: &Numbers, late: Option<&Mailboxes<f64>>) -> SplitResult<Numbers> {
        Ok(vec![self.run_split_late(&x.concat(), late)?.outputs])
    }
}

/// A message-passing model that keeps its weights, with its rows divided.
pub struct Rows {
    pub program: Program,
    pub division: Division,
}

impl Rows {
    /// The shape of input `k`.
    pub fn shape(&self, k: usize) -> Vec<usize> {
        let (space, row) = self.program.shape_of(k);
        core::iter::once(self.program.spaces[space].rows).chain(row.iter().copied()).collect()
    }
}

impl Model for Rows {
    type Number = f32;
    fn workers(&self) -> usize {
        self.division.parts.len() + usize::from(self.division.global.is_some())
    }
    fn run(&self, x: &Numbers, late: Option<&Mailboxes<f32>>) -> SplitResult<Numbers> {
        if x.len() != self.program.inputs {
            return Err(SplitError::bad_input("input", std::format!("{} inputs; the model has {}", x.len(), self.program.inputs)));
        }
        let blocks: Vec<Block> = x.iter().enumerate().map(|(k, v)| Block { dims: self.shape(k), data: v.iter().map(|&v| v as f32).collect() }).collect();
        let (out, _) = rows::run_late(&self.program, &self.division, &blocks, Options::default(), late)?;
        Ok(out.into_iter().map(|b| b.data.into_iter().map(f64::from).collect()).collect())
    }
}
