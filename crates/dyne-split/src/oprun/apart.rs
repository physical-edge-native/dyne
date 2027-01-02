//! One training step with every device by itself (issue #636): threads that have their own values, those they were sent, their
//! own copy of the stored numbers they read, and gradients of their own.
//!
//! [`super::sgd_step_split`] computes a split step once and counts what the devices would hold and send. Here the
//! devices really are apart, so a comparison with one device is a measurement.
//!
//! **Forward** it is a run in one turn ([`super::turns`]): who computes, reads and sends what is the same.
//!
//! **Backward** every device computes the gradient terms of its own results. A term for an element of another device is sent
//! there; the owner of an element adds its terms.
//! - [`TrainGuarantee::BitExact`]: every term is sent by itself. For a node whose results, or the elements they give terms to,
//!   are on several devices, the results are gone through in pieces of 4096: every device sends the terms of its
//!   results in the piece, then every owner adds its own and the received terms in the order of the results. That is the
//!   order of one device. (A term travels with its place. The place is not counted in the bytes: both sides can work it out.)
//! - [`TrainGuarantee::Deterministic`]: every device adds up its terms for an element and sends one sum, when all nodes that
//!   give terms to it are done; the owner adds the sums in the order of the devices.
//!
//! The owner of a parameter's number is the first device that reads it. An element that is computed from stored numbers
//! only, which every device computes for itself, belongs to device 0 here: its terms are sent there. The split step does not
//! count them; [`Sent::uncounted`] does.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

use super::turns::{size, trace_for, Stretch, Trace};
use super::*;

/// How many results of a node are gone through at one time where several devices have a part in it.
const PIECE: usize = 1 << 12;

/// A gradient term: of result `i` of the node, for element `e` of value `v`.
#[derive(Clone, Copy)]
struct Term {
    i: u32,
    v: u32,
    e: u32,
    t: f64,
}

enum Message<'g> {
    Values(Held<'g>),
    Terms(Vec<Term>),
    Sums(Vec<(u32, f64)>),
    /// It was lost on the way.
    Lost,
}

/// The device of every element of a value.
enum Owner {
    All(u32),
    Each(Vec<u32>),
}

impl Owner {
    fn of(by_device: &[Vec<Stretch>], len: usize, unread_counts: bool) -> Owner {
        let mut each = vec![FREE; len];
        for (d, stretches) in by_device.iter().enumerate() {
            for &(a, b) in stretches {
                // (an element that several devices compute is nobody's)
                each[a..b].iter_mut().for_each(|x| *x = if *x == FREE { d as u32 } else { FREE });
            }
        }
        if by_device.len() > 1 && !unread_counts && by_device.windows(2).all(|w| w[0] == w[1]) {
            return Owner::All(FREE);
        }
        let mut seen = each.iter().filter(|&&x| unread_counts || x != FREE);
        match seen.next().copied() {
            None => Owner::All(FREE),
            Some(first) if seen.all(|&x| x == first) => Owner::All(first),
            _ => Owner::Each(each),
        }
    }

    #[inline]
    fn raw(&self, e: usize) -> u32 {
        match self {
            Owner::All(d) => *d,
            Owner::Each(each) => each[e],
        }
    }
}

/// What a device does with a term in place of adding it ([`State::put`]).
pub(super) struct Sink {
    me: u32,
    owners: Arc<Vec<Owner>>,
    /// the result whose terms are computed
    i: u32,
    log: Option<Vec<Term>>,
    /// for sums: per value, one bit per element of another device that this one has a term for
    any: Vec<Vec<u64>>,
}

fn owner_of(owners: &[Owner], v: usize, e: usize) -> u32 {
    match owners[v].raw(e) {
        FREE => 0,
        d => d,
    }
}

impl Sink {
    /// Whether term `t` is taken; if not, it is added where the device adds its own.
    #[inline]
    pub(super) fn takes(&mut self, v: usize, e: usize, t: f64) -> bool {
        if let Some(log) = &mut self.log {
            log.push(Term { i: self.i, v: v as u32, e: e as u32, t });
            return true;
        }
        if owner_of(&self.owners, v, e) != self.me {
            self.any[v][e / 64] |= 1 << (e % 64);
        }
        false
    }
}

/// What the devices sent: `[from * devices + to]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sent {
    pub devices: usize,
    pub forward_bytes: Vec<u64>,
    pub backward_bytes: Vec<u64>,
    /// Bytes of terms from and for elements that every device computes for itself: a split step counts none for them.
    pub uncounted: u64,
}

struct Device<'g, 'a> {
    g: &'g OpGraph,
    trace: &'a Trace,
    owners: Arc<Vec<Owner>>,
    /// per node: the one device that has all its results and all elements these give terms to
    alone: &'a [Option<u32>],
    d: usize,
    st: State<'g>,
    to: Vec<Sender<Message<'g>>>,
    from: Vec<Receiver<Message<'g>>>,
    forward: Vec<u64>,
    backward: Vec<u64>,
    uncounted: u64,
    deliver: Option<Deliver<'a>>,
    /// per device: the messages sent to it so far
    sent: Vec<std::cell::Cell<u64>>,
}

const GONE: &str = "another device of the step has stopped";

impl<'g> Device<'g, '_> {
    fn send(&self, to: usize, message: Message<'g>) -> SplitResult<()> {
        let arrives = self.deliver.map_or(Ok(true), |f| f(self.d, to, self.sent[to].get()))?;
        self.sent[to].set(self.sent[to].get() + 1);
        let message = if arrives { message } else { Message::Lost };
        self.to[to].send(message).map_err(|_| bad("a divided training step", GONE))
    }

    fn receive(&self, from: usize) -> SplitResult<Message<'g>> {
        match self.from[from].recv().map_err(|_| bad("a divided training step", GONE))? {
            Message::Lost => Err(bad("a divided training step", format!("device {} did not get a message that device {from} sent", self.d))),
            message => Ok(message),
        }
    }

    fn others(&self) -> impl Iterator<Item = usize> {
        let d = self.d;
        (0..self.trace.devices).filter(move |&x| x != d)
    }

    /// Keeps of the given and stored numbers those this device has or reads, in memory of its own; 0 stands for the others.
    /// (Stored numbers that are outputs of the model as they are have no reader: their errors are computed by the owner.)
    fn keep_own(&mut self) {
        let mut shown = BTreeSet::new();
        for &v in &self.g.outputs {
            turns::roots_of(self.g, v, &mut |r| {
                shown.insert(r);
            });
        }
        for (v, value) in self.g.values.iter().enumerate() {
            let all = [(0, value.len())];
            let own = match value.kind {
                Kind::Const { .. } if shown.contains(&v) => &all[..],
                Kind::Input => &self.trace.own[v][self.d][..],
                Kind::Const { .. } => &self.trace.read[v][self.d][..],
                _ => continue,
            };
            self.st.val[v] = self.st.val[v].only(own);
        }
    }

    fn exchange(&mut self, v: usize) -> SplitResult<()> {
        let trace = self.trace;
        for (_, to, stretches) in trace.sent[v].iter().filter(|x| x.0 == self.d) {
            self.forward[*to] += size(stretches) as u64 * turns::number_bytes(self.g, v);
            self.send(*to, Message::Values(self.st.val[v].taken(stretches)))?;
        }
        for (from, _, stretches) in trace.sent[v].iter().filter(|x| x.1 == self.d) {
            let Message::Values(numbers) = self.receive(*from)? else { return Err(bad("a divided training step", "a message out of order")) };
            if self.st.val[v].len() == 0 {
                self.st.val[v] = Held::zeros(self.st.f, &self.g.values[v]);
            }
            self.st.val[v].give(stretches, &numbers);
        }
        Ok(())
    }

    fn compute(&mut self) -> SplitResult<()> {
        let (g, trace) = (self.g, self.trace);
        g.inputs.iter().try_for_each(|&v| self.exchange(v))?;
        for (k, node) in g.nodes.iter().enumerate() {
            self.st.row = None;
            let own = &trace.own[node.out][self.d];
            if !own.is_empty() {
                self.st.compute_own(k, own)?;
            }
            self.exchange(node.out)?;
        }
        Ok(())
    }

    /// The error terms of the outputs this device has; the squared errors by output and element.
    fn errors(&mut self, targets: &[Tensor], count: usize) -> Vec<(u32, u32, f64)> {
        let (g, f) = (self.g, self.st.f);
        let mut squares = Vec::new();
        g.outputs.iter().for_each(|&v| self.st.open_errors(v));
        for (j, (&v, t)) in g.outputs.iter().zip(targets).enumerate() {
            for e in 0..g.values[v].len() {
                let (rv, re) = g.root(v, e);
                if owner_of(&self.owners, rv, re) == self.d as u32 {
                    let diff = f.s(self.st.pk(v, e), f.r(t.data[e]));
                    squares.push((j as u32, e as u32, f.m(diff, diff)));
                    self.st.put(0, v, e, f.d(f.m(2.0, diff), count as f64));
                }
            }
        }
        squares
    }

    fn add(&mut self, v: usize, e: usize, t: f64) {
        let sum = self.st.f.a(self.st.grad[v].get(e), t);
        self.st.grad[v].set(e, sum);
    }

    /// Notes a number sent to device `to`, from a result that is `of` (a device, or nobody's) to element `e` of value `v`.
    fn count(&mut self, to: usize, of: u32, v: usize, e: usize) {
        let bytes = self.g.format.bytes();
        if of == FREE || self.owners[v].raw(e) == FREE {
            self.uncounted += bytes;
        } else {
            self.backward[to] += bytes;
        }
    }

    /// Every device sends its sums for elements of value `v` to their owners, which add them in the order of the devices.
    fn gather(&mut self, v: usize) -> SplitResult<()> {
        let Some(sink) = &mut self.st.sink else { return Ok(()) };
        let any = std::mem::take(&mut sink.any[v]);
        let mut out: Vec<Vec<(u32, f64)>> = vec![Vec::new(); self.trace.devices];
        for (w, &word) in any.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let e = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let to = owner_of(&self.owners, v, e) as usize;
                out[to].push((e as u32, self.st.grad[v].get(e)));
                self.count(to, self.d as u32, v, e);
            }
        }
        for to in self.others() {
            self.send(to, Message::Sums(std::mem::take(&mut out[to])))?;
        }
        for from in self.others() {
            let Message::Sums(sums) = self.receive(from)? else { return Err(bad("a divided training step", "a message out of order")) };
            sums.into_iter().for_each(|(e, x)| self.add(v, e as usize, x));
        }
        Ok(())
    }

    /// The terms of the results `range` of node `k` that this device computes, put one after the other.
    fn terms(&mut self, k: usize, range: (usize, usize)) {
        let (out, trace) = (self.g.nodes[k].out, self.trace);
        for &(a, b) in &trace.own[out][self.d] {
            for i in a.max(range.0)..b.min(range.1) {
                if owner_of(&self.owners, out, i) != self.d as u32 {
                    continue;
                }
                if let Some(sink) = &mut self.st.sink {
                    sink.i = i as u32;
                }
                let (y, gi) = (self.st.val[out].get(i), self.st.grad[out].get(i));
                self.st.backward(k, i, 0, y, gi);
            }
        }
    }

    fn node_back(&mut self, k: usize, guarantee: TrainGuarantee) -> SplitResult<()> {
        let node = &self.g.nodes[k];
        let out = node.out;
        if !self.st.graded[out] {
            return Ok(());
        }
        self.st.row = None;
        self.st.open_errors(out);
        if guarantee == TrainGuarantee::Deterministic {
            self.gather(out)?;
        }
        node.op.operands().into_iter().for_each(|v| self.st.open_errors(v));
        self.st.takes = self.st.takes_of(k);
        match (self.alone[k], guarantee) {
            (Some(d), _) if d == self.d as u32 => {
                let sink = self.st.sink.take();
                self.st.terms_of(k);
                self.st.sink = sink;
            }
            (Some(_), _) => {}
            (None, TrainGuarantee::Deterministic) => self.terms(k, (0, self.g.values[out].len())),
            (None, TrainGuarantee::BitExact) => {
                let len = self.g.values[out].len();
                for first in (0..len).step_by(PIECE) {
                    self.st.sink = Some(Box::new(Sink { me: self.d as u32, owners: self.owners.clone(), i: 0, log: Some(Vec::new()), any: Vec::new() }));
                    self.terms(k, (first, len.min(first + PIECE)));
                    let own = self.st.sink.take().and_then(|s| s.log).unwrap_or_default();
                    let mut by_device: Vec<Vec<Term>> = vec![Vec::new(); self.trace.devices];
                    for x in own {
                        let to = owner_of(&self.owners, x.v as usize, x.e as usize) as usize;
                        if to != self.d {
                            self.count(to, self.owners[out].raw(x.i as usize), x.v as usize, x.e as usize);
                        }
                        by_device[to].push(x);
                    }
                    for to in self.others() {
                        self.send(to, Message::Terms(std::mem::take(&mut by_device[to])))?;
                    }
                    let mut all = std::mem::take(&mut by_device[self.d]);
                    for from in self.others() {
                        let Message::Terms(terms) = self.receive(from)? else { return Err(bad("a divided training step", "a message out of order")) };
                        all.extend(terms);
                    }
                    // (a result is one device's, so its terms stay in their order)
                    all.sort_by_key(|x| x.i);
                    all.into_iter().for_each(|x| self.add(x.v as usize, x.e as usize, x.t));
                }
            }
        }
        self.st.grad[out] = Held::NONE;
        if let Some(e) = self.st.err.take() {
            return Err(e);
        }
        Ok(())
    }
}

/// What one device gives: the squared errors of its outputs, and per parameter its gradients.
type Given<'g> = (Vec<(u32, u32, f64)>, Vec<Held<'g>>, Vec<u64>, Vec<u64>, u64);

/// The loss and the gradient of every parameter, each number from the device that owns it.
fn gradients<'g>(g: &'g OpGraph, trace: &Trace, inputs: &[Tensor], targets: &[Tensor], guarantee: TrainGuarantee, deliver: Option<Deliver<'_>>) -> SplitResult<(f64, Vec<Held<'g>>, Sent)> {
    let count = checked_targets(g, targets)?;
    let nd = trace.devices;
    let owners: Arc<Vec<Owner>> = Arc::new(g.values.iter().enumerate().map(|(v, value)| match value.kind {
        Kind::Const { param: true, .. } => Owner::of(&trace.home[v], value.len(), false),
        Kind::Node(_) | Kind::Input => Owner::of(&trace.own[v], value.len(), true),
        _ => Owner::All(FREE),
    }).collect());
    let graded = g.graded();
    let alone: Vec<Option<u32>> = g.nodes.iter().map(|node| {
        let Owner::All(d) = owners[node.out] else { return None };
        let d = if d == FREE { 0 } else { d };
        let mut all = true;
        for v in node.op.operands() {
            turns::roots_of(g, v, &mut |r| {
                let takes = match g.values[r].kind {
                    Kind::Const { param, .. } => param,
                    Kind::Node(_) => graded[r],
                    _ => false,
                };
                all &= !takes || matches!(owners[r], Owner::All(x) if (if x == FREE { 0 } else { x }) == d);
            });
        }
        all.then_some(d)
    }).collect();
    let (mut to, mut from): (Vec<Vec<Sender<Message<'g>>>>, Vec<Vec<Receiver<Message<'g>>>>) = ((0..nd).map(|_| Vec::new()).collect(), (0..nd).map(|_| Vec::new()).collect());
    for out in to.iter_mut() {
        for arrive in from.iter_mut() {
            let (tx, rx) = std::sync::mpsc::channel();
            out.push(tx);
            arrive.push(rx);
        }
    }
    let (owners, alone) = (&owners, &alone[..]);
    let work = move |d: usize, to, from| -> SplitResult<Given<'g>> {
        let st = prepare(g, inputs, None, Some(0), false)?;
        let mut w = Device { g, trace, owners: owners.clone(), alone, d, st, to, from, forward: vec![0; nd], backward: vec![0; nd], uncounted: 0, deliver, sent: vec![std::cell::Cell::new(0); nd] };
        w.keep_own();
        w.compute()?;
        let squares = w.errors(targets, count);
        if guarantee == TrainGuarantee::Deterministic {
            let any = g.values.iter().map(|value| vec![0; value.len().div_ceil(64)]).collect();
            w.st.sink = Some(Box::new(Sink { me: d as u32, owners: owners.clone(), i: 0, log: None, any }));
        }
        for k in (0..g.nodes.len()).rev() {
            w.node_back(k, guarantee)?;
        }
        if guarantee == TrainGuarantee::Deterministic {
            g.params.iter().try_for_each(|&v| w.gather(v))?;
        }
        let gradients = g.params.iter().map(|&v| std::mem::replace(&mut w.st.grad[v], Held::NONE)).collect();
        Ok((squares, gradients, w.forward, w.backward, w.uncounted))
    };
    let results: Vec<SplitResult<_>> = std::thread::scope(|scope| {
        let threads: Vec<_> = to.into_iter().zip(from).enumerate().map(|(d, (to, from))| scope.spawn(move || work(d, to, from))).collect();
        threads.into_iter().map(|t| t.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
    });
    if let Some(e) = results.iter().filter_map(|r| r.as_ref().err()).min_by_key(|e| e.message.contains(GONE)) {
        return Err(e.clone());
    }
    let f = g.format;
    let mut squares = Vec::new();
    let mut all: Vec<Held<'g>> = g.params.iter().map(|&v| Held::zeros(f, &g.values[v])).collect();
    let mut sent = Sent { devices: nd, forward_bytes: Vec::new(), backward_bytes: Vec::new(), uncounted: 0 };
    for (d, (of, gradients, forward, backward, uncounted)) in results.into_iter().map(|r| r.expect("no error")).enumerate() {
        squares.extend(of);
        for ((&v, to), from) in g.params.iter().zip(&mut all).zip(gradients) {
            // (device 0 also has the numbers that are nobody's)
            if d == 0 {
                *to = from;
            } else {
                let own = &trace.home[v][d];
                to.give(own, &from.taken(own));
            }
        }
        sent.forward_bytes.extend(forward);
        sent.backward_bytes.extend(backward);
        sent.uncounted += uncounted;
    }
    squares.sort_by_key(|x| (x.0, x.1));
    let loss = squares.into_iter().fold(0.0, |sum, x| f.a(sum, x.2));
    let loss = f.d(loss, count as f64);
    #[cfg(test)]
    let loss = crate::planted::off(crate::planted::Fault::LossOfTheParts, loss);
    #[cfg(test)]
    if let Some(first) = all.first_mut() {
        first.set(0, crate::planted::off(crate::planted::Fault::GradientOfTheParts, first.get(0)));
    }
    Ok((loss, all, sent))
}

/// The most memory that [`fits`] lets the devices of a divided step take together.
const MOST_BYTES: u64 = 12 << 30;

/// Whether a divided step on `devices` devices is small enough to be taken on one computer: every device has room for all
/// values, parameters and gradients (and touches those it has a part in).
pub(crate) fn fits(g: &OpGraph, devices: usize) -> bool {
    let numbers: u64 = g.values.iter().map(|value| value.len() as u64 * match value.kind {
        Kind::Const { param: true, .. } => 2,
        Kind::View(_) => 0,
        _ => 1,
    }).sum();
    numbers.saturating_mul(g.format.bytes()).saturating_mul(devices as u64) <= MOST_BYTES
}

/// [`super::advance`] with every device by itself. The update of a number needs its own gradient and its own state only,
/// and is made for all devices in one place: no device sends updated parameters here, [`super::SplitStep`] only counts them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn advance_apart(g: &OpGraph, devices: Devices<'_>, inputs: &[Tensor], targets: &[Tensor], rate: f64, hyper: &crate::train::Hyper, kept: &mut Kept, guarantee: TrainGuarantee) -> SplitResult<(Advance, Sent)> {
    let (rule, powers) = crate::train::Rule::new(kept.optimizer, g.format, rate, hyper, kept.powers)?;
    kept.powers = powers;
    let trace = trace_for(g, devices, Some(inputs))?;
    let (loss, gradients, sent) = gradients(g, &trace, inputs, targets, guarantee, None)?;
    let mut st = prepare(g, inputs, None, Some(0), false)?;
    g.params.iter().zip(gradients).for_each(|(&v, x)| st.grad[v] = x);
    let mut ending = Ending { rule, kept, to: Storage::Memory, against: None, first: vec![0; g.params.len()], all: g.params.iter().map(|_| None).collect() };
    Ok((ending.end(&mut st, loss)?, sent))
}

/// [`super::sgd_step_split_in`] with every device by itself, in one segment.
pub fn sgd_step_apart<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64, guarantee: TrainGuarantee) -> SplitResult<(Step, Sent)> {
    sgd_step_apart_delivering(g, device_of_point, inputs, targets, rate, guarantee, None)
}

/// [`sgd_step_apart`] with every message, forward and backward, in the hands of `deliver`. The update sends nothing: it is made in one place.
pub fn sgd_step_apart_delivering<'a>(g: &OpGraph, device_of_point: impl Into<Devices<'a>>, inputs: &[Tensor], targets: &[Tensor], rate: f64, guarantee: TrainGuarantee, deliver: Option<Deliver<'_>>) -> SplitResult<(Step, Sent)> {
    let trace = trace_for(g, device_of_point.into(), Some(inputs))?;
    let (loss, gradients, sent) = gradients(g, &trace, inputs, targets, guarantee, deliver)?;
    let mut st = prepare(g, inputs, None, Some(0), false)?;
    g.params.iter().zip(gradients).for_each(|(&v, x)| st.grad[v] = x);
    Ok((finish(&mut st, rate, loss), sent))
}
