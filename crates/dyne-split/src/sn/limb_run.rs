//! A converted controller of a body in the realtime mode (issue #561, REQ-EX-2, REQ-OPS-1, REQ-HEAL-1 and -4): messages that are
//! late or lost, and devices that stop while the body moves. `dyne run out/ --serve` runs it for a plan of that mode.
//!
//! One use of the model is one step. Its messages are those of [`crate::sn::limb_net`]: a summary per part of the body, a
//! correction per part, and per round what each part sends to those it is joined to. Nobody waits: a part takes the newest of each
//! that has reached its device, and zeros in place of one that never came. Values of an earlier use stand in for the
//! same message of a later one, of the same round. The global model answers in every step, once it has had a summary of every part.
//!
//! **When a message arrives.** It leaves after its sender's computation and takes the way's latency, `L` steps together. If `L` is a
//! step or more, it is used `floor(L)` steps later. Below that the exchanges of one use follow each other within the
//! step: the `k`-th of them (summary, correction, rounds) is in time if `k` latencies fit into the step, and a step late otherwise.
//!
//! **What is recorded** is, for every value a part used, the step it was sent at. The same values follow from that and the inputs, so
//! a record needs no message contents, and its replay ([`Stepper::replay_own`]) computes with the function the run used.
//!
//! **Taking over.** The weights belong to the parts of the body, so a lost device's parts move without training, each to the
//! device that then has the least work for its speed. The others stay where they are. The inputs of a part are measured, and its outputs
//! used, at the body: that another device reaches them is an assumption, which has to be asked for (`sensors_from_other_devices` in the runtime file).
//!
//! Written by an AI assistant (Claude Code), 2026-12-31.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::prelude::v1::*;
use std::rc::Rc;
use std::{format, vec};

use crate::error::{SplitError, SplitResult};
use crate::exec::ExchangeTable;
use crate::heal_run::{Around, Own, Stepper, Way};
use crate::rational::Rational;
use crate::record::StepRecord;
use crate::sn::limb_net::{add, Net, Shape};

/// What is sent: a part's summary, its correction, or its message of a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum What {
    Summary,
    Correction,
    Round(usize),
}

/// The messages of one kind and one part of the body on the way to one device, and the step of the newest that is there.
#[derive(Clone, Debug, Default)]
struct Channel {
    newest: Option<u64>,
    /// `(arrives at, sent at)`.
    under_way: Vec<(u64, u64)>,
}

/// What one step sent, kept as long as it can still be used.
#[derive(Clone, Debug, Default)]
struct Values {
    summary: Vec<Vec<f32>>,
    /// All corrections, one after the other; empty if the global model did not answer.
    corrections: Vec<f32>,
    rounds: Vec<Vec<Vec<f32>>>,
}

/// What the run counts and what the outputs are, seen from outside while [`Controller`] is with the run.
#[derive(Clone, Debug, Default)]
pub struct Counts {
    /// Uses of a value that was sent at an earlier step, and of zeros because nothing had come yet.
    pub stale_values_used: u64,
    pub zeros_used: u64,
    pub lost_messages: u64,
    /// How many steps back a value under way can have been sent.
    pub lag: u64,
}

#[derive(Default)]
struct Inner {
    /// The inputs of the step that is due, part of the body by part.
    x: Vec<f32>,
    channels: BTreeMap<(What, usize, String), Channel>,
    sent: BTreeMap<u64, Values>,
    counts: Counts,
}

/// The converted model as a computation of [`crate::heal_run::HealRun`]: a unit is a part of the body, its state the outputs.
#[derive(Clone)]
pub struct Controller {
    net: Rc<Net>,
    step_s: Rational,
    /// Every message is lost with this probability, decided by the seed, the message and the step.
    drops: (f64, u64),
    inner: Rc<RefCell<Inner>>,
}

/// Every value used in one step, in a fixed order whatever the devices: per round and part the messages of the parts it is joined to, then the
/// corrections, then the summaries the global model used.
fn uses(s: &Shape) -> impl Iterator<Item = (What, usize, Option<usize>)> + '_ {
    let n = s.parts();
    let rounds = (0..s.rounds).flat_map(move |r| (0..n).flat_map(move |p| s.joined[p].iter().map(move |&q| (What::Round(r), q, Some(p)))));
    let with_global = if s.has_global { n } else { 0 };
    rounds.chain((0..with_global).map(|p| (What::Correction, p, Some(p)))).chain((0..with_global).map(|p| (What::Summary, p, None)))
}

/// Which exchange of one use a message belongs to, counted from 1.
fn exchange(what: What, has_global: bool) -> u64 {
    match what {
        What::Summary | What::Round(0) => 1,
        What::Correction => 2,
        What::Round(r) => r as u64 + 1 + u64::from(has_global),
    }
}

/// How many steps after the one it is sent for a message can be used (the module's description).
fn steps_late((delay, compute): Way, exchange: u64) -> u64 {
    let whole = |x: Option<Rational>| x.map_or(u64::MAX, |x| u64::try_from(x.num() / x.den()).unwrap_or(u64::MAX));
    match whole(delay.checked_add(compute)) {
        0 => whole(delay.checked_mul(Rational::from_int(exchange)).and_then(|d| d.checked_add(compute))).min(1),
        steps => steps,
    }
}

/// A number from 0 to 1 that follows from the seed, the message and the step (splitmix64).
fn drawn(seed: u64, message: [u64; 3], step: u64) -> f64 {
    let mut z = message.iter().chain([&step]).fold(seed, |z, x| (z ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

impl Controller {
    /// `step_s`: the time one use stands for.
    pub fn new(net: Net, step_s: Rational, drops: (f64, u64)) -> Controller {
        Controller { net: Rc::new(net), step_s, drops, inner: Rc::default() }
    }

    pub fn counts(&self) -> Counts {
        self.inner.borrow().counts.clone()
    }

    /// The numbers of a state in the order of the parts, without what fills up its rows.
    pub fn outputs(&self, state: &[f64]) -> Vec<f32> {
        let w = self.width();
        self.net.shape.outputs.iter().enumerate().flat_map(|(p, &n)| state[p * w..p * w + n].iter().map(|&v| v as f32)).collect()
    }

    /// Sends this step's messages, lets those arrive that are due, and says which step every used value is of.
    fn exchanged(&self, step: u64, around: &Around<'_>) -> Vec<Option<u64>> {
        let (s, inner) = (&self.net.shape, &mut *self.inner.borrow_mut());
        let device = |k: usize| around.plan.parts[k].device.as_str();
        let global = around.plan.global.as_ref().map(|g| g.device.as_str());
        let part_of = &around.table.part;
        let live = |p: usize| !around.stands[part_of[p]];
        // a device keeps what it received as long as it is there and computes what uses it
        let needed: BTreeSet<(What, usize, &str)> = uses(s)
            .filter_map(|(what, of, by)| match by {
                Some(p) => live(p).then(|| (what, of, device(part_of[p]))),
                None => global.filter(|_| around.global_there).map(|g| (what, of, g)),
            })
            .collect();
        inner.channels.retain(|(what, of, to), _| needed.contains(&(*what, *of, to.as_str())));
        // what is under way arrives, whatever has become of its sender
        for channel in inner.channels.values_mut() {
            channel.newest = channel.newest.max(channel.under_way.iter().filter(|m| m.0 <= step).map(|m| m.1).max());
            channel.under_way.retain(|m| m.0 > step);
        }
        let (drops, counts) = (self.drops, &mut inner.counts);
        let mut send = |what: What, of: usize, to: usize, way: Option<Way>, channels: &mut BTreeMap<(What, usize, String), Channel>| {
            let name = if to < around.stands.len() { device(to) } else { global.expect("it is there") };
            let channel = channels.entry((what, of, name.to_string())).or_default();
            match way {
                None => channel.newest = Some(step),
                Some(way) => {
                    let late = steps_late(way, exchange(what, s.has_global));
                    counts.lag = counts.lag.max(late.min(1 << 20));
                    let kind = match what { What::Summary => 0, What::Correction => 1, What::Round(r) => 2 + r as u64 };
                    if drops.0 > 0.0 && drawn(drops.1, [kind, of as u64, to as u64], step) < drops.0 {
                        counts.lost_messages += 1;
                    } else if late == 0 {
                        channel.newest = Some(step);
                    } else {
                        channel.under_way.push((step.saturating_add(late), step));
                    }
                }
            }
        };
        let mut sent = BTreeSet::new();
        let sends = |k: usize| around.sends[k];
        for (what, q, p) in uses(s).filter(|u| matches!(u.0, What::Round(_))) {
            let (from, to) = (part_of[q], part_of[p.expect("a round's message goes to a part")]);
            if from == to {
                if live(q) {
                    send(what, q, to, None, &mut inner.channels);
                }
            } else if sends(from) && sends(to) && sent.insert((what, q, to)) {
                // (one message serves all parts of the body on that device)
                let way = around.table.flows.iter().position(|f| (f.from, f.to) == (from, to)).map(|i| around.ways[i]);
                if let Some(way) = way {
                    send(what, q, to, Some(way), &mut inner.channels);
                }
            }
        }
        let on_it = |k: usize| global == Some(device(k));
        let newest = |channels: &BTreeMap<(What, usize, String), Channel>, what: What, of: usize, on: &str| channels.get(&(what, of, on.to_string())).and_then(|c| c.newest);
        if let (true, true, Some(g)) = (s.has_global, around.global_there, global) {
            let all = around.stands.len();
            for p in (0..s.parts()).filter(|&p| live(p) && (on_it(part_of[p]) || sends(part_of[p]))) {
                send(What::Summary, p, all, (!on_it(part_of[p])).then(|| around.global_ways[part_of[p]][0]), &mut inner.channels);
            }
            let answered = (0..s.parts()).all(|p| newest(&inner.channels, What::Summary, p, g).is_some());
            for p in (0..s.parts()).filter(|&p| answered && live(p) && (on_it(part_of[p]) || sends(part_of[p]))) {
                send(What::Correction, p, part_of[p], (!on_it(part_of[p])).then(|| around.global_ways[part_of[p]][1]), &mut inner.channels);
            }
        }
        uses(s)
            .map(|(what, of, by)| match by {
                Some(p) => live(p).then(|| newest(&inner.channels, what, of, device(part_of[p]))).flatten(),
                None => global.and_then(|g| newest(&inner.channels, what, of, g)),
            })
            .collect()
    }

    /// One use of the model with the inputs that were taken in: `used` says which step every value is of ([`uses`]), and `idle` which parts of
    /// the body are not computed. The outputs of the others go into `state`.
    fn compute(&self, step: u64, idle: &dyn Fn(usize) -> bool, used: &[Option<u64>], state: &mut [f64]) -> SplitResult<()> {
        let (net, s, inner) = (&*self.net, &self.net.shape, &mut *self.inner.borrow_mut());
        let (n, w, k) = (s.parts(), self.width(), s.summary);
        let wrong = |why: &str| SplitError::bad_input("record", format!("step {step}: {why}"));
        if inner.x.len() != s.inputs.iter().sum::<usize>() || used.len() != uses(s).count() {
            return Err(wrong("its inputs or the values it used are not those of this model"));
        }
        let starts: Vec<usize> = s.inputs.iter().scan(0, |at, &c| Some(std::mem::replace(at, *at + c))).collect();
        let live: Vec<bool> = (0..n).map(|p| !idle(p)).collect();
        let mut h: Vec<Vec<f32>> = (0..n).map(|p| if live[p] { net.encode(p, &inner.x[starts[p]..starts[p] + s.inputs[p]]) } else { Vec::new() }).collect();
        inner.sent.insert(step, Values { summary: (0..n).map(|p| if live[p] { net.summary(p, &h[p]) } else { Vec::new() }).collect(), corrections: Vec::new(), rounds: Vec::new() });
        fn given(step: u64, list: Option<&Vec<f32>>) -> SplitResult<&Vec<f32>> {
            list.filter(|v| !v.is_empty()).ok_or_else(|| SplitError::bad_input("record", format!("step {step}: a value it used was never sent, or too long ago")))
        }
        let (messages, rest) = used.split_at(uses(s).filter(|u| matches!(u.0, What::Round(_))).count());
        let (corrections, summaries) = rest.split_at(rest.len() / 2);
        if s.has_global && summaries.iter().all(Option::is_some) {
            let mut all = Vec::with_capacity(n * k);
            for (p, at) in summaries.iter().enumerate() {
                all.extend(given(step, at.and_then(|at| inner.sent.get(&at)).map(|v| &v.summary[p]))?);
            }
            inner.sent.get_mut(&step).expect("just put there").corrections = net.corrections(&all);
        }
        let mut messages = messages.iter();
        for r in 0..s.rounds {
            let m = (0..n).map(|p| if live[p] { net.message(p, r, &h[p]) } else { Vec::new() }).collect();
            inner.sent.get_mut(&step).expect("just put there").rounds.push(m);
            for p in 0..n {
                let mut sum = vec![0.0f32; s.message];
                for &q in &s.joined[p] {
                    if let Some(at) = messages.next().copied().flatten().filter(|_| live[p]) {
                        add(&mut sum, given(step, inner.sent.get(&at).and_then(|v| v.rounds.get(r)).map(|m| &m[q]))?);
                    }
                }
                if live[p] {
                    let g = match corrections.get(p).copied().flatten() {
                        Some(at) => given(step, inner.sent.get(&at).map(|v| &v.corrections))?[p * k..(p + 1) * k].to_vec(),
                        None => vec![0.0; k],
                    };
                    net.update(p, r, &mut h[p], &sum, &g);
                }
            }
        }
        for p in (0..n).filter(|&p| live[p]) {
            net.output(p, &h[p]).into_iter().enumerate().for_each(|(e, v)| state[p * w + e] = f64::from(v));
        }
        // what was used now can be used again, and what is under way comes later
        let (kept, lag) = (used.iter().flatten().copied().collect::<BTreeSet<u64>>(), inner.counts.lag);
        inner.sent.retain(|at, _| at.saturating_add(lag) >= step || kept.contains(at));
        Ok(())
    }

    /// For a replay: how far back a value can come from.
    pub fn with_lag(self, lag: u64) -> Controller {
        self.inner.borrow_mut().counts.lag = lag;
        self
    }
}

impl Stepper for Controller {
    fn units(&self) -> usize {
        self.net.shape.parts()
    }
    fn width(&self) -> usize {
        self.net.shape.outputs.iter().copied().max().unwrap_or(0).max(1)
    }
    fn initial(&self) -> Vec<f64> {
        vec![0.0; self.units() * self.width()]
    }
    fn round(&self, value: f64) -> f64 {
        f64::from(value as f32)
    }
    fn bits(&self) -> u32 {
        32
    }
    fn flip(&self, value: f64, bit: u32) -> f64 {
        f64::from(f32::from_bits((value as f32).to_bits() ^ (1 << (bit % 32))))
    }
    fn stateless(&self) -> bool {
        true
    }
    fn step_seconds(&self) -> Option<Rational> {
        Some(self.step_s)
    }
    fn step(&self, _step: u64, _state: &[f64], _table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        Err(SplitError::mode_unsupported("exact", "a converted controller under self-healing runs in the realtime mode"))
    }
    fn take_inputs(&self, inputs: &[(usize, f64)]) -> bool {
        self.inner.borrow_mut().x = inputs.iter().map(|x| x.1 as f32).collect();
        true
    }
    fn step_own(&self, step: u64, state: &[f64], around: &Around<'_>) -> Option<Result<Own, SplitError>> {
        let used = self.exchanged(step, around);
        let part_of = &around.table.part;
        let mut after = state.to_vec();
        if let Err(e) = self.compute(step, &|p| around.stands[part_of[p]], &used, &mut after) {
            return Some(Err(e));
        }
        let mut older = vec![false; around.stands.len()];
        // (without a summary of every part the global model does not answer)
        let answered = around.global_there && uses(&self.net.shape).zip(&used).all(|((what, ..), at)| what != What::Summary || at.is_some());
        let counts = &mut self.inner.borrow_mut().counts;
        for ((_, _, by), at) in uses(&self.net.shape).zip(&used) {
            let computed = by.map_or(answered, |p| !around.stands[part_of[p]]);
            if computed && *at != Some(step) {
                *(if at.is_some() { &mut counts.stale_values_used } else { &mut counts.zeros_used }) += 1;
                if let Some(p) = by {
                    older[part_of[p]] = true;
                }
            }
        }
        Some(Ok(Own { after, used, older, corrected: answered && self.net.shape.has_global }))
    }
    fn replay_own(&self, st: &StepRecord, state: &[f64]) -> Option<Result<Vec<f64>, SplitError>> {
        self.take_inputs(&st.inputs);
        let mut after = state.to_vec();
        Some(self.compute(st.step, &|p| st.frozen.contains(&p), &st.arrivals, &mut after).map(|()| after))
    }
}
