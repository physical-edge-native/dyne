//! The global model of a structure made only of physics solvers: it balances what neighbouring parts exchange (issue
//! #603).
//!
//! Solvers of heat, flow or airflow reach only their neighbours in a step, and in the synchronous mode the split run
//! has the bits of one device. In the real-time mode nobody waits: two neighbours can work out the flow over their
//! common border from values of different steps, and one then gives away another amount than the other gets. Neither
//! can see it, and nothing ever brings the missing amount back. The global model can: it is told by both.
//!
//! - **Summary**: every `every` steps a part sends, for each neighbour, the **sum since the start** of what flowed
//!   over their border as the part itself reckoned it, and the total, the least and the largest of its values.
//! - **Correction**: for every two neighbours the two sums, of the same step, are subtracted. The difference was created
//!   or lost between them, and half of it is owed to each. A part is sent **all it was ever owed**, and adds what is new
//!   of it to its cells, in equal shares.
//!
//! **In the synchronous mode nothing changes.** Both sides then reckon with the same numbers in the same order, so the
//! two sums have the same bits, the difference is zero, and zero is not added (adding it could turn −0 into +0). A
//! difference that is not zero means that a message was damaged or a part is wrong.
//!
//! **Lost messages.** Both messages hold sums since the start, so a lost one is made good by the next, and nothing is
//! corrected twice. An exchange of two parts that is lost for good shows in their sums like a late one, and is balanced.
//! What is still missing at the end of a run is what flowed after the last correction that arrived.
//!
//! **Loss of the global model's device.** The global model keeps nothing that the next summaries do not bring again. While
//! there is none the parts go on, uncorrected; another device that takes over goes on with the next summaries, and
//! corrects what was missed in between.
//!
//! It balances totals. It does not make the real-time mode stable: waves with late messages gain energy at the borders,
//! with it and without.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::realtime_run::{Channel, SummaryWay};

/// `plan.global.kind` of this global model.
pub const KIND: &str = "flux_balance";

/// The steps between two summaries unless the setting `balance_every` says another number.
pub const EVERY: u64 = 50;

/// What a summary holds besides one number per neighbour: the total, the least and the largest value of the part.
pub const WATCHED: u64 = 3;

/// The most summaries of one part the global model keeps while it waits for its neighbours' of the same step.
const KEPT: usize = 64;

/// What is balanced for the equation `kind`, and whether its run can grow without bound when messages are late. `None`:
/// this global model is not offered for it.
pub fn quantity_of(kind: &str) -> Option<(&'static str, bool)> {
    Some(match kind {
        "heat" => ("heat", false),
        "advection_upwind" => ("what the flow carries", false),
        "lbm" => ("the mass of the air", false),
        // (no sum of the values themselves is conserved: the sum of their changes is)
        "wave" | "vibration" => ("momentum", true),
        _ => return None,
    })
}

/// How the parts and the global model exchange messages.
pub struct BalanceOptions<'a> {
    /// The steps between two summaries, at least 1.
    pub every: u64,
    /// `arrival(part, way, step)`: the step at which the message sent at `step` is used (not before it), or `None` if it
    /// is lost.
    pub arrival: &'a dyn Fn(usize, SummaryWay, u64) -> Option<u64>,
}

/// What a part and the global model exchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exchanges {
    pub summaries: u64,
    pub corrections: u64,
    /// Of both.
    pub late: u64,
    pub lost: u64,
}

/// What the global model knows of the whole: the sum, the least and the largest of all values, as the parts last said.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    /// The oldest of the steps the parts spoke of.
    pub step: u64,
    pub total: f64,
    pub least: f64,
    pub largest: f64,
}

/// The sums of the parts, the messages on their way, and what came of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Balance {
    /// Neighbouring parts, the lower number first, in increasing order.
    pairs: Vec<(usize, usize)>,
    /// Per pair: what the first got from the second since the start, as the first and as the second reckoned it.
    sums: Vec<[f64; 2]>,
    cells: Vec<usize>,
    /// Per part: summaries on their way, and those that have arrived and are still of use, by step.
    up: Vec<Vec<(u64, u64, Vec<f64>)>>,
    heard: Vec<BTreeMap<u64, Vec<f64>>>,
    down: Vec<Channel>,
    /// Per part: what it was given back since the start.
    given: Vec<f64>,
    /// Per part.
    pub exchanges: Vec<Exchanges>,
    /// The largest amount, over the parts and the steps, by which the values of a part's cells were changed.
    pub largest_correction: f64,
}

impl Balance {
    pub fn new(table: &ExchangeTable) -> Balance {
        let mut pairs: Vec<(usize, usize)> = table.flows.iter().filter(|f| f.from != f.to).map(|f| (f.from.min(f.to), f.from.max(f.to))).collect();
        pairs.sort_unstable();
        pairs.dedup();
        let mut cells = vec![0; table.parts];
        table.part.iter().for_each(|&p| cells[p] += 1);
        Balance {
            sums: vec![[0.0; 2]; pairs.len()],
            pairs,
            cells,
            up: vec![Vec::new(); table.parts],
            heard: vec![BTreeMap::new(); table.parts],
            down: vec![Channel { pending: Vec::new(), latest: None }; table.parts],
            given: vec![0.0; table.parts],
            exchanges: vec![Exchanges::default(); table.parts],
            largest_correction: 0.0,
        }
    }

    /// Something flowed between `to` and `from`: `to` reckons it got `got`, `from` that it gave `gave`. Every step the
    /// same borders come in the same order.
    pub(crate) fn flowed(&mut self, to: usize, from: usize, got: f64, gave: f64) {
        let Ok(k) = self.pairs.binary_search(&(to.min(from), to.max(from))) else { return };
        let of = &mut self.sums[k];
        if to < from {
            *of = [of[0] + got, of[1] + gave];
        } else {
            *of = [of[0] - gave, of[1] - got];
        }
    }

    /// The pairs `part` is in, in order: the numbers of its summary.
    fn of(&self, part: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.pairs.len()).filter(move |&k| self.pairs[k].0 == part || self.pairs[k].1 == part)
    }

    /// The exchange with the global model before step `step`, with the sums of the steps before it. Gives for every part
    /// what to add to each of its cells; `None` for nothing. `watch(part)`: the total, the least and the largest of its
    /// values.
    pub(crate) fn exchange(&mut self, options: &BalanceOptions<'_>, step: u64, watch: &dyn Fn(usize) -> [f64; 3]) -> Result<Vec<Option<f64>>, SplitError> {
        let parts = self.cells.len();
        let due = step % options.every.max(1) == 0;
        let sent = |part: usize, way: SummaryWay, of: &mut Exchanges| -> Result<Option<u64>, SplitError> {
            let at = (options.arrival)(part, way, step);
            match at {
                Some(a) if a < step => return Err(SplitError::bad_input("arrival", format!("a message sent for step {step} cannot arrive at step {a}"))),
                Some(a) => of.late += u64::from(a > step),
                None => of.lost += 1,
            }
            Ok(at)
        };
        for p in 0..parts {
            if due {
                let text: Vec<f64> = self.of(p).map(|k| self.sums[k][usize::from(self.pairs[k].1 == p)]).chain(watch(p)).collect();
                self.exchanges[p].summaries += 1;
                if let Some(at) = sent(p, SummaryWay::Up, &mut self.exchanges[p])? {
                    self.up[p].push((at, step, text));
                }
            }
            let (now, later) = core::mem::take(&mut self.up[p]).into_iter().partition(|m| m.0 <= step);
            self.up[p] = later;
            let now: Vec<_> = now;
            self.heard[p].extend(now.into_iter().map(|(_, s, text)| (s, text)));
        }
        if due {
            // per pair, the newest step both have spoken of; half of what does not agree is owed to each
            let mut owed: Vec<Option<f64>> = vec![Some(0.0); parts];
            let mut needed = vec![u64::MAX; parts];
            for (k, &(a, b)) in self.pairs.iter().enumerate() {
                let common = self.heard[a].keys().rev().find(|s| self.heard[b].contains_key(s)).copied();
                let Some(s) = common else {
                    // nothing is known of this border: then nothing is said to the two, and what they were given stays
                    (owed[a], owed[b]) = (None, None);
                    (needed[a], needed[b]) = (0, 0);
                    continue;
                };
                let said = |p: usize| self.heard[p][&s][self.of(p).position(|x| x == k).expect("a pair is in the summaries of its two parts")];
                let half = 0.5 * (said(b) - said(a));
                for p in [a, b] {
                    owed[p] = owed[p].map(|x| x + half);
                    needed[p] = needed[p].min(s);
                }
            }
            for p in 0..parts {
                // (older summaries than the newest common ones are of no use any more)
                let newest = self.heard[p].keys().next_back().copied().unwrap_or(0);
                self.heard[p] = self.heard[p].split_off(&needed[p].min(newest));
                while self.heard[p].len() > KEPT {
                    self.heard[p].pop_first();
                }
                let Some(owed) = owed[p].filter(|_| !self.heard[p].is_empty()) else { continue };
                self.exchanges[p].corrections += 1;
                if let Some(at) = sent(p, SummaryWay::Down, &mut self.exchanges[p])? {
                    self.down[p].pending.push((at, step, vec![owed]));
                }
            }
        }
        Ok((0..parts)
            .map(|p| {
                self.down[p].deliver(step);
                let owed = self.down[p].latest.as_ref().map_or(0.0, |(_, x)| x[0]);
                let new = owed - self.given[p];
                if new == 0.0 || self.cells[p] == 0 {
                    return None;
                }
                self.given[p] = owed;
                let share = new / self.cells[p] as f64;
                self.largest_correction = if share.abs() > self.largest_correction || share.is_nan() { share.abs() } else { self.largest_correction };
                Some(share)
            })
            .collect())
    }

    /// What the global model sees of the whole; `None` until every part has spoken.
    pub fn seen(&self) -> Option<Seen> {
        let mut all = Seen { step: u64::MAX, total: 0.0, least: f64::INFINITY, largest: f64::NEG_INFINITY };
        for heard in &self.heard {
            let (step, text) = heard.iter().next_back()?;
            let [total, least, largest] = text[text.len() - WATCHED as usize..] else { return None };
            all = Seen { step: all.step.min(*step), total: all.total + total, least: all.least.min(least), largest: all.largest.max(largest) };
        }
        (all.step < u64::MAX).then_some(all)
    }
}

/// The numbers a part with `neighbours` neighbours sends and is sent at one exchange.
pub fn numbers(neighbours: u64) -> (u64, u64) {
    (neighbours + WATCHED, 1)
}

/// The total, the least and the largest of some values.
pub(crate) fn watched(values: impl Iterator<Item = f64>) -> [f64; 3] {
    values.fold([0.0, f64::INFINITY, f64::NEG_INFINITY], |[t, a, b], x| [t + x, a.min(x), b.max(x)])
}
