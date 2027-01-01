//! Messages that are late or lost, for a converted model in the real-time mode (issue #590).
//!
//! In every use of a converted model a device gets the same messages in the same order. So a message is known by its sender,
//! its receiver and its number, and the computation of a device needs no change: where it takes a message from the network,
//! it gives it to its [`Mailboxes`] and gets back **the newest message with that number that has arrived**. With every message in
//! time that is the message itself, and the run is the synchronous run.
//!
//! - One use is one step. The first use is a synchronous one: everybody waits once, so that every mailbox has one of each message.
//! - A message leaves after its sender's computation and takes the way's latency, `L` steps together. If `L` is a step or more,
//!   it can be used `floor(L)` steps later. Below that the exchanges of one use follow each other within the step: the `k`-th is
//!   in time if the computation and `k` latencies fit into the step, and a step late otherwise.
//! - A lost message (drawn from the seed, the message and the step) does not come and is not sent again.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::prelude::v1::*;
use std::sync::Mutex;

use crate::rational::Rational;

/// The time a way takes and the time its sender computes, both in steps.
pub type Way = (Rational, Rational);

/// Which message of a use: its number among those from one sender to one receiver, and the exchange it belongs to, counted from
/// 1 in the order in which the exchanges of a use follow each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Which {
    pub number: u32,
    pub exchange: u64,
}

/// What was counted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Messages sent, those that were lost, and the uses of an older message than the one of the step.
    pub sent: u64,
    pub lost: u64,
    pub older: u64,
    /// The largest age of a message that was used, in steps.
    pub oldest: u64,
}

/// The messages of one number from one sender to one receiver.
#[derive(Clone, Debug)]
struct Slot<T> {
    /// The newest that is there, and the step it was sent at.
    newest: (u64, Vec<T>),
    /// `(arrives at, sent at, the numbers)`.
    under_way: Vec<(u64, u64, Vec<T>)>,
}

/// The mailboxes of one receiver.
#[derive(Clone, Debug)]
struct Receiver<T> {
    slots: BTreeMap<(usize, u32), Slot<T>>,
    counts: Counts,
}

/// Which messages are lost.
#[derive(Clone, Debug, PartialEq)]
pub enum Loss {
    /// The share of all messages, drawn from the seed.
    Drawn { share: f64, seed: u64 },
    /// Those of the steps `first` to before `first + steps`: all of them, or only message `number` from one worker to
    /// another, `(from, to, number)`.
    InARow { first: u64, steps: u64, only: Option<(usize, usize, u32)> },
}

impl Loss {
    fn takes(&self, from: usize, to: usize, number: u32, step: u64) -> bool {
        match *self {
            Loss::Drawn { share, seed } => share > 0.0 && drawn(seed, [from as u64, to as u64, number.into()], step) < share,
            Loss::InARow { first, steps, only } => (first..first + steps).contains(&step) && only.is_none_or(|o| o == (from, to, number)),
        }
    }
}

/// The mailboxes of all workers (the small models, and last the global model). Every worker touches its own only, so the workers can
/// be threads, in any order.
#[derive(Debug)]
pub struct Mailboxes<T> {
    step: u64,
    /// `ways[from][to]`; `None`: on one device, always in time.
    ways: Vec<Vec<Option<Way>>>,
    loss: Loss,
    of: Vec<Mutex<Receiver<T>>>,
}

/// How many steps after the one it is sent for a message can be used (the module's description).
pub fn steps_late((delay, compute): Way, exchange: u64) -> u64 {
    let whole = |x: Option<Rational>| x.map_or(u64::MAX, |x| u64::try_from(x.num() / x.den()).unwrap_or(u64::MAX));
    match whole(delay.checked_add(compute)) {
        0 => whole(delay.checked_mul(Rational::from_int(exchange)).and_then(|d| d.checked_add(compute))).min(1),
        steps => steps,
    }
}

/// A number from 0 to 1 that follows from the seed, the message and the step (splitmix64).
pub fn drawn(seed: u64, message: [u64; 3], step: u64) -> f64 {
    let mut z = message.iter().chain([&step]).fold(seed, |z, x| (z ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

impl<T: Clone> Mailboxes<T> {
    /// Before the first use. `loss`: the share of the messages that is lost, drawn from `seed`.
    pub fn new(ways: Vec<Vec<Option<Way>>>, loss: f64, seed: u64) -> Mailboxes<T> {
        Mailboxes::losing(ways, Loss::Drawn { share: loss, seed })
    }

    /// The same with the messages that are lost given another way.
    pub fn losing(ways: Vec<Vec<Option<Way>>>, loss: Loss) -> Mailboxes<T> {
        let of = ways.iter().map(|_| Mutex::new(Receiver { slots: BTreeMap::new(), counts: Counts::default() })).collect();
        Mailboxes { step: 0, ways, loss, of }
    }

    /// The step of the use that is running, from 0.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// The use is over, the next one begins.
    pub fn next_step(&mut self) {
        self.step += 1;
    }

    /// `message` was sent from `from` to `to` in this step; the result is what `to` has of it now.
    pub fn exchange(&self, from: usize, to: usize, which: Which, message: Vec<T>) -> Vec<T> {
        let step = self.step;
        let mut guard = self.of[to].lock().unwrap_or_else(|e| e.into_inner());
        let Receiver { slots, counts } = &mut *guard;
        let Some(way) = self.ways[from][to] else { return message };
        counts.sent += 1;
        if step == 0 {
            slots.insert((from, which.number), Slot { newest: (0, message.clone()), under_way: Vec::new() });
            return message;
        }
        // (a message that the first use did not have is waited for as that use's are)
        let slot = slots.entry((from, which.number)).or_insert_with(|| Slot { newest: (step, message.clone()), under_way: Vec::new() });
        if self.loss.takes(from, to, which.number, step) {
            counts.lost += 1;
        } else {
            slot.under_way.push((step.saturating_add(steps_late(way, which.exchange)), step, message));
        }
        for (_, sent, numbers) in slot.under_way.extract_if(.., |m| m.0 <= step) {
            if sent > slot.newest.0 {
                slot.newest = (sent, numbers);
            }
        }
        let age = step - slot.newest.0;
        counts.older += u64::from(age > 0);
        counts.oldest = counts.oldest.max(age);
        slot.newest.1.clone()
    }

    /// The messages that there are, `(from, to, number)`, after the first use.
    pub fn messages(&self) -> Vec<(usize, usize, u32)> {
        let of = |to: usize| self.of[to].lock().unwrap_or_else(|e| e.into_inner()).slots.keys().map(|&(from, number)| (from, to, number)).collect::<Vec<_>>();
        (0..self.of.len()).flat_map(of).collect()
    }

    /// Whether every message used since `before` was counted was the one of its step.
    pub fn all_in_time_since(&self, before: &Counts) -> bool {
        self.counts().older == before.older
    }

    /// The counts of all workers together.
    pub fn counts(&self) -> Counts {
        let mut all = Counts::default();
        for r in &self.of {
            let c = &r.lock().unwrap_or_else(|e| e.into_inner()).counts;
            (all.sent, all.lost, all.older) = (all.sent + c.sent, all.lost + c.lost, all.older + c.older);
            all.oldest = all.oldest.max(c.oldest);
        }
        all
    }
}

/// Ways between `workers` workers that take `steps` steps each, for an experiment.
pub fn all_late(workers: usize, steps: u64) -> Vec<Vec<Option<Way>>> {
    let way = Some((Rational::from_int(steps), Rational::ZERO));
    (0..workers).map(|a| (0..workers).map(|b| way.filter(|_| a != b)).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;

    const FIRST: Which = Which { number: 0, exchange: 1 };

    fn received(ways: Vec<Vec<Option<Way>>>, loss: f64, steps: u64) -> (Vec<u64>, Counts) {
        let mut m = Mailboxes::new(ways, loss, 7);
        let got = (0..steps)
            .map(|s| {
                let got = m.exchange(0, 1, FIRST, vec![s])[0];
                m.next_step();
                got
            })
            .collect();
        (got, m.counts())
    }

    #[test]
    fn the_newest_message_that_has_arrived_is_used() {
        assert_eq!(received(all_late(2, 0), 0.0, 5).0, [0, 1, 2, 3, 4]);
        // the first use waits; then everything is two steps late
        let (got, counts) = received(all_late(2, 2), 0.0, 6);
        assert_eq!((got, counts), (vec![0, 0, 0, 1, 2, 3], Counts { sent: 6, lost: 0, older: 5, oldest: 2 }));
        // everything is lost after the first use
        assert_eq!(received(all_late(2, 0), 1.0, 4).0, [0, 0, 0, 0]);
        let (some, counts) = received(all_late(2, 0), 0.3, 1000);
        assert!(some.windows(2).all(|w| w[0] <= w[1]) && (200..400).contains(&counts.lost), "{counts:?}");
        assert_eq!(received(all_late(2, 0), 0.3, 1000).0, some);
        // on one device nothing is late or lost
        assert_eq!(received(vec![vec![None; 2]; 2], 1.0, 3), (vec![0, 1, 2], Counts::default()));
    }

    #[test]
    fn some_steps_in_a_row_can_be_lost() {
        let run = |only| -> Vec<[u64; 2]> {
            let mut m = Mailboxes::losing(all_late(2, 0), Loss::InARow { first: 2, steps: 2, only });
            let one = |s: u64| {
                let got = [0, 1].map(|number| m.exchange(0, 1, Which { number, exchange: 1 }, vec![s])[0]);
                m.next_step();
                got
            };
            let got = (0..5).map(one).collect();
            assert_eq!(m.messages(), [(0, 1, 0), (0, 1, 1)]);
            got
        };
        assert_eq!(run(None), [[0, 0], [1, 1], [1, 1], [1, 1], [4, 4]]);
        assert_eq!(run(Some((0, 1, 1))), [[0, 0], [1, 1], [2, 1], [3, 1], [4, 4]]);
    }

    #[test]
    fn later_exchanges_of_a_use_are_late_first() {
        let r = |n, d| Rational::new(n, d).unwrap();
        // a third of a step per way, and a quarter to compute: two exchanges fit into the step
        assert_eq!([1, 2, 3].map(|k| steps_late((r(1, 3), r(1, 4)), k)), [0, 0, 1]);
        assert_eq!([1, 9].map(|k| steps_late((r(5, 2), r(3, 4)), k)), [3, 3]);
        assert_eq!(steps_late((Rational::ZERO, r(1, 2)), 100), 0);
    }
}
