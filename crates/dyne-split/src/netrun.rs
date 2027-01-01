//! A split run over dyne-core's virtual network: message loss, delay, reordering and partitions (issue #397).
//!
//! [`run_virtnet`] carries out the same two phases per step as [`crate::exec::run`], but every message between
//! devices goes through a [`VirtNet`] in virtual time:
//!
//! - at the start of each step a device sends each device that needs its values one message, tagged with the step;
//! - the network decides each message's fate ([`VirtNet::transit`]). A lost message, by random loss or by a
//!   partition, is sent again after [`NetOptions::resend_us`], and every attempt draws again. A delivered one arrives
//!   after the latency plus a random jitter, so messages can **reorder**: a later step's message can arrive before an
//!   earlier one, and is kept until its step;
//! - a device computes step `s` once it has finished step `s − 1` and holds every value it needs for `s`. Computing
//!   takes no virtual time.
//!
//! Events are ordered by (virtual time, sequence number) and the network draws its random numbers in that order,
//! so a run is repeatable for a seed. Because every vertex's update reads the same values as in
//! [`crate::exec::run`], the result is the same bits however the messages travel; [`crate::pipeline::split_and_run`]
//! checks that against the unsplit run when [`crate::pipeline::Options::network`] is set.
//!
//! Resending after a fixed timeout stands in for an acknowledgement scheme; the acknowledgements themselves are not
//! modelled. Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-16.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::vec;
use std::vec::Vec;

use dyne_core::net::VirtNet;

use crate::exec::{ExchangeTable, ExecError, Measured, Run, VertexModel};
use crate::{Problem, Split};

/// The virtual network for a run: loss, latency, jitter, resend timeout and seed.
#[derive(Clone, Debug, PartialEq)]
pub struct NetOptions {
    /// Probability that one attempt to send a message is lost (0 <= loss < 1).
    pub loss: f64,
    /// Base one-way latency in microseconds.
    pub latency_us: u64,
    /// Jitter in microseconds: each delivered message waits a further uniform 0..=2·jitter.
    pub jitter_us: u64,
    /// A lost message is sent again after this many microseconds.
    pub resend_us: u64,
    /// Partitions `(k, start_us, end_us)`: during \[start, end) messages between devices below `k` and devices at or
    /// above `k` are lost (as in dyne-core).
    pub partitions: Vec<(usize, u64, u64)>,
    /// Seed of the network's random numbers.
    pub seed: u64,
}

impl NetOptions {
    /// A network with the given loss, latency and jitter, a resend timeout of twice the worst delay, no partitions
    /// and seed 1.
    pub fn new(loss: f64, latency_us: u64, jitter_us: u64) -> Self {
        NetOptions { loss, latency_us, jitter_us, resend_us: 2 * (latency_us + 2 * jitter_us).max(1), partitions: Vec::new(), seed: 1 }
    }
}

/// What the network did during a run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NetStats {
    /// Messages delivered (one per sending device, receiving device and step).
    pub delivered: u64,
    /// Attempts lost, by random loss or a partition.
    pub lost: u64,
    /// Attempts sent again after a loss (equal to `lost`: every lost attempt is sent again).
    pub resent: u64,
    /// Messages that arrived after a message of a later step on the same link.
    pub reordered: u64,
    /// Virtual time at which the last device finished its last step, in microseconds.
    pub finish_us: u64,
}

/// The result of [`run_virtnet`]: the run (as from [`crate::exec::run`]) and what the network did.
#[derive(Clone, Debug, PartialEq)]
pub struct NetRun {
    pub run: Run,
    pub stats: NetStats,
}

enum Event {
    /// An attempt to send the message of `from` for `step` to `to`.
    Send { from: usize, to: usize, step: u64, flow: usize },
    /// The message of `from` for `step` arrives at `to`.
    Arrive { from: usize, to: usize, step: u64, flow: usize },
}

/// Runs `model` on `problem` split by `split` for `steps` steps, every message between devices going through a
/// virtual network built from `net`. Gives the same [`Run`] as [`crate::exec::run`]. The exchange is that of
/// [`ExchangeTable::from_split`].
pub fn run_virtnet<M: VertexModel>(problem: &Problem, split: &Split, model: &M, steps: u64, net: &NetOptions) -> Result<NetRun, ExecError> {
    let table = ExchangeTable::from_split(problem, split)?;
    Ok(run_virtnet_table(problem, &table, model, steps, net)?.0)
}

/// [`run_virtnet`] following an exchange table (issue #561, REQ-EXC-2): each device sends exactly the table's
/// flows, each at its period and phase, keeps the last value it received of every vertex, and updates a vertex only
/// in the last step of each of its intervals. Also returns what was sent per flow (a message sent again after a
/// loss counts once). Gives the same values as [`crate::exec::run_table`].
pub fn run_virtnet_table<M: VertexModel>(
    problem: &Problem,
    table: &ExchangeTable,
    model: &M,
    steps: u64,
    net: &NetOptions,
) -> Result<(NetRun, Vec<Measured>), ExecError> {
    let n = problem.len();
    if table.part.len() != n || table.interval.len() != n || table.part.iter().any(|&p| p >= table.parts) || table.interval.contains(&0) {
        return Err(ExecError::Malformed);
    }
    if table.flows.iter().any(|f| {
        f.period_steps == 0 || f.phase_steps >= f.period_steps || f.from >= table.parts || f.to >= table.parts || f.units.iter().any(|&v| v >= n || table.part[v] != f.from)
    }) {
        return Err(ExecError::Malformed);
    }
    let nd = table.parts;
    let mut mine: Vec<Vec<usize>> = vec![Vec::new(); nd];
    for (v, &d) in table.part.iter().enumerate() {
        mine[d].push(v);
    }
    // the flows out of and into every device (indices into the table)
    let mut out_flows: Vec<Vec<usize>> = vec![Vec::new(); nd];
    let mut in_flows: Vec<Vec<usize>> = vec![Vec::new(); nd];
    for (k, f) in table.flows.iter().enumerate() {
        out_flows[f.from].push(k);
        in_flows[f.to].push(k);
    }
    let due = |k: usize, step: u64| step % table.flows[k].period_steps == table.flows[k].phase_steps;
    let mut measured: Vec<Measured> = table
        .flows
        .iter()
        .map(|f| Measured {
            interface: f.interface,
            from: f.from,
            to: f.to,
            bytes_per_exchange: table.flow_bytes(problem, f),
            values_per_exchange: f.units.len() as u64,
            exchanges: 0,
            period_steps: f.period_steps,
            bytes: 0,
        })
        .collect();
    let mut bytes_per_step = vec![0u64; steps as usize];
    // the last value each device received of every vertex
    let mut ghost: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nd];

    let mut vnet = VirtNet::new(net.loss, net.latency_us, net.jitter_us, net.partitions.clone(), net.seed);
    let mut state: Vec<BTreeMap<usize, M::State>> = mine.iter().map(|vs| vs.iter().map(|&v| (v, model.init(v))).collect()).collect();
    // the values each device sent for each step, kept until delivered (a resend sends the same values)
    let mut outbox: BTreeMap<(usize, usize, u64), Vec<(usize, f64)>> = BTreeMap::new();
    // what each device has received, by step
    let mut inbox: Vec<BTreeMap<u64, (usize, BTreeMap<usize, f64>)>> = vec![BTreeMap::new(); nd];
    let mut in_flight: BTreeMap<(usize, usize, u64), Vec<(usize, f64)>> = BTreeMap::new();
    let mut done = vec![0u64; nd]; // steps finished
    let mut newest_arrived: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    let mut stats = NetStats::default();
    let mut queue: BinaryHeap<Reverse<(u64, u64)>> = BinaryHeap::new();
    let mut events: BTreeMap<u64, Event> = BTreeMap::new();
    let mut seq = 0u64;
    let mut push = |queue: &mut BinaryHeap<Reverse<(u64, u64)>>, events: &mut BTreeMap<u64, Event>, t: u64, e: Event| {
        queue.push(Reverse((t, seq)));
        events.insert(seq, e);
        seq += 1;
    };
    let mut err: Option<ExecError> = None;

    // send step s's values of device d (its states after step s − 1) to every device that needs them
    macro_rules! send_step {
        ($d:expr, $s:expr, $t:expr) => {{
            let (d, s, t) = ($d, $s, $t);
            if s < steps {
                for &k in &out_flows[d] {
                    if !due(k, s) {
                        continue;
                    }
                    let to = table.flows[k].to;
                    let values: Vec<(usize, f64)> = table.flows[k].units.iter().map(|&v| (v, model.value(v, &state[d][&v]))).collect();
                    outbox.insert((k, d, s), values);
                    measured[k].exchanges += 1;
                    measured[k].bytes += measured[k].bytes_per_exchange;
                    bytes_per_step[s as usize] += measured[k].bytes_per_exchange;
                    push(&mut queue, &mut events, t, Event::Send { from: d, to, step: s, flow: k });
                }
            }
        }};
    }
    for d in 0..nd {
        send_step!(d, 0, 0);
    }
    // try to compute as many steps of device d as it can at time t
    macro_rules! advance {
        ($d:expr, $t:expr) => {{
            let (d, t) = ($d, $t);
            while done[d] < steps {
                let s = done[d];
                let sources = in_flows[d].iter().filter(|&&k| due(k, s)).count();
                let ready = sources == 0 || inbox[d].get(&s).is_some_and(|(got, _)| *got == sources);
                if !ready {
                    break;
                }
                if let Some((_, m)) = inbox[d].remove(&s) {
                    ghost[d].extend(m);
                }
                let (own, mail) = (&state[d], &ghost[d]);
                let mut next = BTreeMap::new();
                for &v in &mine[d] {
                    if (s + 1) % table.interval[v] != 0 {
                        next.insert(v, own[&v].clone());
                        continue;
                    }
                    let ins = &problem.inputs[v];
                    let bad = core::cell::Cell::new(None);
                    let missing = core::cell::Cell::new(None);
                    let input = |u: usize| -> f64 {
                        if !ins.contains(&u) {
                            bad.set(Some(u));
                            return f64::NAN;
                        }
                        match own.get(&u) {
                            Some(st) => model.value(u, st),
                            None => match mail.get(&u) {
                                Some(&x) => x,
                                None => {
                                    missing.set(Some(u));
                                    f64::NAN
                                }
                            },
                        }
                    };
                    next.insert(v, model.update(v, s, &own[&v], &input));
                    if let Some(u) = bad.get() {
                        err.get_or_insert(ExecError::NotAnInput { vertex: v, input: u });
                    }
                    if let Some(u) = missing.get() {
                        err.get_or_insert(ExecError::MissingValue { vertex: v, input: u });
                    }
                }
                state[d] = next;
                done[d] += 1;
                stats.finish_us = stats.finish_us.max(t);
                send_step!(d, done[d], t);
            }
        }};
    }
    for d in 0..nd {
        advance!(d, 0);
    }
    while let Some(Reverse((t, id))) = queue.pop() {
        match events.remove(&id).expect("an event for every queue entry") {
            Event::Send { from, to, step, flow } => match vnet.transit(from, to, t) {
                Some(arrival) => {
                    let values = outbox.remove(&(flow, from, step)).expect("the values of a message being sent");
                    in_flight.insert((flow, from, step), values);
                    push(&mut queue, &mut events, arrival, Event::Arrive { from, to, step, flow });
                }
                None => {
                    stats.lost += 1;
                    stats.resent += 1;
                    push(&mut queue, &mut events, t + net.resend_us.max(1), Event::Send { from, to, step, flow });
                }
            },
            Event::Arrive { from, to, step, flow } => {
                let values = in_flight.remove(&(flow, from, step)).expect("the values of a message in flight");
                stats.delivered += 1;
                let newest = newest_arrived.entry((from, to)).or_insert(0);
                if step < *newest {
                    stats.reordered += 1;
                }
                *newest = (*newest).max(step);
                let slot = inbox[to].entry(step).or_insert_with(|| (0, BTreeMap::new()));
                slot.0 += 1;
                slot.1.extend(values);
                advance!(to, t);
            }
        }
    }
    if let Some(e) = err {
        return Err(e);
    }
    assert!(done.iter().all(|&s| s == steps), "every device finished (a partition that never heals would stop here)");
    let mut values = vec![0.0; n];
    for dev in &state {
        for (&v, s) in dev {
            values[v] = model.value(v, s);
        }
    }
    Ok((NetRun { run: Run { values, bytes_per_step }, stats }, measured))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{grid, rectangles, Stencil};
    use crate::exec::{run, run_single};
    use crate::Vertex;

    const NX: usize = 20;
    const NY: usize = 14;

    struct Heat;
    impl VertexModel for Heat {
        type State = f64;
        fn init(&self, v: usize) -> f64 {
            if (8..12).contains(&(v % NX)) && (5..9).contains(&(v / NX)) {
                100.0
            } else {
                0.0
            }
        }
        fn value(&self, _v: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
            let (i, j) = (v % NX, v / NX);
            if i == 0 || j == 0 || i == NX - 1 || j == NY - 1 {
                return *u;
            }
            *u + 0.2 * ((input(v - 1) - 2.0 * *u + input(v + 1)) + (input(v - NX) - 2.0 * *u + input(v + NX)))
        }
    }

    fn setup() -> (Problem, Split) {
        (grid([NX, NY], Stencil::Axis, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None }), rectangles([NX, NY], [2, 2]))
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn loss_and_jitter_reorder_and_still_give_the_same_bits() {
        let (p, s) = setup();
        let want = run_single(&p, &Heat, 60).unwrap();
        let r = run_virtnet(&p, &s, &Heat, 60, &NetOptions::new(0.3, 1000, 2000)).unwrap();
        assert_eq!(bits(&r.run.values), bits(&want.values));
        assert_eq!(r.run, run(&p, &s, &Heat, 60).unwrap(), "the same Run as the sequential executor");
        let st = &r.stats;
        assert!(st.lost > 50 && st.resent == st.lost, "{st:?}");
        assert!(st.reordered > 0, "jitter of twice the latency reorders some messages: {st:?}");
        // 4 blocks of a 2x2 split: each sends to its 2 neighbours every step
        assert_eq!(st.delivered, 60 * 8);
    }

    #[test]
    fn the_same_seed_gives_the_same_run_and_another_seed_another_traffic() {
        let (p, s) = setup();
        let o = NetOptions::new(0.2, 500, 500);
        let a = run_virtnet(&p, &s, &Heat, 30, &o).unwrap();
        assert_eq!(a, run_virtnet(&p, &s, &Heat, 30, &o).unwrap());
        let b = run_virtnet(&p, &s, &Heat, 30, &NetOptions { seed: 2, ..o }).unwrap();
        assert_eq!(bits(&a.run.values), bits(&b.run.values));
        assert_ne!(a.stats, b.stats);
    }

    #[test]
    fn a_partition_that_heals_delays_but_does_not_change_the_result() {
        let (p, s) = setup();
        let mut o = NetOptions::new(0.0, 1000, 0);
        let free = run_virtnet(&p, &s, &Heat, 20, &o).unwrap();
        // devices 0,1 cut off from 2,3 for 50 ms
        o.partitions = vec![(2, 5_000, 55_000)];
        let cut = run_virtnet(&p, &s, &Heat, 20, &o).unwrap();
        assert_eq!(bits(&cut.run.values), bits(&free.run.values));
        assert!(cut.stats.lost > 0 && cut.stats.finish_us > free.stats.finish_us + 40_000, "{:?} {:?}", cut.stats, free.stats);
    }
}
