//! The executor with real messages: one thread per device (issue #332, step 5, the PC part).
//!
//! [`run_threads`] carries out the same two phases as [`crate::exec::run`], but every device is an operating-system
//! thread that holds only its own vertices and talks to the others only through messages:
//!
//! 1. at the start of each step, a device sends every other device that needs its values one message, tagged with
//!    the step number, holding those values (each vertex's value once, in increasing vertex order);
//! 2. it waits until it has the message of that step from every device it needs values from (messages for later
//!    steps that arrive early are kept), then updates its vertices in increasing vertex order.
//!
//! The threads run at their own pace; a device may be several steps ahead of a device that does not need its
//! values. Because every vertex's update reads the same values in the same order as in [`crate::exec::run`], the
//! result is the same bits, whatever the timing. The tests check this for heat, waves and a neural network.
//!
//! Needs the `std` feature (on by default).

use std::collections::BTreeMap;
use std::sync::mpsc;
use std::vec;
use std::vec::Vec;

use crate::exec::{ExchangeTable, ExecError, Measured, Run, TableRun, VertexModel};
use crate::{Problem, Split};

/// A message between devices: the sender, the step, and (vertex, value) pairs.
struct Message {
    from: usize,
    step: u64,
    values: Vec<(usize, f64)>,
}

/// Runs `model` on `problem` split by `split` for `steps` steps, one thread per device, exchanging only messages.
/// Gives the same [`Run`] as [`crate::exec::run`]. The exchange is that of [`ExchangeTable::from_split`].
pub fn run_threads<M>(problem: &Problem, split: &Split, model: &M, steps: u64) -> Result<Run, ExecError>
where
    M: VertexModel + Sync,
    M::State: Send,
{
    let table = ExchangeTable::from_split(problem, split)?;
    Ok(run_threads_table(problem, &table, model, steps)?.run)
}

/// [`run_threads`] following an exchange table (issue #561, REQ-EXC-2): each device sends exactly the table's
/// flows, each at its period and phase, keeps the last value it received of every vertex, and updates a vertex only
/// in the last step of each of its intervals. Gives the same [`TableRun`] as [`crate::exec::run_table`].
pub fn run_threads_table<M>(problem: &Problem, table: &ExchangeTable, model: &M, steps: u64) -> Result<TableRun, ExecError>
where
    M: VertexModel + Sync,
    M::State: Send,
{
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

    let (txs, rxs): (Vec<_>, Vec<_>) = (0..nd).map(|_| mpsc::channel::<Message>()).unzip();
    // each thread returns its vertices' values and, per flow it sent, the exchanges and the steps they happened at
    type Sent = Vec<(usize, Vec<u64>)>;
    let results: Vec<Result<(Vec<(usize, f64)>, Sent), ExecError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = rxs
            .into_iter()
            .enumerate()
            .map(|(d, rx)| {
                let txs = txs.clone();
                let (mine, out_flows, in_flows, due) = (&mine[d], &out_flows[d], &in_flows[d], &due);
                scope.spawn(move || -> Result<(Vec<(usize, f64)>, Sent), ExecError> {
                    let mut state: BTreeMap<usize, M::State> = mine.iter().map(|&v| (v, model.init(v))).collect();
                    let mut early: BTreeMap<u64, Vec<Message>> = BTreeMap::new();
                    let mut sent: Sent = out_flows.iter().map(|&k| (k, Vec::new())).collect();
                    // the last value received of every vertex
                    let mut mail: BTreeMap<usize, f64> = BTreeMap::new();
                    // an error is kept and reported at the end: stopping early would leave the other devices
                    // waiting for this one's messages
                    let mut err: Option<ExecError> = None;
                    for step in 0..steps {
                        for (i, &k) in out_flows.iter().enumerate() {
                            if !due(k, step) {
                                continue;
                            }
                            let f = &table.flows[k];
                            let values = f.units.iter().map(|&v| (v, model.value(v, &state[&v]))).collect();
                            // a receiver that stopped early has failed; its error is reported below
                            let _ = txs[f.to].send(Message { from: d, step, values });
                            sent[i].1.push(step);
                        }
                        let sources = in_flows.iter().filter(|&&k| due(k, step)).count();
                        let mut got = 0;
                        for m in early.remove(&step).unwrap_or_default() {
                            mail.extend(m.values);
                            got += 1;
                        }
                        while got < sources {
                            let m = rx.recv().expect("a sending device stopped");
                            if m.step == step {
                                mail.extend(m.values);
                                got += 1;
                            } else {
                                debug_assert!(m.step > step, "message from device {} for a past step", m.from);
                                early.entry(m.step).or_default().push(m);
                            }
                        }
                        let mut next = BTreeMap::new();
                        for &v in mine {
                            if (step + 1) % table.interval[v] != 0 {
                                next.insert(v, state[&v].clone());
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
                                match state.get(&u) {
                                    Some(s) => model.value(u, s),
                                    None => match mail.get(&u) {
                                        Some(&x) => x,
                                        None => {
                                            missing.set(Some(u));
                                            f64::NAN
                                        }
                                    },
                                }
                            };
                            let s = model.update(v, step, &state[&v], &input);
                            if let Some(u) = bad.get() {
                                err.get_or_insert(ExecError::NotAnInput { vertex: v, input: u });
                            }
                            if let Some(u) = missing.get() {
                                err.get_or_insert(ExecError::MissingValue { vertex: v, input: u });
                            }
                            next.insert(v, s);
                        }
                        state = next;
                    }
                    match err {
                        Some(e) => Err(e),
                        None => Ok((state.iter().map(|(&v, s)| (v, model.value(v, s))).collect(), sent)),
                    }
                })
            })
            .collect();
        drop(txs);
        handles.into_iter().map(|h| h.join().expect("a device thread panicked")).collect()
    });
    let mut values = vec![0.0; n];
    // what the threads sent, as they counted it
    let mut bytes_per_step = vec![0u64; steps as usize];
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
    for r in results {
        let (vals, sent) = r?;
        for (v, x) in vals {
            values[v] = x;
        }
        for (k, at) in sent {
            let m = &mut measured[k];
            m.exchanges = at.len() as u64;
            m.bytes = m.bytes_per_exchange * m.exchanges;
            for step in at {
                bytes_per_step[step as usize] += m.bytes_per_exchange;
            }
        }
    }
    Ok(TableRun { run: Run { values, bytes_per_step }, measured })
}
