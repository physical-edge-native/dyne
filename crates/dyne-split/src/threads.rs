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

use crate::exec::{ExecError, Run, VertexModel};
use crate::{Problem, Split};

/// A message between devices: the sender, the step, and (vertex, value) pairs.
struct Message {
    from: usize,
    step: u64,
    values: Vec<(usize, f64)>,
}

/// Runs `model` on `problem` split by `split` for `steps` steps, one thread per device, exchanging only messages.
/// Gives the same [`Run`] as [`crate::exec::run`].
pub fn run_threads<M>(problem: &Problem, split: &Split, model: &M, steps: u64) -> Result<Run, ExecError>
where
    M: VertexModel + Sync,
    M::State: Send,
{
    let n = problem.len();
    if split.device.len() != n {
        return Err(ExecError::Malformed);
    }
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    let mut mine: Vec<Vec<usize>> = vec![Vec::new(); nd];
    for (v, &d) in split.device.iter().enumerate() {
        mine[d].push(v);
    }
    // sends[d]: for each receiving device, the vertices of d it needs (increasing, without repeats)
    let mut sends: Vec<BTreeMap<usize, Vec<usize>>> = vec![BTreeMap::new(); nd];
    for (to, ins) in problem.inputs.iter().enumerate() {
        for &from in ins {
            let (df, dt) = (split.device[from], split.device[to]);
            if df != dt {
                sends[df].entry(dt).or_default().push(from);
            }
        }
    }
    for s in sends.iter_mut() {
        for vs in s.values_mut() {
            vs.sort_unstable();
            vs.dedup();
        }
    }
    // sources[d]: how many devices send to d each step
    let mut sources = vec![0usize; nd];
    for s in &sends {
        for &to in s.keys() {
            sources[to] += 1;
        }
    }
    let bytes: u64 = sends
        .iter()
        .flat_map(|s| s.values())
        .flat_map(|vs| vs.iter().map(|&v| problem.vertices[v].out_bytes))
        .sum();

    let (txs, rxs): (Vec<_>, Vec<_>) = (0..nd).map(|_| mpsc::channel::<Message>()).unzip();
    let results: Vec<Result<Vec<(usize, f64)>, ExecError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = rxs
            .into_iter()
            .enumerate()
            .map(|(d, rx)| {
                let txs = txs.clone();
                let (mine, sends, sources) = (&mine[d], &sends[d], sources[d]);
                scope.spawn(move || -> Result<Vec<(usize, f64)>, ExecError> {
                    let mut state: BTreeMap<usize, M::State> = mine.iter().map(|&v| (v, model.init(v))).collect();
                    let mut early: BTreeMap<u64, Vec<Message>> = BTreeMap::new();
                    // an error is kept and reported at the end: stopping early would leave the other devices
                    // waiting for this one's messages
                    let mut err: Option<ExecError> = None;
                    for step in 0..steps {
                        for (&to, vs) in sends {
                            let values = vs.iter().map(|&v| (v, model.value(v, &state[&v]))).collect();
                            // a receiver that stopped early has failed; its error is reported below
                            let _ = txs[to].send(Message { from: d, step, values });
                        }
                        let mut mail: BTreeMap<usize, f64> = BTreeMap::new();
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
                            let ins = &problem.inputs[v];
                            let bad = core::cell::Cell::new(None);
                            let input = |u: usize| -> f64 {
                                if !ins.contains(&u) {
                                    bad.set(Some(u));
                                    return f64::NAN;
                                }
                                match state.get(&u) {
                                    Some(s) => model.value(u, s),
                                    None => mail[&u],
                                }
                            };
                            let s = model.update(v, step, &state[&v], &input);
                            if let Some(u) = bad.get() {
                                err.get_or_insert(ExecError::NotAnInput { vertex: v, input: u });
                            }
                            next.insert(v, s);
                        }
                        state = next;
                    }
                    match err {
                        Some(e) => Err(e),
                        None => Ok(state.iter().map(|(&v, s)| (v, model.value(v, s))).collect()),
                    }
                })
            })
            .collect();
        drop(txs);
        handles.into_iter().map(|h| h.join().expect("a device thread panicked")).collect()
    });
    let mut values = vec![0.0; n];
    for r in results {
        for (v, x) in r? {
            values[v] = x;
        }
    }
    Ok(Run { values, bytes_per_step: vec![bytes; steps as usize] })
}
