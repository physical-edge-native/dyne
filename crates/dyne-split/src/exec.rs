//! One executor for every solver described in the common form (issue #332, step 3).
//!
//! A solver is given vertex by vertex ([`VertexModel`]): the state a vertex keeps, the value it sends to the
//! vertices that need it, and its update from its own state and its inputs' values. The executor runs a
//! [`Problem`] split over devices by a [`Split`]. Each device holds only its own vertices' states. Each step:
//!
//! 1. every device sends each of its vertices' values once to every other device that needs it (the same rule as
//!    [`crate::evaluate`]);
//! 2. every device updates its vertices in increasing vertex order, reading its own states and the values it
//!    received. Reading a value the device does not hold is an error: it would mean the split lost an edge.
//!
//! The update of a vertex depends only on the vertex, the step and its inputs' values, never on which device
//! runs it. So every split of the same problem gives the same bits as the single-device run, and the
//! [`run`] result reports the bytes actually sent, which must equal the cost model's.
//!
//! This executor simulates the devices one after another on the calling thread, deterministically. A device
//! runtime (a thread per device on a PC, `node-esp32` on a board) carries out the same two phases with real
//! messages; it can be checked against this one bit for bit.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::{Problem, Split};

/// A solver, vertex by vertex.
pub trait VertexModel {
    /// What a vertex keeps between steps (for example the current and the previous value).
    type State: Clone;
    /// The state of vertex `v` before the first step.
    fn init(&self, v: usize) -> Self::State;
    /// The value vertex `v` sends to the vertices that need it, from its state.
    fn value(&self, v: usize, s: &Self::State) -> f64;
    /// The state of `v` after step `step` (0 for the first step), from its own state and its inputs' values.
    /// `input(u)` gives the value of input `u` of `v` at the start of the step; `u` must be one of
    /// `problem.inputs[v]`.
    fn update(&self, v: usize, step: u64, own: &Self::State, input: &dyn Fn(usize) -> f64) -> Self::State;
}

/// The result of [`run`].
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// The value of every vertex after the last step.
    pub values: Vec<f64>,
    /// The bytes sent between devices in each step.
    pub bytes_per_step: Vec<u64>,
}

/// An error of [`run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecError {
    /// The split does not give every vertex a device.
    Malformed,
    /// Vertex `vertex` read the value of `input`, which is not one of its inputs.
    NotAnInput { vertex: usize, input: usize },
}

/// Runs `model` on `problem` split by `split` for `steps` steps.
pub fn run<M: VertexModel>(problem: &Problem, split: &Split, model: &M, steps: u64) -> Result<Run, ExecError> {
    let n = problem.len();
    if split.device.len() != n {
        return Err(ExecError::Malformed);
    }
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    // each device's vertices, in increasing order
    let mut mine: Vec<Vec<usize>> = vec![Vec::new(); nd];
    for (v, &d) in split.device.iter().enumerate() {
        mine[d].push(v);
    }
    // what each device must receive: (vertex, receiving device), in increasing order, without repeats
    let mut sends: Vec<(usize, usize)> = Vec::new();
    for (to, ins) in problem.inputs.iter().enumerate() {
        for &from in ins {
            if split.device[from] != split.device[to] {
                sends.push((from, split.device[to]));
            }
        }
    }
    sends.sort_unstable();
    sends.dedup();
    let bytes: u64 = sends.iter().map(|&(v, _)| problem.vertices[v].out_bytes).sum();

    // each device's own states
    let mut state: Vec<BTreeMap<usize, M::State>> =
        mine.iter().map(|vs| vs.iter().map(|&v| (v, model.init(v))).collect()).collect();
    let mut bytes_per_step = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        // 1. exchange: each device's mailbox of received values
        let mut mailbox: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nd];
        for &(v, d) in &sends {
            let from = split.device[v];
            mailbox[d].insert(v, model.value(v, &state[from][&v]));
        }
        bytes_per_step.push(bytes);
        // 2. update every device from what it holds
        let mut err: Option<ExecError> = None;
        let mut next: Vec<BTreeMap<usize, M::State>> = Vec::with_capacity(nd);
        for d in 0..nd {
            let (own, mail) = (&state[d], &mailbox[d]);
            let mut out = BTreeMap::new();
            for &v in &mine[d] {
                let ins = &problem.inputs[v];
                let bad = core::cell::Cell::new(None);
                let input = |u: usize| -> f64 {
                    if !ins.contains(&u) {
                        bad.set(Some(u));
                        return f64::NAN;
                    }
                    match own.get(&u) {
                        Some(s) => model.value(u, s),
                        // a missing value here would be a bug in the exchange above
                        None => mail[&u],
                    }
                };
                out.insert(v, model.update(v, step, &own[&v], &input));
                if let Some(u) = bad.get() {
                    err.get_or_insert(ExecError::NotAnInput { vertex: v, input: u });
                }
            }
            next.push(out);
        }
        if let Some(e) = err {
            return Err(e);
        }
        state = next;
    }
    let mut values = vec![0.0; n];
    for dev in &state {
        for (&v, s) in dev {
            values[v] = model.value(v, s);
        }
    }
    Ok(Run { values, bytes_per_step })
}

/// [`run`] with every vertex on one device: the reference for the bit-exact check.
pub fn run_single<M: VertexModel>(problem: &Problem, model: &M, steps: u64) -> Result<Run, ExecError> {
    run(problem, &Split { device: vec![0; problem.len()] }, model, steps)
}
