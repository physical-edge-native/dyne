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
    /// Vertex `vertex` read the value of its input `input`, which lives on another part and which the exchange
    /// table never delivers to this part (a halo too narrow, or a direction left out).
    MissingValue { vertex: usize, input: usize },
}

/// One directed exchange a runtime performs: the values of `units` (which live on part `from`) go to part `to`
/// every `period_steps` steps. It belongs to interface `interface` of the partition plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flow {
    pub interface: usize,
    pub from: usize,
    pub to: usize,
    /// In increasing order, each once.
    pub units: Vec<usize>,
    /// The exchange happens at the steps `s` with `s % period_steps == phase_steps`.
    pub period_steps: u64,
    pub phase_steps: u64,
}

/// Everything about the exchange that a runtime follows instead of deciding it in code (issue #561, REQ-EXC-2):
/// which part every vertex is on, what goes from which part to which and how often, and how often every vertex is
/// updated. [`ExchangeTable::from_split`] gives the table of Dyne's first runtimes (every value a neighbouring
/// device reads, every step, both ways where the problem has edges both ways); a partition plan gives its own
/// (`crate::plan::PartitionPlan::exchange_table`), with the halo width, the period and the direction of each
/// interface as the plan states them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExchangeTable {
    /// `part[v]`: the part (device) of vertex `v`.
    pub part: Vec<usize>,
    /// The number of parts.
    pub parts: usize,
    /// Sorted by `(from, to)`. One flow per pair of parts unless pairs of fields with different periods cross
    /// between them: then one flow per sending field, period and phase.
    pub flows: Vec<Flow>,
    /// `interval[v]`: vertex `v` is updated once every `interval[v]` steps, in the last step of each such period
    /// (the steps `s` with `(s + 1) % interval[v] == 0`; 1: every step). So a new value is there for the others
    /// from a multiple of the interval on.
    pub interval: Vec<u64>,
}

impl ExchangeTable {
    /// The table Dyne's first runtimes had fixed in code: each vertex's value goes once per step to every other
    /// device that reads it. Interfaces are numbered by their pair of devices, lower pair first.
    pub fn from_split(problem: &Problem, split: &Split) -> Result<ExchangeTable, ExecError> {
        let n = problem.len();
        if split.device.len() != n {
            return Err(ExecError::Malformed);
        }
        let parts = split.device.iter().copied().max().map_or(0, |m| m + 1);
        let mut sends: Vec<(usize, usize, usize)> = Vec::new();
        for (to, ins) in problem.inputs.iter().enumerate() {
            for &from in ins {
                if split.device[from] != split.device[to] {
                    sends.push((split.device[from], split.device[to], from));
                }
            }
        }
        sends.sort_unstable();
        sends.dedup();
        let mut pairs: Vec<(usize, usize)> = sends.iter().map(|&(a, b, _)| (a.min(b), a.max(b))).collect();
        pairs.sort_unstable();
        pairs.dedup();
        let mut flows: Vec<Flow> = Vec::new();
        for (from, to, v) in sends {
            match flows.last_mut() {
                Some(f) if f.from == from && f.to == to => f.units.push(v),
                _ => {
                    let interface = pairs.binary_search(&(from.min(to), from.max(to))).unwrap();
                    flows.push(Flow { interface, from, to, units: vec![v], period_steps: 1, phase_steps: 0 });
                }
            }
        }
        Ok(ExchangeTable { part: split.device.clone(), parts, flows, interval: vec![1; n] })
    }

    /// Bytes of one exchange of `flow` (each unit's value once).
    pub fn flow_bytes(&self, problem: &Problem, flow: &Flow) -> u64 {
        flow.units.iter().map(|&v| problem.vertices[v].out_bytes).sum()
    }
}

/// What a runtime measured on one directed exchange.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Measured {
    pub interface: usize,
    pub from: usize,
    pub to: usize,
    /// Bytes of one exchange, and the values in it.
    pub bytes_per_exchange: u64,
    pub values_per_exchange: u64,
    /// How many exchanges happened, and at which period (steps between them).
    pub exchanges: u64,
    pub period_steps: u64,
    /// All bytes sent this way.
    pub bytes: u64,
}

/// The result of [`run_table`].
#[derive(Clone, Debug, PartialEq)]
pub struct TableRun {
    pub run: Run,
    /// One entry per flow of the table, in the table's order.
    pub measured: Vec<Measured>,
}

/// Runs `model` on `problem` for `steps` steps, exchanging exactly what `table` says: nothing else is sent, and a
/// vertex that reads a value its part neither owns nor has received stops the run with
/// [`ExecError::MissingValue`]. A part keeps the last value it received of every vertex, so an exchange every
/// `period_steps` steps serves a reader between exchanges. A vertex is updated only in the last step of each of
/// its intervals and keeps its state in between.
pub fn run_table<M: VertexModel>(problem: &Problem, table: &ExchangeTable, model: &M, steps: u64) -> Result<TableRun, ExecError> {
    let n = problem.len();
    if table.part.len() != n || table.interval.len() != n || table.part.iter().any(|&p| p >= table.parts) {
        return Err(ExecError::Malformed);
    }
    if table.interval.contains(&0) || table.flows.iter().any(|f| f.period_steps == 0 || f.phase_steps >= f.period_steps || f.from >= table.parts || f.to >= table.parts) {
        return Err(ExecError::Malformed);
    }
    if table.flows.iter().any(|f| f.units.iter().any(|&v| v >= n || table.part[v] != f.from)) {
        return Err(ExecError::Malformed);
    }
    let nd = table.parts;
    // each part's vertices, in increasing order
    let mut mine: Vec<Vec<usize>> = vec![Vec::new(); nd];
    for (v, &d) in table.part.iter().enumerate() {
        mine[d].push(v);
    }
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
    // each part's own states, and the last value it received of every vertex it was sent
    let mut state: Vec<BTreeMap<usize, M::State>> =
        mine.iter().map(|vs| vs.iter().map(|&v| (v, model.init(v))).collect()).collect();
    let mut ghost: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nd];
    let mut bytes_per_step = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        // 1. exchange what the table says is due at this step
        let mut bytes = 0;
        for (f, m) in table.flows.iter().zip(measured.iter_mut()) {
            if step % f.period_steps != f.phase_steps {
                continue;
            }
            for &v in &f.units {
                ghost[f.to].insert(v, model.value(v, &state[f.from][&v]));
            }
            m.exchanges += 1;
            m.bytes += m.bytes_per_exchange;
            bytes += m.bytes_per_exchange;
        }
        bytes_per_step.push(bytes);
        // 2. update every part from what it holds
        let mut err: Option<ExecError> = None;
        let mut next: Vec<BTreeMap<usize, M::State>> = Vec::with_capacity(nd);
        for d in 0..nd {
            let (own, mail) = (&state[d], &ghost[d]);
            let mut out = BTreeMap::new();
            for &v in &mine[d] {
                if (step + 1) % table.interval[v] != 0 {
                    out.insert(v, own[&v].clone());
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
                out.insert(v, model.update(v, step, &own[&v], &input));
                if let Some(u) = bad.get() {
                    err.get_or_insert(ExecError::NotAnInput { vertex: v, input: u });
                }
                if let Some(u) = missing.get() {
                    err.get_or_insert(ExecError::MissingValue { vertex: v, input: u });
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
    Ok(TableRun { run: Run { values, bytes_per_step }, measured })
}

/// Runs `model` on `problem` split by `split` for `steps` steps, with the exchange of
/// [`ExchangeTable::from_split`].
pub fn run<M: VertexModel>(problem: &Problem, split: &Split, model: &M, steps: u64) -> Result<Run, ExecError> {
    let table = ExchangeTable::from_split(problem, split)?;
    Ok(run_table(problem, &table, model, steps)?.run)
}

/// [`run_table`] with every vertex on one part and nothing exchanged: the single-device reference of a table (the
/// vertices keep the table's update intervals).
pub fn run_table_single<M: VertexModel>(problem: &Problem, table: &ExchangeTable, model: &M, steps: u64) -> Result<Run, ExecError> {
    let single = ExchangeTable { part: vec![0; problem.len()], parts: 1, flows: Vec::new(), interval: table.interval.clone() };
    Ok(run_table(problem, &single, model, steps)?.run)
}

/// A solver in flux form (issue #561, REQ-SP-3): what passes between two neighbouring vertices is one number per
/// face, computed once from the two values, which one side subtracts and the other adds.
pub trait FluxModel {
    type State: Clone;
    /// The state of vertex `v` before the first step.
    fn init(&self, v: usize) -> Self::State;
    /// The value of vertex `v` that fluxes are computed from.
    fn value(&self, v: usize, s: &Self::State) -> f64;
    /// The flux through the face between `lo` and `hi` (`lo < hi`) during one step, counted positive from `lo` to
    /// `hi`, from the two vertices' values.
    fn flux(&self, lo: usize, hi: usize, value_lo: f64, value_hi: f64) -> f64;
    /// The state of `v` after step `step`, from its own state and what flows into it through each of its faces:
    /// `inflow` holds `(neighbour, flux into v)` in increasing neighbour order.
    fn apply(&self, v: usize, step: u64, own: &Self::State, inflow: &[(usize, f64)]) -> Self::State;
}

/// What [`run_flux`] measured on one interface (a pair of parts, `a < b`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FluxMeasured {
    pub a: usize,
    pub b: usize,
    /// The part that computes the interface's fluxes: the lower-numbered one.
    pub owner: usize,
    /// Faces between the two parts: fluxes sent from the owner to the other part in each step.
    pub faces: u64,
    /// Values the other part sends the owner in each step (its vertices that have a face on the interface).
    pub values_to_owner: u64,
    /// Steps in which the interface exchanged.
    pub exchanges: u64,
}

/// The result of [`run_flux`].
#[derive(Clone, Debug, PartialEq)]
pub struct FluxRun {
    pub values: Vec<f64>,
    /// One entry per pair of parts that share a face, lower pair first.
    pub measured: Vec<FluxMeasured>,
}

/// Runs a solver in flux form on `problem` with vertex `v` on part `part[v]`. A face is a pair of vertices joined
/// by an edge of the problem (either way). Each part holds only its own vertices' states. Each step:
///
/// 1. for every face between two parts, the higher-numbered part sends the lower-numbered one (the **owner**) the
///    value of its vertex on that face;
/// 2. every part computes the fluxes of the faces it owns: those inside it, and those it shares with a
///    higher-numbered part, from its own value and the value it received; it sends each shared face's flux to the
///    other part;
/// 3. every vertex applies the fluxes of its faces: the lower vertex of a face gets minus the flux, the higher one
///    plus the same number, in increasing neighbour order.
///
/// No flux is computed twice. Every flux is computed from the same two values in the same order whatever the
/// split, so every split gives the bits of the run on one part.
pub fn run_flux<M: FluxModel>(problem: &Problem, part: &[usize], model: &M, steps: u64) -> Result<FluxRun, ExecError> {
    let n = problem.len();
    if part.len() != n {
        return Err(ExecError::Malformed);
    }
    let np = part.iter().copied().max().map_or(0, |m| m + 1);
    // faces: (lo, hi), each once, in increasing order
    let mut faces: Vec<(usize, usize)> = Vec::new();
    for (to, ins) in problem.inputs.iter().enumerate() {
        for &from in ins {
            faces.push((from.min(to), from.max(to)));
        }
    }
    faces.sort_unstable();
    faces.dedup();
    // every face belongs to one part: the lower-numbered of its two vertices' parts
    let mut owned: Vec<Vec<(usize, usize)>> = vec![Vec::new(); np];
    // per interface (a, b): its faces and the vertices of b on it
    let mut between: BTreeMap<(usize, usize), (u64, alloc::collections::BTreeSet<usize>)> = BTreeMap::new();
    for &(lo, hi) in &faces {
        let (pl, ph) = (part[lo], part[hi]);
        owned[pl.min(ph)].push((lo, hi));
        if pl != ph {
            let (a, b) = (pl.min(ph), pl.max(ph));
            let e = between.entry((a, b)).or_default();
            e.0 += 1;
            e.1.insert(if pl == b { lo } else { hi });
        }
    }
    let mut measured: Vec<FluxMeasured> = between
        .iter()
        .map(|(&(a, b), (f, vs))| FluxMeasured { a, b, owner: a, faces: *f, values_to_owner: vs.len() as u64, exchanges: 0 })
        .collect();
    let mut mine: Vec<Vec<usize>> = vec![Vec::new(); np];
    for (v, &p) in part.iter().enumerate() {
        mine[p].push(v);
    }
    let mut state: Vec<BTreeMap<usize, M::State>> = mine.iter().map(|vs| vs.iter().map(|&v| (v, model.init(v))).collect()).collect();
    for step in 0..steps {
        // 1. values to the owners
        let mut received: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); np];
        for (&(a, b), (_, vs)) in &between {
            for &v in vs {
                received[a].insert(v, model.value(v, &state[b][&v]));
            }
        }
        // 2. every part computes the fluxes it owns; a shared face's flux goes to the other part
        let mut inflow: Vec<BTreeMap<usize, Vec<(usize, f64)>>> = vec![BTreeMap::new(); np];
        let mut fluxes_in: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); np];
        for p in 0..np {
            let value = |v: usize| -> f64 {
                match state[p].get(&v) {
                    Some(s) => model.value(v, s),
                    None => received[p][&v],
                }
            };
            for &(lo, hi) in &owned[p] {
                let f = model.flux(lo, hi, value(lo), value(hi));
                for (v, other, signed) in [(lo, hi, -f), (hi, lo, f)] {
                    if part[v] == p {
                        inflow[p].entry(v).or_default().push((other, signed));
                    } else {
                        fluxes_in[part[v]].push((v, other, signed));
                    }
                }
            }
        }
        for m in measured.iter_mut() {
            m.exchanges += 1;
        }
        // 3. apply
        for p in 0..np {
            for &(v, other, signed) in &fluxes_in[p] {
                inflow[p].entry(v).or_default().push((other, signed));
            }
            let mut next = BTreeMap::new();
            for &v in &mine[p] {
                let mut fl = inflow[p].remove(&v).unwrap_or_default();
                fl.sort_by_key(|x| x.0);
                next.insert(v, model.apply(v, step, &state[p][&v], &fl));
            }
            state[p] = next;
        }
    }
    let mut values = vec![0.0; n];
    for dev in &state {
        for (&v, s) in dev {
            values[v] = model.value(v, s);
        }
    }
    Ok(FluxRun { values, measured })
}

/// Devices that leave a run and may come back (issue #417): `(device, leave, rejoin)`. The device computes no step
/// from `leave` on and sends nothing tagged `leave` or later; with `Some(rejoin)` it comes back at step `rejoin` as a
/// new device, with its vertices' initial states, and exchanges values again from that step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Schedule {
    pub absent: Vec<(usize, u64, Option<u64>)>,
}

impl Schedule {
    /// Whether `device` computes and sends at `step`.
    pub fn present(&self, device: usize, step: u64) -> bool {
        self.absent.iter().all(|&(d, l, r)| d != device || step < l || r.is_some_and(|r| step >= r))
    }

    /// Whether `device` comes back as a new device at `step`.
    pub fn rejoins(&self, device: usize, step: u64) -> bool {
        self.absent.iter().any(|&(d, _, r)| d == device && r == Some(step))
    }
}

/// [`run`] with devices leaving and rejoining by `schedule` (issue #417): the reference for a split whose devices
/// do so, the rule of the boards' solver (`split-actor`). Each device keeps the last value it received of every
/// vertex it reads from another device, starting at 0.0 before any arrives. A device that is away sends nothing, so
/// its neighbours go on with the values it sent last; one that rejoins starts again from the initial states, with a
/// new memory of received values (all 0.0 until its neighbours' next values arrive). Without absences this is
/// [`run`]. A rejoin not after its leave is [`ExecError::Malformed`].
pub fn run_schedule<M: VertexModel>(problem: &Problem, split: &Split, model: &M, steps: u64, schedule: &Schedule) -> Result<Run, ExecError> {
    let n = problem.len();
    if split.device.len() != n || schedule.absent.iter().any(|&(_, l, r)| r.is_some_and(|r| r <= l)) {
        return Err(ExecError::Malformed);
    }
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    let mut mine: Vec<Vec<usize>> = vec![Vec::new(); nd];
    for (v, &d) in split.device.iter().enumerate() {
        mine[d].push(v);
    }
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
    let mut state: Vec<BTreeMap<usize, M::State>> =
        mine.iter().map(|vs| vs.iter().map(|&v| (v, model.init(v))).collect()).collect();
    // what each device last received of each vertex it reads
    let mut ghost: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nd];
    let mut bytes_per_step = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        for d in 0..nd {
            if schedule.rejoins(d, step) {
                state[d] = mine[d].iter().map(|&v| (v, model.init(v))).collect();
                ghost[d] = BTreeMap::new();
            }
        }
        // 1. exchange: only devices present at this step send, only devices present at this step receive
        for &(v, to) in &sends {
            let from = split.device[v];
            if schedule.present(from, step) && schedule.present(to, step) {
                ghost[to].insert(v, model.value(v, &state[from][&v]));
            }
        }
        bytes_per_step.push(bytes);
        // 2. present devices update from their own states and what they last received
        let mut err: Option<ExecError> = None;
        for d in 0..nd {
            if !schedule.present(d, step) {
                continue;
            }
            let (own, mail) = (&state[d], &ghost[d]);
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
                        None => mail.get(&u).copied().unwrap_or(0.0),
                    }
                };
                out.insert(v, model.update(v, step, &own[&v], &input));
                if let Some(u) = bad.get() {
                    err.get_or_insert(ExecError::NotAnInput { vertex: v, input: u });
                }
            }
            state[d] = out;
        }
        if let Some(e) = err {
            return Err(e);
        }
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
