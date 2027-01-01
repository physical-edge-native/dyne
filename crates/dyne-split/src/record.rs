//! Record and replay (issue #561).
//!
//! While a plan runs, a [`Record`] keeps, step by step, what every device received: the external inputs and the
//! interface messages (the values that crossed from one part to another), with the step number. It also keeps
//! the hash of the state after every step, whole and per part.
//!
//! [`replay`] computes the run again on one computer from the record alone: every part's step is computed from
//! that part's own replayed values and from the messages it received in the field. If every device computed as
//! it should, the replayed states equal the field's bit for bit. If one did not, [`first_difference`] names the
//! smallest step, and at that step the smallest part, whose hash differs: the device to look at.
//!
//! A part is computed without the other parts' values, so a message that is missing in the record shows: as a difference at its step, or as an
//! error. (Version 1 of the form lacked some of what was sent, and its records are replayed with all values at hand.)
//!
//! In the realtime mode a part goes on with the last value that arrived. The record then also keeps the step at which
//! every message arrived, and the replay runs the parts together with the messages arriving at those steps. Values
//! that were made up after a loss are in the record too: they cannot be computed again.
//!
//! The hash of the state after step `k` is the SHA-256 of the values of all units after step `k`, in the order of
//! the units' ids, each as its eight bytes, lowest first. A part's hash is the same over the part's units.
//!
//! A record is a text file ([`Record::to_text`], [`Record::from_text`]); numbers are written as the sixteen
//! hexadecimal digits of their bits, so nothing is rounded.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::BTreeMap;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::heal_run::Stepper;
use crate::sha256::Sha256;

/// The values that went from one part to another at one step.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub from: usize,
    pub to: usize,
    pub units: Vec<usize>,
    /// `width` values per unit.
    pub values: Vec<f64>,
}

/// The flux of a face that the part `from` computed and sent, where the receiver cannot work it out from the units' values it got: it is a sum over small
/// steps ([`crate::multirate_run`]).
pub use crate::multirate_run::SentFlux;

/// One step of a record.
#[derive(Clone, Debug, PartialEq)]
pub struct StepRecord {
    pub step: u64,
    /// The time on the runtime's clock when the step's outputs were there.
    pub at_ns: u64,
    /// External inputs: `(unit, value)`.
    pub inputs: Vec<(usize, f64)>,
    /// Units that were not computed at this step (their device was down, or they are suspended).
    pub frozen: Vec<usize>,
    pub messages: Vec<Message>,
    /// The fluxes that were sent in place of values, where values alone do not say them.
    pub fluxes: Vec<SentFlux>,
    /// The hash of the state after the step.
    pub state_sha256: String,
    /// The same per part of the plan that ran the step.
    pub part_sha256: Vec<String>,
    /// The largest first value of a unit after the step.
    pub largest: f64,
    /// Realtime mode: per message of [`StepRecord::messages`], the step at which it arrived (`None`: never). Empty
    /// in the synchronous mode, where every message arrives in time. Of a computation with messages of its own
    /// ([`Stepper::step_own`]): the steps the values it used were sent at.
    pub arrivals: Vec<Option<u64>>,
}

fn largest(state: &[f64], width: usize) -> f64 {
    state.iter().step_by(width.max(1)).copied().fold(f64::NEG_INFINITY, f64::max)
}

fn hash_units(state: &[f64], width: usize, units: impl Iterator<Item = usize>) -> String {
    let mut h = Sha256::new();
    for u in units {
        for x in &state[u * width..(u + 1) * width] {
            h.update(&x.to_le_bytes());
        }
    }
    h.finish_hex()
}

/// The hash of a state: all units in the order of their ids.
pub fn state_hash(state: &[f64]) -> String {
    hash_units(state, 1, 0..state.len())
}

fn part_hashes(state: &[f64], width: usize, part: &[usize], parts: usize) -> Vec<String> {
    (0..parts).map(|p| hash_units(state, width, (0..part.len()).filter(|&u| part[u] == p))).collect()
}

impl StepRecord {
    /// The record of step `step`: `before` is the state the step was computed from (inputs added), `after` the
    /// state after it, `table` the exchange that ran it.
    #[allow(clippy::too_many_arguments)]
    pub fn of(step: u64, inputs: &[(usize, f64)], frozen: &[usize], before: &[f64], after: &[f64], table: &ExchangeTable, width: usize, at_ns: u64) -> StepRecord {
        let messages = table
            .flows
            .iter()
            .filter(|f| step % f.period_steps.max(1) == f.phase_steps)
            .map(|f| Message { from: f.from, to: f.to, units: f.units.clone(), values: f.units.iter().flat_map(|&u| before[u * width..(u + 1) * width].iter().copied()).collect() })
            .collect();
        StepRecord {
            step,
            at_ns,
            inputs: inputs.to_vec(),
            frozen: frozen.to_vec(),
            messages,
            fluxes: Vec::new(),
            state_sha256: hash_units(after, width, 0..after.len() / width.max(1)),
            part_sha256: part_hashes(after, width, &table.part, table.parts),
            largest: largest(after, width),
            arrivals: Vec::new(),
        }
    }
}

/// What a run received, step by step. See the module's description.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// The version of the form: 2. A record of version 1 can lack what a part received in a step with small steps or after a flow turned round, and is
    /// replayed with every part seeing the others' values.
    pub version: u32,
    pub units: usize,
    pub width: usize,
    /// What computes the steps, for a replay from the file alone: `problem` (`problem f32`), with ` walls ` and the
    /// cells of a voxel file when there is one, followed by the problem file's text, or
    /// `counting` followed by the units' intervals, or `body` and how many steps a message can be late, with the converted model in
    /// the folder `model` beside the record. Empty if the caller knows.
    pub model: String,
    /// The state before step 0.
    pub initial: Vec<f64>,
    /// The plans that ran: the first step of each and the part of every unit.
    pub plans: Vec<(u64, Vec<usize>)>,
    pub steps: Vec<StepRecord>,
    /// Values that were not computed but made up after a loss: the step they were in place for, and per unit its
    /// values.
    pub made_up: Vec<(u64, Vec<(usize, Vec<f64>)>)>,
    /// Values that went with a device, in the same form: what is left are the rows other devices had received, and a unit without values has
    /// nothing left (not a number in the state). They come before [`Record::made_up`] of the same step.
    pub taken_away: Vec<(u64, Vec<(usize, Vec<f64>)>)>,
    /// Inputs of steps that were dropped by going back; they are used again when the steps are run again.
    kept_inputs: BTreeMap<u64, Vec<(usize, f64)>>,
}

/// The first place where two records differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    pub step: u64,
    pub part: usize,
    /// The hash in the first record and in the second.
    pub first: String,
    pub second: String,
}

impl Record {
    /// An empty record of a run that starts from `initial` under a plan that puts unit `u` on part `part[u]`.
    pub fn new(units: usize, width: usize, initial: &[f64], part: &[usize]) -> Record {
        Record { version: 2, units, width, model: String::new(), initial: initial.to_vec(), plans: vec![(0, part.to_vec())], steps: Vec::new(), made_up: Vec::new(), taken_away: Vec::new(), kept_inputs: BTreeMap::new() }
    }

    /// From step `step` on, unit `u` is on part `part[u]`.
    pub fn plan_changed(&mut self, step: u64, part: &[usize]) {
        self.plans.retain(|p| p.0 < step);
        self.plans.push((step, part.to_vec()));
    }

    /// Before step `step` the state of some units was made up (`(unit, its values)`).
    pub fn made_up(&mut self, step: u64, units: Vec<(usize, Vec<f64>)>) {
        self.made_up.push((step, units));
    }

    /// Before step `step` the values of a device went with it; `units`: what is left of them.
    pub fn taken_away(&mut self, step: u64, units: Vec<(usize, Vec<f64>)>) {
        // (also those that were made up before the same step)
        for (_, made_up) in self.made_up.iter_mut().filter(|m| m.0 == step) {
            made_up.retain(|m| !units.iter().any(|u| u.0 == m.0));
        }
        self.taken_away.push((step, units));
    }

    pub fn push(&mut self, s: StepRecord) {
        self.kept_inputs.remove(&s.step);
        self.steps.push(s);
    }

    /// Drops the steps from `step` on (the run goes back to the state before `step`); their inputs are kept for
    /// [`Record::inputs_of`].
    pub fn go_back(&mut self, step: u64) {
        while self.steps.last().is_some_and(|s| s.step >= step) {
            let s = self.steps.pop().expect("checked");
            self.kept_inputs.insert(s.step, s.inputs);
        }
        self.plans.retain(|p| p.0 <= step);
        self.made_up.retain(|m| m.0 <= step);
        // (it has all its values at that step)
        self.taken_away.retain(|m| m.0 < step);
    }

    /// The recorded inputs of a step that is about to be run again; `None` for a step that runs for the first time.
    pub fn inputs_of(&self, step: u64) -> Option<Vec<(usize, f64)>> {
        self.kept_inputs.get(&step).cloned()
    }

    /// The part of every unit at step `step`.
    pub fn part_at(&self, step: u64) -> &[usize] {
        let i = self.plans.iter().rposition(|p| p.0 <= step).unwrap_or(0);
        &self.plans[i].1
    }

    /// The record as text.
    pub fn to_text(&self) -> String {
        let hex = |x: &f64| std::format!("{:016x}", x.to_bits());
        let list = |v: &[usize]| v.iter().map(|u| u.to_string()).collect::<Vec<_>>().join(",");
        let mut s = std::format!("dyne-record {}\nunits {}\nwidth {}\n", self.version, self.units, self.width);
        if !self.model.is_empty() {
            s += &std::format!("model {}\n", self.model.len());
            s += &self.model;
            s.push('\n');
        }
        s += &std::format!("initial {}\n", self.initial.iter().map(hex).collect::<Vec<_>>().join(" "));
        let mut plans = self.plans.iter().peekable();
        for st in &self.steps {
            while let Some(p) = plans.next_if(|p| p.0 <= st.step) {
                s += &std::format!("plan {} {}\n", p.0, list(&p.1));
            }
            for (name, list) in [("taken-away", &self.taken_away), ("made-up", &self.made_up)] {
                for (u, values) in list.iter().filter(|m| m.0 == st.step).flat_map(|m| &m.1) {
                    s += &std::format!("{name} {} {u} {}\n", st.step, values.iter().map(hex).collect::<Vec<_>>().join(" "));
                }
            }
            s += &std::format!("step {} {}\n", st.step, st.at_ns);
            for (u, v) in &st.inputs {
                s += &std::format!("input {u} {}\n", hex(v));
            }
            if !st.frozen.is_empty() {
                s += &std::format!("frozen {}\n", list(&st.frozen));
            }
            for m in &st.messages {
                s += &std::format!("message {} {} {} {}\n", m.from, m.to, list(&m.units), m.values.iter().map(hex).collect::<Vec<_>>().join(" "));
            }
            for f in &st.fluxes {
                s += &std::format!("flux {} {} {} {} {}\n", f.from, f.to, f.lo, f.hi, hex(&f.value));
            }
            if !st.arrivals.is_empty() {
                s += &std::format!("arrivals {}\n", st.arrivals.iter().map(|a| a.map_or("-".to_string(), |x| x.to_string())).collect::<Vec<_>>().join(","));
            }
            s += &std::format!("state {}\n", st.state_sha256);
            s += &std::format!("largest {}\n", hex(&st.largest));
            for (p, h) in st.part_sha256.iter().enumerate() {
                s += &std::format!("part {p} {h}\n");
            }
        }
        s
    }

    /// Reads [`Record::to_text`]. `E_BAD_INPUT` with the line for anything else.
    pub fn from_text(text: &str) -> Result<Record, SplitError> {
        let bad = |line: usize, why: &str| SplitError::bad_input(std::format!("record line {}", line + 1), why.to_string());
        let mut r = Record { version: 2, units: 0, width: 1, model: String::new(), initial: Vec::new(), plans: Vec::new(), steps: Vec::new(), made_up: Vec::new(), taken_away: Vec::new(), kept_inputs: BTreeMap::new() };
        let mut rest = text;
        let mut n = 0usize;
        let mut first = true;
        while !rest.is_empty() {
            let (line, tail) = rest.split_once('\n').unwrap_or((rest, ""));
            rest = tail;
            let line = line.trim_end_matches('\r');
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            let num = |v: &str| v.parse::<u64>().map_err(|_| bad(n, "a whole number was expected"));
            let floats = |v: &str| -> Result<Vec<f64>, SplitError> {
                v.split_whitespace().map(|h| u64::from_str_radix(h, 16).map(f64::from_bits).map_err(|_| bad(n, "sixteen hexadecimal digits were expected"))).collect()
            };
            let ids = |v: &str| -> Result<Vec<usize>, SplitError> {
                v.split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<usize>().map_err(|_| bad(n, "a list of whole numbers was expected"))).collect()
            };
            if first {
                r.version = match line {
                    "dyne-record 1" => 1,
                    "dyne-record 2" => 2,
                    _ => return Err(bad(n, "a record starts with the line `dyne-record 2` (or 1, from an earlier version of dyne)")),
                };
                first = false;
                n += 1;
                continue;
            }
            match key {
                "units" => r.units = num(value)? as usize,
                "width" => r.width = (num(value)? as usize).max(1),
                "model" => {
                    let len = num(value)? as usize;
                    if rest.len() < len || !rest.is_char_boundary(len) {
                        return Err(bad(n, "the model's text is shorter than its stated length"));
                    }
                    r.model = rest[..len].to_string();
                    n += r.model.matches('\n').count();
                    rest = rest[len..].strip_prefix('\n').unwrap_or(&rest[len..]);
                }
                "initial" => r.initial = floats(value)?,
                "plan" => {
                    let (step, part) = value.split_once(' ').ok_or_else(|| bad(n, "`plan <step> <parts>`"))?;
                    r.plans.push((num(step)?, ids(part)?));
                }
                "made-up" | "taken-away" => {
                    let mut f = value.splitn(3, ' ');
                    let (Some(step), Some(unit), Some(values)) = (f.next(), f.next(), f.next()) else { return Err(bad(n, "`made-up <step> <unit> <values>` (or `taken-away`)")) };
                    let (step, unit, values) = (num(step)?, num(unit)? as usize, floats(values)?);
                    let of = if key == "made-up" { &mut r.made_up } else { &mut r.taken_away };
                    match of.last_mut() {
                        Some((s, units)) if *s == step => units.push((unit, values)),
                        _ => of.push((step, vec![(unit, values)])),
                    }
                }
                "step" => {
                    let (step, at) = value.split_once(' ').ok_or_else(|| bad(n, "`step <number> <time>`"))?;
                    r.steps.push(StepRecord { step: num(step)?, at_ns: num(at)?, inputs: Vec::new(), frozen: Vec::new(), messages: Vec::new(), fluxes: Vec::new(), state_sha256: String::new(), part_sha256: Vec::new(), largest: f64::NEG_INFINITY, arrivals: Vec::new() });
                }
                _ => {
                    let Some(st) = r.steps.last_mut() else { return Err(bad(n, "a line of a step before any `step` line")) };
                    match key {
                        "input" => {
                            let (u, v) = value.split_once(' ').ok_or_else(|| bad(n, "`input <unit> <value>`"))?;
                            let v = floats(v)?;
                            st.inputs.push((num(u)? as usize, *v.first().ok_or_else(|| bad(n, "a value was expected"))?));
                        }
                        "frozen" => st.frozen = ids(value)?,
                        "message" => {
                            let mut f = value.splitn(4, ' ');
                            let (Some(from), Some(to), Some(units)) = (f.next(), f.next(), f.next()) else { return Err(bad(n, "`message <from> <to> <units> <values>`")) };
                            st.messages.push(Message { from: num(from)? as usize, to: num(to)? as usize, units: ids(units)?, values: floats(f.next().unwrap_or(""))? });
                        }
                        "arrivals" => {
                            st.arrivals = value.split(',').map(|a| if a == "-" { Ok(None) } else { num(a).map(Some) }).collect::<Result<_, _>>()?;
                        }
                        "state" => st.state_sha256 = value.to_string(),
                        "flux" => {
                            let f: Vec<&str> = value.split(' ').collect();
                            let [from, to, lo, hi, x] = f[..] else { return Err(bad(n, "`flux <from> <to> <lower unit> <upper unit> <value>`")) };
                            let value = *floats(x)?.first().ok_or_else(|| bad(n, "a value was expected"))?;
                            st.fluxes.push(SentFlux { from: num(from)? as usize, to: num(to)? as usize, lo: num(lo)? as usize, hi: num(hi)? as usize, value });
                        }
                        "largest" => st.largest = *floats(value)?.first().ok_or_else(|| bad(n, "a value was expected"))?,
                        "part" => {
                            let (_, h) = value.split_once(' ').ok_or_else(|| bad(n, "`part <number> <hash>`"))?;
                            st.part_sha256.push(h.to_string());
                        }
                        _ => return Err(bad(n, "an unknown line")),
                    }
                }
            }
            n += 1;
        }
        if first || r.initial.len() != r.units * r.width || r.plans.iter().any(|p| p.1.len() != r.units) || r.made_up.iter().chain(&r.taken_away).flat_map(|m| &m.1).any(|(u, v)| *u >= r.units || (v.len() != r.width && !v.is_empty())) || r.made_up.iter().flat_map(|m| &m.1).any(|m| m.1.is_empty()) {
            return Err(bad(n, "the record is incomplete: its header, its initial state or a plan does not fit the number of units"));
        }
        Ok(r)
    }
}

/// Computes the recorded run again on one computer: every part's step from the part's own replayed values, the
/// recorded inputs and the messages the part received. Returns the record of the replay (same inputs and
/// messages, the replay's hashes) and its final state.
pub fn replay(record: &Record, stepper: &dyn Stepper) -> Result<(Record, Vec<f64>), SplitError> {
    let (n, w) = (record.units, record.width);
    if stepper.units() != n || stepper.width() != w {
        return Err(SplitError::bad_input("record", std::format!("the record has {n} units of width {w}, the model {} of width {}", stepper.units(), stepper.width())));
    }
    let alone = ExchangeTable { part: vec![0; n], parts: 1, flows: Vec::new(), interval: vec![1; n] };
    let mut out = Record { steps: Vec::new(), kept_inputs: BTreeMap::new(), ..record.clone() };
    let mut state = record.initial.clone();
    let mut flight = None;
    let mut equal = true;
    for st in &record.steps {
        for (u, values) in record.taken_away.iter().chain(&record.made_up).filter(|m| m.0 == st.step).flat_map(|m| &m.1) {
            let row = &mut state[u * w..(u + 1) * w];
            if values.is_empty() {
                row.fill(f64::NAN);
            } else {
                row.copy_from_slice(values);
            }
        }
        if record.plans.iter().any(|p| p.0 == st.step) {
            flight = None;
        }
        let part = record.part_at(st.step);
        let parts = st.part_sha256.len().max(part.iter().copied().max().map_or(0, |m| m + 1));
        let own = stepper.replay_own(st, &state).transpose()?;
        let mut before = state.clone();
        for &(u, v) in st.inputs.iter().filter(|_| own.is_none()) {
            if u >= n {
                return Err(SplitError::bad_input("record", std::format!("step {}: an input for unit {u} of {n}", st.step)));
            }
            before[u * w] = stepper.plus(before[u * w], v);
        }
        let computed_already = own.is_some();
        let mut after = own.unwrap_or_else(|| state.clone());
        if !st.arrivals.is_empty() && !computed_already {
            // the realtime mode: the same messages, arriving at the steps they arrived at in the field
            let fits = st.arrivals.len() == st.messages.len() && st.messages.iter().all(|m| m.from < parts && m.to < parts && m.units.iter().all(|&u| u < n));
            if !fits {
                return Err(SplitError::bad_input("record", std::format!("step {}: its messages and their arrivals do not fit", st.step)));
            }
            // (the parts are computed together, each message from its sender's state: as long as that was the field's, it has to be what was recorded)
            let sent = |m: &Message| m.units.iter().flat_map(|&u| &before[u * w..(u + 1) * w]).map(|x| x.to_bits()).eq(m.values.iter().map(|x| x.to_bits()));
            if let Some(m) = st.messages.iter().find(|m| equal && record.version >= 2 && !sent(m)) {
                return Err(SplitError::bad_input("record", std::format!("step {}: the message from part {} to part {} is not what that part had", st.step, m.from, m.to)));
            }
            let flows = st.messages.iter().enumerate().map(|(i, m)| crate::exec::Flow { interface: i, from: m.from, to: m.to, units: m.units.clone(), period_steps: 1, phase_steps: 0 }).collect();
            let table = ExchangeTable { part: part.to_vec(), parts, flows, interval: vec![1; n] };
            let (computed, next) = stepper
                .step_realtime(st.step, &before, flight.take(), &table, &st.arrivals)
                .ok_or_else(|| SplitError::bad_input("record", "a record of the realtime mode, and the model has no realtime form"))??;
            flight = Some(next);
            for u in (0..n).filter(|u| !st.frozen.contains(u)) {
                after[u * w..(u + 1) * w].copy_from_slice(&computed[u * w..(u + 1) * w]);
            }
        }
        for p in (0..parts).filter(|_| st.arrivals.is_empty() && !computed_already) {
            // the part's view: its own values, and what it received
            // (the rest is not a number, so that a message that is missing in the record shows)
            let mine = |i: usize| record.version < 2 || part.get(i / w) == Some(&p);
            let mut view: Vec<f64> = before.iter().enumerate().map(|(i, &x)| if mine(i) { x } else { f64::NAN }).collect();
            for m in st.messages.iter().filter(|m| m.to == p) {
                if m.values.len() != m.units.len() * w || m.units.iter().any(|&u| u >= n) {
                    return Err(SplitError::bad_input("record", std::format!("step {}: a message that does not fit its units", st.step)));
                }
                for (i, &u) in m.units.iter().enumerate() {
                    view[u * w..(u + 1) * w].copy_from_slice(&m.values[i * w..(i + 1) * w]);
                }
            }
            let table = || {
                let flows = st.messages.iter().enumerate().map(|(i, m)| crate::exec::Flow { interface: i, from: m.from, to: m.to, units: m.units.clone(), period_steps: 1, phase_steps: 0 }).collect();
                ExchangeTable { part: part.to_vec(), parts, flows, interval: vec![1; n] }
            };
            let computed = match Some(()).filter(|_| record.version >= 2).and_then(|_| stepper.step_received(&view, &table, &st.fluxes.iter().filter(|f| f.to == p).cloned().collect::<Vec<_>>())) {
                Some(computed) => computed.map_err(|e| SplitError::bad_input("record", std::format!("step {}: part {p} cannot be computed from what the record holds: {}", st.step, e.message)))?,
                None => stepper.step(st.step, &view, &alone)?,
            };
            for u in (0..n).filter(|&u| part[u] == p && !st.frozen.contains(&u)) {
                after[u * w..(u + 1) * w].copy_from_slice(&computed[u * w..(u + 1) * w]);
            }
        }
        equal &= hash_units(&after, w, 0..n) == st.state_sha256;
        out.steps.push(StepRecord {
            state_sha256: hash_units(&after, w, 0..n),
            part_sha256: part_hashes(&after, w, part, parts),
            largest: largest(&after, w),
            ..st.clone()
        });
        state = after;
    }
    Ok((out, state))
}

/// The smallest step, and at it the smallest part, whose hash differs between two records of the same run (the
/// field's record and its replay). `None` if every step both have is the same. A step whose number or number of
/// parts differs counts as a difference of part 0.
pub fn first_difference(first: &Record, second: &Record) -> Option<Difference> {
    for (a, b) in first.steps.iter().zip(&second.steps) {
        if a.step != b.step || a.part_sha256.len() != b.part_sha256.len() {
            return Some(Difference { step: a.step.min(b.step), part: 0, first: a.state_sha256.clone(), second: b.state_sha256.clone() });
        }
        for (p, (x, y)) in a.part_sha256.iter().zip(&b.part_sha256).enumerate() {
            if x != y {
                return Some(Difference { step: a.step, part: p, first: x.clone(), second: y.clone() });
            }
        }
        if a.state_sha256 != b.state_sha256 {
            return Some(Difference { step: a.step, part: 0, first: a.state_sha256.clone(), second: b.state_sha256.clone() });
        }
    }
    None
}
