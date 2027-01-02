//! Upwind advection with a flow that changes direction during the run (issue #561).
//!
//! A quantity carried by a flow is computed with the first-order upwind step
//! (`template::equations::advection_upwind`): a unit reads only its upstream neighbour along each axis,
//!
//! ```text
//! u' = u - sum over axes a of C_a * (u - upstream_a),      C_a = |v_a| dt / dx
//! ```
//!
//! so an interface across the flow carries values one way only, from upstream to downstream, and a partition
//! plan's exchange table says so. When the velocity is given as a table over the steps ([`FlowSchedule`], the
//! problem file's `[flow] velocity_schedule`), the upstream side can change during the run.
//!
//! [`run_advection`] follows the plan's exchange table until then. Before every step, every part looks up the
//! step's velocity in the schedule, which all parts share, so all decide the same at the same step. When the
//! velocity along an axis has changed sign since the start (or was zero and is not any more) and a part then needs
//! a value the table does not bring it, the two parts concerned switch, at that step, to exchanging **both ways**:
//! from that step on each sends the other, before the update, the current values of all its units next to the
//! other part. The switch is recorded with its step. A need the table does not cover without any change of the
//! flow is a fault of the table (`E_PLAN_INVALID`).
//!
//! [`run_advection_single`] is the same step as a plain loop over the grid, without parts or exchange; a split
//! run gives its bits at every step, before and after a switch.
//!
//! Uniform speeds, no solid cells. Outside the grid the upstream value is the unit's own (`insulated`), 0
//! (`fixed`) or the far side (`periodic`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::builtin_run::Arithmetic;
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::rational::Rational;
use crate::template::{Boundary, ProblemInstance};

/// A velocity: the speed along x, y, z in metres per second and whether it runs in the negative direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Velocity {
    pub speed: [Rational; 3],
    pub negative: [bool; 3],
}

impl Velocity {
    /// The velocity of a problem instance: its coefficients `u_x`, `u_y`, `u_z` (zero when absent) and its flow
    /// directions.
    pub fn of(instance: &ProblemInstance) -> Velocity {
        let s = |name: &str| instance.coefficients.get(name).map_or(Rational::ZERO, |c| c.reference);
        Velocity { speed: [s("u_x"), s("u_y"), s("u_z")], negative: instance.flow_negative }
    }

    /// `instance` with this velocity.
    pub fn applied(&self, instance: &ProblemInstance) -> ProblemInstance {
        let mut inst = instance.clone();
        for (a, name) in ["u_x", "u_y", "u_z"].into_iter().enumerate() {
            if a < inst.grid.len() {
                inst = inst.with(name, self.speed[a]);
            }
        }
        inst.flow_negative = [0, 1, 2].map(|a| self.negative[a] && !self.speed[a].is_zero());
        inst
    }
}

/// The velocity over the steps: `(step, velocity)` pairs in increasing order of step; an entry holds from its
/// step until the next. Before the first entry the problem instance's own velocity holds.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FlowSchedule {
    pub entries: Vec<(u64, Velocity)>,
}

impl FlowSchedule {
    /// The velocity at `step`, `start` being the velocity before the first entry.
    pub fn at(&self, step: u64, start: Velocity) -> Velocity {
        self.entries.iter().take_while(|(s, _)| *s <= step).last().map_or(start, |(_, v)| *v)
    }
}

/// What went from one part to another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowMeasured {
    pub from: usize,
    pub to: usize,
    /// The plan's interface of the two parts, if the table has one.
    pub interface: Option<usize>,
    /// How many exchanges happened, and all their bytes.
    pub exchanges: u64,
    pub bytes: u64,
    /// Bytes of one exchange before the switch (the table's) and after it (0 if it never switched).
    pub bytes_per_exchange: u64,
    pub bytes_per_exchange_both_ways: u64,
}

/// Two parts switched to exchanging both ways.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Switch {
    /// The step before whose update the switch happened (from 0).
    pub step: u64,
    /// The two parts, lower first.
    pub a: usize,
    pub b: usize,
    pub interface: Option<usize>,
}

/// The result of [`run_advection`].
#[derive(Clone, Debug, PartialEq)]
pub struct FlowRun {
    /// `states[s]`: the value of every unit after step `s + 1`.
    pub states: Vec<Vec<f64>>,
    /// One entry per ordered pair of parts that exchanged anything, by `(from, to)`.
    pub measured: Vec<FlowMeasured>,
    pub switches: Vec<Switch>,
}

/// The pairs of units of `instance` next to each other along an axis of its grid, each once: what
/// [`crate::plan::PlanOptions::next_to`] takes.
pub fn next_to(instance: &ProblemInstance) -> Vec<(usize, usize)> {
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let dims = [g(0), g(1), g(2)];
    let mut out = Vec::new();
    for p in 0..dims.iter().product() {
        let mut stride = 1;
        for n in dims {
            let c = p / stride % n;
            if c + 1 < n {
                out.push((p, p + stride));
            } else if n > 1 && instance.boundary == Boundary::Periodic {
                out.push((p, p - c * stride));
            }
            stride *= n;
        }
    }
    out
}

struct Setup {
    dims: [usize; 3],
    ndim: usize,
    boundary: Boundary,
    start: Velocity,
    /// `dt / dx`, exact.
    dt_over_dx: Rational,
    /// The floating-point format of the run.
    arithmetic: Arithmetic,
}

fn unsupported(why: &str) -> SplitError {
    SplitError::mode_unsupported("exact", format!("the advection run has no arithmetic for this problem ({why})"))
}

fn setup(arithmetic: Arithmetic, instance: &ProblemInstance, schedule: &FlowSchedule, initial: &[f64], steps: u64) -> Result<Setup, SplitError> {
    if instance.solid.is_some() {
        return Err(unsupported("solid cells"));
    }
    if ["u_x", "u_y", "u_z"].iter().any(|n| instance.coefficients.get(*n).is_some_and(|c| c.values.is_some())) {
        return Err(unsupported("a speed given per place"));
    }
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let dims = [g(0), g(1), g(2)];
    if instance.grid.is_empty() || instance.grid.len() > 3 || dims.contains(&0) {
        return Err(SplitError::bad_input("grid", "the grid needs 1 to 3 sizes, each at least 1"));
    }
    if initial.len() != dims[0] * dims[1] * dims[2] {
        return Err(SplitError::bad_input("initial", format!("{} values for {} units", initial.len(), dims[0] * dims[1] * dims[2])));
    }
    if schedule.entries.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err(SplitError::bad_input("flow.velocity_schedule", "the steps must increase"));
    }
    let start = Velocity::of(instance);
    // every velocity of the run must be stable (REQ-ST-2)
    let template = crate::template::equations::advection_upwind();
    crate::template::check_stability(&template, &start.applied(instance), false)?;
    crate::template::whole_steps_only(&template, &start.applied(instance))?;
    for (s, v) in &schedule.entries {
        if *s < steps {
            crate::template::check_stability(&template, &v.applied(instance), false)?;
            crate::template::whole_steps_only(&template, &v.applied(instance))?;
        }
    }
    let dt_over_dx = instance.dt.checked_div(instance.spacing).ok_or_else(|| SplitError::bad_input("spacing, dt", "dt / dx does not fit an exact 128-bit fraction"))?;
    Ok(Setup { dims, ndim: instance.grid.len(), boundary: instance.boundary, start, dt_over_dx, arithmetic })
}

/// What is upstream of a unit along an axis.
#[derive(Clone, Copy)]
enum Up {
    Unit(usize),
    /// The unit's own value (an insulated edge, or a periodic axis of one point).
    Own,
    Zero,
}

impl Setup {
    /// The step's Courant numbers `C_a` as the nearest `f64` of the exact value.
    fn courant(&self, v: &Velocity) -> Result<[f64; 3], SplitError> {
        let mut c = [0.0f64; 3];
        for (a, slot) in c.iter_mut().enumerate().take(self.ndim) {
            *slot = self.arithmetic.round(v.speed[a].checked_mul(self.dt_over_dx).ok_or_else(|| SplitError::bad_input("flow", "a Courant number does not fit an exact 128-bit fraction"))?.to_f64());
        }
        Ok(c)
    }

    /// The neighbour of unit `p` one point along `axis` in direction `sign`.
    fn neighbour(&self, p: usize, axis: usize, sign: i64) -> Up {
        let c = [p % self.dims[0], p / self.dims[0] % self.dims[1], p / (self.dims[0] * self.dims[1])];
        let n = self.dims[axis] as i64;
        let mut x = c[axis] as i64 + sign;
        if x < 0 || x >= n {
            match self.boundary {
                Boundary::Insulated => return Up::Own,
                Boundary::Fixed => return Up::Zero,
                Boundary::Periodic => x = x.rem_euclid(n),
            }
        }
        if x as usize == c[axis] {
            return Up::Own;
        }
        let stride = [1, self.dims[0], self.dims[0] * self.dims[1]];
        Up::Unit(p - c[axis] * stride[axis] + x as usize * stride[axis])
    }

    /// The upstream neighbour of `p` along `axis` for the velocity `v`.
    fn upstream(&self, p: usize, axis: usize, v: &Velocity) -> Up {
        self.neighbour(p, axis, if v.negative[axis] { 1 } else { -1 })
    }

    /// One unit's step: `u - sum C_a * (u - upstream_a)`, axes in order, zero terms left out.
    fn step(&self, p: usize, u: f64, courant: &[f64; 3], v: &Velocity, read: &dyn Fn(usize) -> f64) -> f64 {
        let f = self.arithmetic;
        let mut total = 0.0;
        for a in 0..self.ndim {
            if courant[a] == 0.0 {
                continue;
            }
            let up = match self.upstream(p, a, v) {
                Up::Unit(w) => read(w),
                Up::Own => u,
                Up::Zero => 0.0,
            };
            total = f.add(total, f.mul(courant[a], f.sub(u, up)));
        }
        f.sub(u, total)
    }
}

/// The velocities of a run on boards (issue #575): from which step each holds, the first from 0, as Courant numbers
/// and directions, and the units each unit reads at any of them. Every velocity of `steps` steps is stable.
#[allow(clippy::type_complexity)]
pub(crate) fn for_boards(arithmetic: Arithmetic, instance: &ProblemInstance, schedule: &FlowSchedule, initial: &[f64], steps: u64) -> Result<(Vec<(u64, [f64; 3], [bool; 3])>, Vec<Vec<usize>>), SplitError> {
    let s = setup(arithmetic, instance, schedule, initial, steps)?;
    let mut flows = Vec::new();
    if schedule.entries.first().is_none_or(|e| e.0 > 0) {
        flows.push((0, s.start));
    }
    flows.extend(schedule.entries.iter().filter(|e| e.0 < steps).copied());
    let mut reads = vec![BTreeSet::new(); initial.len()];
    let mut out = Vec::with_capacity(flows.len());
    for (step, v) in flows {
        let courant = s.courant(&v)?;
        for (p, reads) in reads.iter_mut().enumerate() {
            for a in (0..s.ndim).filter(|&a| courant[a] != 0.0) {
                if let Up::Unit(w) = s.upstream(p, a, &v) {
                    reads.insert(w);
                }
            }
        }
        out.push((step, courant, v.negative));
    }
    Ok((out, reads.into_iter().map(|r| r.into_iter().collect()).collect()))
}

/// The advection of `instance` on one device, as a plain loop over the grid: the reference of [`run_advection`].
/// Returns the value of every unit after every step.
pub fn run_advection_single(instance: &ProblemInstance, schedule: &FlowSchedule, initial: &[f64], steps: u64) -> Result<Vec<Vec<f64>>, SplitError> {
    run_advection_single_in(Arithmetic::F64, instance, schedule, initial, steps)
}

/// [`run_advection_single`] in the given floating-point format.
pub fn run_advection_single_in(arithmetic: Arithmetic, instance: &ProblemInstance, schedule: &FlowSchedule, initial: &[f64], steps: u64) -> Result<Vec<Vec<f64>>, SplitError> {
    let s = setup(arithmetic, instance, schedule, initial, steps)?;
    let mut cur = arithmetic.all(initial);
    let mut states = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        let v = schedule.at(step, s.start);
        let courant = s.courant(&v)?;
        let next: Vec<f64> = (0..cur.len()).map(|p| s.step(p, cur[p], &courant, &v, &|w| cur[w])).collect();
        cur = next;
        states.push(cur.clone());
    }
    Ok(states)
}

/// The advection of `instance` split as `table` says, with the velocity of `schedule`. See the module's
/// description.
///
/// Errors: `E_UNSTABLE` when a velocity of the run breaks the stability condition; `E_BAD_INPUT` for the wrong
/// number of initial values or a schedule out of order; `E_MODE_UNSUPPORTED` for solid cells, speeds per place or a
/// table with a period other than 1; `E_PLAN_INVALID` when a part needs a value the table does not deliver although
/// the flow has not changed.
pub fn run_advection(instance: &ProblemInstance, schedule: &FlowSchedule, initial: &[f64], table: &ExchangeTable, steps: u64) -> Result<FlowRun, SplitError> {
    run_advection_tables(instance, schedule, initial, table, None, steps)
}

/// [`run_advection`] with the exchange to switch to given as a table too (`reversed`, a partition plan's
/// [`crate::plan::PartitionPlan::exchange_table_both_ways`]): after two parts switch, they exchange exactly what
/// that table lists between them, both ways, in place of all their units next to each other. So the bytes after a
/// switch are the plan's `exchange.if_reversed`. A value a part needs after the switch and the table does not
/// list is `E_PLAN_INVALID`. Two parts of which neither table has an exchange (cut along the flow) start one as in
/// [`run_advection`], and the switch has no interface. `None`: as [`run_advection`].
pub fn run_advection_tables(
    instance: &ProblemInstance,
    schedule: &FlowSchedule,
    initial: &[f64],
    table: &ExchangeTable,
    reversed: Option<&ExchangeTable>,
    steps: u64,
) -> Result<FlowRun, SplitError> {
    run_advection_tables_in(Arithmetic::F64, instance, schedule, initial, table, reversed, steps)
}

/// [`run_advection_tables`] in the given floating-point format; the reference is [`run_advection_single_in`]'s.
pub fn run_advection_tables_in(
    arithmetic: Arithmetic,
    instance: &ProblemInstance,
    schedule: &FlowSchedule,
    initial: &[f64],
    table: &ExchangeTable,
    reversed: Option<&ExchangeTable>,
    steps: u64,
) -> Result<FlowRun, SplitError> {
    let s = setup(arithmetic, instance, schedule, initial, steps)?;
    let n = initial.len();
    if table.part.len() != n || table.part.iter().any(|&p| p >= table.parts) {
        return Err(SplitError::plan_invalid("REQ-EXC-2", "parts", "the table does not give every unit a part"));
    }
    if table.flows.iter().any(|f| f.period_steps != 1) || table.interval.iter().any(|&i| i != 1) {
        return Err(unsupported("an exchange or update period other than every step"));
    }
    let part = &table.part;
    // what the table delivers, per ordered pair of parts
    let mut planned: BTreeMap<(usize, usize), BTreeSet<usize>> = BTreeMap::new();
    let mut interface: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for f in &table.flows {
        planned.entry((f.from, f.to)).or_default().extend(f.units.iter().copied());
        interface.insert((f.from.min(f.to), f.from.max(f.to)), f.interface);
    }
    // the units of each part next to another part, whichever way the flow runs: what is sent after a switch
    let mut border: BTreeMap<(usize, usize), BTreeSet<usize>> = BTreeMap::new();
    for p in 0..n {
        for a in 0..s.ndim {
            for sign in [-1, 1] {
                if let Up::Unit(w) = s.neighbour(p, a, sign) {
                    if part[w] != part[p] {
                        border.entry((part[w], part[p])).or_default().insert(w);
                    }
                }
            }
        }
    }
    // with a table for the switched exchange: what it lists per ordered pair of parts
    if let Some(r) = reversed {
        if r.part != table.part || r.flows.iter().any(|f| f.period_steps != 1) {
            return Err(SplitError::plan_invalid("REQ-FLOW-3", "exchange.if_reversed", "the both-ways table is for another split or period than the planned table"));
        }
        // (two parts without an interface have no exchange prepared: theirs starts as without a table)
        for f in table.flows.iter().chain(&r.flows) {
            border.remove(&(f.from, f.to));
            border.remove(&(f.to, f.from));
        }
        for f in &r.flows {
            border.entry((f.from, f.to)).or_default().extend(f.units.iter().copied());
        }
    }
    let mut both: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut switches = Vec::new();
    let mut measured: BTreeMap<(usize, usize), FlowMeasured> = BTreeMap::new();
    let mut cur = arithmetic.all(initial);
    let mut states = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        let v = schedule.at(step, s.start);
        let courant = s.courant(&v)?;
        // has the flow changed along an axis since the start?
        let changed = |a: usize| {
            let was = !s.start.speed[a].is_zero();
            let is = !v.speed[a].is_zero();
            is && (!was || s.start.negative[a] != v.negative[a])
        };
        // 1. every part checks, from the shared schedule, whether it now needs a value it is not sent
        for p in 0..n {
            for a in 0..s.ndim {
                if courant[a] == 0.0 {
                    continue;
                }
                let Up::Unit(w) = s.upstream(p, a, &v) else { continue };
                let (from, to) = (part[w], part[p]);
                if from == to {
                    continue;
                }
                let pair = (from.min(to), from.max(to));
                let switched_delivers = border.get(&(from, to)).is_some_and(|u| u.contains(&w));
                if (both.contains(&pair) && switched_delivers) || (!both.contains(&pair) && planned.get(&(from, to)).is_some_and(|u| u.contains(&w))) {
                    continue;
                }
                if both.contains(&pair) || (changed(a) && !switched_delivers) {
                    return Err(SplitError::plan_invalid(
                        "REQ-FLOW-3",
                        format!("unit {p}"),
                        format!("it reads unit {w} of part {from}, which the both-ways exchange of the two parts does not deliver"),
                    ));
                }
                if !changed(a) {
                    return Err(SplitError::plan_invalid(
                        "REQ-EXC-2",
                        format!("unit {p}"),
                        format!("it reads unit {w} of part {from}, which the table does not deliver, and the flow has not changed"),
                    ));
                }
                both.insert(pair);
                switches.push(Switch { step, a: pair.0, b: pair.1, interface: interface.get(&pair).copied() });
            }
        }
        // 2. the exchange of this step, before the update
        let mut halo: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); table.parts];
        let mut send = |from: usize, to: usize, units: &BTreeSet<usize>, switched: bool| {
            if units.is_empty() {
                return;
            }
            for &u in units {
                halo[to].insert(u, cur[u]);
            }
            let bytes = arithmetic.value_bytes() * units.len() as u64;
            let m = measured.entry((from, to)).or_insert(FlowMeasured {
                from,
                to,
                interface: interface.get(&(from.min(to), from.max(to))).copied(),
                exchanges: 0,
                bytes: 0,
                bytes_per_exchange: 0,
                bytes_per_exchange_both_ways: 0,
            });
            m.exchanges += 1;
            m.bytes += bytes;
            if switched {
                m.bytes_per_exchange_both_ways = bytes;
            } else {
                m.bytes_per_exchange = bytes;
            }
        };
        for (&(from, to), units) in &planned {
            if !both.contains(&(from.min(to), from.max(to))) {
                send(from, to, units, false);
            }
        }
        for &(a, b) in &both {
            for (from, to) in [(a, b), (b, a)] {
                if let Some(units) = border.get(&(from, to)) {
                    send(from, to, units, true);
                }
            }
        }
        // 3. the update: a value of another part is the one received
        let mut next = vec![0.0f64; n];
        for p in 0..n {
            let me = part[p];
            let read = |w: usize| if part[w] == me { cur[w] } else { halo[me].get(&w).copied().expect("checked in phase 1") };
            next[p] = s.step(p, cur[p], &courant, &v, &read);
        }
        cur = next;
        states.push(cur.clone());
    }
    Ok(FlowRun { states, measured: measured.into_values().collect(), switches })
}
