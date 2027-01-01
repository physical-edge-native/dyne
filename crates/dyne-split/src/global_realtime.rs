//! The solve by iteration of [`crate::global`] in the realtime mode (issue #561; REQ-EX-2, REQ-GL-1): no part waits,
//! and messages are late or lost.
//!
//! One step is one round, at every part's own deadline:
//!
//! 1. every part sends its border values, and takes the newest that have arrived of its neighbours';
//! 2. the global component may answer with a correction (below), which the parts it reaches in this step add;
//! 3. every part does one Jacobi sweep from its own values and the newest it has of the others'.
//!
//! **Why it converges.** Steps 1 and 3 alone are the asynchronous Jacobi iteration. For a system in which no unit's
//! weights add up to more than 1, some unit's to less, and every unit depends on such a one (the Poisson problem with
//! fixed edges), it converges to the solution from any start, whatever is late or lost, as long as every
//! border value is replaced by a newer one again and again (Chazan and Miranker, "Chaotic relaxation", 1969).
//!
//! **When it ends.** A part whose border values of one step have all arrived, in time or later, knows its residual of
//! that step, and sends the two sums of [`crate::global`]'s summary. (A device keeps its values of the last steps for
//! it.) With every part's summary of one step the global component knows the residual of the whole field at that
//! step, not one put together from several steps, and ends the solve when it is within the tolerance. A
//! step of which a message is lost has no such residual, and a later one decides. The run ends where the decision is made;
//! that it reaches the parts is not simulated.
//!
//! **When it corrects.** Only in the step the residual is of, and only while its corrections pay: before the
//! `k`-th further one the sum of the residual's squares must be at most `100 · 0.999^k` times the first one. A correction that
//! reaches some parts and not others can disturb the field, so without this condition disturbance and correction could
//! follow each other for ever. With it, only finitely many corrections are possible while the residual is above the
//! tolerance, and after the last of them the sweeps alone converge. A solve that converges well never meets it: with
//! every message in time the run is then the synchronous mode's (`exact`), bit for bit.
//!
//! The result is compared with [`crate::global::solve_single_in`], the solve on one device, by the relative L2 difference.
//! Both end at a residual, so on a large grid the difference can be larger than the tolerance of the residual: a smaller
//! `solve_tolerance` makes it smaller.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::SplitError;
use crate::global::{arithmetic_of, convergence_of, solve_dense, solve_single_in, Iteration};
use crate::matching::Demand;
use crate::plan::{PartitionPlan, PerStep};
use crate::realtime_run::{relative_l2, Channel, Delivery, RealtimeOptions, SummaryTraffic, SummaryWay};

/// The result of [`solve_plan_realtime`].
#[derive(Clone, Debug, PartialEq)]
pub struct RealtimeSolve {
    /// The value of every unit where the run ended.
    pub values: Vec<f64>,
    /// The global component found a residual within the tolerance.
    pub converged: bool,
    /// Steps run; every one but the last of a converged run ends with a sweep.
    pub iterations: u64,
    pub sweeps: u64,
    /// How often the global component corrected.
    pub corrected: u64,
    /// The largest magnitude of the residual of `values`.
    pub residual_max: f64,
    /// The relative L2 difference from the solve on one device, and whether it is within the tolerance of the options.
    pub error: f64,
    pub within: bool,
    /// The sweeps of the solve on one device, and whether it converged.
    pub single_sweeps: u64,
    pub single_converged: bool,
    /// What happened to the border values, per flow of the exchange table.
    pub deliveries: Vec<Delivery>,
    /// What every part exchanged with the global component; empty for a plan without one.
    pub summaries: Vec<SummaryTraffic>,
}

/// Solves the plan's globally reaching field for `rhs` in the realtime mode; see the module's description. The
/// solve's tolerance and the most steps are the plan's ([`crate::global::convergence_of`]); `options.tolerance` is the one of
/// the comparison with one device. `summary_arrival` is that of
/// [`crate::realtime_run::run_graph_realtime_with_global`].
///
/// Errors: `E_PLAN_INVALID` when the plan does not deliver what a part reads, is not for a solve by iteration, or has
/// several parts and no global component; `E_BAD_INPUT` for a message that arrives before it is sent; `E_MODE_UNSUPPORTED` for several
/// fields or number formats; `E_GLOBAL_WITHOUT_COARSE` as in [`crate::global::solve_plan`].
pub fn solve_plan_realtime(
    demand: &Demand,
    plan: &PartitionPlan,
    rhs: &[f64],
    options: &RealtimeOptions<'_>,
    summary_arrival: &dyn Fn(usize, SummaryWay, u64) -> Option<u64>,
) -> Result<RealtimeSolve, SplitError> {
    let n = demand.units.len();
    if rhs.len() != n {
        return Err(SplitError::bad_input("rhs", format!("{} values for {} units", rhs.len(), n)));
    }
    if demand.fields.len() != 1 {
        return Err(SplitError::mode_unsupported("realtime", format!("the iterative solve handles one field and the graph has {}", demand.fields.len())));
    }
    if let Some(i) = plan.interfaces.iter().find(|i| matches!(i.exchange.per_step, PerStep::Times(_))) {
        return Err(SplitError::plan_invalid("REQ-EXC-1", format!("interfaces[{}].exchange.per_step", i.id), "a field solved by iteration exchanges until converged"));
    }
    if plan.global.is_none() && plan.parts.len() > 1 {
        return Err(SplitError::plan_invalid("REQ-SP-4", "global", "the plan has no global component"));
    }
    let ar = arithmetic_of(plan)?;
    let it = Iteration::new_in(ar, demand, rhs.to_vec())?;
    let (tolerance, most) = convergence_of(plan);
    let mut own = vec![0.0f64; n];
    let mut run = RealtimeIteration::new(it, demand, plan, &own, 0)?;
    let mut done = false;
    while run.step < most && !done {
        done = run.round(&mut own, options.arrival, summary_arrival)?;
    }
    let RealtimeIteration { it, corrected, step, deliveries, summaries, .. } = run;
    let residual_max = (0..n).map(|i| ar.sub(it.sweep_unit(i, |j| own[j]), own[i]).abs()).fold(0.0, f64::max);
    let (single, single_sweeps, single_converged) = solve_single_in(ar, demand, &it.rhs, tolerance, most);
    let error = relative_l2(&own, &single);
    Ok(RealtimeSolve {
        converged: done,
        iterations: step,
        sweeps: step - u64::from(done),
        corrected,
        residual_max,
        within: error <= options.tolerance,
        error,
        single_sweeps,
        single_converged,
        deliveries,
        summaries,
        values: own,
    })
}

/// The solve in the realtime mode one round at a time, from the values of all units: of [`solve_plan_realtime`], and of
/// a run whose plan can change between two rounds. It holds what is on its way, and what the global component knows.
#[derive(Clone, Debug)]
pub(crate) struct RealtimeIteration {
    it: Iteration,
    /// The part of every unit, and how many there are.
    part: Vec<usize>,
    parts: usize,
    flows: Vec<crate::exec::Flow>,
    has_global: bool,
    tolerance: f64,
    coarse: Vec<Vec<f64>>,
    /// Every part's copies of the others' border values: `copy[p][j]`, `None` where the plan delivers none.
    copy: Vec<Vec<Option<f64>>>,
    channels: Vec<Channel>,
    stale_run: Vec<u64>,
    /// Residuals the global component will know: the step it knows it at, the step it is of, the parts' sums, the sum of squares.
    known: Vec<(u64, u64, Vec<f64>, f64)>,
    /// What the sum of squares must not exceed for a correction (see the module's description).
    limit: Option<f64>,
    /// The corrections so far, and the step that comes next.
    pub(crate) corrected: u64,
    step: u64,
    deliveries: Vec<Delivery>,
    summaries: Vec<SummaryTraffic>,
}

impl RealtimeIteration {
    /// Before step `first`; every part knows `start`, the values of all units, and nothing is on its way.
    pub(crate) fn new(it: Iteration, demand: &Demand, plan: &PartitionPlan, start: &[f64], first: u64) -> Result<RealtimeIteration, SplitError> {
        let table = plan.exchange_table(demand)?;
        let (part, np, n, ar) = (&table.part, table.parts, start.len(), it.arithmetic());
        let mut coarse = vec![vec![0.0f64; np]; np];
        for i in 0..n {
            coarse[part[i]][part[i]] = ar.add(coarse[part[i]][part[i]], 1.0);
            for &(j, wij) in &it.weights[i] {
                coarse[part[i]][part[j]] = ar.sub(coarse[part[i]][part[j]], wij);
            }
        }
        let mut copy: Vec<Vec<Option<f64>>> = vec![vec![None; if np > 1 { n } else { 0 }]; np];
        for f in &table.flows {
            for &u in &f.units {
                copy[f.to][u] = Some(start[u]);
            }
        }
        for (i, inputs) in it.weights.iter().enumerate() {
            if let Some(&(j, _)) = inputs.iter().find(|&&(j, _)| part[j] != part[i] && copy[part[i]][j].is_none()) {
                return Err(SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("unit {i} reads unit {j} of another part, which the plan's exchange does not deliver")));
            }
        }
        let deliveries =
            table.flows.iter().map(|f| Delivery { interface: f.interface, from: f.from, to: f.to, values: 0, sent: 0, late: 0, lost: 0, stale_steps: 0, longest_stale_run: 0 }).collect();
        let summaries = if let Some(g) = &plan.global {
            let number = g.bytes_per_number();
            (0..np).map(|part| SummaryTraffic { part, summary_bytes: 2 * number, correction_bytes: number * np as u64, summaries: 0, corrections: 0, late: 0, lost: 0, newest_answer: 0 }).collect()
        } else {
            Vec::new()
        };
        Ok(RealtimeIteration {
            channels: table.flows.iter().map(|_| Channel { pending: Vec::new(), latest: None }).collect(),
            stale_run: vec![0u64; table.flows.len()],
            has_global: plan.global.is_some(),
            tolerance: convergence_of(plan).0,
            parts: np,
            part: table.part,
            flows: table.flows,
            it,
            coarse,
            copy,
            known: Vec::new(),
            limit: None,
            corrected: 0,
            step: first,
            deliveries,
            summaries,
        })
    }

    /// One step from the values `own`, which it changes. `true`: the global component knows a residual within the tolerance, and
    /// the step ended there, without a sweep. The arrivals are those of [`solve_plan_realtime`].
    pub(crate) fn round(&mut self, own: &mut Vec<f64>, arrival: &dyn Fn(usize, u64) -> Option<u64>, summary_arrival: &dyn Fn(usize, SummaryWay, u64) -> Option<u64>) -> Result<bool, SplitError> {
        let after = |at: Option<u64>, sent: u64| match at {
            Some(at) if at < sent => Err(SplitError::bad_input("arrival", format!("a message sent for step {sent} cannot arrive at step {at}"))),
            at => Ok(at),
        };
        let (it, part, flows) = (&self.it, &self.part, &self.flows);
        let (n, np, step, ar, measure) = (own.len(), self.parts, self.step, it.arithmetic(), it.measure);
        // 1. the border values, and when every part has all of this step's
        let mut complete = vec![Some(step); np];
        for (i, f) in flows.iter().enumerate() {
            let (channel, d) = (&mut self.channels[i], &mut self.deliveries[i]);
            let at = after(arrival(i, step), step)?;
            let payload: Vec<f64> = f.units.iter().map(|&u| own[u]).collect();
            d.sent += 1;
            d.values = payload.len() as u64;
            complete[f.to] = complete[f.to].zip(at).map(|(a, b)| a.max(b));
            match at {
                None => d.lost += 1,
                Some(at) => {
                    d.late += u64::from(at > step);
                    channel.pending.push((at, step, payload));
                }
            }
            let before = channel.latest.as_ref().map(|(sent, _)| *sent);
            channel.deliver(step);
            // (only a new message replaces the copies: an older one would undo a correction)
            if let Some((_, payload)) = channel.latest.as_ref().filter(|(sent, _)| Some(*sent) != before) {
                for (&u, &x) in f.units.iter().zip(payload) {
                    self.copy[f.to][u] = Some(x);
                }
            }
            if at == Some(step) {
                self.stale_run[i] = 0;
            } else {
                self.stale_run[i] += 1;
                d.stale_steps += 1;
                d.longest_stale_run = d.longest_stale_run.max(self.stale_run[i]);
            }
        }
        // the residual of this step, and when the global component has all of its summaries
        let (mut sums, mut squares, mut largest) = (vec![0.0f64; np], vec![0.0f64; np], vec![0.0f64; np]);
        for i in 0..n {
            let r = ar.sub(it.sweep_unit(i, |j| own[j]), own[i]);
            sums[part[i]] = ar.add(sums[part[i]], r);
            squares[part[i]] = ar.add(squares[part[i]], measure.square(r));
            largest[part[i]] = largest[part[i]].max(r.abs());
        }
        let mut all = Some(step);
        for (p, ready) in complete.into_iter().enumerate() {
            let at = match (ready, self.summaries.get_mut(p)) {
                (Some(sent), Some(t)) => {
                    let at = after(summary_arrival(p, SummaryWay::Up, sent), sent)?;
                    t.summaries += 1;
                    t.late += u64::from(at.is_some_and(|at| at > step));
                    t.lost += u64::from(at.is_none());
                    at
                }
                (ready, _) => ready,
            };
            all = all.zip(at).map(|(a, b)| a.max(b));
        }
        if let Some(at) = all {
            self.known.push((at, step, sums, squares.iter().zip(&largest).fold(0.0, |a, (&x, &most)| ar.add(a, measure.of_part(x, most)))));
        }
        // 2. what the global component does with the residuals it knows from this step on
        let (now, later): (Vec<_>, Vec<_>) = core::mem::take(&mut self.known).into_iter().partition(|k| k.0 <= step);
        self.known = later;
        if now.iter().any(|k| measure.converged(k.3, self.tolerance)) {
            self.step += 1;
            return Ok(true);
        }
        // (as in the synchronous mode there is none before the first sweep)
        if let Some((_, _, sums, _)) = now.into_iter().find(|k| k.1 == step && step > 0 && k.3 <= *self.limit.get_or_insert(100.0 * k.3)) {
            if self.has_global {
                let e = solve_dense(ar, &self.coarse, &sums).ok_or_else(|| SplitError::global_without_coarse("0"))?;
                (self.limit, self.corrected) = (self.limit.map(|l| 0.999 * l), self.corrected + 1);
                let mut reached = vec![false; np];
                for (p, t) in self.summaries.iter_mut().enumerate() {
                    let at = after(summary_arrival(p, SummaryWay::Down, step), step)?;
                    t.corrections += 1;
                    t.late += u64::from(at.is_some_and(|at| at > step));
                    t.lost += u64::from(at.is_none());
                    reached[p] = at == Some(step);
                    if reached[p] {
                        t.newest_answer = self.corrected;
                    }
                }
                for i in 0..n {
                    if reached[part[i]] {
                        own[i] = ar.add(own[i], e[part[i]]);
                    }
                }
                for (copies, _) in self.copy.iter_mut().zip(&reached).filter(|(_, &r)| r) {
                    for (j, x) in copies.iter_mut().enumerate() {
                        *x = x.map(|x| ar.add(x, e[part[j]]));
                    }
                }
            }
        }
        // 3. the sweep
        *own = (0..n).map(|i| it.sweep_unit(i, |j| if part[j] == part[i] { own[j] } else { self.copy[part[i]][j].unwrap_or(0.0) })).collect();
        self.step += 1;
        Ok(false)
    }
}
