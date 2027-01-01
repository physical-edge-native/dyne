//! The global component of a classical solver, on the Poisson equation (issue #561; the maintainer's instructions of
//! 2026-12-27, REQ-SP-4 and REQ-GL-1).
//!
//! A field that reaches everywhere in one step cannot be advanced by one exchange between neighbours: every point
//! depends on every other. Split over parts, it is solved by iteration, and the partition plan then carries a
//! **global component** (`plan.global`): one device that sees the whole domain coarsely.
//!
//! The system solved is the one the coupling graph states: for every unit `i`
//!
//! ```text
//! u_i - sum over its inputs j of w_ij * u_j = c_i        (w_ij: the strength of the edge j -> i)
//! ```
//!
//! which for the Poisson template (`w = 1 / (2 d)` to each neighbour, nothing beyond the box) is the usual
//! second-order discrete Poisson equation with the value zero outside the box, `c = h² f / (2 d)`.
//!
//! One iteration, as the plan's settings say (`per_step = until_converged` on the interfaces, `per_step =
//! each_iteration` on the global component):
//!
//! 1. neighbouring parts exchange their border values (the interfaces' exchange, halo width from the plan);
//! 2. every part computes its residual `r_i = c_i + sum_j w_ij u_j - u_i` and sends the global component a
//!    **summary** of two numbers: the sum of its residuals and the sum of their squares;
//! 3. the global component stops the iteration if the residual's 2-norm is within the tolerance relative to the
//!    right-hand side's 2-norm (in `f64`); otherwise it
//!    solves the **coarse problem** (one unknown per part: the system restricted to functions that are constant on
//!    each part) and returns the **correction**: one number per part;
//! 4. every part adds its part's correction to its values (and its neighbours' corrections to its copies of their
//!    border values), which completes the iteration that the sweep before it began, then does the next Jacobi sweep.
//!
//! An iteration is thus one sweep and **then** one coarse correction, as the maintainer's instructions say; the
//! correction needs the residual after the sweep, so it follows the next exchange. The first round has no sweep
//! before it and makes no correction (until 2026-12-28 it did, and every correction came before its sweep).
//!
//! Without step 3's correction this is the Jacobi iteration, and the split run then equals the single-device
//! Jacobi iteration bit for bit ([`solve_plan`] with `use_global = false`, [`solve_single`]). With the correction
//! the iteration is another one: it converges to the same solution within the tolerance in fewer iterations, but
//! not to the bits of the plain Jacobi iteration. What the split run then equals bit for bit is the same two-level
//! iteration run on one device ([`solve_two_level_single`]: the same parts, summaries, coarse solve and order of
//! sums, with every value in one array and nothing exchanged). The plan records both: the reference of the
//! bit-exact equivalence and the tolerance by which the difference from the plain single-device solve is judged. The
//! solver bounds the residual of each run, not the difference of two solutions; a bound on that follows with the
//! condition number of the system ([`crate::plan::difference_bound`]), and without it the tolerance is a criterion.
//!
//! One field only: a graph with more than one field is refused rather than solved as one system. The boundary is
//! the graph's: a unit without a neighbour on some side simply has no term there, which for the Poisson template is
//! the value zero outside the box (a fixed boundary); a problem stated with another boundary is not what this
//! solves, and the caller must not pass it.
//! All sums run in increasing unit order and the coarse solve is Gaussian elimination in a fixed order, so the
//! same plan gives the same bits on every platform.
//!
//! What is not here yet: the estimate of the iteration count and the requirement that it stays nearly constant as
//! parts are added (REQ-GL-2; one constant per part is the smallest coarse space, and Jacobi is the simplest
//! smoother), a run with one thread per device, and a global model for a learned solver.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

use crate::builtin_run::Arithmetic;
use crate::error::SplitError;
use crate::exec::Measured;
use crate::matching::Demand;
use crate::norm::Measure;
use crate::plan::{PartitionPlan, PerStep};

/// The result of [`solve_plan`].
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalRun {
    /// The value of every unit.
    pub values: Vec<f64>,
    /// Iterations: rounds of exchange and residual check. Every round but the one that finds the residual within
    /// the tolerance also sweeps, so a converged run did `iterations - 1` sweeps; every round between the first and
    /// the last also corrects.
    pub iterations: u64,
    /// Jacobi sweeps done.
    pub sweeps: u64,
    pub converged: bool,
    /// The largest residual magnitude at the last check.
    pub residual_max: f64,
    /// What went over every interface and direction: one exchange per residual check.
    pub measured: Vec<Measured>,
    /// Messages to and from the global component, and their bytes (parts on the global component's own device
    /// send nothing over a network but are counted here all the same).
    pub summaries: u64,
    pub summary_bytes: u64,
    pub corrections: u64,
    pub correction_bytes: u64,
    /// The largest residual magnitude at every check, in order (`iterations` values).
    pub residual_history: Vec<f64>,
    /// Jacobi sweeps done by every part.
    pub sweeps_per_part: Vec<u64>,
    /// The iteration after which the global component was no longer used although the run asked for it
    /// ([`GlobalOptions::global_until`]); `None` when it was used to the end or never.
    pub global_lost_after: Option<u64>,
}

/// Settings of [`solve_plan_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalOptions {
    /// Use the plan's global component.
    pub use_global: bool,
    /// The global component answers only in the first so many iterations; after them the parts go on with their
    /// exchange and sweeps alone, without summaries and corrections (the global component's device is lost).
    /// `None`: to the end.
    pub global_until: Option<u64>,
}

/// The weights of the system, per unit: `(input, w)` in increasing input order.
pub(crate) fn weights(f: Arithmetic, demand: &Demand) -> Vec<Vec<(usize, f64)>> {
    let mut w: Vec<Vec<(usize, f64)>> = vec![Vec::new(); demand.units.len()];
    for e in &demand.edges {
        w[e.dst].push((e.src, f.round(e.strength.num() as f64 / e.strength.den() as f64)));
    }
    for v in w.iter_mut() {
        v.sort_by_key(|x| x.0);
    }
    w
}

/// The Jacobi iteration on one device: sweeps until the residual's 2-norm is at most `tolerance` times the
/// right-hand side's 2-norm, or `max_sweeps` sweeps. Returns the values, the sweeps and whether it
/// converged.
/// The boundary is not part of the graph: the value outside the grid is taken as 0. A caller that has the problem
/// checks it first ([`crate::solvers::check_poisson`]) or uses [`crate::solvers::solve_poisson`].
pub fn solve_single(demand: &Demand, rhs: &[f64], tolerance: f64, max_sweeps: u64) -> (Vec<f64>, u64, bool) {
    solve_single_in(Arithmetic::F64, demand, rhs, tolerance, max_sweeps)
}

/// [`solve_single`] in the given floating-point format: the right-hand side, the weights and every operation are
/// rounded to it. In `f32` a residual can stop falling before it is within a small tolerance; the sweeps then run
/// to `max_sweeps` and the result says that it did not converge.
pub fn solve_single_in(f: Arithmetic, demand: &Demand, rhs: &[f64], tolerance: f64, max_sweeps: u64) -> (Vec<f64>, u64, bool) {
    let n = demand.units.len();
    assert_eq!(rhs.len(), n, "one right-hand side value per unit");
    // (a right-hand side the format cannot hold is not solved: the split solve says why)
    let Ok(measure) = Measure::of(f, rhs) else { return (vec![0.0; n], 0, false) };
    let rhs = &f.all(rhs)[..];
    let w = weights(f, demand);
    let mut u = vec![0.0f64; n];
    let mut sweeps = 0;
    loop {
        let mut next = vec![0.0f64; n];
        let (mut squares, mut largest) = (0.0f64, 0.0f64);
        for i in 0..n {
            let mut x = rhs[i];
            for &(j, wij) in &w[i] {
                x = f.add(x, f.mul(wij, u[j]));
            }
            let r = f.sub(x, u[i]);
            squares = f.add(squares, measure.square(r));
            largest = largest.max(r.abs());
            next[i] = x;
        }
        if measure.converged(measure.of_part(squares, largest), tolerance) {
            return (u, sweeps, true);
        }
        if sweeps == max_sweeps {
            return (u, sweeps, false);
        }
        u = next;
        sweeps += 1;
    }
}

/// Solves the plan's globally reaching field for the right-hand side `rhs` (one value per unit), following the
/// plan: the interfaces' halo and direction, exchanges until converged, and the global component's summary and
/// correction each iteration. With `use_global = false` the correction is left out (the plain Jacobi iteration over
/// the parts), which is only for comparison: a plan that splits such a field always has a global component.
///
/// Errors: `E_PLAN_INVALID` when the plan and the graph disagree or the plan has no global component although
/// `use_global` asks for one; `E_GLOBAL_WITHOUT_COARSE` when the coarse problem cannot be solved (the system does
/// not fix the level of the solution, for example a periodic box).
/// As in [`solve_single`] the value outside the grid is taken as 0; [`crate::solvers::solve_poisson`] refuses a
/// problem with another boundary.
pub fn solve_plan(demand: &Demand, plan: &PartitionPlan, rhs: &[f64], use_global: bool) -> Result<GlobalRun, SplitError> {
    solve_plan_with(demand, plan, rhs, &GlobalOptions { use_global, global_until: None })
}

/// Why a solve that used up its rounds did not reach the plan's tolerance, and what to do: one line for the reader.
/// `values` and `residual_max` are what it ended with.
///
/// A value of the residual is a sum of at most `terms + 2` numbers, so rounding can make it as large as
/// `(terms + 3) e` times the magnitudes in it, `e` being the format's unit of rounding. A residual that is no larger
/// than that need not fall any further, whatever the number of rounds; a larger one was still on its way.
#[cfg(feature = "std")]
pub(crate) fn why_not_converged(demand: &Demand, plan: &PartitionPlan, rhs: &[f64], values: &[f64], residual_max: f64) -> Result<alloc::string::String, SplitError> {
    let ar = arithmetic_of(plan)?;
    let (tolerance, rounds) = convergence_of(plan);
    let rhs = ar.all(rhs);
    let mut terms = vec![0u32; demand.units.len()];
    demand.edges.iter().for_each(|e| terms[e.dst] += 1);
    let (name, unit) = if ar == Arithmetic::F32 { ("f32", f64::from(f32::EPSILON) / 2.0) } else { ("f64", f64::EPSILON / 2.0) };
    let of_rounding = f64::from(terms.into_iter().max().unwrap_or(0) + 3) * unit;
    let largest = |v: &[f64]| crate::norm::largest(v.iter().copied());
    if !residual_max.is_finite() || values.iter().any(|x| !x.is_finite()) {
        let wide = if ar == Arithmetic::F32 { ", or compute in f64" } else { "" };
        return Ok(format!("the values left the range of {name}: more rounds do not help; choose units in which the source and the solution are of ordinary size{wide}"));
    }
    let by = crate::norm::factor(Arithmetic::F64, largest(values).max(largest(&rhs)));
    let norm = |v: &[f64]| v.iter().map(|x| (x * by) * (x * by)).sum::<f64>().sqrt();
    let stuck = residual_max <= of_rounding * (largest(&rhs) + 2.0 * largest(values));
    // the relative residual that rounding can make, as one digit, and above the tolerance that was missed
    let reachable = of_rounding * (1.0 + 2.0 * norm(values) / norm(&rhs));
    let larger = {
        let x = reachable.max(2.0 * tolerance);
        let power = x.log10().floor();
        format!("{}e{power}", (x / 10f64.powf(power) - 1e-9).ceil())
    };
    let wide = if ar == Arithmetic::F32 { ", or compute in f64 (`numeric: f64` for the devices, and no compute_format=f32)" } else { "" };
    let larger = if larger.parse::<f64>().is_ok_and(|t| t < 1.0) { format!("split again with a larger tolerance (--set solve_tolerance={larger}){wide}") } else { format!("split again with a larger tolerance (--set solve_tolerance){wide}") };
    Ok(if stuck {
        format!("the residual that is left is no larger than what rounding in {name} can make here, so more rounds need not make it smaller, and the tolerance {tolerance:e} may be out of reach: {larger}")
    } else if reachable > tolerance {
        format!("the residual was still larger than what rounding can make: more than {rounds} rounds bring it down (--set solve_max_exchanges), but rounding in {name} may keep it above the tolerance {tolerance:e}: {larger}")
    } else {
        format!("the residual was still larger than what rounding can make: split again with more than {rounds} rounds (--set solve_max_exchanges) or a larger tolerance than {tolerance:e} (--set solve_tolerance)")
    })
}

/// The floating-point format of the plan's parts, which must be one; the global component computes in it too.
pub(crate) fn arithmetic_of(plan: &PartitionPlan) -> Result<Arithmetic, SplitError> {
    #[cfg(feature = "std")]
    return crate::formats::one_float(plan, "the solve by iteration");
    #[cfg(not(feature = "std"))]
    {
        let _ = plan;
        Ok(Arithmetic::F64)
    }
}

/// [`solve_plan`] with settings: the global component may stop answering after some iterations. The parts then
/// continue from the values they have; the iteration still converges (it is the one without a global component
/// from there on), only more slowly. With `global_until: None` this is [`solve_plan`], bit for bit.
pub fn solve_plan_with(demand: &Demand, plan: &PartitionPlan, rhs: &[f64], options: &GlobalOptions) -> Result<GlobalRun, SplitError> {
    let use_global = options.use_global;
    let n = demand.units.len();
    if rhs.len() != n {
        return Err(SplitError::bad_input("rhs", format!("{} values for {} units", rhs.len(), n)));
    }
    if demand.fields.len() != 1 {
        return Err(SplitError::mode_unsupported(plan.mode.clone(), format!("the iterative solve handles one field and the graph has {}", demand.fields.len())));
    }
    let ar = arithmetic_of(plan)?;
    let measure = Measure::of(ar, rhs)?;
    let rhs = &ar.all(rhs)[..];
    let table = plan.exchange_table(demand)?;
    let part = &table.part;
    let np = table.parts;
    let global = match (&plan.global, use_global) {
        (Some(g), true) => Some(g),
        (None, true) => return Err(SplitError::plan_invalid("REQ-SP-4", "global", "the plan has no global component")),
        (_, false) => None,
    };
    if let Some(i) = plan.interfaces.iter().find(|i| matches!(i.exchange.per_step, PerStep::Times(_))) {
        return Err(SplitError::plan_invalid("REQ-EXC-1", format!("interfaces[{}].exchange.per_step", i.id), "a field solved by iteration exchanges until converged"));
    }
    let (tolerance, max_exchanges) = convergence_of(plan);
    let w = weights(ar, demand);
    let mut mine: Vec<Vec<usize>> = vec![Vec::new(); np];
    for (u, &p) in part.iter().enumerate() {
        mine[p].push(u);
    }
    // the coarse matrix: a_c[p][q] = sum over i in p, j in q of A_ij, with A = I - W
    let mut coarse = vec![vec![0.0f64; np]; np];
    for i in 0..n {
        coarse[part[i]][part[i]] = ar.add(coarse[part[i]][part[i]], 1.0);
        for &(j, wij) in &w[i] {
            coarse[part[i]][part[j]] = ar.sub(coarse[part[i]][part[j]], wij);
        }
    }
    // (a value and a number of a summary: 4 bytes where both sides compute in f32, as the plan counts them)
    let single = demand.values_in_device_format && ar == Arithmetic::F32;
    let value_bytes = plan.global.as_ref().map_or(8, |g| g.bytes_per_number());
    let mut measured: Vec<Measured> = table
        .flows
        .iter()
        .map(|f| Measured {
            interface: f.interface,
            from: f.from,
            to: f.to,
            bytes_per_exchange: f.units.iter().map(|&v| crate::matching::sent_bytes(demand.edges.iter().filter(|e| e.src == v).map(|e| e.bytes).max().unwrap_or(0), single)).sum(),
            values_per_exchange: f.units.len() as u64,
            exchanges: 0,
            period_steps: f.period_steps,
            bytes: 0,
        })
        .collect();
    // every part's own values and its copies of other parts' border values
    let mut own: Vec<BTreeMap<usize, f64>> = mine.iter().map(|us| us.iter().map(|&u| (u, 0.0)).collect()).collect();
    let mut halo: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); np];
    let mut run = GlobalRun {
        values: Vec::new(),
        iterations: 0,
        sweeps: 0,
        converged: false,
        residual_max: f64::INFINITY,
        measured: Vec::new(),
        summaries: 0,
        summary_bytes: 0,
        corrections: 0,
        correction_bytes: 0,
        residual_history: Vec::new(),
        sweeps_per_part: vec![0; np],
        global_lost_after: None,
    };
    let planned = global;
    let mut missing: Option<(usize, usize)> = None;
    loop {
        run.iterations += 1;
        // the global component answers in the first `global_until` iterations only
        let global = match options.global_until {
            Some(k) if run.iterations > k => {
                if planned.is_some() && run.global_lost_after.is_none() {
                    run.global_lost_after = Some(k);
                }
                None
            }
            _ => planned,
        };
        // 1. the interfaces' exchange
        for (f, m) in table.flows.iter().zip(measured.iter_mut()) {
            for &v in &f.units {
                let x = own[f.from][&v];
                halo[f.to].insert(v, x);
            }
            m.exchanges += 1;
            m.bytes += m.bytes_per_exchange;
        }
        // 2. residuals and summaries, part by part
        let mut sums = vec![0.0f64; np];
        let mut squares = vec![0.0f64; np];
        let mut rmax = 0.0f64;
        for p in 0..np {
            let mut local_max = 0.0f64;
            for &i in &mine[p] {
                let mut x = rhs[i];
                for &(j, wij) in &w[i] {
                    let uj = match own[p].get(&j) {
                        Some(&x) => x,
                        None => match halo[p].get(&j) {
                            Some(&x) => x,
                            None => {
                                missing.get_or_insert((i, j));
                                0.0
                            }
                        },
                    };
                    x = ar.add(x, ar.mul(wij, uj));
                }
                let ri = ar.sub(x, own[p][&i]);
                sums[p] = ar.add(sums[p], ri);
                squares[p] = ar.add(squares[p], measure.square(ri));
                local_max = local_max.max(ri.abs());
            }
            squares[p] = measure.of_part(squares[p], local_max);
            rmax = rmax.max(local_max);
            if global.is_some() {
                run.summaries += 1;
                run.summary_bytes += 2 * value_bytes;
            }
        }
        if let Some((i, j)) = missing {
            return Err(SplitError::plan_invalid(
                "REQ-EXC-2",
                "interfaces",
                format!("unit {i} reads unit {j} of another part, which the plan's exchange does not deliver"),
            ));
        }
        run.residual_max = rmax;
        run.residual_history.push(rmax);
        // 3. the global component: stop (the residual's 2-norm against the right-hand side's, from the parts' sums
        //    of squares added in part order), or solve the coarse problem
        let mut total = 0.0f64;
        for sq in &squares {
            total = ar.add(total, *sq);
        }
        if measure.converged(total, tolerance) {
            run.converged = true;
            break;
        }
        if run.iterations >= max_exchanges {
            break;
        }
        // the correction follows a sweep: none before the first
        let global = global.filter(|_| run.iterations > 1);
        let correction = match global {
            None => vec![0.0f64; np],
            Some(_) => {
                let e = solve_dense(ar, &coarse, &sums).ok_or_else(|| {
                    SplitError::global_without_coarse(plan.global.as_ref().map_or("?".to_string(), |g| g.fields.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(",")))
                })?;
                run.corrections += np as u64;
                run.correction_bytes += np as u64 * np as u64 * value_bytes;
                e
            }
        };
        // 4. correct, then one Jacobi sweep on the corrected values
        for p in 0..np {
            if global.is_some() {
                for (_, x) in own[p].iter_mut() {
                    *x = ar.add(*x, correction[p]);
                }
                for (&j, x) in halo[p].iter_mut() {
                    *x = ar.add(*x, correction[part[j]]);
                }
            }
            // the sweep, computed as on one device: c + sum w u, inputs in increasing order
            let mut next = BTreeMap::new();
            for &i in &mine[p] {
                let mut x = rhs[i];
                for &(j, wij) in &w[i] {
                    x = ar.add(x, ar.mul(wij, own[p].get(&j).or_else(|| halo[p].get(&j)).copied().unwrap_or(0.0)));
                }
                next.insert(i, x);
            }
            own[p] = next;
            run.sweeps_per_part[p] += 1;
        }
        run.sweeps += 1;
    }
    let mut values = vec![0.0f64; n];
    for p in own {
        for (u, x) in p {
            values[u] = x;
        }
    }
    run.values = values;
    run.measured = measured;
    Ok(run)
}

/// The iteration of [`solve_plan`], one round at a time from the values of all units: for a run whose plan can
/// change between two rounds (a device is lost). The values, the residuals and the sums are formed in the same
/// order as there, so rounds under one plan give the bits of [`solve_plan`].
#[derive(Clone, Debug)]
pub struct Iteration {
    pub(crate) weights: Vec<Vec<(usize, f64)>>,
    pub(crate) rhs: Vec<f64>,
    pub(crate) measure: Measure,
    arithmetic: Arithmetic,
}

impl Iteration {
    /// For the system the graph states with the right-hand side `rhs`, one value per unit.
    pub fn new(demand: &Demand, rhs: Vec<f64>) -> Result<Iteration, SplitError> {
        Iteration::new_in(Arithmetic::F64, demand, rhs)
    }

    /// [`Iteration::new`] in the given floating-point format: the right-hand side, the weights and every operation are
    /// rounded to it, as [`solve_plan`] does for a plan whose parts compute in it.
    pub fn new_in(arithmetic: Arithmetic, demand: &Demand, rhs: Vec<f64>) -> Result<Iteration, SplitError> {
        if rhs.len() != demand.units.len() {
            return Err(SplitError::bad_input("rhs", format!("{} values for {} units", rhs.len(), demand.units.len())));
        }
        if demand.fields.len() != 1 {
            return Err(SplitError::mode_unsupported("exact", format!("the iterative solve handles one field and the graph has {}", demand.fields.len())));
        }
        let measure = Measure::of(arithmetic, &rhs)?;
        Ok(Iteration { weights: weights(arithmetic, demand), rhs: arithmetic.all(&rhs), measure, arithmetic })
    }

    /// The format it computes in.
    pub fn arithmetic(&self) -> Arithmetic {
        self.arithmetic
    }

    pub fn units(&self) -> usize {
        self.rhs.len()
    }

    /// The units unit `i` reads.
    pub fn inputs(&self, i: usize) -> usize {
        self.weights[i].len()
    }

    /// The residuals of `state`: their sum per part of `part` (`parts` parts), whether their 2-norm is within
    /// `tolerance` of the right-hand side's, and the largest magnitude.
    pub fn residual(&self, state: &[f64], part: &[usize], parts: usize, tolerance: f64) -> (Vec<f64>, bool, f64) {
        self.residual_without(state, part, parts, tolerance, &|_| false)
    }

    /// [`Iteration::residual`] of the units that are computed: one for which `stands` is true is held at its value, and has none.
    pub fn residual_without(&self, state: &[f64], part: &[usize], parts: usize, tolerance: f64, stands: &dyn Fn(usize) -> bool) -> (Vec<f64>, bool, f64) {
        let f = self.arithmetic;
        let (mut sums, mut squares, mut largest) = (vec![0.0f64; parts], vec![0.0f64; parts], vec![0.0f64; parts]);
        for i in (0..self.rhs.len()).filter(|&i| !stands(i)) {
            let r = f.sub(self.sweep_unit(i, |j| state[j]), state[i]);
            sums[part[i]] = f.add(sums[part[i]], r);
            squares[part[i]] = f.add(squares[part[i]], self.measure.square(r));
            largest[part[i]] = largest[part[i]].max(r.abs());
        }
        let total = squares.iter().zip(&largest).fold(0.0f64, |a, (&x, &most)| f.add(a, self.measure.of_part(x, most)));
        (sums, self.measure.converged(total, tolerance), largest.into_iter().fold(0.0, f64::max))
    }

    pub(crate) fn sweep_unit(&self, i: usize, value: impl Fn(usize) -> f64) -> f64 {
        self.weights[i].iter().fold(self.rhs[i], |x, &(j, w)| self.arithmetic.add(x, self.arithmetic.mul(w, value(j))))
    }

    /// The values after one round on the split `table`: with `use_global` the correction of the global component
    /// (every round but the first, before which there was no sweep to correct after),
    /// then one Jacobi sweep, in which a part reads its own values and the copies the plan's exchange delivers.
    pub fn round(&self, state: &[f64], table: &crate::exec::ExchangeTable, use_global: bool) -> Result<Vec<f64>, SplitError> {
        let (part, parts, f) = (&table.part, table.parts, self.arithmetic);
        let correction = if use_global {
            let mut coarse = vec![vec![0.0f64; parts]; parts];
            for i in 0..part.len() {
                coarse[part[i]][part[i]] = f.add(coarse[part[i]][part[i]], 1.0);
                for &(j, w) in &self.weights[i] {
                    coarse[part[i]][part[j]] = f.sub(coarse[part[i]][part[j]], w);
                }
            }
            let sums = self.residual(state, part, parts, 0.0).0;
            solve_dense(f, &coarse, &sums).ok_or_else(|| SplitError::global_without_coarse("0"))?
        } else {
            vec![0.0f64; parts]
        };
        let corrected = |j: usize| if use_global { f.add(state[j], correction[part[j]]) } else { state[j] };
        let mut delivered = alloc::collections::BTreeSet::new();
        for f in &table.flows {
            delivered.extend(f.units.iter().map(|&u| (f.to, u)));
        }
        for (i, inputs) in self.weights.iter().enumerate() {
            if let Some(&(j, _)) = inputs.iter().find(|&&(j, _)| part[j] != part[i] && !delivered.contains(&(part[i], j))) {
                return Err(SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("unit {i} reads unit {j} of another part, which the plan's exchange does not deliver")));
            }
        }
        Ok((0..part.len()).map(|i| self.sweep_unit(i, corrected)).collect())
    }
}

/// The tolerance and the largest number of rounds of a plan's iteration, as its entry `solver` states them (the defaults for
/// a plan without one, whose graph names no field solved by iteration).
pub fn convergence_of(plan: &PartitionPlan) -> (f64, u64) {
    plan.solver.map_or((1e-6, 10_000), |s| (s.tolerance.num() as f64 / s.tolerance.den() as f64, s.max_rounds))
}

/// Solves `a x = b` by Gaussian elimination without pivoting choices that depend on anything but the matrix (the
/// largest magnitude in the column, the lowest row on ties). `None` if the matrix is singular to working precision.
pub(crate) fn solve_dense(p: Arithmetic, a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a.iter().map(|r| r.to_vec()).collect();
    let mut x: Vec<f64> = b.to_vec();
    // a few hundred units of the format's last digit
    let singular = match p {
        Arithmetic::F64 => 1e-13,
        Arithmetic::F32 => 5e-5,
    };
    let scale = m.iter().flat_map(|r| r.iter()).fold(0.0f64, |s, v| s.max(v.abs()));
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if m[row][col].abs() > m[pivot][col].abs() {
                pivot = row;
            }
        }
        if m[pivot][col].abs() <= scale * singular {
            return None;
        }
        m.swap(col, pivot);
        x.swap(col, pivot);
        for row in col + 1..n {
            let f = p.round(m[row][col] / m[col][col]);
            if f != 0.0 {
                for k in col..n {
                    let t = m[col][k];
                    m[row][k] = p.sub(m[row][k], p.mul(f, t));
                }
                x[row] = p.sub(x[row], p.mul(f, x[col]));
            }
        }
    }
    for col in (0..n).rev() {
        for k in col + 1..n {
            let t = x[k];
            x[col] = p.sub(x[col], p.mul(m[col][k], t));
        }
        x[col] = p.round(x[col] / m[col][col]);
    }
    Some(x)
}

/// The two-level iteration of [`solve_plan`] (with its global component) on one device: the same parts, the same
/// summaries in the same order, the same coarse solve and the same sweeps, with every value in one array and
/// nothing exchanged. Returns the values and the iterations (rounds of residual check). The split run equals this
/// bit for bit; that is the sense in which a plan with a global component is bit-exact.
pub fn solve_two_level_single(demand: &Demand, plan: &PartitionPlan, rhs: &[f64]) -> Result<(Vec<f64>, u64, bool), SplitError> {
    let n = demand.units.len();
    if rhs.len() != n {
        return Err(SplitError::bad_input("rhs", format!("{} values for {} units", rhs.len(), n)));
    }
    if demand.fields.len() != 1 {
        return Err(SplitError::mode_unsupported(plan.mode.clone(), format!("the iterative solve handles one field and the graph has {}", demand.fields.len())));
    }
    let ar = arithmetic_of(plan)?;
    let measure = Measure::of(ar, rhs)?;
    let rhs = &ar.all(rhs)[..];
    let part = plan.part_of_units(n)?;
    let np = plan.parts.len();
    let (tolerance, max_exchanges) = convergence_of(plan);
    let w = weights(ar, demand);
    let mut coarse = vec![vec![0.0f64; np]; np];
    for i in 0..n {
        coarse[part[i]][part[i]] = ar.add(coarse[part[i]][part[i]], 1.0);
        for &(j, wij) in &w[i] {
            coarse[part[i]][part[j]] = ar.sub(coarse[part[i]][part[j]], wij);
        }
    }
    let mut u = vec![0.0f64; n];
    let mut iterations = 0;
    loop {
        iterations += 1;
        let mut sums = vec![0.0f64; np];
        let mut squares = vec![0.0f64; np];
        let mut largest = vec![0.0f64; np];
        for i in 0..n {
            let mut x = rhs[i];
            for &(j, wij) in &w[i] {
                x = ar.add(x, ar.mul(wij, u[j]));
            }
            let ri = ar.sub(x, u[i]);
            sums[part[i]] = ar.add(sums[part[i]], ri);
            squares[part[i]] = ar.add(squares[part[i]], measure.square(ri));
            largest[part[i]] = largest[part[i]].max(ri.abs());
        }
        let mut total = 0.0f64;
        for (sq, &most) in squares.iter().zip(&largest) {
            total = ar.add(total, measure.of_part(*sq, most));
        }
        if measure.converged(total, tolerance) {
            return Ok((u, iterations, true));
        }
        if iterations >= max_exchanges {
            return Ok((u, iterations, false));
        }
        // the correction follows a sweep: none before the first
        if iterations > 1 {
            let e = solve_dense(ar, &coarse, &sums).ok_or_else(|| SplitError::global_without_coarse("0"))?;
            for i in 0..n {
                u[i] = ar.add(u[i], e[part[i]]);
            }
        }
        let mut next = vec![0.0f64; n];
        for i in 0..n {
            let mut x = rhs[i];
            for &(j, wij) in &w[i] {
                x = ar.add(x, ar.mul(wij, u[j]));
            }
            next[i] = x;
        }
        u = next;
    }
}
