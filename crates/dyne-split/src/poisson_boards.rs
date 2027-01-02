//! A Poisson problem on microcontrollers, its global component on a larger device (issue #575).
//!
//! Every value of a Poisson problem depends on every other one, so its plan has a global component, and the solve is an
//! iteration ([`crate::global`]): residuals, a summary of two numbers per part, a coarse solve, one correction per part, a
//! sweep. Here the parts are files for the firmware `node-esp32`, as those of a converted model are ([`crate::sn::boards`]; the
//! solver is the same, in its form `FORM_ITERATION`), and the global component takes part in the boards' run from a larger device
//! ([`CoarseNode`], [`crate::peer`]).
//!
//! One iteration is three exchanges: the border values; the summaries; the orders of the global component (end, sweep, or
//! correct and sweep) with the corrections. A board gets its own correction and its neighbours', which it needs for its copies
//! of their border values; the plan counts the corrections of all parts. The residuals are measured against the right-hand side
//! by the global component alone, so a board never decides that the solve has ended.
//!
//! The values are those of [`solve_two_level_single`], the same iteration on one device, bit for bit.
//!
//! Limits: those of [`crate::sn::boards`]; one field, a fixed edge, no solid cells ([`crate::solvers::check_poisson`]).
//! `dyne partition` writes the files beside the plan ([`crate::board_files`]), which does not name them.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use dyne_wire::abi::small_model::*;
use dyne_wire::abi::split::{CFG_MODEL, CFG_SUBSTEPS};

use crate::board::{BoardConfig, Val, MAX_PART_LINKS, MAX_LINK_VALUES};
use crate::builtin_run::Arithmetic;
use crate::error::{SplitError, SplitResult};
use crate::global::{arithmetic_of, convergence_of, solve_dense, solve_two_level_single, weights};
use crate::matching::Demand;
use crate::norm::Measure;
use crate::peer::{framed, unframed, Node};
use crate::plan::PartitionPlan;
use crate::problem_file::ProblemFile;
use crate::sn::boards::{smallest, BoardModels, GlobalNode, Lists};

/// The parts of a Poisson problem as files for boards, with the solution they must reach.
#[derive(Clone, Debug)]
pub struct PoissonBoards {
    /// The files, and the global component as a device of the run. `calls` is the calls of one iteration.
    pub models: BoardModels,
    /// The solution on one device, by unit, and the iterations it takes.
    pub values: Vec<f64>,
    pub iterations: u64,
    /// The units of every part, in increasing order.
    pub own: Vec<Vec<usize>>,
}

fn no(why: String) -> SplitError {
    SplitError::mode_unsupported("exact", format!("the Poisson problem cannot run on microcontrollers: {why}"))
}

impl PoissonBoards {
    /// The problem `file`, whose graph is `demand`, split as `plan` says.
    pub fn new(file: &ProblemFile, demand: &Demand, plan: &PartitionPlan) -> SplitResult<PoissonBoards> {
        let models = models(file, demand, plan)?;
        let (values, iterations, converged) = solve_two_level_single(demand, plan, &crate::solvers::poisson_rhs(file))?;
        if !converged {
            let (tolerance, most) = convergence_of(plan);
            return Err(no(format!("the solve does not reach the tolerance {tolerance:e} in {most} iterations")));
        }
        Ok(PoissonBoards { models, values, iterations, own: units_of(&plan.exchange_table(demand)?.part, plan.parts.len()) })
    }
}

/// The units of every part, in increasing order.
fn units_of(part: &[usize], parts: usize) -> Vec<Vec<usize>> {
    let mut own = vec![Vec::new(); parts];
    part.iter().enumerate().for_each(|(u, &p)| own[p].push(u));
    own
}

/// The files of the problem's parts and its global component, without solving it. See [`PoissonBoards::new`].
pub fn models(file: &ProblemFile, demand: &Demand, plan: &PartitionPlan) -> SplitResult<BoardModels> {
    crate::solvers::check_poisson(&file.instance)?;
    crate::solvers::check_poisson_source(file)?;
    if plan.mode != "exact" || plan.global.is_none() {
        return Err(no(format!("the plan is of the mode {} and has {} global component", plan.mode, if plan.global.is_some() { "a" } else { "no" })));
    }
    let rhs = crate::solvers::poisson_rhs(file);
    let (tolerance, most) = convergence_of(plan);
    let f = arithmetic_of(plan)?;
    let measure = Measure::of(f, &rhs)?;
    let rhs = f.all(&rhs);
    let table = plan.exchange_table(demand)?;
    let (part, parts) = (&table.part, table.parts);
    let w = weights(f, demand);
    let own = units_of(part, parts);
    let empty = Vec::new();
    let flow = |from: usize, to: usize| table.flows.iter().find(|x| (x.from, x.to) == (from, to)).map_or(&empty, |x| &x.units);
    let mut link: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for x in &table.flows {
        let next = link.len() as u32;
        link.entry((x.from.min(x.to), x.from.max(x.to))).or_insert(next);
    }
    let (mut modules, mut global_links, mut beside) = (Vec::new(), Vec::new(), Vec::new());
    for p in 0..parts {
        let mut links: Vec<(u32, usize)> = link.iter().filter(|((a, b), _)| *a == p || *b == p).map(|(&(a, b), &id)| (id, if a == p { b } else { a })).collect();
        beside.push(links.iter().map(|l| l.1).collect::<Vec<_>>());
        global_links.push(((link.len() + p) as u32, p));
        links.push(((link.len() + p) as u32, parts));
        if links.len() > MAX_PART_LINKS {
            return Err(no(format!("part {p} has {} neighbours and the global component, and a board has {MAX_PART_LINKS} links", links.len() - 1)));
        }
        // a slot per unit whose value the part holds: its own, then what every link brings
        let mut slot: BTreeMap<usize, usize> = own[p].iter().enumerate().map(|(k, &u)| (u, k)).collect();
        let mut shape = vec![0; SHAPE_LEN];
        (shape[SHAPE_VALUES_IN], shape[SHAPE_VALUES_OUT], shape[SHAPE_ROUNDS]) = (1, 1, ITERATION_CALLS as usize - 1);
        (shape[SHAPE_FORM], shape[SHAPE_GLOBAL_FACE]) = (FORM_ITERATION as usize, links.len() - 1);
        for (face, &(_, q)) in links.iter().enumerate().take(links.len() - 1) {
            for &u in flow(q, p) {
                let next = slot.len();
                slot.insert(u, next);
            }
            shape[SHAPE_RECEIVED + face] = flow(q, p).len();
            let values = flow(q, p).len().max(flow(p, q).len());
            if values > MAX_LINK_VALUES {
                return Err(no(format!("part {p} exchanges {values} values with part {q}, and a message holds {MAX_LINK_VALUES}")));
            }
        }
        let (mut places, mut neighbors, mut different) = (Vec::new(), Vec::new(), Vec::<f64>::new());
        for &u in &own[p] {
            for &(v, x) in &w[u] {
                let Some(&at) = slot.get(&v) else {
                    return Err(SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("unit {u} reads unit {v} of another part, which the plan's exchange does not deliver")));
                };
                let k = different.iter().position(|y| y.to_bits() == x.to_bits()).unwrap_or_else(|| {
                    different.push(x);
                    different.len() - 1
                });
                neighbors.extend([at, k]);
            }
            places.extend([neighbors.len() / 2, 0, 0]);
        }
        shape[SHAPE_TERMS] = different.len();
        let model = if f == Arithmetic::F32 { MODEL_SMALL_SINGLE } else { MODEL_SMALL };
        let mut lists = Lists(vec![(CFG_MODEL, Val::Int(u64::from(model))), (CFG_SUBSTEPS, Val::Int(ITERATION_CALLS))]);
        lists.whole(LIST_SHAPE, shape);
        lists.whole(LIST_PLACES, places);
        lists.whole(LIST_NEIGHBORS, neighbors);
        for (face, &(_, q)) in links.iter().enumerate().take(links.len() - 1) {
            lists.whole(LIST_SEND + face as u32, flow(p, q).iter().map(|u| slot[u]));
        }
        lists.numbers(LIST_INPUT, own[p].iter().map(|_| 0.0));
        lists.numbers(LIST_WEIGHTS, different);
        lists.numbers(LIST_OUTSIDE, own[p].iter().map(|&u| rhs[u]));
        lists.numbers(LIST_PROJECTION, [measure.factor()]);
        modules.push(smallest(&BoardConfig { idx: p, json: String::new(), expected_crc32: 0, own: own[p].clone(), links, cfg: lists.pairs() })?);
    }
    // the coarse matrix, formed in the order `solve_two_level_single` forms it
    let mut coarse = vec![vec![0.0f64; parts]; parts];
    for (i, inputs) in w.iter().enumerate() {
        coarse[part[i]][part[i]] = f.add(coarse[part[i]][part[i]], 1.0);
        for &(j, x) in inputs {
            coarse[part[i]][part[j]] = f.sub(coarse[part[i]][part[j]], x);
        }
    }
    let node = CoarseNode { f, measure, coarse, tolerance, most, links: global_links.iter().map(|l| l.0).collect(), beside, step: 0, iterations: 0, summaries: vec![[0.0; 2]; parts], orders: vec![Vec::new(); parts], ended: None };
    Ok(BoardModels { modules, calls: ITERATION_CALLS, global_links, global_part: parts, global: Some(GlobalNode::Coarse(node)) })
}

/// The global component as a device of the boards' run.
#[derive(Clone, Debug)]
pub struct CoarseNode {
    f: Arithmetic,
    measure: Measure,
    coarse: Vec<Vec<f64>>,
    tolerance: f64,
    most: u64,
    links: Vec<u32>,
    /// Per part the parts at the other ends of its links, in the order of its faces
    beside: Vec<Vec<usize>>,
    step: u64,
    /// Residual checks so far.
    pub iterations: u64,
    summaries: Vec<[f64; 2]>,
    orders: Vec<Vec<f64>>,
    /// Once the solve has ended: whether the residual is within the tolerance.
    pub ended: Option<bool>,
}

impl CoarseNode {
    /// What every part is told after a round of summaries.
    fn decide(&mut self) -> SplitResult<()> {
        if self.ended.is_none() {
            self.iterations += 1;
            let total = self.summaries.iter().fold(0.0f64, |t, s| self.f.add(t, s[1]));
            if self.measure.converged(total, self.tolerance) {
                self.ended = Some(true);
            } else if self.iterations >= self.most {
                self.ended = Some(false);
            }
        }
        let none = vec![0.0; self.links.len()];
        let (order, e) = if self.ended.is_some() {
            (ORDER_STOP, none)
        } else if self.iterations == 1 {
            (ORDER_SWEEP, none)
        } else {
            let sums: Vec<f64> = self.summaries.iter().map(|s| s[0]).collect();
            (ORDER_CORRECT, solve_dense(self.f, &self.coarse, &sums).ok_or_else(|| SplitError::global_without_coarse("0"))?)
        };
        for (p, out) in self.orders.iter_mut().enumerate() {
            *out = [order, e[p]].into_iter().chain(self.beside[p].iter().map(|&q| e[q])).collect();
        }
        Ok(())
    }
}

impl Node for CoarseNode {
    fn outbox(&mut self) -> SplitResult<Vec<(u32, Vec<u8>)>> {
        let now = self.step % ITERATION_CALLS == 2;
        self.links.iter().zip(&self.orders).map(|(&l, o)| Ok((l, framed(l, self.step, if now { o } else { &[] })?))).collect()
    }

    fn inbox(&mut self, link: u32, message: &[u8]) -> SplitResult<()> {
        let values = unframed(link, self.step, message)?;
        let want = if self.step % ITERATION_CALLS == 1 { 2 } else { 0 };
        let p = self.links.iter().position(|&l| l == link).filter(|_| values.len() == want);
        let p = p.ok_or_else(|| SplitError::bad_input(format!("message on link {link} in step {}", self.step), format!("{} values instead of {want}", values.len())))?;
        if let [sum, squares] = values[..] {
            self.summaries[p] = [sum, squares];
        }
        Ok(())
    }

    fn step(&mut self) -> SplitResult<()> {
        if self.step % ITERATION_CALLS == 1 {
            self.decide()?;
        }
        self.step += 1;
        Ok(())
    }
}
