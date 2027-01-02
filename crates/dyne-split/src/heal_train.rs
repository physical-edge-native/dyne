//! Training under self-healing (issue #561): the loss of a device during a run of training steps.
//!
//! `dyne run out/ --runtime …` on a directory made with `--task train` runs its training steps under
//! [`crate::heal_run::HealRun`], like the steps of any other problem: heartbeats, the prepared fallback plan, saves,
//! the plan made again. What differs is what a step computes and what is saved:
//!
//! - a step is one training step ([`TrainStepper`]): forward, backward and the update with the optimizer;
//! - the state is the parameters and the optimizer's numbers. With `rollback` every device goes back to the last save
//!   and the steps are run again. Under the guarantee `bit_exact` a step has the same bits on every split, so the
//!   parameters at the end are those of a run in which nothing was lost;
//! - `none` starts again from the first parameters. `reconstruct` is refused: parameters cannot be made up from the
//!   values at a part's interfaces.
//!
//! [`HealRun`](crate::heal_run::HealRun) holds one number per unit as the state of a step; here that is only the count of the steps done, and
//! [`TrainStepper`] keeps the parameters that belong to each count it may be asked to go on from.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::format;
use std::rc::Rc;
use std::string::String;
use std::sync::Arc;
use std::vec;
use std::vec::Vec;

use crate::commands::{Input, PartitionSettings, TrainSettings};
use crate::dense::Network;
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::heal_run::Stepper;
use crate::matching::Demand;
use crate::onnx_run::Tensor;
use crate::opcoupling::OpCoupling;
use crate::opgraph::OpGraph;
use crate::plan::{PartitionPlan, Partitioned, Traffic};
use crate::train::{Difference, Hyper, Optimizer, TrainGuarantee};

/// What is trained, with the optimizer's state, before some step.
#[derive(Clone)]
pub enum Trained {
    Dense(Network, crate::train::OptimizerState),
    Operators(OpGraph, crate::train::OptimizerState),
}

impl Trained {
    /// SHA-256 of the parameters, as `dyne train` prints it.
    pub fn sha256(&self) -> Result<String, SplitError> {
        match self {
            Trained::Dense(net, _) => Ok(crate::sha256::sha256_hex(&net.numbers().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())),
            Trained::Operators(g, _) => crate::operator_train::digest(g),
        }
    }

    /// How far the parameters are from `reference`'s, and `loss` from its loss, as [`crate::train::difference`]
    /// measures it.
    fn difference(&self, reference: &Trained, loss: (f64, f64)) -> Result<Difference, SplitError> {
        let numbers = |t: &Trained| -> Result<Vec<f64>, SplitError> {
            Ok(match t {
                Trained::Dense(net, _) => net.numbers().copied().collect(),
                Trained::Operators(g, _) => crate::operator_train::parameters(g)?.into_iter().flat_map(|t| t.data).collect(),
            })
        };
        let (num, den) = crate::norm::difference_squares(numbers(self)?.into_iter().zip(numbers(reference)?));
        let rel = |d: f64, r: f64| if d == 0.0 { 0.0 } else { d / r };
        Ok(Difference { loss_relative: rel((loss.0 - loss.1).abs(), loss.1.abs()), parameters_relative_l2: rel(num.sqrt(), den.sqrt()) })
    }

    /// Whether the parameters and the optimizer's state are the same, bit for bit.
    pub fn same(&self, other: &Trained) -> Result<bool, SplitError> {
        Ok(match (self, other) {
            (Trained::Dense(a, s), Trained::Dense(b, t)) => a.same_bits(b) && s == t,
            (Trained::Operators(_, s), Trained::Operators(_, t)) => self.sha256()? == other.sha256()? && s == t,
            _ => false,
        })
    }
}

/// The batch, the same at every step.
enum Batch {
    Dense(Vec<Vec<f64>>, Vec<Vec<f64>>),
    Operators(Vec<Tensor>, Vec<Tensor>, Arc<OpCoupling>),
}

/// Training steps as the steps of a [`crate::heal_run::HealRun`]. See the module's description.
pub struct TrainStepper {
    units: usize,
    batch: Batch,
    rate: f64,
    guarantee: TrainGuarantee,
    /// The parameters before the steps the run may go on from: the first, the saves, the newest.
    at: RefCell<BTreeMap<u64, Rc<Trained>>>,
    /// A save is made every so many steps.
    interval: u64,
    /// What every step reported last: the loss before it, and whether all it computed was finite.
    losses: RefCell<BTreeMap<u64, (f64, bool)>>,
    /// The sum of the traffic per second of the steps computed, and their number.
    sent: RefCell<(Option<Traffic>, u64)>,
    /// With a comparison: the same training on one device, kept for the same steps as `at`, and for every step how
    /// far the split run was from it and whether it had the same bits.
    alone: Option<RefCell<BTreeMap<u64, Rc<Trained>>>>,
    compared: RefCell<BTreeMap<u64, (Difference, bool)>>,
}

impl TrainStepper {
    /// For `input` split as `part` says, with the settings of the split and of the training. Returns also the text
    /// that says what is trained. `compare`: every step is also taken on one device ([`TrainStepper::differences`]).
    pub fn new(input: &Input, part: &Partitioned, settings: &PartitionSettings, run: &TrainSettings, interval: u64, compare: bool) -> Result<(TrainStepper, String), SplitError> {
        if settings.recompute != 0 {
            return Err(SplitError::mode_unsupported("--recompute", "training under self-healing keeps every value: split without --recompute"));
        }
        let optimizer = match settings.optimizer.as_str() {
            "sgd" => Optimizer::Sgd,
            "momentum" => Optimizer::Momentum,
            "adam" => Optimizer::Adam,
            other => return Err(SplitError::bad_input("--optimizer", format!("sgd, momentum or adam, not {other:?}"))),
        };
        let guarantee = TrainGuarantee::from_name(settings.train_guarantee.as_deref().unwrap_or("bit_exact")).ok_or_else(|| SplitError::bad_input("--train-guarantee", "bit_exact or deterministic"))?;
        let mut held = String::new();
        let (batch, start, samples) = match input {
            Input::Network { bytes } => {
                if run.inputs.is_some() || !run.input_ranges.is_empty() {
                    return Err(SplitError::bad_input("command line", "--inputs and --input-range are for an ONNX model; a .dynm network's batch is drawn from --input-seed"));
                }
                let net = Network::from_mlp(&*crate::commands::load_network(bytes, "model")?)?;
                let widths = net.widths();
                let rows = |seed: u64, width: usize| -> Vec<Vec<f64>> { crate::model_inputs::numbers(settings.batch as usize * width, seed).chunks(width.max(1)).map(<[f64]>::to_vec).collect() };
                let batch = Batch::Dense(rows(run.input_seed, widths[0]), rows(run.target_seed, widths[widths.len() - 1]));
                let state = crate::train::OptimizerState::new(optimizer, &net);
                (batch, Trained::Dense(net, state), settings.batch)
            }
            Input::Operators { graph, .. } => {
                crate::operator_train::check_batch(graph, settings.batch)?;
                crate::operator_train::are_finite(graph)?;
                let coupling = part.operators.clone().ok_or_else(|| SplitError::bad_input("input", "a split of a model of operators is expected"))?;
                let inputs = match &run.inputs {
                    Some(folder) => crate::model_inputs::given_batch(graph, folder)?,
                    None => {
                        let (inputs, text) = crate::model_inputs::drawn_inputs(graph, run.input_seed, &run.input_ranges)?;
                        held = text;
                        inputs
                    }
                };
                let targets = graph.outputs.iter().enumerate().map(|(k, &v)| crate::model_inputs::drawn(graph, v, run.target_seed.wrapping_add(k as u64), &[])).collect();
                let state = crate::operator_train::optimizer_state(graph, optimizer)?;
                (Batch::Operators(inputs, targets, coupling), Trained::Operators((**graph).clone(), state), crate::operator_train::batch_of(graph))
            }
            _ => return Err(SplitError::mode_unsupported("task train", "training is run for a network (a .dynm file) or an ONNX model")),
        };
        let given = run.inputs.as_ref().map_or_else(|| format!("inputs of seed {}", run.input_seed), |f| format!("inputs in {}", f.display()));
        let text = format!("training: {} on a batch of {samples} ({given}, targets of seed {}), rate {}, guarantee {}\n{held}", settings.optimizer, run.target_seed, run.rate.text(), guarantee.name());
        let start = Rc::new(start);
        let stepper = TrainStepper {
            alone: compare.then(|| RefCell::new(BTreeMap::from([(0, start.clone())]))),
            compared: RefCell::default(),
            units: part.demand.units.len(),
            batch,
            rate: run.rate.to_f64(),
            guarantee,
            at: RefCell::new(BTreeMap::from([(0, start)])),
            interval: interval.max(1),
            losses: RefCell::default(),
            sent: RefCell::default(),
        };
        Ok((stepper, text))
    }

    /// The parameters before `step`, if they are kept.
    pub fn before(&self, step: u64) -> Option<Rc<Trained>> {
        self.at.borrow().get(&step).cloned()
    }

    /// The loss before each of the first `steps` steps, as they were computed last, and whether everything those
    /// steps computed was finite.
    pub fn losses(&self, steps: u64) -> (Vec<f64>, bool) {
        let losses = self.losses.borrow();
        let taken: Vec<&(f64, bool)> = losses.range(..steps).map(|x| x.1).collect();
        (taken.iter().map(|x| x.0).collect(), taken.iter().all(|x| x.1))
    }

    /// What the steps sent in bytes per second, over all plans that ran; a step computed again counts again.
    pub fn traffic(&self) -> Option<Traffic> {
        let (sum, steps) = &*self.sent.borrow();
        sum.as_ref()?.per(*steps)
    }

    /// With a comparison, over the first `steps` steps: how far the last one was from the run on one device, the
    /// largest difference of all, and whether every step had the same bits (loss, parameters, optimizer's state).
    pub fn differences(&self, steps: u64) -> Option<(Difference, Difference, bool)> {
        let compared = self.compared.borrow();
        let last = compared.get(&steps.checked_sub(1)?)?.0;
        let taken = || compared.range(..steps).map(|x| x.1);
        Some((last, taken().fold(last, |worst, x| worst.or(&x.0)), taken().count() as u64 == steps && taken().all(|x| x.1)))
    }

    /// What is kept of the parameters when `step` is being computed: the first, and the last two saves. The run goes
    /// back to the newest save at most.
    fn keep(&self, at: &mut BTreeMap<u64, Rc<Trained>>, step: u64) {
        let save = step / self.interval * self.interval;
        at.retain(|&k, _| k == 0 || k == save || k + self.interval == save);
    }

    /// One step from `from`; `part`: the part of every unit (`None`: one device). Returns the result, the loss, what
    /// every pair of parts sent (forward with the updated parameters, backward), and whether all of it is finite.
    #[allow(clippy::type_complexity)]
    fn one(&self, from: &Trained, part: Option<&[usize]>, deliver: Option<crate::oprun::Deliver<'_>>) -> Result<(Trained, f64, Vec<(usize, usize, u64)>, bool), SplitError> {
        let hyper = Hyper::default();
        let finite = |loss: f64, mut numbers: std::boxed::Box<dyn Iterator<Item = &f64> + '_>| loss.is_finite() && numbers.all(|x| x.is_finite());
        match (from, &self.batch) {
            (Trained::Dense(net, state), Batch::Dense(x, t)) => {
                let alone = vec![0; self.units];
                let (split, next) = crate::train::train_step_split(net, part.unwrap_or(&alone), x, t, self.rate, &hyper, state, self.guarantee)?;
                let sent = split.interfaces().iter().map(|i| (i.a, i.b, i.forward_bytes + i.backward_bytes)).collect();
                let ok = finite(split.step.loss, std::boxed::Box::new(split.step.gradients.numbers().chain(split.step.updated.numbers())));
                Ok((Trained::Dense(split.step.updated, next), split.step.loss, sent, ok))
            }
            (Trained::Operators(g, state), Batch::Operators(x, t, coupling)) => {
                let alone = vec![0; self.units];
                let points = coupling.device_of_point(part.unwrap_or(&alone))?;
                let (mut split, mut next) = crate::operator_train::train_step_split(g, &points, x, t, self.rate, &hyper, state, self.guarantee)?;
                if let Some(deliver) = deliver {
                    // (the run above gives what is sent; the numbers are those of the devices that had to send them)
                    (split.step, next) = crate::operator_train::train_step_delivering(g, &points, x, t, self.rate, &hyper, state, self.guarantee, deliver)?;
                }
                let n = split.devices;
                let mut sent = Vec::new();
                for a in 0..n {
                    for b in a + 1..n {
                        let bytes: u64 = [&split.forward_bytes, &split.backward_bytes, &split.update_bytes].iter().map(|m| m[a * n + b] + m[b * n + a]).sum();
                        if bytes > 0 {
                            sent.push((a, b, bytes));
                        }
                    }
                }
                let ok = finite(split.step.loss, std::boxed::Box::new(split.step.gradients.iter().chain(&split.step.updated).flat_map(|x| &x.data)));
                let loss = split.step.loss;
                Ok((Trained::Operators(crate::operator_train::advanced(g.clone(), split.step.updated.into_iter().map(|t| t.data.into()).collect()), next), loss, sent, ok))
            }
            _ => unreachable!("the batch was made for the model"),
        }
    }

    fn compute(&self, step: u64, table: &ExchangeTable, plan: Option<(&PartitionPlan, &Demand)>, deliver: Option<crate::oprun::Deliver<'_>>) -> Result<Vec<f64>, SplitError> {
        let from = self.before(step).ok_or_else(|| SplitError::mode_unsupported("self-healing run", format!("the parameters before step {step} are not kept")))?;
        let (next, loss, sent, finite) = self.one(&from, Some(&table.part), deliver)?;
        self.losses.borrow_mut().insert(step, (loss, finite));
        if let Some((plan, demand)) = plan {
            add_traffic(&mut self.sent.borrow_mut(), plan, demand, &sent)?;
        }
        if let Some(alone) = &self.alone {
            let from = alone.borrow().get(&step).cloned().ok_or_else(|| SplitError::mode_unsupported("self-healing run", format!("the parameters of one device before step {step} are not kept")))?;
            let (single, single_loss, _, _) = self.one(&from, None, None)?;
            let same = loss.to_bits() == single_loss.to_bits() && next.same(&single)?;
            self.compared.borrow_mut().insert(step, (next.difference(&single, (loss, single_loss))?, same));
            let mut alone = alone.borrow_mut();
            self.keep(&mut alone, step);
            alone.insert(step + 1, Rc::new(single));
        }
        let mut at = self.at.borrow_mut();
        self.keep(&mut at, step);
        at.insert(step + 1, Rc::new(next));
        Ok(vec![(step + 1) as f64; self.units])
    }
}

/// Adds what one step under `plan` sent (`(part, part, bytes)`, the smaller part first) to a sum of traffic per
/// second and its number of steps. `E_PLAN_INVALID` for two parts that have no interface.
pub(crate) fn add_traffic(sum: &mut (Option<Traffic>, u64), plan: &PartitionPlan, demand: &Demand, sent: &[(usize, usize, u64)]) -> Result<(), SplitError> {
    let mut measured = Vec::new();
    for &(a, b, bytes) in sent {
        let i = plan.interfaces.iter().find(|i| (i.a, i.b) == (a, b)).ok_or_else(|| SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("parts {a} and {b} exchange and have no interface")))?;
        measured.push(crate::exec::Measured { interface: i.id, from: a, to: b, bytes_per_exchange: bytes, values_per_exchange: 0, exchanges: 1, period_steps: 1, bytes });
    }
    let counts = crate::traffic::RunCounts { steps: 1, measured: &measured, summaries: 0, corrections: 0 };
    let t = crate::traffic::measured_traffic_at(plan, &counts, crate::traffic::step_rate(demand))?;
    sum.0 = Some(match sum.0.take() {
        None => t,
        Some(all) => all.plus(&t).ok_or_else(|| SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions"))?,
    });
    sum.1 += 1;
    Ok(())
}

/// A [`TrainStepper`] that is read after the run that steps it.
impl Stepper for Rc<TrainStepper> {
    fn units(&self) -> usize {
        self.units
    }
    fn initial(&self) -> Vec<f64> {
        vec![0.0; self.units]
    }
    fn accepts(&self, plan: &PartitionPlan) -> Result<(), SplitError> {
        if plan.task != "train" {
            return Err(SplitError::plan_invalid("REQ-TASK-1", "task", format!("a plan for training is expected, not for `{}`", plan.task)));
        }
        Ok(())
    }
    fn lost(&self, step: u64, saved: u64) {
        // (the first parameters are in the files of every device)
        self.at.borrow_mut().retain(|&k, _| k == 0 || (k != step && k <= saved));
    }
    fn delivers(&self) -> bool {
        // (the devices of a divided step that compute by themselves take more memory on the one computer there is)
        matches!(&*self.at.borrow().values().next().expect("the first are always kept").clone(), Trained::Operators(g, _) if crate::oprun::apart::fits(g, 16))
    }
    fn step_delivering(&self, step: u64, plan: &PartitionPlan, demand: &Demand, table: &ExchangeTable, deliver: crate::oprun::Deliver<'_>) -> Option<Result<Vec<f64>, SplitError>> {
        self.delivers().then(|| self.compute(step, table, Some((plan, demand)), Some(deliver)))
    }
    fn step(&self, step: u64, _state: &[f64], table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        self.compute(step, table, None, None)
    }
    fn step_plan(&self, step: u64, _state: &[f64], table: &ExchangeTable, plan: &PartitionPlan, demand: &Demand) -> Result<(Vec<f64>, bool), SplitError> {
        Ok((self.compute(step, table, Some((plan, demand)), None)?, false))
    }
}
