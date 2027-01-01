//! Inference under self-healing (issue #561): the loss of a device while a model answers one input after the other.
//!
//! `dyne run out/ --runtime …` on a directory with a network (`.dynm`) or an ONNX model runs `--steps` inferences
//! under [`crate::heal_run::HealRun`]. A step is one inference; its input is drawn from a seed of its own, so every
//! step has another answer. An inference needs nothing of the ones before it. So nothing is saved, and after a loss
//! nothing is gone back to: the inference that was not finished is computed under the fallback plan. Every answer has
//! the bits of one device, whichever plan it was computed under.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::string::String;
use std::vec;
use std::vec::Vec;

use crate::commands::{Input, TrainSettings};
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::heal_run::Stepper;
use crate::matching::Demand;
use crate::model_inputs::{drawn_inputs, numbers, InputRange};
use crate::plan::{PartitionPlan, Partitioned, Traffic};

enum Model {
    Dense(crate::dense::Network),
    /// A dense chain whose weights stay in their file.
    Streamed(crate::dense_stream::DenseStream),
    Operators(std::boxed::Box<crate::opgraph::OpGraph>, std::sync::Arc<crate::opcoupling::OpCoupling>),
}

/// Inferences as the steps of a [`crate::heal_run::HealRun`]. See the module's description.
pub struct InferStepper {
    model: Model,
    units: usize,
    seed: u64,
    ranges: Vec<InputRange>,
    /// The answer of every step computed.
    answers: RefCell<BTreeMap<u64, Vec<f64>>>,
    /// The sum of the traffic per second of the steps computed, and their number.
    sent: RefCell<(Option<Traffic>, u64)>,
}

impl InferStepper {
    /// For `input` split as `part` says; the inputs are drawn from `run`'s seed and ranges.
    pub fn new(input: &Input, part: &Partitioned, run: &TrainSettings) -> Result<InferStepper, SplitError> {
        if !part.plan.fallback_blocks.is_empty() {
            return Err(SplitError::mode_unsupported("self-healing run", "a model with parts for ONNX Runtime cannot yet be run under self-healing"));
        }
        let model = match input {
            Input::Network { bytes } => Model::Dense(crate::dense::Network::from_mlp(&*crate::commands::load_network(bytes, "model")?)?),
            Input::Onnx { net, .. } => Model::Streamed(net.clone()),
            Input::Operators { graph, .. } => Model::Operators(graph.clone(), part.operators.clone().ok_or_else(|| SplitError::bad_input("input", "a split of a model of operators is expected"))?),
            _ => return Err(SplitError::mode_unsupported("self-healing run", "inferences are run for a network or an ONNX model")),
        };
        if !run.input_ranges.is_empty() && !matches!(model, Model::Operators(..)) {
            return Err(SplitError::bad_input("--input-range", "it is for the whole-number inputs of an ONNX model read as a graph of operators"));
        }
        Ok(InferStepper { model, units: part.demand.units.len(), seed: run.input_seed, ranges: run.input_ranges.clone(), answers: RefCell::default(), sent: RefCell::default() })
    }

    /// The answers of the first `steps` steps, each as it was computed last.
    pub fn answers(&self, steps: u64) -> Vec<Vec<f64>> {
        self.answers.borrow().range(..steps).map(|x| x.1.clone()).collect()
    }

    /// What the steps sent in bytes per second, over all plans that ran.
    pub fn traffic(&self) -> Option<Traffic> {
        let (sum, steps) = &*self.sent.borrow();
        sum.as_ref()?.per(*steps)
    }

    /// The seed of step `step`'s input: the `k`-th input of a model takes the `k`-th seed from there, so the steps
    /// are as many seeds apart as the model has inputs.
    fn seed_of(&self, step: u64) -> u64 {
        let inputs = if let Model::Operators(g, _) = &self.model { g.inputs.len().max(1) as u64 } else { 1 };
        self.seed.wrapping_add(step.wrapping_mul(inputs))
    }

    /// The answer to the input of `step`, on the parts `part` or on one device, and what every pair of parts sent.
    #[allow(clippy::type_complexity)]
    pub fn infer(&self, step: u64, part: Option<&[usize]>) -> Result<(Vec<f64>, Vec<(usize, usize, u64)>), SplitError> {
        self.infer_delivering(step, part, None)
    }

    #[allow(clippy::type_complexity)]
    fn infer_delivering(&self, step: u64, part: Option<&[usize]>, deliver: Option<crate::oprun::Deliver<'_>>) -> Result<(Vec<f64>, Vec<(usize, usize, u64)>), SplitError> {
        let seed = self.seed_of(step);
        let pairs = |devices: usize, bytes: &[u64]| {
            let both = |a: usize, b: usize| bytes[a * devices + b] + bytes[b * devices + a];
            (0..devices).flat_map(|a| (a + 1..devices).map(move |b| (a, b))).map(|(a, b)| (a, b, both(a, b))).filter(|x| x.2 > 0).collect::<Vec<_>>()
        };
        match &self.model {
            Model::Dense(net) => {
                let x = vec![numbers(net.layers[0].n_in, seed)];
                match part {
                    None => Ok((crate::dense::infer(net, &x)?.concat(), Vec::new())),
                    Some(p) => crate::dense::infer_split(net, p, &x).map(|r| (r.outputs.concat(), pairs(r.devices, &r.bytes))),
                }
            }
            Model::Streamed(net) => {
                let limits = crate::dense_stream::Limits::default();
                let x = vec![numbers(net.layers[0].n_in, seed).into_iter().map(|v| net.arithmetic.format.round(v)).collect::<Vec<f64>>()];
                match part {
                    None => Ok((crate::dense_stream::infer(net, &x, &limits)?.concat(), Vec::new())),
                    Some(p) => crate::dense_stream::infer_split(net, p, &x, &limits).map(|r| (r.outputs.concat(), pairs(r.devices, &r.bytes))),
                }
            }
            Model::Operators(g, coupling) => {
                let (inputs, _) = drawn_inputs(g, seed, &self.ranges)?;
                let all = |outputs: &[crate::onnx_run::Tensor]| outputs.iter().flat_map(|t| t.data.iter().copied()).collect::<Vec<f64>>();
                match part {
                    None => Ok((all(&crate::oprun::infer(g, &inputs)?), Vec::new())),
                    Some(p) => {
                        let points = coupling.device_of_point(p)?;
                        crate::oprun::turns::run_apart_delivering(g, &points, &inputs, deliver).map(|(outputs, devices, bytes)| (all(&outputs), pairs(devices, &bytes)))
                    }
                }
            }
        }
    }

    fn compute(&self, step: u64, table: &ExchangeTable, plan: Option<(&PartitionPlan, &Demand)>, deliver: Option<crate::oprun::Deliver<'_>>) -> Result<Vec<f64>, SplitError> {
        let (answer, sent) = self.infer_delivering(step, Some(&table.part), deliver)?;
        self.answers.borrow_mut().insert(step, answer);
        if let Some((plan, demand)) = plan {
            crate::heal_train::add_traffic(&mut self.sent.borrow_mut(), plan, demand, &sent)?;
        }
        Ok(vec![(step + 1) as f64; self.units])
    }
}

/// An [`InferStepper`] that is read after the run that steps it.
impl Stepper for Rc<InferStepper> {
    fn units(&self) -> usize {
        self.units
    }
    fn initial(&self) -> Vec<f64> {
        vec![0.0; self.units]
    }
    fn accepts(&self, plan: &PartitionPlan) -> Result<(), SplitError> {
        if plan.mode != "exact" {
            return Err(SplitError::mode_unsupported(plan.mode.clone(), "inferences under --runtime are for a plan of the synchronous mode (`exact`)"));
        }
        if plan.task == "train" {
            return Err(SplitError::mode_unsupported(plan.task.clone(), "this directory was split for training, not for inference"));
        }
        Ok(())
    }
    fn stateless(&self) -> bool {
        true
    }
    fn delivers(&self) -> bool {
        matches!(self.model, Model::Operators(..))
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

/// SHA-256 of numbers, each as its eight bytes, low byte first.
pub fn digest(values: &[f64]) -> String {
    crate::sha256::sha256_hex(&values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}
