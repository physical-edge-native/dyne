//! A model converted with its weights kept ([`crate::sn::inherit`]) under self-healing (issue #629): devices are lost and come back while it is used.
//!
//! The small models of such a conversion have the weights of the original, which every device has in its files. So its places can be divided again without training:
//! after a loss the plan is the conversion from the start for the devices that are left ([`crate::heal_run::HealRun`] switches to it), with the
//! global model on one of them. A step is one use of the model with an input of its own; the one that was not finished is computed again.
//!
//! Dividing a large mesh takes longer than using the model, so the plan for a loss is made when a device was lost and not for each beforehand.
//!
//! The answer agrees with the original's within the conversion's tolerance under every plan, and not bit for bit: the edges into a vertex are added up
//! in an order that depends on the division.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::prelude::v1::*;
use std::rc::Rc;
use std::vec;

use crate::device_map::DeviceMapInput;
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::heal_run::Stepper;
use crate::matching::Demand;
use crate::plan::{PartitionPlan, Partitioned, Traffic};
use crate::resource::Resource;
use crate::sn::inherit::{self, Moving};
use crate::sn::rows::{self, Division, Options};

/// Who computes what: the devices with their places, and the global model's device.
type Who = (Vec<(String, Vec<(u64, u64)>)>, Option<String>);

fn who(plan: &PartitionPlan) -> Who {
    (plan.parts.iter().map(|p| (p.device.clone(), p.units.clone())).collect(), plan.global.as_ref().map(|g| g.device.clone()))
}

/// A division that was made, with the devices it is for.
struct Made {
    who: Who,
    /// The devices and networks, without the number of their revision.
    of: (Vec<crate::resource::ResourceDevice>, String),
    part: Partitioned,
    division: Division,
    resource: Resource,
}

/// One use of the model.
struct Answer {
    sha256: String,
    values: Vec<f64>,
    /// The largest difference from the original, if it is compared.
    worst: Option<f64>,
}

/// The converted model as a computation of [`crate::heal_run::HealRun`]; a unit is a place.
pub(crate) struct RowsStepper {
    moving: Moving,
    units: usize,
    seed: u64,
    compare: bool,
    /// The divisions made last: a plan is asked for again after the switch to it, and when the devices are as they were.
    made: RefCell<Vec<Rc<Made>>>,
    answers: RefCell<BTreeMap<u64, Answer>>,
    sent: RefCell<(Option<Traffic>, u64)>,
}

/// So many divisions are kept: the directory's, the running one and the one before.
const KEPT: usize = 3;

fn devices_of(r: &Resource) -> (Vec<crate::resource::ResourceDevice>, String) {
    (r.devices.clone(), std::format!("{:?}", r.networks))
}

impl RowsStepper {
    pub fn new(moving: Moving, devices: &DeviceMapInput, seed: u64, compare: bool) -> Result<RowsStepper, SplitError> {
        let s = RowsStepper { moving, units: 0, seed, compare, made: RefCell::default(), answers: RefCell::default(), sent: RefCell::default() };
        let first = s.make(devices, true)?;
        Ok(RowsStepper { units: first.part.demand.units.len(), ..s })
    }

    fn make(&self, devices: &DeviceMapInput, home: bool) -> Result<Rc<Made>, SplitError> {
        let (part, division, resource) = self.moving.split(devices, home)?;
        let made = Rc::new(Made { who: who(&part.plan), of: devices_of(&resource), part, division, resource });
        let mut all = self.made.borrow_mut();
        // (the first is the directory's)
        if all.len() >= KEPT {
            all.remove(1);
        }
        all.push(made.clone());
        Ok(made)
    }

    /// The split for `devices`: one that was made for the same devices, or a new one.
    pub fn split(&self, devices: &DeviceMapInput) -> Result<Partitioned, SplitError> {
        let of = devices_of(&devices.resource()?);
        let known = self.made.borrow().iter().find(|m| m.of == of).cloned();
        known.map_or_else(|| self.make(devices, false), Ok).map(|m| m.part.clone())
    }

    /// The hash of every step's outputs, those of the last step, and, if they are compared, the largest difference from the original.
    pub fn answers(&self, steps: u64) -> (Vec<String>, Vec<f64>, Option<f64>) {
        let all = self.answers.borrow();
        let worst = all.range(..steps).filter_map(|a| a.1.worst).fold(None, |w: Option<f64>, x| Some(w.map_or(x, |w| if x > w || x.is_nan() { x } else { w })));
        (all.range(..steps).map(|a| a.1.sha256.clone()).collect(), all.range(..steps).next_back().map_or(Vec::new(), |a| a.1.values.clone()), worst)
    }

    /// Bytes per second over all plans that ran.
    pub fn traffic(&self) -> Option<Traffic> {
        let (sum, steps) = &*self.sent.borrow();
        sum.as_ref()?.per(*steps)
    }

    fn compute(&self, step: u64, plan: &PartitionPlan) -> Result<(), SplitError> {
        let of = who(plan);
        let made = self.made.borrow().iter().find(|m| m.who == of).cloned().ok_or_else(|| SplitError::plan_invalid("REQ-HEAL-5", "parts", "the plan is none that was made for this model"))?;
        let program = &self.moving.program;
        let x = self.moving.drawn(self.seed.wrapping_add(step));
        let (out, sent) = rows::run(program, &made.division, &x, Options::default())?;
        let worst = if self.compare { Some(inherit::worst_difference(&out, &rows::run(program, &Division::single(program), &x, Options::default())?.0)) } else { None };
        let values: Vec<f64> = out.iter().flat_map(|o| o.data.iter().map(|&v| f64::from(v))).collect();
        let mut answers = self.answers.borrow_mut();
        // (the numbers of the last use are enough)
        answers.values_mut().for_each(|a| a.values = Vec::new());
        answers.insert(step, Answer { sha256: crate::heal_infer::digest(&values), values, worst });
        let size = made.division.sending.number_bytes();
        let measured: Vec<_> = sent
            .between
            .iter()
            .map(|(&(a, b), &n)| (plan.interfaces.iter().find(|i| (i.a, i.b) == (a.min(b), a.max(b))).map_or(usize::MAX, |i| i.id), a, b, size * n, 1))
            .collect();
        let of = |m: &BTreeMap<usize, u64>, p: usize| u128::from(size * m.get(&p).copied().unwrap_or(0));
        let with_global: Vec<(usize, u128)> = (0..plan.parts.len()).map(|p| (p, of(&sent.summaries, p) + of(&sent.corrections, p))).collect();
        let t = crate::sn::run::traffic_on(&made.resource, plan, &measured, &with_global, 1, self.moving.rate_hz)?;
        let total = &mut *self.sent.borrow_mut();
        *total = (match total.0.take() { None => Some(t), Some(sum) => sum.plus(&t) }, total.1 + 1);
        Ok(())
    }
}

impl Stepper for Rc<RowsStepper> {
    fn units(&self) -> usize {
        self.units
    }
    fn initial(&self) -> Vec<f64> {
        vec![0.0; self.units]
    }
    fn stateless(&self) -> bool {
        true
    }
    fn needs_global(&self) -> bool {
        true
    }
    fn step(&self, _step: u64, _state: &[f64], _table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        Err(SplitError::mode_unsupported("exact", "a converted model is used under its plan"))
    }
    fn step_plan(&self, step: u64, _state: &[f64], _table: &ExchangeTable, plan: &PartitionPlan, _demand: &Demand) -> Result<(Vec<f64>, bool), SplitError> {
        self.compute(step, plan)?;
        // (a place has no state; what the run keeps is how often it was used)
        Ok((vec![(step + 1) as f64; self.units], false))
    }
}
