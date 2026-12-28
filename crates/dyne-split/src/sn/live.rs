//! A converted model that keeps running while its devices change (REQ-SN-2, issue #561).
//!
//! [`Live::from_dir`] reads the output directory of a conversion. Between two uses of the model, [`Live::revise`]
//! takes a newer `resource.yaml` (a link that carries nothing any more, a device that moved, was lost or came back)
//! and, for parts whose device was lost, the devices that take them over. The neighbours are decided again from the
//! places' graph and the devices that now talk directly, and the plan's interfaces, the way to the global model and the
//! traffic follow. **No weight changes and nothing is trained:** a small model works with any set of neighbours, so the
//! files of the weights keep their hashes. The state (the values of the last step) is kept. Either all of it is done,
//! or an error is returned and the model runs on as it was.
//!
//! A part that the global model does not reach runs with a correction of zero and is reported (`W_DEGRADED`). Who
//! notices a change, which device takes over a part, and how the values of a lost device are restored is not decided
//! here.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::path::Path;
use std::prelude::v1::*;

use crate::error::{SplitError, SplitResult, Warning};
use crate::plan::PartitionPlan;
use crate::resource::Resource;
use crate::sn::run::{Loaded, SplitOutput};
use crate::sn::Converted;

/// What [`Live::revise`] changed.
#[derive(Clone, Debug, PartialEq)]
pub struct Revised {
    /// The revision of `resource.yaml` the model now runs for.
    pub revision: u64,
    /// The pairs of parts that became neighbours, and those that no longer are.
    pub joined: Vec<(usize, usize)>,
    pub parted: Vec<(usize, usize)>,
    /// `(part, device it was on, device it is on)`.
    pub moved: Vec<(usize, String, String)>,
    /// The parts the global model does not reach.
    pub degraded: Vec<usize>,
    pub warnings: Vec<Warning>,
}

/// See the [module description](self).
#[derive(Clone, Debug)]
pub struct Live {
    converted: Converted,
    loaded: Loaded,
    state: Option<Vec<f64>>,
}

impl Live {
    /// `E_MODE_UNSUPPORTED` for a conversion that kept its weights: its long edges would have to be divided again.
    pub fn from_dir(dir: &Path) -> SplitResult<Live> {
        if crate::sn::inherit::is_inherited(dir) {
            return Err(SplitError::mode_unsupported("changing devices", "a model converted with its weights kept cannot change its neighbours while it runs yet"));
        }
        let loaded = Loaded::from_dir(dir)?;
        let converted = Converted::from_loaded(dir, &loaded)?;
        Ok(Live { converted, loaded, state: None })
    }

    pub fn plan(&self) -> &PartitionPlan {
        &self.converted.plan
    }

    /// The model with its present neighbours, for writing it out ([`Converted::write`]).
    pub fn converted(&self) -> &Converted {
        &self.converted
    }

    /// The values the next step starts from (in the original model's order); `None` before the first ones are given.
    pub fn state(&self) -> Option<&[f64]> {
        self.state.as_deref()
    }

    /// `E_BAD_INPUT` when there is not one value per input.
    pub fn set_state(&mut self, values: Vec<f64>) -> SplitResult<()> {
        let n = self.loaded.arrangement.elements_in;
        if values.len() != n {
            return Err(SplitError::bad_input("state", format!("{} values for a model of {n} inputs", values.len())));
        }
        self.state = Some(values);
        Ok(())
    }

    /// One use of the model, split over the parts; the state stays as it is.
    pub fn run(&self, input: &[f64]) -> SplitResult<SplitOutput> {
        self.loaded.run_split(input)
    }

    /// The same on one device: the reference of [`Live::run`], bit for bit.
    pub fn run_single(&self, input: &[f64]) -> SplitResult<Vec<f64>> {
        self.loaded.run_single(input)
    }

    /// One step of a model that reads its own output: the outputs become the state. `E_STABILITY_UNVERIFIED` as for
    /// `dyne run --steps` ([`crate::sn::stability::repeated`]); `E_BAD_INPUT` without a state, or for a model whose
    /// outputs are not its inputs.
    pub fn step(&mut self) -> SplitResult<SplitOutput> {
        let a = &self.loaded.arrangement;
        if a.elements_in != a.elements_out {
            return Err(SplitError::bad_input("step", format!("a model of {} inputs and {} outputs does not read its own output", a.elements_in, a.elements_out)));
        }
        crate::sn::stability::repeated(&self.loaded.plan.guarantees.stability)?;
        let state = self.state.as_ref().ok_or_else(|| SplitError::bad_input("state", "the values of the first step are not given"))?;
        let out = self.loaded.run_split(state)?;
        self.state = Some(out.outputs.clone());
        Ok(out)
    }

    /// Goes over to `resource`, with the parts of `moves` on other devices. `Ok(None)`, and nothing changes, when its
    /// revision is the one the model runs for (neighbours are not decided again within a revision).
    ///
    /// Errors, each leaving the model as it was: `E_BAD_INPUT` for a move of a part that is not there or to a device
    /// that is not there or lost, for moves without a new revision, and for a part left on a lost device;
    /// `E_INFEASIBLE_MEMORY` for a device that would hold more than its memory.
    pub fn revise(&mut self, resource: &Resource, moves: &[(usize, String)]) -> SplitResult<Option<Revised>> {
        if resource.revision == self.converted.decided.revision {
            if !moves.is_empty() {
                return Err(SplitError::bad_input("moves", "a part changes its device only with a new revision of resource.yaml"));
            }
            return Ok(None);
        }
        let mut next = self.converted.clone();
        let mut moved = Vec::new();
        for (part, device) in moves {
            let on = next.device_of_part.get_mut(*part).ok_or_else(|| SplitError::bad_input("moves", format!("there is no part {part}")))?;
            if on != device {
                moved.push((*part, core::mem::replace(on, device.clone()), device.clone()));
            }
        }
        let supply = crate::matching::Supply::from_device_graph(&resource.graph());
        let mut held = vec![0u64; supply.devices.len()];
        for (part, id) in next.device_of_part.iter().enumerate() {
            let d = supply.devices.iter().position(|d| &d.id == id).ok_or_else(|| SplitError::bad_input("moves", format!("part {part} is on {id:?}, which is not in resource.yaml")))?;
            let device = &supply.devices[d];
            if !device.alive {
                return Err(SplitError::bad_input("moves", format!("part {part} is on {id:?}, which is lost: it needs another device")));
            }
            let p = &mut next.plan.parts[part];
            held[d] += p.memory_bytes;
            if &p.device != id {
                p.device = id.clone();
                p.target = (device.class.name().to_string(), crate::device_graph::target_numeric(device.numeric, crate::plan::PlanOptions::default().model_dtype).name().to_string());
            }
        }
        if let Some(d) = (0..held.len()).find(|&d| held[d] > supply.devices[d].memory_bytes) {
            return Err(SplitError::infeasible_memory(held[d], supply.devices[d].memory_bytes));
        }
        let pairs = |c: &Converted| -> Vec<(usize, usize)> { c.decided.parts.iter().map(|p| (p.a, p.b)).collect() };
        let before = pairs(&self.converted);
        next.redecide(resource)?;
        let after = pairs(&next);
        let mut loaded = self.loaded.clone();
        loaded.plan = next.plan.clone();
        for part in &mut loaded.parts {
            part.neighbors.clone_from(&next.model.neighbors);
        }
        loaded.reached = (0..loaded.parts.len()).map(|p| next.plan.global.as_ref().is_some_and(|g| !g.links[p].is_empty())).collect();
        let revised = Revised {
            revision: next.decided.revision,
            joined: after.iter().filter(|p| !before.contains(p)).copied().collect(),
            parted: before.iter().filter(|p| !after.contains(p)).copied().collect(),
            moved,
            degraded: next.degraded.clone(),
            warnings: next.warnings.clone(),
        };
        (self.converted, self.loaded) = (next, loaded);
        Ok(Some(revised))
    }
}
