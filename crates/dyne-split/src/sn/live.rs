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
//! A device holds one part (REQ-SP-7). A part whose device was lost and that no free device takes is **stopped**: it
//! computes nothing, sends nothing and has no interface; the places that read it go on with its last values, which stay
//! in the state; and it goes on when its device is back or another takes it.
//!
//! A part that the global model does not reach runs with a correction of zero and is reported (`W_DEGRADED`). Who
//! notices a change, which device takes over a part, and how the values of a lost device are restored is not decided
//! here.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::path::Path;
use std::prelude::v1::*;

use crate::error::{Json, SplitError, SplitResult, Warning, WarningCode};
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
    /// The parts the global model does not reach (the stopped ones among them).
    pub degraded: Vec<usize>,
    /// The parts without a device: they compute nothing.
    pub stopped: Vec<usize>,
    pub warnings: Vec<Warning>,
}

/// See the [module description](self).
#[derive(Clone, Debug)]
pub struct Live {
    converted: Converted,
    loaded: Loaded,
    state: Option<Vec<f64>>,
    /// The input of the last use: the last values of a part that is stopped now.
    last: Option<Vec<f64>>,
    /// Devices of waiting parts that are no longer listed, as they were known.
    absent: Vec<crate::resource::ResourceDevice>,
}

impl Live {
    /// `E_MODE_UNSUPPORTED` for a conversion that kept its weights: its long edges would have to be divided again.
    pub fn from_dir(dir: &Path) -> SplitResult<Live> {
        if crate::sn::inherit::is_inherited(dir) {
            return Err(SplitError::mode_unsupported("changing devices", "a model converted with its weights kept cannot change its neighbours while it runs yet"));
        }
        let loaded = Loaded::from_dir(dir)?;
        let converted = Converted::from_loaded(dir, &loaded)?;
        Ok(Live { converted, loaded, state: None, last: None, absent: Vec::new() })
    }

    pub fn plan(&self) -> &PartitionPlan {
        &self.converted.plan
    }

    /// The bytes of every part's state ([`Converted::state_bytes`]).
    pub fn state_bytes(&self) -> SplitResult<Option<Vec<u64>>> {
        self.converted.state_bytes()
    }

    /// Takes the saves out of the plan: they are where the parts were, and the parts can move. Who runs the model
    /// works them out for every plan ([`crate::heal_live`]).
    pub(crate) fn without_saves(&mut self) {
        for plan in [&mut self.converted.plan, &mut self.loaded.plan] {
            plan.parts.iter_mut().for_each(|p| *p = p.without_saves());
            plan.checkpoint = None;
        }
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
        self.last = Some(values.clone());
        self.state = Some(values);
        Ok(())
    }

    /// The first input of a run of the directory `dir` the model was read from, the steps, and how a text names the
    /// input: as `dyne run` has them.
    pub(crate) fn first_input(&self, dir: &Path, settings: &crate::commands::RunSettings) -> SplitResult<(Vec<f64>, u64, String)> {
        crate::sn::run::input(dir, &self.loaded, settings)
    }

    /// The numbers the model takes in and gives out.
    pub fn sizes(&self) -> (usize, usize) {
        (self.loaded.arrangement.elements_in, self.loaded.arrangement.elements_out)
    }

    /// The bytes of one exchanged number, and how often the parts exchange in one step.
    pub fn exchange_form(&self) -> (u64, u64) {
        (self.loaded.format().bytes(), u64::from(self.loaded.parts[0].rounds))
    }

    /// Whether every output of a part that computes at present is finite.
    pub fn finite(&self, outputs: &[f64]) -> bool {
        let (a, model) = (&self.loaded.arrangement, &self.converted.model);
        let mut waits = vec![false; outputs.len()];
        for i in (0..model.len()).filter(|&i| self.loaded.stopped[model.part_of_place[i]]) {
            for &e in &a.outputs[i * a.values_out..(i + 1) * a.values_out] {
                if let Some(w) = waits.get_mut(e) {
                    *w = true;
                }
            }
        }
        outputs.iter().zip(waits).all(|(x, w)| w || x.is_finite())
    }

    /// The parts that compute nothing at present.
    pub fn stopped(&self) -> Vec<usize> {
        (0..self.loaded.stopped.len()).filter(|&p| self.loaded.stopped[p]).collect()
    }

    /// `input` with the last values in place of what belongs to a stopped part: nobody reads its sensors. `E_BAD_INPUT`
    /// when a part is stopped and the model was not used before.
    fn as_known(&self, input: &[f64]) -> SplitResult<Vec<f64>> {
        let mut x = input.to_vec();
        if self.loaded.stopped.contains(&true) {
            let last = self.last.as_ref().ok_or_else(|| SplitError::bad_input("input", "a part is stopped and has no last values: the model was not used before"))?;
            let (model, ci) = (&self.converted.model, self.loaded.arrangement.values_in);
            for i in (0..model.len()).filter(|&i| self.loaded.stopped[model.part_of_place[i]]) {
                for &e in &self.loaded.arrangement.inputs[i * ci..(i + 1) * ci] {
                    if let (Some(x), Some(v)) = (x.get_mut(e), last.get(e)) {
                        *x = *v;
                    }
                }
            }
        }
        Ok(x)
    }

    /// One use of the model, split over the parts; the state stays as it is. The outputs of a stopped part's places
    /// are not-a-number, and its inputs are those of the last use before it stopped, whatever `input` says there.
    pub fn run(&mut self, input: &[f64]) -> SplitResult<SplitOutput> {
        let x = self.as_known(input)?;
        let out = self.loaded.run_split(&x)?;
        self.last = Some(x);
        Ok(out)
    }

    /// The same on one device: the reference of [`Live::run`], bit for bit.
    pub fn run_single(&self, input: &[f64]) -> SplitResult<Vec<f64>> {
        self.loaded.run_single(&self.as_known(input)?)
    }

    /// One step of a model that reads its own output: the outputs become the state, where a stopped part's places keep
    /// their last values. It depends on the state and the neighbours only: from the same state it gives the same bits
    /// again. `E_STABILITY_UNVERIFIED` as for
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
        let mut next = out.outputs.clone();
        let (model, co) = (&self.converted.model, a.values_out);
        for i in (0..model.len()).filter(|&i| self.loaded.stopped[model.part_of_place[i]]) {
            for &e in a.outputs[i * co..(i + 1) * co].iter().filter(|&&e| e < state.len()) {
                next[e] = state[e];
            }
        }
        self.last = Some(next.clone());
        self.state = Some(next);
        Ok(out)
    }

    /// The model goes on as it is, except that the parts `stopped` compute nothing and, without `global`, no part gets a correction. Nobody takes
    /// over: the plan, the neighbours and the other parts' work stay. The readers of a stopped part use its last values.
    pub fn stand(&mut self, stopped: Vec<bool>, global: bool) {
        let (plan, model) = (&self.converted.plan, &self.converted.model);
        // (nothing is sent to a part that computes nothing)
        let read: Vec<_> = model.neighbors.iter().zip(&model.part_of_place).map(|(list, &p)| if stopped[p] { Default::default() } else { list.clone() }).collect();
        self.loaded.parts.iter_mut().for_each(|part| part.neighbors.clone_from(&read));
        self.loaded.reached = (0..stopped.len()).map(|p| global && !stopped[p] && plan.global.as_ref().is_some_and(|g| !g.links[p].is_empty())).collect();
        self.loaded.stopped = stopped;
    }

    /// Puts the values of `from` in the places of `part`, in a model that reads its own outputs.
    pub(crate) fn put(&mut self, part: usize, from: &[f64]) {
        let (a, model) = (&self.loaded.arrangement, &self.converted.model);
        for state in [&mut self.state, &mut self.last].into_iter().flatten() {
            for i in model.places_of(part) {
                for &e in a.inputs[i * a.values_in..(i + 1) * a.values_in].iter().filter(|&&e| e < from.len()) {
                    state[e] = from[e];
                }
            }
        }
    }

    /// Of `part`, whose device is gone with its values, those of `from` stay that other parts read. The rest is not a number.
    pub(crate) fn keep_read(&mut self, part: usize, from: &[f64]) {
        let (a, model) = (&self.loaded.arrangement, &self.converted.model);
        let mut kept = vec![f64::NAN; from.len()];
        for p in model.places_of(part) {
            if (0..model.len()).any(|i| model.part_of_place[i] != part && model.neighbors[i].contains(&p)) {
                a.inputs[p * a.values_in..(p + 1) * a.values_in].iter().filter(|&&e| e < from.len()).for_each(|&e| kept[e] = from[e]);
            }
        }
        self.put(part, &kept);
    }

    /// The values of `part` in `state` are gone.
    pub(crate) fn blank(&self, part: usize, state: &mut [f64]) {
        let (a, model) = (&self.loaded.arrangement, &self.converted.model);
        for p in model.places_of(part) {
            for &e in &a.inputs[p * a.values_in..(p + 1) * a.values_in] {
                if let Some(x) = state.get_mut(e) {
                    *x = f64::NAN;
                }
            }
        }
    }

    /// The values of `part`, whose device is back without them: made up from those of its places that its neighbours hold, or, where they hold none, `first`.
    pub(crate) fn make_up(&mut self, part: usize, first: &[f64]) {
        let (a, model) = (&self.loaded.arrangement, &self.converted.model);
        let Some(mut values) = self.state.clone() else { return };
        let places: Vec<usize> = model.places_of(part).into_iter().collect();
        let read = |p: usize| (0..model.len()).any(|i| model.part_of_place[i] != part && model.neighbors[i].contains(&p));
        let known: Vec<bool> = places.iter().map(|&p| read(p)).collect();
        if !known.contains(&true) {
            return self.put(part, first);
        }
        let nb: Vec<Vec<usize>> = places.iter().map(|&p| model.neighbors[p].iter().filter_map(|q| places.iter().position(|x| x == q)).collect()).collect();
        let fixed = vec![Vec::new(); places.len()];
        for k in 0..a.values_in {
            let at: Vec<usize> = places.iter().map(|&p| a.inputs[p * a.values_in + k]).collect();
            if at.iter().all(|&e| e < values.len()) {
                let mut x: Vec<f64> = at.iter().map(|&e| values[e]).collect();
                crate::heal::fill(&mut x, &known, &nb, &fixed);
                at.iter().zip(x).for_each(|(&e, v)| values[e] = model.format.round(v));
            }
        }
        self.put(part, &values);
    }

    /// Goes over to `resource`, with the parts of `moves` on other devices, or stopped (`None`). A device that is
    /// no longer listed counts as lost. A stopped part goes on by itself when the device it was on is back. `Ok(None)`, and nothing changes, when its
    /// revision is the one the model runs for (neighbours are not decided again within a revision).
    ///
    /// Errors, each leaving the model as it was: `E_BAD_INPUT` for a move of a part that is not there or to a device
    /// that is not there, lost or has a part already, for a stop of a part whose device is there, for moves without a new
    /// revision, and for a part left on a lost device;
    /// `E_INFEASIBLE_MEMORY` for a part that does not fit its device's memory.
    pub fn revise(&mut self, resource: &Resource, moves: &[(usize, Option<String>)]) -> SplitResult<Option<Revised>> {
        if resource.revision == self.converted.decided.revision {
            if !moves.is_empty() {
                return Err(SplitError::bad_input("moves", "a part changes its device only with a new revision of resource.yaml"));
            }
            return Ok(None);
        }
        // a device that is not listed any more is one that is gone: the parts that were on it may wait for it
        let given = resource;
        let mut resource = given.clone();
        let known = Resource::parse(&self.converted.resource_yaml)?;
        let mut absent = Vec::new();
        for id in &self.converted.device_of_part {
            if resource.devices.iter().chain(&absent).any(|d| &d.id == id) {
                continue;
            }
            if let Some(d) = known.devices.iter().chain(&self.absent).find(|d| &d.id == id) {
                let mut d = d.clone();
                d.observed.alive = false;
                absent.push(d);
            }
        }
        resource.devices.extend(absent.iter().cloned());
        let resource = &resource;
        let mut next = self.converted.clone();
        let mut moved = Vec::new();
        // a part that was stopped may stay so without being named again
        let mut may_stop = self.loaded.stopped.clone();
        for (part, device) in moves {
            let on = next.device_of_part.get_mut(*part).ok_or_else(|| SplitError::bad_input("moves", format!("there is no part {part}")))?;
            may_stop[*part] = device.is_none();
            let Some(device) = device else { continue };
            if on != device {
                moved.push((*part, core::mem::replace(on, device.clone()), device.clone()));
            }
        }
        let supply = crate::matching::Supply::from_device_graph(&resource.graph());
        let mut taken: Vec<Option<usize>> = vec![None; supply.devices.len()];
        let mut stopped = vec![false; next.device_of_part.len()];
        for (part, id) in next.device_of_part.iter().enumerate() {
            let bad = |what: String| SplitError::bad_input("moves", format!("part {part} is on {id:?}, {what}"));
            let d = supply.devices.iter().position(|d| &d.id == id).ok_or_else(|| bad("which is not in resource.yaml".to_string()))?;
            let device = &supply.devices[d];
            if !device.alive {
                if !may_stop[part] {
                    return Err(bad("which is lost: it needs another device, or to be stopped".to_string()));
                }
                stopped[part] = true;
                continue;
            }
            if moves.iter().any(|(p, to)| *p == part && to.is_none()) {
                // (one that waits may go on waiting: its device can be there and out of reach, or taken by another part)
                if !self.loaded.stopped[part] {
                    return Err(bad("which is there: it is not stopped".to_string()));
                }
                stopped[part] = true;
                continue;
            }
            if let Some(other) = taken[d].replace(part) {
                return Err(bad(format!("which has part {other} already: a device has one part")));
            }
            if next.settings.problem && device.numeric != crate::device_graph::numeric_of(next.model.format) {
                return Err(bad(format!("which computes in {}, and the model computes in {}, the format of the devices it was made for", device.numeric.name(), next.model.format.name())));
            }
            let p = &mut next.plan.parts[part];
            if p.memory_bytes > device.memory_bytes {
                return Err(SplitError::infeasible_memory(p.memory_bytes, device.memory_bytes));
            }
            if &p.device != id {
                p.device = id.clone();
                p.target = (device.class.name().to_string(), crate::device_graph::target_numeric(device.numeric, (!next.settings.problem).then_some(crate::device_graph::numeric_of(next.model.format))).name().to_string());
            }
        }
        let names: Vec<usize> = (0..stopped.len()).filter(|&p| stopped[p]).collect();
        let pairs = |c: &Converted| -> Vec<(usize, usize)> { c.decided.parts.iter().map(|p| (p.a, p.b)).collect() };
        let before = pairs(&self.converted);
        next.redecide(resource)?;
        // the plan is for the devices as they were given
        next.resource_yaml = given.to_yaml();
        next.plan.input.devices_sha256 = given.sha256();
        let after = pairs(&next);
        let mut loaded = self.loaded.clone();
        loaded.plan = next.plan.clone();
        // the neighbours of now, and those whose part is stopped: read as long as it is, from the values held
        let part_of_place = &next.model.part_of_place;
        let mut read = next.model.neighbors.clone();
        for (i, list) in read.iter_mut().enumerate().filter(|(i, _)| !stopped[part_of_place[*i]]) {
            list.extend(self.loaded.parts[0].neighbors[i].iter().filter(|&&j| stopped[part_of_place[j]]));
            list.sort_unstable();
        }
        for part in &mut loaded.parts {
            part.neighbors.clone_from(&read);
        }
        loaded.reached = (0..loaded.parts.len()).map(|p| next.plan.global.as_ref().is_some_and(|g| !g.links[p].is_empty())).collect();
        loaded.stopped = stopped;
        let mut warnings = next.warnings.clone();
        if !names.is_empty() {
            warnings.push(Warning::new(
                WarningCode::Degraded,
                format!("{} of {} parts have no device and compute nothing; their places keep their last values", names.len(), next.device_of_part.len()),
                Json::object([("stopped_parts", Json::uints(names.iter().map(|&p| p as u64)))]),
            ));
        }
        let revised = Revised {
            revision: next.decided.revision,
            joined: after.iter().filter(|p| !before.contains(p)).copied().collect(),
            parted: before.iter().filter(|p| !after.contains(p)).copied().collect(),
            moved,
            degraded: next.degraded.clone(),
            stopped: names,
            warnings,
        };
        (self.converted, self.loaded, self.absent) = (next, loaded, absent);
        Ok(Some(revised))
    }
}
