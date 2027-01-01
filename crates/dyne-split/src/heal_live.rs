//! A converted model ([`crate::sn`]) under self-healing (issue #561, REQ-HEAL-2, -6 to -9 and REQ-SN-2): devices are
//! lost, come back and join while the model is used.
//!
//! The parts of a converted model are small models with weights of their own, so the model is **not split again**. This
//! departs from REQ-HEAL-5 (a new plan equals a split from the start), which would need training while running:
//!
//! - a part whose device is lost moves, with its weights unchanged, to a device without a part that can take it
//!   ([`crate::heal::moves_of_parts`]); if there is none it waits, its neighbours use its last values and the run
//!   reports `W_DEGRADED`, until a device is there;
//! - the neighbours are decided again for the devices as they are ([`crate::sn::live::Live::revise`]).
//!
//! A step is one use of the model. If the model has as many outputs as inputs, a step reads the outputs of the one
//! before, as with `dyne run` (a run of one step uses it once). When a part's device is lost, its values are gone: the
//! run goes back to the last save (a conversion made with `--recovery rollback`), or starts again from the first values,
//! which every device has, if nothing was saved or a part of the save is lost as well. Otherwise every step has an input of its own, and only the step that was not
//! finished is computed again.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::{BTreeMap, BTreeSet};
use std::prelude::v1::*;
use std::vec;

use crate::clock::Clock;
use crate::device_map::DeviceMapInput;
use crate::error::SplitError;
use crate::heal::{Cause, Degraded, HealSettings, Report, Rewrite, Rollback, RunStats, Switch, SwitchTo};
use crate::heal_run::Progress;
use crate::keeper::{Heartbeat, ResourceKeeper};
use crate::plan::{Decision, PartitionPlan, Traffic};
use crate::resource::Resource;
use crate::sn::live::Live;
use crate::sn::run::SplitOutput;

/// What was sent under one plan.
#[derive(Default)]
struct Sent {
    steps: u64,
    /// The first step under the plan.
    from_step: u64,
    /// `(from part, to part)`: exchanged values, summed over the steps.
    values: BTreeMap<(usize, usize), u64>,
    /// Per part: the values of its summaries and corrections, summed over the steps.
    with_global: BTreeMap<usize, u64>,
}

/// See the module's description.
pub struct LiveRun<C: Clock> {
    live: Live,
    keeper: ResourceKeeper<C>,
    memory_share: (u64, u64),
    interval_ns: u64,
    /// The first values of a model that reads its own outputs; else the source of the inputs.
    first: Vec<f64>,
    /// How the state is saved, with the bytes of every part's; `None`: it is not.
    saves: Option<(HealSettings, Vec<u64>)>,
    /// The running plan with where its saves are.
    written: PartitionPlan,
    /// The last save: the step, the values before it, and per part the devices that hold them.
    saved: (u64, Vec<f64>, Vec<Vec<String>>),
    inputs: crate::sn::data::Rng,
    drawn: Option<Vec<f64>>,
    recurrent: bool,
    up: BTreeMap<String, bool>,
    held: BTreeMap<String, u64>,
    /// Devices that stopped while they had a part whose values the next step needs. Up again, such a device has nothing to
    /// go on with: it sends no heartbeat, and computes nothing, until the others have noticed that it was gone.
    emptied: BTreeSet<String>,
    /// As in [`crate::heal_run::HealRun`]: when the devices stopped whose loss was not noticed yet.
    stopped: BTreeMap<String, u64>,
    /// With [`HealSettings::messages_count`]: the devices that ran in the last round.
    ran: Option<Vec<String>>,
    messages_count: bool,
    /// Nobody takes over a lost device's part ([`HealSettings::go_on`]).
    go_on: bool,
    /// Then: the global model's device is gone.
    without_global: bool,
    /// And: the state before the last step, which is what the parts sent for it; and, per part whose device stopped, that state at the time.
    last_sent: Vec<f64>,
    heard: BTreeMap<usize, Vec<f64>>,
    /// No device is left: the run waits, and goes back for what they all had once one is there.
    all_gone: bool,
    beat_ns: BTreeMap<String, u64>,
    queued: Vec<Rewrite>,
    /// The device of every part; `None` while it waits.
    placed: Vec<Option<String>>,
    step: u64,
    last: Vec<f64>,
    stats: RunStats,
    handled: usize,
    installed: Vec<(usize, PartitionPlan)>,
    /// Per step whether the split run had the bits of one device, if that is compared, and whether its values were finite.
    compared: Option<BTreeMap<u64, (bool, bool)>>,
    sent: Sent,
    /// The traffic of the plans that ended, summed over their steps, and the state of the devices of the running one.
    traffic: Option<Traffic>,
    resource: Resource,
    rate: crate::rational::Rational,
}

impl<C: Clock> LiveRun<C> {
    /// Starts `live`, read from the directory made for `devices`. `first`: the values of the first step. `seed`: of the
    /// inputs drawn for the steps of a model that does not read its own outputs (the first step's is `first`).
    /// `rate`: uses of the model per second, for the traffic. `steps`: how many the run is to have.
    #[allow(clippy::too_many_arguments)]
    pub fn new(mut live: Live, devices: DeviceMapInput, heal: HealSettings, clock: C, first: Vec<f64>, inputs: crate::sn::data::Rng, rate: crate::rational::Rational, steps: u64, compare: bool) -> Result<LiveRun<C>, SplitError> {
        let (n, out) = live.sizes();
        // (one use reads nothing of its own, so nothing needs to be known about repeating it)
        let recurrent = n == out && steps > 1;
        if n == out {
            live.set_state(first.clone())?;
        }
        let (interval_ns, go_on, messages_count) = (heal.heartbeat_interval_ns, heal.go_on, heal.messages_count);
        let keeper = ResourceKeeper::new(devices, heal, clock)?;
        let resource = keeper.resource().clone();
        let up = resource.devices.iter().map(|d| (d.id.clone(), d.observed.alive)).collect();
        let placed = live.plan().parts.iter().map(|p| Some(p.device.clone())).collect();
        let written = live.plan().clone();
        let first_sent = first.clone();
        Ok(LiveRun {
            live,
            keeper,
            memory_share: crate::matching::Settings::default().memory_share,
            interval_ns,
            drawn: Some(first.clone()),
            saved: (0, first.clone(), Vec::new()),
            saves: None,
            written,
            first,
            inputs,
            recurrent,
            up,
            held: BTreeMap::new(),
            emptied: BTreeSet::new(),
            stopped: BTreeMap::new(),
            ran: None,
            messages_count,
            go_on,
            without_global: false,
            last_sent: first_sent,
            heard: BTreeMap::new(),
            all_gone: false,
            beat_ns: BTreeMap::new(),
            queued: Vec::new(),
            placed,
            step: 0,
            last: Vec::new(),
            stats: RunStats::default(),
            handled: 0,
            installed: Vec::new(),
            compared: compare.then(BTreeMap::new),
            sent: Sent::default(),
            traffic: None,
            resource,
            rate,
        })
    }

    /// With the state saved as `heal` says; `None`: not saved.
    pub fn saving(mut self, heal: Option<HealSettings>) -> Result<LiveRun<C>, SplitError> {
        self.live.without_saves();
        self.saves = heal.zip(self.live.state_bytes()?);
        self.written = self.plan_with_saves();
        Ok(self)
    }

    /// The running plan with where the state is saved now. If the saves do not fit on the devices that are left, that
    /// is reported and nothing is saved.
    fn plan_with_saves(&mut self) -> PartitionPlan {
        let plan = self.live.plan().clone();
        let Some((heal, bytes)) = &self.saves else { return plan };
        // (a waiting part computes nothing: what is known of its values stays where it is)
        let bytes: Vec<u64> = bytes.iter().zip(&self.placed).map(|(&b, d)| if d.is_some() { b } else { 0 }).collect();
        let mut with = plan.clone();
        match crate::heal::write_state_saves(&mut with, &bytes, &self.resource, heal, self.memory_share) {
            Ok(()) => with,
            Err(e) => {
                self.stats.warnings.push(Report { step: self.step, at_ns: self.keeper.clock().now_ns(), code: e.code.as_str().to_string(), message: std::format!("the state is not saved from step {}: {}", self.step, e.message) });
                plan
            }
        }
    }

    /// Every part's values before step `step` are saved, on its own device and where the plan says.
    fn save(&mut self, step: u64, plan: &PartitionPlan) {
        let state = self.live.state().expect("a model that reads its own outputs has a state").to_vec();
        let mut on = std::mem::take(&mut self.saved.2);
        on.resize(self.placed.len(), Vec::new());
        for ((on, device), part) in on.iter_mut().zip(&self.placed).zip(&plan.parts) {
            if let Some(d) = device {
                *on = std::iter::once(d).chain(&part.checkpoint_on).cloned().collect();
            }
        }
        self.saved = (step, state, on);
    }

    pub fn keeper(&mut self) -> &mut ResourceKeeper<C> {
        &mut self.keeper
    }

    pub fn stats(&self) -> &RunStats {
        &self.stats
    }

    pub fn plan(&self) -> &PartitionPlan {
        self.live.plan()
    }

    /// Every plan that was put in place while running, with the index of its entry in [`RunStats::switches`].
    pub fn installed(&self) -> &[(usize, PartitionPlan)] {
        &self.installed
    }

    pub fn next_step(&self) -> u64 {
        self.step
    }

    /// Whether the model reads its own outputs.
    pub fn recurrent(&self) -> bool {
        self.recurrent
    }

    /// The outputs of the last step; the places of a waiting part have their last values, or, in a model that does not
    /// read its own outputs, are not-a-number.
    pub fn values(&self) -> &[f64] {
        &self.last
    }

    /// With a comparison: whether every one of `steps` steps had the bits of the same model, with the same neighbours,
    /// on one device. Never for a run that did not stay finite: two runs that blow up in the same way are equal and wrong.
    pub fn equal_to_single(&self, steps: u64) -> Option<bool> {
        self.compared.as_ref().map(|c| c.range(..steps).count() as u64 == steps && c.range(..steps).all(|x| x.1 .0 && x.1 .1))
    }

    /// With a comparison: the first step whose values were not all finite, but for parts that wait.
    pub fn not_finite(&self) -> Option<u64> {
        self.compared.iter().flatten().find(|x| !x.1 .1).map(|x| *x.0)
    }

    /// The share of a device's memory a part and the saves may take (the setting `memory_share` of the split).
    pub fn with_memory_share(mut self, share: (u64, u64)) -> LiveRun<C> {
        self.memory_share = share;
        self
    }

    /// The simulated device `device` stops: no heartbeats, no computing; its values and what it held of the last save are
    /// gone.
    pub fn lose(&mut self, device: &str) {
        self.up.insert(device.to_string(), false);
        let now = self.keeper.clock().now_ns();
        self.stopped.entry(device.to_string()).or_insert(now);
        self.saved.2.iter_mut().for_each(|on| on.retain(|d| d != device));
        self.saves_lost();
        if self.recurrent && self.placed.iter().flatten().any(|d| d == device) {
            self.emptied.insert(device.to_string());
            if let Some(p) = self.placed.iter().position(|d| d.as_deref() == Some(device)) {
                self.live.put(p, &std::vec![f64::NAN; self.first.len()]);
            }
            if let Some(p) = self.placed.iter().position(|d| d.as_deref() == Some(device)).filter(|_| self.go_on) {
                self.heard.entry(p).or_insert_with(|| self.last_sent.clone());
            }
        }
    }

    /// The values of a part's save that no device holds any more are gone.
    fn saves_lost(&mut self) {
        for p in (0..self.saved.2.len()).filter(|&p| self.saved.0 > 0 && self.saved.2[p].is_empty()) {
            self.live.blank(p, &mut self.saved.1);
        }
    }

    /// `device` is up again. Its weights are in its files; the values it had are not.
    pub fn bring_back(&mut self, device: &str) {
        self.up.insert(device.to_string(), true);
        if !self.emptied.contains(device) {
            self.stopped.remove(device);
        }
    }

    /// As [`crate::heal_run::HealRun::hold_heartbeats`].
    pub fn hold_heartbeats(&mut self, device: &str, until_ns: u64) {
        self.held.insert(device.to_string(), until_ns);
    }

    /// `count` messages in a row did not arrive on `network`.
    pub fn lose_messages(&mut self, network: &str, count: u64) -> Result<(), SplitError> {
        for _ in 0..count {
            self.queued.extend(self.keeper.delivery(network, false)?);
        }
        Ok(())
    }

    pub fn heartbeat_from(&mut self, device: &str, beat: &Heartbeat) -> Result<(), SplitError> {
        self.queued.extend(self.keeper.heartbeat(device, beat)?);
        Ok(())
    }

    pub fn observe_strength(&mut self, network: &str, strength: crate::rational::Rational) -> Result<(), SplitError> {
        self.queued.extend(self.keeper.observe_strength(network, strength)?);
        Ok(())
    }

    fn is_up(&self, device: &str) -> bool {
        self.up.get(device).copied().unwrap_or(false)
    }

    /// Opens or closes the stretch of reduced accuracy with this reason, so that it says `units`.
    fn note(&mut self, reason: &str, now: Option<Vec<u64>>, message: impl Fn(u64) -> String) {
        let open = self.stats.degraded.iter().rposition(|d| d.reason == reason && d.until_step.is_none());
        if open.map(|i| &self.stats.degraded[i].units) == now.as_ref() {
            return;
        }
        if let Some(i) = open {
            self.stats.degraded[i].until_step = Some(self.step);
        }
        if let Some(units) = now {
            self.stats.degraded.push(Degraded { from_step: self.step, until_step: None, reason: reason.to_string(), units });
            self.stats.warnings.push(Report { step: self.step, at_ns: self.keeper.clock().now_ns(), code: "W_DEGRADED".to_string(), message: message(self.step) });
        }
    }

    /// The devices changed: parts without a device move or wait, and the neighbours are decided again.
    fn handle(&mut self, rewrites: &[Rewrite]) -> Result<(), SplitError> {
        // what is reported is the loss of a device in use, or else the first change
        let uses = |r: &&Rewrite| matches!(&r.cause, Cause::DeviceLost(d) if self.placed.iter().flatten().any(|p| p == d));
        let Some(of) = rewrites.iter().find(uses).or(rewrites.first()).cloned() else { return Ok(()) };
        self.stats.rewrites.extend(rewrites.iter().cloned());
        let resource = self.keeper.resource().clone();
        if !resource.devices.iter().any(|d| d.observed.alive) {
            self.all_gone = true;
            return Ok(());
        }
        if self.go_on {
            return self.go_on_without(&resource);
        }
        // (a model with a format of its own computes in it on every device: any free one can take a part)
        let mut seen = resource.clone();
        let c = self.live.converted();
        if !c.settings.problem {
            seen.devices.iter_mut().for_each(|d| d.numeric = crate::device_graph::numeric_of(c.model.format));
        }
        let moves = crate::heal::moves_of_parts(self.live.plan(), &self.placed, &seen, self.memory_share);
        // a part that had a device until now: its values since the first step are gone
        let lost = std::mem::take(&mut self.all_gone) || moves.iter().any(|(p, _)| self.placed[*p].is_some());
        let before = self.live.plan().clone();
        let Some(revised) = self.live.revise(&resource, &moves)? else { return Ok(()) };
        self.close_traffic(&before)?;
        self.resource = resource;
        for (p, to) in &moves {
            self.placed[*p] = to.clone();
        }
        let mut written = self.plan_with_saves();
        self.written = written.clone();
        // what a lost device held of the last save is gone
        let there: Vec<&String> = self.resource.devices.iter().filter(|d| d.observed.alive).map(|d| &d.id).collect();
        self.saved.2.iter_mut().for_each(|on| on.retain(|d| there.contains(&d)));
        self.saves_lost();
        if lost && self.recurrent {
            let whole = self.saved.0 > 0 && self.saved.2.iter().all(|on| !on.is_empty());
            let (to, values) = if whole { (self.saved.0, self.saved.1.clone()) } else { (0, self.first.clone()) };
            self.stats.rollbacks.push(Rollback { noticed_at_step: self.step, to_step: to });
            self.step = to;
            self.live.set_state(values)?;
            // (a device that is up has the values of its part again; one that is down does not)
            let up = &self.up;
            self.emptied.retain(|d| !up.get(d).copied().unwrap_or(false));
            // everybody has these values now, and holds them where the new plan says
            self.save(to, &written);
        }
        self.sent.from_step = self.step;
        let plan = self.live.plan();
        let units_of = |parts: &[usize]| -> Vec<u64> { parts.iter().flat_map(|&p| plan.parts[p].units.iter().flat_map(|&(a, b)| a..=b)).collect() };
        let changed = !revised.moved.is_empty() || plan.parts != before.parts || plan.interfaces != before.interfaces || plan.global != before.global || revised.stopped != self.stats_stopped(&before);
        let moved: Vec<usize> = revised.moved.iter().map(|m| m.0).collect();
        let (moved_units, stopped) = (units_of(&moved).len() as u64, units_of(&revised.stopped));
        let mut devices: Vec<String> = self.placed.iter().flatten().cloned().collect();
        devices.sort_by(|a, b| crate::device_map::id_order(a, b));
        written.decisions.push(kept_decision(&revised.moved, &revised.stopped));
        self.stats.switches.push(Switch { step: self.step, at_ns: of.at_ns, cause: of.cause, to: SwitchTo::Rebuilt, revision: revised.revision, changed, moved_units, devices });
        if changed {
            self.installed.push((self.stats.switches.len() - 1, written));
        }
        let n = revised.stopped.len();
        self.note("suspended", (n > 0).then_some(stopped), |s| std::format!("running with reduced accuracy from step {s}: {n} parts have no device and wait; their neighbours use their last values"));
        let unreached = revised.degraded.iter().filter(|p| !revised.stopped.contains(p)).count();
        self.note("no_global", (unreached > 0).then(Vec::new), |s| std::format!("running with reduced accuracy from step {s}: the global model does not reach {unreached} parts"));
        Ok(())
    }

    /// Nobody takes over: the parts of the devices that are gone compute nothing until these are back.
    fn go_on_without(&mut self, resource: &Resource) -> Result<(), SplitError> {
        self.all_gone = false;
        let there = |id: &String| resource.devices.iter().any(|d| &d.id == id && d.observed.alive);
        let home: Vec<String> = self.live.plan().parts.iter().map(|p| p.device.clone()).collect();
        let global = self.live.plan().global.as_ref().is_none_or(|g| there(&g.device));
        for (p, id) in home.iter().enumerate() {
            match (there(id), self.placed[p].is_some()) {
                (false, true) => {
                    self.placed[p] = None;
                    if self.recurrent {
                        let sent = self.heard.get(&p).unwrap_or(&self.last_sent).clone();
                        self.live.keep_read(p, &sent);
                    }
                }
                (true, false) => {
                    self.placed[p] = Some(id.clone());
                    // (one that was only out of reach has its values, and goes on from those the others know)
                    if self.heard.remove(&p).is_some() && self.recurrent {
                        self.live.make_up(p, &self.first);
                        self.stats.reconstructed.push(crate::heal::Reconstructed { part: p, step: self.step });
                    }
                }
                _ => {}
            }
        }
        self.live.stand(self.placed.iter().map(Option::is_none).collect(), global);
        self.without_global = !global;
        let units: Vec<u64> = self.live.stopped().iter().flat_map(|&p| self.live.plan().parts[p].units.iter().flat_map(|&(a, b)| a..=b)).collect();
        let said = crate::heal::stretches(&units);
        self.note(crate::heal_run::NOT_TAKEN_OVER, (!units.is_empty()).then_some(units), |s| std::format!("running with reduced accuracy from step {s}: {said} are not computed and nobody takes them over; their neighbours use their last values"));
        self.note("no_global", (!global).then(Vec::new), |s| std::format!("running with reduced accuracy from step {s}: the global model's device is gone and nobody takes it over"));
        Ok(())
    }

    /// The parts that waited under the plan that ends.
    fn stats_stopped(&self, before: &PartitionPlan) -> Vec<usize> {
        let open = self.stats.degraded.iter().rfind(|d| d.reason == "suspended" && d.until_step.is_none());
        let waits = |p: &usize| open.is_some_and(|d| before.parts[*p].units.first().is_some_and(|r| d.units.contains(&r.0)));
        (0..before.parts.len()).filter(waits).collect()
    }

    /// Adds what was sent under `plan`, which ends, to the sum.
    fn close_traffic(&mut self, plan: &PartitionPlan) -> Result<(), SplitError> {
        let sent = std::mem::take(&mut self.sent);
        if sent.steps == 0 {
            return Ok(());
        }
        let (bytes, rounds) = self.live.exchange_form();
        let measured: Vec<(usize, usize, usize, u64, u64)> = sent
            .values
            .iter()
            .map(|(&(from, to), &v)| {
                let id = plan.interfaces.iter().find(|i| (i.a, i.b) == (from.min(to), from.max(to))).map_or(usize::MAX, |i| i.id);
                (id, from, to, v * bytes, rounds)
            })
            .collect();
        for &(id, from, to, bytes, rounds) in measured.iter().filter(|m| m.0 != usize::MAX) {
            self.stats.exchanged.push(crate::heal::Exchanged { plan: self.installed.len(), plan_from_step: sent.from_step, interface: id, from, to, exchanges: sent.steps * rounds, bytes: bytes * rounds });
        }
        let with_global: Vec<(usize, u128)> = sent.with_global.iter().map(|(&p, &v)| (p, u128::from(v * bytes))).collect();
        // (counted as one step, so that the figures are sums, and shared out at the end)
        let t = crate::sn::run::traffic_on(&self.resource, plan, &measured, &with_global, 1, self.rate)?;
        self.traffic = match self.traffic.take() {
            None => Some(t),
            Some(sum) => sum.plus(&t),
        };
        Ok(())
    }

    fn count(&mut self, out: &SplitOutput) {
        self.sent.steps += 1;
        for &(from, to, v) in &out.exchanged {
            *self.sent.values.entry((from, to)).or_insert(0) += v;
        }
        for &(p, up, down) in &out.with_global {
            *self.sent.with_global.entry(p).or_insert(0) += up + down;
        }
    }

    /// One round: heartbeats, the keeper's look at the time and at `device.yaml`, the handling of what changed, and one
    /// step if every device in use is there.
    pub fn step(&mut self) -> Result<Progress, SplitError> {
        let now = self.keeper.clock().now_ns();
        let mut rewrites = std::mem::take(&mut self.queued);
        let ids: Vec<String> = self.up.iter().filter(|(_, &up)| up).map(|(id, _)| id.clone()).collect();
        // once its loss was noticed a device is like any other that comes back
        let there: BTreeSet<&String> = self.keeper.resource().devices.iter().filter(|d| d.observed.alive).map(|d| &d.id).collect();
        self.emptied.retain(|d| there.contains(d));
        let running: Vec<String> = ids.into_iter().filter(|id| !self.emptied.contains(id)).collect();
        // (a message of the last step is a sign of life, whatever has become of its sender)
        let last = if self.messages_count { self.ran.replace(running.clone()) } else { None };
        for id in last.unwrap_or(running) {
            let held = self.held.get(&id).is_some_and(|&until| now < until);
            if !held && self.beat_ns.get(&id).is_none_or(|&t| now >= t + self.interval_ns) {
                self.beat_ns.insert(id.clone(), now);
                rewrites.extend(self.keeper.heartbeat(&id, &Heartbeat::default())?);
            }
        }
        rewrites.extend(self.keeper.tick()?);
        self.stats.note_losses(&rewrites, &mut self.stopped, self.step);
        for d in &self.keeper.resource().devices {
            self.up.entry(d.id.clone()).or_insert(true);
        }
        let installed = self.installed.len();
        self.handle(&rewrites)?;
        self.stats.bad_device_maps = self.keeper.bad_device_maps();
        while self.handled < self.keeper.reports().len() {
            let r = Report { step: self.step, ..self.keeper.reports()[self.handled].clone() };
            self.stats.warnings.push(r);
            self.handled += 1;
        }
        if self.installed.len() > installed {
            return Ok(Progress::Switched(self.step));
        }
        // every device in use must be there; that one is gone is known only when its heartbeats stay out
        let global = self.live.plan().global.as_ref().filter(|g| !self.without_global && g.links.iter().any(|l| !l.is_empty())).map(|g| &g.device);
        if self.all_gone || self.placed.iter().flatten().chain(global).any(|d| !self.is_up(d) || self.emptied.contains(d)) {
            return Ok(Progress::Waiting);
        }
        let s = self.step;
        if let Some(every) = self.saves.as_ref().filter(|_| self.recurrent).map(|x| x.0.checkpoint_interval.max(1)) {
            if s > 0 && s % every == 0 && self.saved.0 != s {
                let plan = self.written.clone();
                if let Some(c) = &plan.checkpoint {
                    self.stats.checkpoints.push(s);
                    self.stats.checkpoint_bytes.push(c.bytes_per_checkpoint);
                    self.save(s, &plan);
                }
            }
        }
        // (the outputs of a waiting part are the same not-a-number on both sides)
        let same = |single: &[f64], out: &[f64]| single.len() == out.len() && single.iter().zip(out).all(|(a, b)| a.to_bits() == b.to_bits());
        let (out, equal) = if self.recurrent {
            let from = self.live.state().expect("given at the start").to_vec();
            if self.go_on {
                self.last_sent.clone_from(&from);
            }
            let out = self.live.step()?;
            let equal = match self.compared {
                // (from the state before the step: a waiting part's values are the same in both)
                Some(_) => Some(same(&self.live.run_single(&from)?, &out.outputs)),
                None => None,
            };
            self.last = self.live.state().expect("just computed").to_vec();
            (out, equal)
        } else {
            let n = self.first.len();
            // kept until the step is done: a step computed again has the same input
            let x = match self.drawn.take() {
                Some(x) => x,
                None => (0..n).map(|_| self.inputs.symmetric()).collect(),
            };
            self.drawn = Some(x.clone());
            let out = self.live.run(&x)?;
            let equal = match self.compared {
                Some(_) => Some(same(&self.live.run_single(&x)?, &out.outputs)),
                None => None,
            };
            self.drawn = None;
            self.last.clone_from(&out.outputs);
            (out, equal)
        };
        if let (Some(c), Some(e)) = (self.compared.as_mut(), equal) {
            c.insert(s, (e, self.live.finite(&out.outputs)));
        }
        self.count(&out);
        self.step = s + 1;
        self.stats.steps = self.step;
        self.stats.steps_computed += 1;
        Ok(Progress::Computed(s))
    }

    /// The statistics, complete.
    pub fn finish(mut self) -> Result<RunStats, SplitError> {
        let plan = self.live.plan().clone();
        self.close_traffic(&plan)?;
        self.stats.strangers = self.keeper.strangers().iter().map(|(id, n)| (id.clone(), *n)).collect();
        self.stats.traffic = self.traffic.as_ref().and_then(|t| t.per(self.stats.steps_computed.max(1)));
        Ok(self.stats)
    }
}

/// The decision that says a plan was not made by splitting again.
fn kept_decision(moved: &[(usize, String, String)], stopped: &[usize]) -> Decision {
    let mut evidence: Vec<(String, String)> = moved.iter().map(|(p, from, to)| (std::format!("part {p} moved"), std::format!("{from} to {to}"))).collect();
    evidence.extend(stopped.iter().map(|p| (std::format!("part {p}"), "waits for a device".to_string())));
    Decision {
        interface: None,
        rule: "REQ-HEAL-5".to_string(),
        source: vec!["device".to_string()],
        evidence,
        alternatives: vec![("a split from the start".to_string(), "it would give other small models, which need training".to_string())],
        text: "the devices changed; the parts of the converted model keep their weights and their places, a part without a device moves to a free one or waits, and the neighbours are decided again. This is not the plan of a split from the start for these devices".to_string(),
    }
}
