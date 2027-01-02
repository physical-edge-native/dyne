//! Keeping `resource.yaml` true while a plan runs (issue #561).
//!
//! `device.yaml` is what the user declares; `resource.yaml` is that declaration with what Dyne observed laid over
//! it. [`ResourceKeeper`] holds the current resource and changes it when it observes
//!
//! - **silence**: a device whose last heartbeat is older than the timeout (three heartbeat intervals by default)
//!   is recorded as not alive, and is not used until its heartbeats return, even though `device.yaml` lists it;
//! - **a returning heartbeat**: the device is alive again;
//! - **a move**: a heartbeat can carry a position and a zone; another zone, or a position one metre or more (by
//!   default) from the recorded one, is recorded;
//! - **messages that do not arrive**: every ten in a row (by default) on one network halve its observed strength
//!   (not below 0.05); a hundred arrivals in a row put it back to the declared value;
//! - **a changed `device.yaml`**: the file is read once per polling interval (one second by default). The same
//!   content (the same hash) does nothing. A changed one makes the resource anew: the derived facts come from the
//!   new file, the observed state of the devices and networks that are still listed is carried over, and the
//!   revision continues. A file that is not a valid device map changes nothing: the run goes on with the last
//!   valid content, and the error is reported as a warning.
//!
//! Every such change raises the revision by one, is written to the `resource.yaml` file if one was named
//! (`device.yaml` is never written), and is returned as a [`Rewrite`]; the caller makes the plan again for
//! [`ResourceKeeper::devices`] and switches to it. A heartbeat's time alone is recorded without a new revision.
//!
//! Time comes from a [`Clock`], so a test moves it by hand.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::boxed::Box;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::string::{String, ToString};
use std::vec::Vec;

use crate::clock::{seconds, Clock};
use crate::device_map::{DeviceMapInput, Signed};
use crate::error::SplitError;
use crate::heal::{Cause, HealSettings, Report, Rewrite};
use crate::rational::Rational;
use crate::resource::Resource;
use crate::sha256::sha256_hex;

/// Where the text of `device.yaml` is read from at every poll.
pub type DeviceMapSource = Box<dyn FnMut() -> Result<String, SplitError>>;

/// A [`DeviceMapSource`] that reads a file.
pub fn file_source(path: impl AsRef<Path>) -> DeviceMapSource {
    let path = path.as_ref().to_path_buf();
    Box::new(move || std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e)))
}

/// What a heartbeat can carry besides the fact that the device is there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Heartbeat {
    pub pos: Option<[Signed; 3]>,
    pub zone: Option<String>,
    /// What the device is, as `device.yaml` would say it. A device the map does not list joins with it
    /// (REQ-HEAL-9); without it, it is only counted ([`ResourceKeeper::strangers`]). A listed device's is not
    /// looked at: the user's file says what that device is.
    pub declares: Option<Declaration>,
}

/// A device's own declaration, with the networks it is on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declaration {
    device: crate::device_map::DeviceDecl,
    networks: Vec<String>,
}

impl Declaration {
    /// From the settings of a device as one item of `device.yaml`'s `devices` has them, without its `id`:
    /// `{class: cpu, memory_bytes: 1000000}`. `E_BAD_INPUT` for what `device.yaml` would not take.
    pub fn new(id: &str, settings: &str, networks: Vec<String>) -> Result<Declaration, SplitError> {
        let inside = settings.trim().strip_prefix('{').and_then(|s| s.strip_suffix('}')).ok_or_else(|| SplitError::bad_input("declares", "the settings of a device are expected: {class: …}"))?;
        let quoted = id.replace('\\', "\\\\").replace('"', "\\\"");
        let map = crate::device_map::DeviceMap::parse(&std::format!("devices:\n  - {{id: \"{quoted}\", {inside}}}\n"))?;
        let device = map.devices.into_iter().next().ok_or_else(|| SplitError::bad_input("declares", "one device is expected"))?;
        Ok(Declaration { device, networks })
    }

    /// `map` with this device. `E_BAD_INPUT` for a network that is not in it.
    pub fn onto(&self, map: &crate::device_map::DeviceMap) -> Result<crate::device_map::DeviceMap, SplitError> {
        if let Some(n) = self.networks.iter().find(|n| !map.networks.iter().any(|x| &x.id == *n)) {
            return Err(SplitError::bad_input("networks", std::format!("there is no network {n:?}")));
        }
        Ok(with_joined(map, std::slice::from_ref(self)))
    }
}

/// The current resource of a running system. See the module's description.
pub struct ResourceKeeper<C: Clock> {
    clock: C,
    settings: HealSettings,
    devices: DeviceMapInput,
    resource: Resource,
    source: Option<DeviceMapSource>,
    out: Option<PathBuf>,
    /// When `device.yaml` is read next.
    next_poll_ns: u64,
    /// When `device.yaml` was last read.
    last_read_ns: Option<u64>,
    /// The hash of the last text read that was not a valid device map (reported once).
    last_bad: Option<String>,
    /// When each device was last heard (at the start: when the keeper was made).
    heard_ns: BTreeMap<String, u64>,
    /// Messages in a row that did not arrive, per network.
    missed: BTreeMap<String, u64>,
    /// Messages in a row that arrived, per network.
    arrived: BTreeMap<String, u64>,
    rewrites: Vec<Rewrite>,
    reports: Vec<Report>,
    bad_device_maps: u64,
    strangers: BTreeMap<String, u64>,
    /// Devices that joined by their own declaration, and that `device.yaml` does not list.
    joined: Vec<Declaration>,
}

/// `map` with the devices of `joined` that it does not list. A network that is not in the map (any more) is left out.
fn with_joined(map: &crate::device_map::DeviceMap, joined: &[Declaration]) -> crate::device_map::DeviceMap {
    let mut map = map.clone();
    for j in joined {
        if map.devices.iter().any(|d| d.id == j.device.id) {
            continue;
        }
        for net in map.networks.iter_mut().filter(|n| j.networks.contains(&n.id)) {
            net.devices.push(j.device.id.clone());
        }
        map.devices.push(j.device.clone());
    }
    map
}

/// So many arrivals in a row put a network's observed strength back to the declared one.
const RESTORE_AFTER: u64 = 100;

fn distance_m(a: &[Signed; 3], b: &[Signed; 3]) -> f64 {
    let d: f64 = (0..3).map(|i| (a[i].to_f64() - b[i].to_f64()).powi(2)).sum();
    d.sqrt()
}

impl<C: Clock> ResourceKeeper<C> {
    /// Starts from the device map a plan was made for: the resource has revision 1 and every device counts as
    /// heard now.
    pub fn new(devices: DeviceMapInput, settings: HealSettings, clock: C) -> Result<ResourceKeeper<C>, SplitError> {
        let resource = devices.resource()?;
        let now = clock.now_ns();
        let heard_ns = resource.devices.iter().map(|d| (d.id.clone(), now)).collect();
        let next_poll_ns = now + settings.poll_interval_ns;
        let devices = DeviceMapInput { observed: None, ..devices };
        Ok(ResourceKeeper { clock, settings, devices, resource, source: None, out: None, next_poll_ns, last_read_ns: None, last_bad: None, heard_ns, missed: BTreeMap::new(), arrived: BTreeMap::new(), rewrites: Vec::new(), reports: Vec::new(), bad_device_maps: 0, strangers: BTreeMap::new(), joined: Vec::new() })
    }

    /// Reads `device.yaml` from `source` once per polling interval.
    pub fn poll_from(mut self, source: DeviceMapSource) -> Self {
        self.source = Some(source);
        self
    }

    /// Writes `resource.yaml` to `path` now and after every change.
    pub fn write_to(mut self, path: impl AsRef<Path>) -> Result<Self, SplitError> {
        self.out = Some(path.as_ref().to_path_buf());
        self.write()?;
        Ok(self)
    }

    /// Like [`ResourceKeeper::poll_from`], on a keeper that is in use.
    pub fn set_source(&mut self, source: DeviceMapSource) {
        self.source = Some(source);
    }

    /// Like [`ResourceKeeper::write_to`], on a keeper that is in use.
    pub fn set_output(&mut self, path: impl AsRef<Path>) -> Result<(), SplitError> {
        self.out = Some(path.as_ref().to_path_buf());
        self.write()
    }

    /// The resource as observed now.
    pub fn resource(&self) -> &Resource {
        &self.resource
    }

    /// The device map to split for now: the last valid `device.yaml` with the observed state.
    pub fn devices(&self) -> DeviceMapInput {
        self.devices.with_observed(self.resource.clone())
    }

    /// The devices that joined by their own word and that `device.yaml` does not list, in the order they came.
    pub fn joined(&self) -> Vec<String> {
        self.joined.iter().map(|j| j.device.id.clone()).collect()
    }

    /// [`Self::devices`] without the devices `ids`.
    pub fn devices_without(&self, ids: &[String]) -> Result<DeviceMapInput, SplitError> {
        let mut input = self.devices.clone();
        input.map.devices.retain(|d| !ids.contains(&d.id));
        input.map.networks.iter_mut().for_each(|n| n.devices.retain(|d| !ids.contains(d)));
        let mut resource = self.resource.clone();
        resource.refresh(&input.map)?;
        Ok(input.with_observed(resource))
    }

    /// Every change so far, oldest first.
    pub fn rewrites(&self) -> &[Rewrite] {
        &self.rewrites
    }

    /// What was reported without stopping (a `device.yaml` that could not be read), oldest first.
    pub fn reports(&self) -> &[Report] {
        &self.reports
    }

    /// How many readings of `device.yaml` were not a valid device map.
    pub fn bad_device_maps(&self) -> u64 {
        self.bad_device_maps
    }

    pub fn settings(&self) -> &HealSettings {
        &self.settings
    }

    pub fn clock(&self) -> &C {
        &self.clock
    }

    fn write(&self) -> Result<(), SplitError> {
        match &self.out {
            Some(path) => crate::error::write_file_atomic(path, self.resource.to_yaml().as_bytes()),
            None => Ok(()),
        }
    }

    fn changed(&mut self, cause: Cause) -> Result<Rewrite, SplitError> {
        let r = Rewrite { revision: self.resource.revision, at_ns: self.clock.now_ns(), cause };
        self.write()?;
        self.rewrites.push(r.clone());
        Ok(r)
    }

    /// A heartbeat of `device` arrived now. Returns the changes it caused: the device is alive again, or it
    /// moved.
    ///
    /// A heartbeat of a device the device map does not list is how a new device is noticed before the next poll:
    /// `device.yaml` is read at once, and if it now lists the device, the device enters
    /// ([`Cause::DeviceJoined`]). If it does not, the heartbeat is counted ([`ResourceKeeper::strangers`]) and
    /// nothing changes: what a device is and which networks it is on is the user's declaration.
    pub fn heartbeat(&mut self, device: &str, beat: &Heartbeat) -> Result<Vec<Rewrite>, SplitError> {
        let now = self.clock.now_ns();
        let mut joined = None;
        if !self.resource.devices.iter().any(|d| d.id == device) {
            joined = self.read(Cause::DeviceJoined(device.to_string()))?;
            if let (Some(declares), false) = (&beat.declares, self.resource.devices.iter().any(|d| d.id == device)) {
                joined = self.join(device, declares)?;
            }
            if !self.resource.devices.iter().any(|d| d.id == device) {
                *self.strangers.entry(device.to_string()).or_insert(0) += 1;
                return Ok(joined.into_iter().collect());
            }
        }
        self.resource.heartbeat(device, seconds(now))?;
        self.heard_ns.insert(device.to_string(), now);
        let mut out: Vec<Rewrite> = joined.into_iter().collect();
        if self.resource.set_alive(device, true)? {
            out.push(self.changed(Cause::DeviceReturned(device.to_string()))?);
        }
        if beat.pos.is_some() || beat.zone.is_some() {
            let d = self.resource.devices.iter().find(|d| d.id == device).expect("checked above");
            let known_pos = d.observed.pos.clone().or_else(|| d.pos.clone());
            let known_zone = d.observed.zone.clone().or_else(|| d.zone.clone());
            let zone = beat.zone.clone().or_else(|| d.observed.zone.clone());
            let pos = beat.pos.clone().or_else(|| d.observed.pos.clone());
            let other_zone = matches!((&beat.zone, &known_zone), (Some(z), Some(k)) if z != k);
            let far = matches!((&beat.pos, &known_pos), (Some(p), Some(k)) if distance_m(p, k) >= self.settings.move_threshold_m);
            if other_zone || far {
                if self.resource.set_observed_position(device, pos, zone)? {
                    out.push(self.changed(Cause::DeviceMoved(device.to_string()))?);
                }
            } else {
                // nothing to compare with: the first observation is kept, like a heartbeat's time, without a
                // new revision
                let d = self.resource.devices.iter_mut().find(|d| d.id == device).expect("checked above");
                if known_pos.is_none() && beat.pos.is_some() {
                    d.observed.pos = beat.pos.clone();
                }
                if known_zone.is_none() && beat.zone.is_some() {
                    d.observed.zone = beat.zone.clone();
                }
            }
        }
        Ok(out)
    }

    /// A message on `network` arrived (`true`) or did not (`false`). Every ten misses in a row (the settings'
    /// limit) halve the network's observed strength, from the observed strength if there is one, else from the
    /// declared one, and not below 0.05. A hundred arrivals in a row put the strength back to the declared value.
    pub fn delivery(&mut self, network: &str, arrived: bool) -> Result<Option<Rewrite>, SplitError> {
        let Some(net) = self.resource.networks.iter().find(|x| x.id == network) else {
            return Err(SplitError::bad_input("network", std::format!("`{network}` is not a network of the resource")));
        };
        let (declared, observed) = (net.strength, net.observed_strength);
        if arrived {
            self.missed.remove(network);
            let n = self.arrived.entry(network.to_string()).or_insert(0);
            *n += 1;
            if *n >= RESTORE_AFTER && observed.is_some_and(|o| o != declared) {
                self.arrived.remove(network);
                return self.observe_strength(network, declared);
            }
            return Ok(None);
        }
        self.arrived.remove(network);
        let n = self.missed.entry(network.to_string()).or_insert(0);
        *n += 1;
        if *n < self.settings.undelivered_limit.max(1) {
            return Ok(None);
        }
        self.missed.remove(network);
        let half = Rational::new(1, 2).expect("not zero");
        let floor = Rational::new(1, 20).expect("not zero");
        let current = observed.unwrap_or(declared);
        let lower = current.checked_mul(half).unwrap_or(floor).max(floor.min(current));
        self.observe_strength(network, lower)
    }

    /// Whether the next deliveries can change something: messages were missed, or a network is not as strong as it was declared.
    pub(crate) fn counts_deliveries(&self) -> bool {
        !self.missed.is_empty() || self.resource.networks.iter().any(|n| n.observed_strength.is_some_and(|o| o != n.strength))
    }

    /// The strength of `network` was observed (0 to 1).
    pub fn observe_strength(&mut self, network: &str, strength: Rational) -> Result<Option<Rewrite>, SplitError> {
        if self.resource.set_observed_strength(network, strength)? {
            return Ok(Some(self.changed(Cause::StrengthChanged(network.to_string()))?));
        }
        Ok(None)
    }

    /// Looks at the time: devices that were silent for longer than the timeout are recorded as not alive, and
    /// `device.yaml` is read if a polling interval has passed. Returns the changes, in that order.
    pub fn tick(&mut self) -> Result<Vec<Rewrite>, SplitError> {
        let now = self.clock.now_ns();
        let timeout = self.settings.heartbeat_timeout();
        let mut out = Vec::new();
        let silent: Vec<String> = self
            .resource
            .devices
            .iter()
            .filter(|d| d.observed.alive && now.saturating_sub(self.heard_ns.get(&d.id).copied().unwrap_or(0)) > timeout)
            .map(|d| d.id.clone())
            .collect();
        for id in silent {
            if self.resource.set_alive(&id, false)? {
                out.push(self.changed(Cause::DeviceLost(id))?);
            }
        }
        if self.source.is_some() && now >= self.next_poll_ns {
            // the next reading is one interval after this one was due, or after now if readings were missed
            let interval = self.settings.poll_interval_ns.max(1);
            self.next_poll_ns += interval * ((now - self.next_poll_ns) / interval + 1);
            if let Some(r) = self.poll()? {
                out.push(r);
            }
        }
        Ok(out)
    }

    /// Reads `device.yaml` now, whatever the time.
    pub fn poll(&mut self) -> Result<Option<Rewrite>, SplitError> {
        self.read(Cause::DeviceMapChanged)
    }

    /// When `device.yaml` was last read again, on the keeper's clock.
    pub fn last_read_ns(&self) -> Option<u64> {
        self.last_read_ns
    }

    /// Heartbeats that came from devices the device map does not list, per sender.
    pub fn strangers(&self) -> &BTreeMap<String, u64> {
        &self.strangers
    }

    /// A device that is not listed joins with what it says of itself. A declaration that does not fit the map (a
    /// network that does not exist) is reported and changes nothing.
    fn join(&mut self, device: &str, declares: &Declaration) -> Result<Option<Rewrite>, SplitError> {
        let now = self.clock.now_ns();
        let mut resource = self.resource.clone();
        let map = match declares.onto(&self.devices.map).and_then(|map| resource.refresh(&map).map(|_| map)) {
            Ok(map) if declares.device.id == device => map,
            Ok(_) => return Err(SplitError::bad_input("heartbeat", std::format!("the declaration is of {:?}, the heartbeat of {device:?}", declares.device.id))),
            Err(e) => {
                self.reports.push(Report { step: 0, at_ns: now, code: "E_BAD_INPUT".to_string(), message: std::format!("{device} cannot join: {}", e.message) });
                return Ok(None);
            }
        };
        self.joined.retain(|j| j.device.id != device);
        self.joined.push(declares.clone());
        self.resource = resource;
        // (the user's file, its text and its hash stay what they are)
        self.devices.map = map;
        self.heard_ns.insert(device.to_string(), now);
        Ok(Some(self.changed(Cause::DeviceJoined(device.to_string()))?))
    }

    fn read(&mut self, cause: Cause) -> Result<Option<Rewrite>, SplitError> {
        let Some(source) = self.source.as_mut() else { return Ok(None) };
        let now = self.clock.now_ns();
        self.last_read_ns = Some(now);
        let text = source();
        let key = match &text {
            Ok(t) => sha256_hex(t.as_bytes()),
            Err(e) => sha256_hex(e.to_json().as_bytes()),
        };
        if key == self.devices.device_yaml_sha256 {
            self.last_bad = None;
            return Ok(None);
        }
        // the declared part is replaced and what was observed is carried over, with a continued revision
        // (Resource::refresh); a file whose text changed but declares the same changes nothing
        let read = text.and_then(|t| {
            let input = DeviceMapInput::from_yaml(&t)?;
            // a device that joined by its own word stays until the file lists it; from then on the file decides
            let joined: Vec<Declaration> = self.joined.iter().filter(|j| !input.map.devices.iter().any(|d| d.id == j.device.id)).cloned().collect();
            let input = DeviceMapInput { map: with_joined(&input.map, &joined), ..input };
            let mut resource = self.resource.clone();
            let changed = resource.refresh(&input.map)?;
            Ok((input, resource, changed, joined))
        });
        let (input, resource, changed, joined) = match read {
            Ok(x) => x,
            Err(e) => {
                // the run goes on with the last valid content; the same bad content is reported once
                if self.last_bad.as_deref() != Some(key.as_str()) {
                    self.bad_device_maps += 1;
                    self.reports.push(Report { step: 0, at_ns: now, code: "E_BAD_INPUT".to_string(), message: e.message.clone() });
                    self.last_bad = Some(key);
                }
                return Ok(None);
            }
        };
        self.last_bad = None;
        for d in &resource.devices {
            self.heard_ns.entry(d.id.clone()).or_insert(now);
        }
        self.heard_ns.retain(|id, _| resource.devices.iter().any(|d| &d.id == id));
        self.resource = resource;
        self.devices = input;
        self.joined = joined;
        if !changed {
            return Ok(None);
        }
        Ok(Some(self.changed(cause)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{MockClock, NS_PER_MS};
    use std::sync::{Arc, Mutex};
    use std::vec;

    const MAP: &str = "\
networks:
  - {id: radio, kind: wireless, devices: [a, b, c]}
devices:
  - {id: a, class: cpu, pos: [0, 0, 0], zone: hall}
  - {id: b, class: cpu}
  - {id: c, class: cpu}
";

    fn keeper(clock: &MockClock) -> ResourceKeeper<MockClock> {
        ResourceKeeper::new(DeviceMapInput::from_yaml(MAP).unwrap(), HealSettings::default(), clock.clone()).unwrap()
    }

    fn at(x: &str, y: &str) -> Heartbeat {
        Heartbeat { pos: Some([Signed::parse(x).unwrap(), Signed::parse(y).unwrap(), Signed::ZERO]), ..Heartbeat::default() }
    }

    #[test]
    fn silence_longer_than_three_intervals_loses_a_device_and_a_heartbeat_returns_it() {
        let clock = MockClock::new();
        let mut k = keeper(&clock);
        // a and b keep sending every 100 ms; c is silent from the start
        for _ in 0..3 {
            clock.advance_ms(100);
            k.heartbeat("a", &Heartbeat::default()).unwrap();
            k.heartbeat("b", &Heartbeat::default()).unwrap();
            // exactly three intervals of silence is not yet longer than the timeout
            assert!(k.tick().unwrap().is_empty());
        }
        assert_eq!(k.resource().revision, 1);
        clock.advance_ns(1);
        let lost = k.tick().unwrap();
        assert_eq!(lost, vec![Rewrite { revision: 2, at_ns: 300 * NS_PER_MS + 1, cause: Cause::DeviceLost("c".to_string()) }]);
        assert!(!k.resource().devices[2].observed.alive);
        // the split is now made for two devices
        assert_eq!(k.devices().resource().unwrap().devices.iter().filter(|d| d.observed.alive).count(), 2);
        // nothing more happens while it stays silent
        k.heartbeat("a", &Heartbeat::default()).unwrap();
        k.heartbeat("b", &Heartbeat::default()).unwrap();
        assert!(k.tick().unwrap().is_empty());
        // its heartbeat brings it back with a new revision
        let back = k.heartbeat("c", &Heartbeat::default()).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!((back[0].revision, &back[0].cause), (3, &Cause::DeviceReturned("c".to_string())));
        assert!(k.resource().devices[2].observed.alive);
        assert_eq!(k.resource().devices[2].observed.last_heartbeat_s, Some(seconds(300 * NS_PER_MS + 1)));
        assert_eq!(k.rewrites().len(), 2);
    }

    #[test]
    fn a_longer_timeout_keeps_a_slow_device() {
        let clock = MockClock::new();
        let settings = HealSettings { heartbeat_timeout_ns: Some(2_000 * NS_PER_MS), ..HealSettings::default() };
        let mut k = ResourceKeeper::new(DeviceMapInput::from_yaml(MAP).unwrap(), settings, clock.clone()).unwrap();
        clock.advance_ms(1_500);
        assert!(k.tick().unwrap().is_empty());
        clock.advance_ms(501);
        assert_eq!(k.tick().unwrap().len(), 3);
    }

    #[test]
    fn a_move_of_a_metre_or_to_another_zone_is_recorded_and_a_smaller_one_is_not() {
        let clock = MockClock::new();
        let mut k = keeper(&clock);
        assert!(k.heartbeat("a", &at("0.9", "0")).unwrap().is_empty());
        assert_eq!(k.resource().revision, 1);
        let moved = k.heartbeat("a", &at("0.6", "0.8")).unwrap();
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[0].cause, Cause::DeviceMoved("a".to_string()));
        assert_eq!(k.resource().revision, 2);
        // measured from the recorded position from now on
        assert!(k.heartbeat("a", &at("0.6", "0")).unwrap().is_empty());
        let zone = Heartbeat { zone: Some("lab".to_string()), ..Heartbeat::default() };
        assert_eq!(k.heartbeat("a", &zone).unwrap().len(), 1);
        assert_eq!(k.resource().devices[0].observed.zone.as_deref(), Some("lab"));
        assert!(k.heartbeat("a", &zone).unwrap().is_empty());
        // a device without a recorded place: the first observation is kept without a new revision
        assert!(k.heartbeat("b", &at("5", "5")).unwrap().is_empty());
        assert_eq!(k.resource().revision, 3);
        assert_eq!(k.heartbeat("b", &at("5", "6")).unwrap().len(), 1);
    }

    #[test]
    fn ten_misses_in_a_row_lower_a_networks_strength() {
        let clock = MockClock::new();
        let mut k = keeper(&clock);
        for _ in 0..9 {
            assert!(k.delivery("radio", false).unwrap().is_none());
        }
        // one that arrives starts the count again
        k.delivery("radio", true).unwrap();
        for _ in 0..9 {
            assert!(k.delivery("radio", false).unwrap().is_none());
        }
        let r = k.delivery("radio", false).unwrap().unwrap();
        assert_eq!(r.cause, Cause::StrengthChanged("radio".to_string()));
        assert_eq!(k.resource().networks[0].observed_strength, Rational::new(1, 2));
        assert_eq!(k.resource().revision, 2);
        // it does not go below 0.05: 1/2, 1/4, 1/8, 1/16, then 1/20 and no further
        for _ in 0..60 {
            k.delivery("radio", false).unwrap();
        }
        assert_eq!(k.resource().networks[0].observed_strength, Rational::new(1, 20));
        let revision = k.resource().revision;
        assert_eq!(revision, 6);
        // ninety-nine arrivals in a row change nothing; the hundredth puts the declared strength back
        for _ in 0..99 {
            assert!(k.delivery("radio", true).unwrap().is_none());
        }
        let back = k.delivery("radio", true).unwrap().unwrap();
        assert_eq!(back.revision, revision + 1);
        assert_eq!(k.resource().networks[0].observed_strength, Rational::new(1, 1));
    }

    #[test]
    fn device_yaml_is_read_once_per_interval_and_a_change_continues_the_revision() {
        let clock = MockClock::new();
        let text = Arc::new(Mutex::new(MAP.to_string()));
        let reads = Arc::new(Mutex::new(0u32));
        let (t, n) = (text.clone(), reads.clone());
        let dir = std::env::temp_dir().join(std::format!("dyne-keeper-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("resource.yaml");
        let mut k = keeper(&clock)
            .poll_from(Box::new(move || {
                *n.lock().unwrap() += 1;
                Ok(t.lock().unwrap().clone())
            }))
            .write_to(&out)
            .unwrap();
        let first = std::fs::read_to_string(&out).unwrap();
        assert_eq!(first, Resource::from_device_map(&DeviceMapInput::from_yaml(MAP).unwrap().map).unwrap().to_yaml());
        let beat = |k: &mut ResourceKeeper<MockClock>, ids: &[&str]| -> Vec<Rewrite> {
            let mut out = Vec::new();
            for id in ids {
                out.extend(k.heartbeat(id, &Heartbeat::default()).unwrap());
            }
            out
        };
        // the same content: read once per second, nothing happens
        for _ in 0..25 {
            clock.advance_ms(100);
            beat(&mut k, &["a", "b", "c"]);
            assert!(k.tick().unwrap().is_empty());
        }
        assert_eq!(*reads.lock().unwrap(), 2);
        // c stops; later the user takes b out of the file and adds d
        for _ in 0..4 {
            clock.advance_ms(100);
            beat(&mut k, &["a", "b"]);
            k.tick().unwrap();
        }
        assert_eq!(k.resource().revision, 2);
        let changed_at = clock.now_ns();
        *text.lock().unwrap() = MAP.replace("devices: [a, b, c]", "devices: [a, c, d]").replace("  - {id: b, class: cpu}\n", "  - {id: d, class: mcu}\n");
        let mut seen = None;
        while seen.is_none() {
            clock.advance_ms(100);
            beat(&mut k, &["a"]);
            seen = k.tick().unwrap().into_iter().find(|r| r.cause == Cause::DeviceMapChanged);
        }
        let seen = seen.unwrap();
        // the file holds the resource as of the change (later heartbeat times alone do not rewrite it)
        let written = std::fs::read_to_string(&out).unwrap();
        assert_eq!(written, k.resource().to_yaml());
        assert!(written.starts_with("version: 1\nrevision: 3\n"));
        assert!(beat(&mut k, &["a", "d"]).is_empty());
        // noticed within one polling interval of the change (so well within two)
        assert!(seen.at_ns <= changed_at + k.settings().poll_interval_ns);
        assert_eq!(seen.revision, 3);
        let ids: Vec<&str> = k.resource().devices.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids, ["a", "c", "d"]);
        // what was observed of the devices that stay is kept: c is still lost, a's heartbeat time is there
        assert!(!k.resource().devices[1].observed.alive);
        assert!(k.resource().devices[0].observed.last_heartbeat_s.is_some());
        assert!(k.resource().devices[2].observed.alive);
        // a file that is not a device map: the run goes on with the last valid one, reported once
        *text.lock().unwrap() = "devices: [".to_string();
        for _ in 0..25 {
            clock.advance_ms(100);
            beat(&mut k, &["a", "d"]);
            assert!(k.tick().unwrap().is_empty());
        }
        assert_eq!(k.bad_device_maps(), 1);
        assert_eq!(k.reports().len(), 1);
        assert_eq!(k.reports()[0].code, "E_BAD_INPUT");
        assert_eq!(k.resource().revision, 3);
        assert_eq!(k.devices().map.devices.len(), 3);
        // a new device's heartbeat is noticed before the next poll, if the file lists it by then
        *text.lock().unwrap() = MAP.replace("devices: [a, b, c]", "devices: [a, c, d, e]").replace("  - {id: b, class: cpu}\n", "  - {id: d, class: mcu}\n  - {id: e, class: cpu}\n");
        let entered = beat(&mut k, &["e"]);
        assert_eq!(entered.len(), 1);
        assert_eq!((entered[0].revision, &entered[0].cause), (4, &Cause::DeviceJoined("e".to_string())));
        assert_eq!(k.resource().devices.len(), 4);
        // one the file does not list changes nothing
        assert!(beat(&mut k, &["zz", "zz"]).is_empty());
        assert_eq!(k.strangers().get("zz"), Some(&2));
        assert_eq!(k.resource().revision, 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
