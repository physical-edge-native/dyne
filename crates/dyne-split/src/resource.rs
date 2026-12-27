//! `resource.yaml`: the device map with its blanks filled and the facts a split uses derived from it (issue #561;
//! requirement REQ-MAP-8 and section 7.3 of the maintainer's instructions of 2026-12-27).
//!
//! [`Resource::from_device_map`] fills every blank of a [`DeviceMap`] with its default and marks it.
//! [`Resource::to_yaml`] writes the canonical text: fixed key order, networks and devices in increasing order of
//! id, exact numbers. The same `device.yaml` gives the same bytes, and [`Resource::sha256`] of those bytes is the
//! partition plan's `input.devices_sha256`. The text also carries what [`crate::device_graph::DeviceGraph`] derives:
//! each network's effective bandwidth, the pairs that can talk directly, the bridging devices, the hop count and
//! path between any two devices, and each device's path to the cloud.
//!
//! While a system runs, Dyne records what it observes (a device stopped answering, came back, moved; a network's
//! strength changed) in the observed state here, never in `device.yaml`, and raises the revision each time.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::string::String;
use alloc::vec::Vec;

use crate::device_graph::DeviceGraph;
use crate::device_map::{DeviceClass, DeviceMap, Location, MapError, NetworkKind, Numeric, Signed};
use crate::rational::Rational;

/// The values that fill the blanks of a device of one class (section 7.2: "defaults per class").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassDefaults {
    pub flops: Rational,
    pub memory_bytes: u64,
    pub fpu: bool,
    pub numeric: Numeric,
}

/// The defaults of a class. The values and their reasons are in docs/spec-2026-12-27/device-map-mapping.md.
pub fn class_defaults(class: DeviceClass) -> ClassDefaults {
    let _ = class;
    todo!("561")
}

/// The values that fill the blanks of a network of one kind (section 7.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetworkDefaults {
    pub bandwidth_bps: Rational,
    pub strength: Rational,
    pub latency_s: Rational,
    pub energy_j_per_bit: Rational,
}

/// Wired: 100 Mbit/s, 1 ms, 1e-9 J/bit. Wireless: 1 Mbit/s, 5 ms, 5e-8 J/bit. Strength 1 for both.
pub fn network_defaults(kind: NetworkKind) -> NetworkDefaults {
    let _ = kind;
    todo!("561")
}

/// A network with no blanks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceNetwork {
    pub id: String,
    pub kind: NetworkKind,
    pub bandwidth_bps: Rational,
    pub strength: Rational,
    pub latency_s: Rational,
    pub energy_j_per_bit: Rational,
    /// Device ids in increasing order.
    pub devices: Vec<String>,
    /// The names of the items that were blank and hold a default, in the order of the file's keys.
    pub defaulted: Vec<&'static str>,
    /// The strength Dyne observed while running, if it differs from the stated one; it then replaces `strength` in
    /// the effective bandwidth.
    pub observed_strength: Option<Rational>,
}

impl ResourceNetwork {
    /// `bandwidth_bps × strength` (the observed strength if there is one).
    pub fn effective_bps(&self) -> Rational {
        todo!("561")
    }
}

/// What Dyne observed of a device while running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observed {
    /// `false` once the device's heartbeats stopped; such a device is not used until they return.
    pub alive: bool,
    /// When the last heartbeat arrived, in seconds on the clock of the running system; `None` before the first.
    pub last_heartbeat_s: Option<Rational>,
    pub pos: Option<[Signed; 3]>,
    pub zone: Option<String>,
}

/// A device with no blanks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceDevice {
    pub id: String,
    pub class: DeviceClass,
    pub flops: Rational,
    pub memory_bytes: u64,
    pub fpu: bool,
    pub numeric: Numeric,
    pub pos: Option<[Signed; 3]>,
    pub zone: Option<String>,
    /// Sensor kinds in increasing order, without repeats.
    pub sensors: Vec<String>,
    pub location: Location,
    pub defaulted: Vec<&'static str>,
    pub observed: Observed,
}

/// The content of `resource.yaml`. The derived facts are not stored: [`Resource::graph`] computes them and
/// [`Resource::to_yaml`] writes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resource {
    pub version: u32,
    /// 1 when made from a `device.yaml`; one more after every observed change.
    pub revision: u64,
    /// In increasing order of id; a network's position here is its index in the [`DeviceGraph`].
    pub networks: Vec<ResourceNetwork>,
    /// In increasing order of id; a device's position here is its index in the [`DeviceGraph`].
    pub devices: Vec<ResourceDevice>,
}

impl Resource {
    /// Fills the blanks and orders the entries. `E_BAD_INPUT` if a value is out of range (a strength above 1, a
    /// bandwidth of zero).
    pub fn from_device_map(map: &DeviceMap) -> Result<Resource, MapError> {
        let _ = map;
        todo!("561")
    }

    /// The device graph of the current state (devices observed as not alive take no part).
    pub fn graph(&self) -> DeviceGraph {
        todo!("561")
    }

    /// The canonical text of `resource.yaml`.
    pub fn to_yaml(&self) -> String {
        todo!("561")
    }

    /// SHA-256 of [`Resource::to_yaml`], in hexadecimal: the partition plan's `input.devices_sha256`.
    pub fn sha256(&self) -> String {
        todo!("561")
    }

    /// Reads a `resource.yaml` back. `E_BAD_INPUT` if it is not canonical (writing it again must give the same
    /// bytes, derived facts included).
    pub fn parse(text: &str) -> Result<Resource, MapError> {
        let _ = text;
        todo!("561")
    }

    /// Records that a device stopped answering (`false`) or came back (`true`). Raises the revision if this changes
    /// the state. `E_BAD_INPUT` if there is no such device.
    pub fn set_alive(&mut self, device: &str, alive: bool) -> Result<bool, MapError> {
        let _ = (device, alive);
        todo!("561")
    }

    /// Records a heartbeat's arrival time. Does not raise the revision by itself (only a change of `alive` does).
    pub fn heartbeat(&mut self, device: &str, at_s: Rational) -> Result<(), MapError> {
        let _ = (device, at_s);
        todo!("561")
    }

    /// Records an observed strength of a network (0 to 1). Raises the revision if it changes the state.
    pub fn set_observed_strength(&mut self, network: &str, strength: Rational) -> Result<bool, MapError> {
        let _ = (network, strength);
        todo!("561")
    }
}

/// `dyne resource device.yaml -o resource.yaml` as a function: the text of a `device.yaml` in, the canonical text
/// of `resource.yaml` out.
pub fn device_yaml_to_resource_yaml(device_yaml: &str) -> Result<String, MapError> {
    Ok(Resource::from_device_map(&DeviceMap::parse(device_yaml)?)?.to_yaml())
}
