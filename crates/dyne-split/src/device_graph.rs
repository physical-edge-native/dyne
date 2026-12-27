//! The device graph: devices as points, pairs that can talk directly as edges (issue #561; requirements REQ-MAP-7,
//! REQ-MAP-8 and REQ-MATCH-2 of the maintainer's instructions of 2026-12-27).
//!
//! Built from a [`Resource`]. It answers what the matcher asks of the devices' side: which pairs can exchange and
//! over which networks, with what bandwidth, delay and energy; how many networks a message crosses between any two
//! devices and through which devices; how each device reaches the cloud; how fast each device computes, how much
//! memory it has, which sensors it reads and roughly where it is.
//!
//! All numbers are exact ([`Rational`]). Indices are positions in [`Resource::devices`] and
//! [`Resource::networks`], which are in increasing order of id.
//!
//! **Paths.** Two devices on the same network talk directly (one hop). Otherwise the message is relayed by
//! devices that are on two or more networks. Among all paths, the recorded one has the smallest transfer time per
//! bit (the sum of `1 / effective bandwidth` over the networks it crosses); ties go to the smaller summed latency,
//! then the fewer hops, then the sequence of device indices that is smaller in dictionary order, then the same for
//! the networks. A network of effective bandwidth zero carries nothing.
//!
//! **Sharing.** Devices on a wireless network share its bandwidth: everything that crosses it adds up against its
//! effective bandwidth. A wired network gives each pair of devices its bandwidth ([`DeviceGraph::loads`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::string::String;
use alloc::vec::Vec;

use crate::device_map::{DeviceClass, Location, MapError, NetworkKind, Numeric, Signed};
use crate::rational::Rational;
use crate::resource::Resource;

/// A device of the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphDevice {
    pub id: String,
    pub class: DeviceClass,
    /// Floating-point operations per second.
    pub flops: Rational,
    pub memory_bytes: u64,
    pub fpu: bool,
    pub numeric: Numeric,
    /// The observed position if there is one, else the stated one.
    pub pos: Option<[Signed; 3]>,
    pub zone: Option<String>,
    pub sensors: Vec<String>,
    pub location: Location,
    /// `false`: observed as not answering. It has no edges and must get no part of the split.
    pub alive: bool,
    /// The networks it is on, in increasing order of index.
    pub networks: Vec<usize>,
}

/// A network of the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphNetwork {
    pub id: String,
    pub kind: NetworkKind,
    /// `bandwidth × strength`, in bits per second.
    pub effective_bps: Rational,
    pub latency_s: Rational,
    pub energy_j_per_bit: Rational,
    /// The devices on it that are alive, in increasing order of index.
    pub devices: Vec<usize>,
}

/// The way from one device to another: `devices.len() == networks.len() + 1`, and `networks[k]` carries the
/// message from `devices[k]` to `devices[k + 1]`. From a device to itself: one device, no network.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Route {
    pub devices: Vec<usize>,
    pub networks: Vec<usize>,
}

impl Route {
    /// The number of networks crossed.
    pub fn hops(&self) -> usize {
        self.networks.len()
    }
}

/// What is sent from one device to another, for [`DeviceGraph::loads`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flow {
    pub from: usize,
    pub to: usize,
    pub bits_per_s: Rational,
}

/// The load of one network under a set of flows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkLoad {
    /// Everything that crosses the network, in bits per second (the plan's `networks[].load_bps`).
    pub load_bps: Rational,
    /// The network's effective bandwidth (the plan's `networks[].capacity_bps`).
    pub capacity_bps: Rational,
    /// What is held against the capacity: `load_bps` on a wireless network; on a wired one, the largest load of
    /// one pair of devices, both directions together.
    pub binding_bps: Rational,
}

/// See the module's description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceGraph {
    pub devices: Vec<GraphDevice>,
    pub networks: Vec<GraphNetwork>,
    /// `routes[a * n + b]`, `None` if `b` cannot be reached from `a`.
    routes: Vec<Option<Route>>,
}

impl DeviceGraph {
    /// The graph of a resource's current state.
    pub fn new(resource: &Resource) -> DeviceGraph {
        let _ = resource;
        todo!("561")
    }

    pub fn len(&self) -> usize {
        self.devices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.devices.is_empty()
    }

    /// The index of the device with this id.
    pub fn device(&self, id: &str) -> Option<usize> {
        self.devices.iter().position(|d| d.id == id)
    }

    /// The index of the network with this id.
    pub fn network(&self, id: &str) -> Option<usize> {
        self.networks.iter().position(|n| n.id == id)
    }

    /// The network over which `a` and `b` talk directly (the best one if they share several), if any.
    pub fn direct(&self, a: usize, b: usize) -> Option<usize> {
        let _ = (a, b);
        todo!("561")
    }

    /// Every pair `(a, b, network)` with `a < b` that can talk directly, in increasing order.
    pub fn direct_pairs(&self) -> Vec<(usize, usize, usize)> {
        todo!("561")
    }

    /// The devices that are on two or more networks, in increasing order.
    pub fn bridges(&self) -> Vec<usize> {
        todo!("561")
    }

    /// The recorded path from `a` to `b`; `None` if there is none. The path from `b` to `a` is the same one in
    /// reverse.
    pub fn route(&self, a: usize, b: usize) -> Option<&Route> {
        self.routes[a * self.devices.len() + b].as_ref()
    }

    /// The number of networks between `a` and `b`.
    pub fn hops(&self, a: usize, b: usize) -> Option<usize> {
        self.route(a, b).map(Route::hops)
    }

    /// Seconds to move `bytes` from `a` to `b`, latency not included: the sum of `bytes × 8 / effective bandwidth`
    /// over the networks of the path.
    pub fn transfer_s(&self, a: usize, b: usize, bytes: u64) -> Option<Rational> {
        let _ = (a, b, bytes);
        todo!("561")
    }

    /// The summed latency of the networks of the path from `a` to `b`, in seconds.
    pub fn latency_s(&self, a: usize, b: usize) -> Option<Rational> {
        let _ = (a, b);
        todo!("561")
    }

    /// The summed energy per bit of the networks of the path from `a` to `b`, in joules.
    pub fn energy_j_per_bit(&self, a: usize, b: usize) -> Option<Rational> {
        let _ = (a, b);
        todo!("561")
    }

    /// The path from a device to the cloud device that is best to reach from it (the order of the module's
    /// description; ties go to the smaller index). `None` for a device that is itself in the cloud, when there
    /// is no cloud device, or when none can be reached.
    pub fn cloud_route(&self, a: usize) -> Option<&Route> {
        let _ = a;
        todo!("561")
    }

    /// The groups of alive devices that can reach each other, each in increasing order, ordered by their first
    /// device.
    pub fn components(&self) -> Vec<Vec<usize>> {
        todo!("561")
    }

    /// `E_TOPOLOGY_DISCONNECTED` unless every device of `used` can reach every other.
    pub fn require_connected(&self, used: &[usize]) -> Result<(), MapError> {
        let _ = used;
        todo!("561")
    }

    /// The load of every network (by index) when each flow follows its recorded path. A flow between devices that
    /// cannot reach each other is an error (`E_TOPOLOGY_DISCONNECTED`).
    pub fn loads(&self, flows: &[Flow]) -> Result<Vec<NetworkLoad>, MapError> {
        let _ = flows;
        todo!("561")
    }

    /// `E_INFEASIBLE_BANDWIDTH` for the first network (by index) whose binding load exceeds its capacity.
    pub fn require_bandwidth(&self, flows: &[Flow]) -> Result<Vec<NetworkLoad>, MapError> {
        let _ = flows;
        todo!("561")
    }

    /// The same devices in the crate's older cost model ([`crate::Devices`], floating point): one
    /// [`crate::Device`] per device and one [`crate::Link`] per pair that can talk directly, with the network's
    /// effective bandwidth, latency and energy. For [`crate::evaluate`] and [`crate::check`]; decisions of the
    /// new matcher use the exact numbers of this graph.
    pub fn to_devices(&self) -> crate::Devices {
        todo!("561")
    }
}
