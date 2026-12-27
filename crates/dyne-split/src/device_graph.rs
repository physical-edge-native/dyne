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
//! the networks. A network of effective bandwidth zero carries nothing. The recorded path between two devices on
//! one slow network can therefore lead around it over faster ones; [`DeviceGraph::direct`] still says that the two
//! can talk directly.
//!
//! **Sharing.** By default devices on a wireless network share its bandwidth: everything that crosses it adds up
//! against its effective bandwidth; a wired network gives each pair of devices its bandwidth
//! ([`DeviceGraph::loads`]). [`Sharing`] is the setting that changes this per kind of network
//! ([`DeviceGraph::new_with`], [`Resource::graph_with`]); each network of the graph says how it is used
//! ([`GraphNetwork::shared`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::device_map::{bad_input, decimal, DeviceClass, Location, NetworkKind, Numeric, Signed};
use crate::error::{ErrorCode, Json, SplitError};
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
    /// The runtimes besides Dyne's own as the device map names them; `None`: not named ([`GraphDevice::runs`]
    /// then goes by the class).
    pub runtimes: Option<Vec<String>>,
    pub location: Location,
    /// `false`: observed as not answering. It has no edges and must get no part of the split.
    pub alive: bool,
    /// The networks it is on, in increasing order of index.
    pub networks: Vec<usize>,
}

/// How the devices of a network use its bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Share {
    /// Each pair of devices has the bandwidth to itself.
    PerPair,
    /// Everything that crosses the network adds up against its bandwidth.
    Shared,
}

/// The sharing model: a setting, not part of the device map. The default is the instructions' (REQ-MAP-7): a
/// wired network gives each pair of devices its bandwidth, the devices of a wireless network share it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sharing {
    pub wired: Share,
    pub wireless: Share,
}

impl Default for Sharing {
    fn default() -> Self {
        Sharing { wired: Share::PerPair, wireless: Share::Shared }
    }
}

impl Sharing {
    /// How a network of this kind is used.
    pub fn of(&self, kind: NetworkKind) -> Share {
        match kind {
            NetworkKind::Wired => self.wired,
            NetworkKind::Wireless => self.wireless,
        }
    }

    /// Reads `wired=pair|shared,wireless=pair|shared` (either part may be left out and keeps its default).
    pub fn parse(text: &str) -> Result<Sharing, SplitError> {
        let mut s = Sharing::default();
        for item in text.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            let bad = || bad_input("sharing", None, format!("expected `wired=pair|shared` or `wireless=pair|shared`, not `{item}`"));
            let (kind, share) = item.split_once('=').ok_or_else(bad)?;
            let share = match share.trim() {
                "pair" => Share::PerPair,
                "shared" => Share::Shared,
                _ => return Err(bad()),
            };
            match kind.trim() {
                "wired" => s.wired = share,
                "wireless" => s.wireless = share,
                _ => return Err(bad()),
            }
        }
        Ok(s)
    }

    /// The canonical text, read back by [`Sharing::parse`]: `wired=pair,wireless=shared` for the default.
    pub fn canonical(&self) -> String {
        let name = |s: Share| if s == Share::Shared { "shared" } else { "pair" };
        format!("wired={},wireless={}", name(self.wired), name(self.wireless))
    }
}

/// A network of the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphNetwork {
    pub id: String,
    pub kind: NetworkKind,
    /// Whether everything that crosses the network adds up against its bandwidth ([`Sharing`]); `false`: each pair
    /// of devices has the bandwidth to itself.
    pub shared: bool,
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

/// What one interface of a split sends from one device to another, for [`DeviceGraph::loads`]. An interface
/// that exchanges both ways is two transfers with the same number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    /// The interface's number in the partition plan (named when a network cannot carry it).
    pub interface: u64,
    pub from: usize,
    pub to: usize,
    pub bits_per_s: Rational,
}

/// The load of one network under a set of transfers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkLoad {
    /// Everything that crosses the network, in bits per second (the plan's `networks[].load_bps`).
    pub load_bps: Rational,
    /// The network's effective bandwidth (the plan's `networks[].capacity_bps`).
    pub capacity_bps: Rational,
    /// What is held against the capacity: `load_bps` on a shared network (a wireless one by default); otherwise
    /// the largest load of one pair of devices, both directions together.
    pub binding_bps: Rational,
}

/// See the module's description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceGraph {
    pub devices: Vec<GraphDevice>,
    pub networks: Vec<GraphNetwork>,
    /// `routes[a * n + b]`, `None` if `b` cannot be reached from `a`.
    routes: Vec<Option<Route>>,
    /// Per device, the cloud device it reaches best.
    cloud: Vec<Option<usize>>,
    /// As `routes`, for the paths of least power ([`DeviceGraph::power_route`]).
    power_routes: Vec<Option<Route>>,
}

/// What a path costs, in the order paths are compared.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Cost {
    /// Joules per bit, summed, when paths are compared by power first; zero otherwise.
    energy: Rational,
    /// Seconds per bit: the sum of `1 / effective bandwidth`.
    bit_s: Rational,
    latency_s: Rational,
    hops: usize,
    devices: Vec<usize>,
    networks: Vec<usize>,
}

fn too_large() -> SplitError {
    bad_input("networks", None, "the networks' bandwidths and latencies add up to numbers that do not fit exact 128-bit fractions")
}

impl DeviceGraph {
    /// The graph of a resource's current state. `E_BAD_INPUT` if the sums along a path do not fit exact 128-bit
    /// fractions (a [`Resource`] is checked for this when it is made, so [`Resource::graph`] cannot fail).
    pub fn new(resource: &Resource) -> Result<DeviceGraph, SplitError> {
        DeviceGraph::new_with(resource, &Sharing::default())
    }

    /// [`DeviceGraph::new`] with a sharing model other than the default.
    pub fn new_with(resource: &Resource, sharing: &Sharing) -> Result<DeviceGraph, SplitError> {
        let index = |id: &str| resource.devices.iter().position(|d| d.id == id).expect("a resource's networks name its devices");
        let networks: Vec<GraphNetwork> = resource
            .networks
            .iter()
            .map(|n| {
                let mut devices: Vec<usize> = n.devices.iter().map(|d| index(d)).filter(|&i| resource.devices[i].observed.alive).collect();
                devices.sort_unstable();
                GraphNetwork {
                    id: n.id.clone(),
                    kind: n.kind,
                    shared: sharing.of(n.kind) == Share::Shared,
                    effective_bps: n.effective_bps(),
                    latency_s: n.latency_s,
                    energy_j_per_bit: n.energy_j_per_bit,
                    devices,
                }
            })
            .collect();
        let devices: Vec<GraphDevice> = resource
            .devices
            .iter()
            .map(|d| GraphDevice {
                id: d.id.clone(),
                class: d.class,
                flops: d.flops,
                memory_bytes: d.memory_bytes,
                fpu: d.fpu,
                numeric: d.numeric,
                pos: d.observed.pos.or(d.pos),
                zone: d.observed.zone.clone().or_else(|| d.zone.clone()),
                sensors: d.sensors.clone(),
                runtimes: d.runtimes.clone(),
                location: d.location,
                alive: d.observed.alive,
                networks: (0..resource.networks.len()).filter(|&k| resource.networks[k].devices.contains(&d.id)).collect(),
            })
            .collect();
        let n = devices.len();
        let mut g = DeviceGraph { devices, networks, routes: vec![None; n * n], cloud: vec![None; n], power_routes: vec![None; n * n] };
        // seconds per bit of each network; None: it carries nothing
        let mut per_bit = Vec::with_capacity(g.networks.len());
        for net in &g.networks {
            per_bit.push(if net.effective_bps.is_zero() { None } else { Some(Rational::ONE.checked_div(net.effective_bps).ok_or_else(too_large)?) });
        }
        for a in 0..n {
            for by_power in [false, true] {
                let best = g.shortest(a, &per_bit, by_power)?;
                for (b, cost) in best.into_iter().enumerate().skip(a) {
                    if let Some(c) = cost {
                        let back = Route { devices: c.devices.iter().rev().copied().collect(), networks: c.networks.iter().rev().copied().collect() };
                        let there = Route { devices: c.devices, networks: c.networks };
                        let table = if by_power { &mut g.power_routes } else { &mut g.routes };
                        table[b * n + a] = Some(back);
                        table[a * n + b] = Some(there);
                    }
                }
            }
        }
        for a in 0..n {
            if g.devices[a].location == Location::Cloud || !g.devices[a].alive {
                continue;
            }
            let mut best: Option<((Rational, Rational, usize), usize)> = None;
            for c in (0..n).filter(|&c| g.devices[c].location == Location::Cloud && g.devices[c].alive) {
                if let Some(r) = g.route(a, c) {
                    let key = (g.sum(r, |k| per_bit[k].expect("a network on a path carries data")).ok_or_else(too_large)?,
                        g.sum(r, |k| g.networks[k].latency_s).ok_or_else(too_large)?, r.hops());
                    if best.as_ref().is_none_or(|(b, _)| key < *b) {
                        best = Some((key, c));
                    }
                }
            }
            g.cloud[a] = best.map(|(_, c)| c);
        }
        // the sums the accessors return must fit too
        for r in g.routes.iter().chain(&g.power_routes).flatten() {
            g.sum(r, |k| g.networks[k].energy_j_per_bit).ok_or_else(too_large)?;
            g.sum(r, |k| per_bit[k].expect("a network on a path carries data")).ok_or_else(too_large)?;
            g.sum(r, |k| g.networks[k].latency_s).ok_or_else(too_large)?;
        }
        Ok(g)
    }

    /// The best path from `src` to every device (the order of the module's description): Dijkstra's algorithm
    /// with the whole path in the label, so that ties are settled the same way everywhere. With `by_power` the
    /// summed energy per bit is compared first, and the usual order settles ties.
    fn shortest(&self, src: usize, per_bit: &[Option<Rational>], by_power: bool) -> Result<Vec<Option<Cost>>, SplitError> {
        let n = self.devices.len();
        let mut best: Vec<Option<Cost>> = vec![None; n];
        let mut done = vec![false; n];
        best[src] = Some(Cost { energy: Rational::ZERO, bit_s: Rational::ZERO, latency_s: Rational::ZERO, hops: 0, devices: vec![src], networks: Vec::new() });
        if !self.devices[src].alive {
            return Ok(best);
        }
        loop {
            let mut u = None;
            for v in 0..n {
                if !done[v] && best[v].is_some() && u.is_none_or(|u: usize| best[v] < best[u]) {
                    u = Some(v);
                }
            }
            let Some(u) = u else { break };
            done[u] = true;
            let from = best[u].clone().expect("a chosen device has a label");
            for &k in &self.devices[u].networks {
                let Some(bit) = per_bit[k] else { continue };
                let net = &self.networks[k];
                let bit_s = from.bit_s.checked_add(bit).ok_or_else(too_large)?;
                let latency_s = from.latency_s.checked_add(net.latency_s).ok_or_else(too_large)?;
                let energy = if by_power { from.energy.checked_add(net.energy_j_per_bit).ok_or_else(too_large)? } else { Rational::ZERO };
                for &v in &net.devices {
                    if done[v] {
                        continue;
                    }
                    // compare before building the candidate's lists
                    let head = (&energy, &bit_s, &latency_s, &(from.hops + 1));
                    if let Some(old) = &best[v] {
                        if head > (&old.energy, &old.bit_s, &old.latency_s, &old.hops) {
                            continue;
                        }
                    }
                    let mut cand = Cost { energy, bit_s, latency_s, hops: from.hops + 1, devices: from.devices.clone(), networks: from.networks.clone() };
                    cand.devices.push(v);
                    cand.networks.push(k);
                    if best[v].as_ref().is_none_or(|old| cand < *old) {
                        best[v] = Some(cand);
                    }
                }
            }
        }
        Ok(best)
    }

    /// The sum of a per-network number over the networks of a path.
    fn sum(&self, r: &Route, f: impl Fn(usize) -> Rational) -> Option<Rational> {
        r.networks.iter().try_fold(Rational::ZERO, |s, &k| s.checked_add(f(k)))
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

    /// A device's position in metres as floating-point numbers (the observed position if there is one, else the
    /// stated one), for distances. Not for a decision that must be exact.
    pub fn position(&self, device: usize) -> Option<[f64; 3]> {
        self.devices[device].pos.map(|p| [p[0].to_f64(), p[1].to_f64(), p[2].to_f64()])
    }

    /// The square of the distance in metres between a device and a point, exactly (positions are exact numbers):
    /// `None` if the device has no position or the number does not fit. Squares compare like distances, so the
    /// nearest device needs no square root.
    pub fn distance_squared(&self, device: usize, point: [Signed; 3]) -> Option<Rational> {
        let p = self.devices[device].pos?;
        let mut sum = Rational::ZERO;
        for a in 0..3 {
            // |x - y| for signed exact numbers
            let d = if p[a].negative == point[a].negative {
                if p[a].abs >= point[a].abs { p[a].abs.checked_sub(point[a].abs)? } else { point[a].abs.checked_sub(p[a].abs)? }
            } else {
                p[a].abs.checked_add(point[a].abs)?
            };
            sum = sum.checked_add(d.checked_mul(d)?)?;
        }
        Some(sum)
    }

    /// The devices that can read a sensor of this kind and are alive, in increasing order.
    pub fn with_sensor(&self, kind: &str) -> Vec<usize> {
        (0..self.devices.len()).filter(|&d| self.devices[d].alive && self.devices[d].sensors.iter().any(|s| s == kind)).collect()
    }

    /// The index of the network with this id.
    pub fn network(&self, id: &str) -> Option<usize> {
        self.networks.iter().position(|n| n.id == id)
    }

    /// The network over which `a` and `b` talk directly, if any. If they share several, the one with the largest
    /// effective bandwidth, then the smallest latency, then the smallest index.
    pub fn direct(&self, a: usize, b: usize) -> Option<usize> {
        if a == b {
            return None;
        }
        let mut best: Option<usize> = None;
        for &k in &self.devices[a].networks {
            let net = &self.networks[k];
            if net.effective_bps.is_zero() || !net.devices.contains(&a) || !net.devices.contains(&b) {
                continue;
            }
            let better = best.is_none_or(|o| {
                let old = &self.networks[o];
                net.effective_bps > old.effective_bps || (net.effective_bps == old.effective_bps && net.latency_s < old.latency_s)
            });
            if better {
                best = Some(k);
            }
        }
        best
    }

    /// Every pair `(a, b, network)` with `a < b` that can talk directly, in increasing order.
    pub fn direct_pairs(&self) -> Vec<(usize, usize, usize)> {
        let n = self.devices.len();
        let mut out = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if let Some(k) = self.direct(a, b) {
                    out.push((a, b, k));
                }
            }
        }
        out
    }

    /// The devices that are on two or more networks, in increasing order.
    pub fn bridges(&self) -> Vec<usize> {
        (0..self.devices.len()).filter(|&d| self.devices[d].networks.len() >= 2).collect()
    }

    /// The recorded path from `a` to `b`; `None` if there is none. The path from `b` to `a` is the same one in
    /// reverse.
    pub fn route(&self, a: usize, b: usize) -> Option<&Route> {
        self.routes[a * self.devices.len() + b].as_ref()
    }

    /// The path from `a` to `b` that spends the least energy per bit (the sum of the networks' `energy_j_per_bit`);
    /// among equals, the order of [`DeviceGraph::route`]. `resource.yaml` records these paths when a power budget
    /// or a weight on energy is set, and a split may then choose, interface by interface, which of the two paths
    /// it uses. [`DeviceGraph::route_transfer_s`], [`DeviceGraph::route_latency_s`] and
    /// [`DeviceGraph::route_energy_j_per_bit`] give what either path costs.
    pub fn power_route(&self, a: usize, b: usize) -> Option<&Route> {
        self.power_routes[a * self.devices.len() + b].as_ref()
    }

    /// Seconds to move `bytes` along a path, latency not included.
    pub fn route_transfer_s(&self, r: &Route, bytes: u64) -> Option<Rational> {
        let bits = Rational::new(bytes as u128 * 8, 1)?;
        r.networks.iter().try_fold(Rational::ZERO, |s, &k| s.checked_add(bits.checked_div(self.networks[k].effective_bps)?))
    }

    /// The summed latency of the networks of a path, in seconds.
    pub fn route_latency_s(&self, r: &Route) -> Option<Rational> {
        self.sum(r, |k| self.networks[k].latency_s)
    }

    /// The summed energy per bit of the networks of a path, in joules.
    pub fn route_energy_j_per_bit(&self, r: &Route) -> Option<Rational> {
        self.sum(r, |k| self.networks[k].energy_j_per_bit)
    }

    /// The alive devices that can run a part with the runtime `name` ([`GraphDevice::runs`]), in increasing order.
    pub fn with_runtime(&self, name: &str) -> Vec<usize> {
        (0..self.devices.len()).filter(|&d| self.devices[d].alive && self.devices[d].runs(name)).collect()
    }

    /// The number of networks between `a` and `b`.
    pub fn hops(&self, a: usize, b: usize) -> Option<usize> {
        self.route(a, b).map(Route::hops)
    }

    /// Seconds to move `bytes` from `a` to `b`, latency not included: the sum of `bytes × 8 / effective bandwidth`
    /// over the networks of the path. `None` if there is no path (or the number does not fit 128 bits).
    pub fn transfer_s(&self, a: usize, b: usize, bytes: u64) -> Option<Rational> {
        let bits = Rational::new(bytes as u128 * 8, 1)?;
        let r = self.route(a, b)?;
        r.networks.iter().try_fold(Rational::ZERO, |s, &k| s.checked_add(bits.checked_div(self.networks[k].effective_bps)?))
    }

    /// The summed latency of the networks of the path from `a` to `b`, in seconds.
    pub fn latency_s(&self, a: usize, b: usize) -> Option<Rational> {
        self.sum(self.route(a, b)?, |k| self.networks[k].latency_s)
    }

    /// The summed energy per bit of the networks of the path from `a` to `b`, in joules.
    pub fn energy_j_per_bit(&self, a: usize, b: usize) -> Option<Rational> {
        self.sum(self.route(a, b)?, |k| self.networks[k].energy_j_per_bit)
    }

    /// The cloud device that is best to reach from `a` (smallest transfer time per bit, then latency, then hops,
    /// then index). `None` for a device that is itself in the cloud, when there is no cloud device, or when none can
    /// be reached.
    pub fn cloud_of(&self, a: usize) -> Option<usize> {
        self.cloud[a]
    }

    /// The path from `a` to [`DeviceGraph::cloud_of`]`(a)`.
    pub fn cloud_route(&self, a: usize) -> Option<&Route> {
        self.route(a, self.cloud[a]?)
    }

    /// The groups of alive devices that can reach each other, each in increasing order, ordered by their first
    /// device.
    pub fn components(&self) -> Vec<Vec<usize>> {
        let n = self.devices.len();
        let mut seen = vec![false; n];
        let mut out = Vec::new();
        for a in (0..n).filter(|&a| self.devices[a].alive) {
            if !seen[a] {
                let group: Vec<usize> = (a..n).filter(|&b| self.route(a, b).is_some()).collect();
                for &b in &group {
                    seen[b] = true;
                }
                out.push(group);
            }
        }
        out
    }

    /// `E_TOPOLOGY_DISCONNECTED` with the groups of devices that can reach each other.
    fn disconnected(&self) -> SplitError {
        SplitError::topology_disconnected(self.components().iter().map(|g| g.iter().map(|&d| self.devices[d].id.as_str()).collect::<Vec<_>>()))
    }

    /// `E_TOPOLOGY_DISCONNECTED` unless every device of `used` can reach every other.
    pub fn require_connected(&self, used: &[usize]) -> Result<(), SplitError> {
        for (i, &a) in used.iter().enumerate() {
            for &b in &used[i + 1..] {
                if self.route(a, b).is_none() {
                    return Err(self.disconnected());
                }
            }
        }
        Ok(())
    }

    /// The load of every network (by index) when each flow follows its recorded path. A flow between devices that
    /// cannot reach each other is an error (`E_TOPOLOGY_DISCONNECTED`).
    pub fn loads(&self, flows: &[Transfer]) -> Result<Vec<NetworkLoad>, SplitError> {
        let mut total = vec![Rational::ZERO; self.networks.len()];
        // wired networks: the load of each pair of devices
        let mut pairs: BTreeMap<(usize, usize, usize), Rational> = BTreeMap::new();
        for f in flows {
            let r = self.route(f.from, f.to).ok_or_else(|| self.disconnected())?;
            for (h, &k) in r.networks.iter().enumerate() {
                total[k] = total[k].checked_add(f.bits_per_s).ok_or_else(too_large)?;
                if !self.networks[k].shared {
                    let (u, v) = (r.devices[h], r.devices[h + 1]);
                    let e = pairs.entry((k, u.min(v), u.max(v))).or_insert(Rational::ZERO);
                    *e = e.checked_add(f.bits_per_s).ok_or_else(too_large)?;
                }
            }
        }
        let mut out: Vec<NetworkLoad> = self
            .networks
            .iter()
            .zip(&total)
            .map(|(net, &load_bps)| NetworkLoad {
                load_bps,
                capacity_bps: net.effective_bps,
                binding_bps: if net.shared { load_bps } else { Rational::ZERO },
            })
            .collect();
        for (&(k, _, _), &load) in &pairs {
            if load > out[k].binding_bps {
                out[k].binding_bps = load;
            }
        }
        Ok(out)
    }

    /// [`DeviceGraph::loads`], and `E_INFEASIBLE_BANDWIDTH` for the first network (by index) whose binding load
    /// exceeds its capacity. The details name the network, the needed and the offered bandwidth (a whole number, or
    /// a fraction as text), every interface that crosses the network (`interfaces`) and the first of them
    /// (`interface`).
    pub fn require_bandwidth(&self, flows: &[Transfer]) -> Result<Vec<NetworkLoad>, SplitError> {
        let loads = self.loads(flows)?;
        for (k, l) in loads.iter().enumerate() {
            if l.binding_bps > l.capacity_bps {
                let net = &self.networks[k];
                let mut interfaces: Vec<u64> =
                    flows.iter().filter(|f| self.route(f.from, f.to).is_some_and(|r| r.networks.contains(&k))).map(|f| f.interface).collect();
                interfaces.sort_unstable();
                interfaces.dedup();
                let bps = |r: Rational| match u64::try_from(r.num()) {
                    Ok(n) if r.den() == 1 => Json::UInt(n),
                    _ => Json::Str(r.text()),
                };
                return Err(SplitError::new(
                    ErrorCode::InfeasibleBandwidth,
                    format!(
                        "network {} would carry {} bit/s and offers {} ({})",
                        net.id,
                        decimal(l.binding_bps),
                        decimal(l.capacity_bps),
                        if net.shared { "all its devices share it" } else { "the busiest pair of devices" }
                    ),
                    Json::object([
                        ("interface", interfaces.first().map_or(Json::Null, |&i| Json::UInt(i))),
                        ("interfaces", Json::uints(interfaces)),
                        ("network", Json::Str(net.id.clone())),
                        ("required_bps", bps(l.binding_bps)),
                        ("network_bps", bps(l.capacity_bps)),
                    ]),
                ));
            }
        }
        Ok(loads)
    }

    /// The same devices in the crate's older cost model ([`crate::Devices`], floating point): one
    /// [`crate::Device`] per device (in the same order) and one [`crate::Link`] per pair that can talk directly,
    /// with the network's effective bandwidth, latency and energy. The device map says nothing about a device's
    /// energy per operation, power budget or owner, so those are 0, none and domain 0; `central` is a device in the
    /// cloud. For [`crate::evaluate`] and [`crate::check`]; decisions of the matcher use this graph's exact numbers.
    pub fn to_devices(&self) -> crate::Devices {
        let devices = self
            .devices
            .iter()
            .map(|d| crate::Device {
                ops_per_s: d.flops.to_f64(),
                memory: d.memory_bytes,
                joules_per_op: 0.0,
                power_w: None,
                domain: 0,
                central: d.location == Location::Cloud,
            })
            .collect();
        let links = self
            .direct_pairs()
            .into_iter()
            .map(|(a, b, k)| {
                let net = &self.networks[k];
                crate::Link {
                    a,
                    b,
                    bytes_per_s: net.effective_bps.to_f64() / 8.0,
                    latency_s: net.latency_s.to_f64(),
                    loss: 0.0,
                    joules_per_bit: net.energy_j_per_bit.to_f64(),
                }
            })
            .collect();
        crate::Devices { devices, links }
    }
}

impl GraphDevice {
    /// Whether the device can run a part with the runtime `name` (for example `onnxruntime`): what the device
    /// map's `runtimes` says; where it says nothing, a `cpu` and a `gpu` run `onnxruntime` and nothing else, and
    /// an `mcu` runs none.
    pub fn runs(&self, name: &str) -> bool {
        match &self.runtimes {
            Some(named) => named.iter().any(|r| r == name),
            None => name == "onnxruntime" && matches!(self.class, DeviceClass::Cpu | DeviceClass::Gpu),
        }
    }
}

/// The number format a part is generated for (the plan's `parts[].target.numeric`): the data type of a
/// floating-point model wins over the device's own format; a model without a data type of its own (a physics
/// problem, a coupling graph given directly) takes the device's.
pub fn target_numeric(device: Numeric, model: Option<Numeric>) -> Numeric {
    match model {
        Some(m @ (Numeric::F32 | Numeric::F64)) => m,
        _ => device,
    }
}
