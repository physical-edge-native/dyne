//! `resource.yaml`: the device map with its blanks filled and the facts a split uses derived from it (issue #561;
//! requirement REQ-MAP-8 and section 7.3 of the maintainer's instructions of 2026-12-27).
//!
//! [`Resource::from_device_map`] fills every blank of a [`DeviceMap`] with its default and marks it.
//! [`Resource::to_yaml`] writes the canonical text: fixed key order, networks and devices in increasing order of
//! id ([`crate::device_map::id_order`]: digits compare as numbers), exact numbers. The same `device.yaml` gives the same bytes, and [`Resource::sha256`] of those bytes is the
//! partition plan's `input.devices_sha256`. The text also carries what [`crate::device_graph::DeviceGraph`] derives:
//! each network's effective bandwidth, the pairs that can talk directly, the bridging devices, the hop count and
//! path between any two devices, and each device's path to the cloud.
//!
//! While a system runs, Dyne records what it observes (a device stopped answering, came back, moved; a network's
//! strength changed) in the observed state here, never in `device.yaml`, and raises the revision each time.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::device_graph::{DeviceGraph, Route};
use crate::device_map::{
    bad_input, decimal, id_order, yaml_error, yaml_list, yaml_str, DeviceClass, DeviceMap, Fields, Location, NetworkKind, Numeric, Signed,
    FORMAT_VERSION,
};
use crate::error::SplitError;
use crate::rational::Rational;
use crate::sha256::sha256_hex;
use crate::yaml;

/// The values that fill the blanks of a device of one class (section 7.2: "defaults per class").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassDefaults {
    pub flops: Rational,
    pub memory_bytes: u64,
    pub fpu: bool,
    pub numeric: Numeric,
}

/// The defaults of a class. The values are defaults chosen for this crate; they are marked `defaulted` in the canonical file.
///
/// | class | flops | memory | fpu | numeric |
/// |---|---|---|---|---|
/// | `gpu` | 1e12 | 8 GiB | true | `f32` |
/// | `cpu` | 1e10 | 4 GiB | true | `f64` |
/// | `mcu` | 2e7 | 256 KiB | false | `f64` |
pub fn class_defaults(class: DeviceClass) -> ClassDefaults {
    match class {
        DeviceClass::Gpu => ClassDefaults {
            flops: Rational::from_int(1_000_000_000_000),
            memory_bytes: 8 << 30,
            fpu: true,
            numeric: Numeric::F32,
        },
        DeviceClass::Cpu => ClassDefaults { flops: Rational::from_int(10_000_000_000), memory_bytes: 4 << 30, fpu: true, numeric: Numeric::F64 },
        DeviceClass::Mcu => ClassDefaults {
            flops: Rational::from_int(20_000_000),
            memory_bytes: 256 << 10,
            fpu: false,
            numeric: Numeric::F64,
        },
    }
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
    let frac = |n, d| Rational::new(n, d).expect("a non-zero denominator");
    match kind {
        NetworkKind::Wired => NetworkDefaults {
            bandwidth_bps: Rational::from_int(100_000_000),
            strength: Rational::ONE,
            latency_s: frac(1, 1000),
            energy_j_per_bit: frac(1, 1_000_000_000),
        },
        NetworkKind::Wireless => NetworkDefaults {
            bandwidth_bps: Rational::from_int(1_000_000),
            strength: Rational::ONE,
            latency_s: frac(5, 1000),
            energy_j_per_bit: frac(5, 100_000_000),
        },
    }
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
    /// The strength Dyne observed while running; it then replaces `strength` in the effective bandwidth.
    pub observed_strength: Option<Rational>,
}

impl ResourceNetwork {
    /// `bandwidth_bps × strength` (the observed strength if there is one).
    pub fn effective_bps(&self) -> Rational {
        self.bandwidth_bps.checked_mul(self.observed_strength.unwrap_or(self.strength)).expect("checked when the resource was made")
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
    /// The runtimes besides Dyne's own, in increasing order without repeats, if the `device.yaml` named them.
    /// `None` (nothing in the file): by the device's class. The item is written to `resource.yaml` only when it
    /// was given, so a device map without it gives the same file as before the item existed.
    pub runtimes: Option<Vec<String>>,
    /// Bytes per second from the device's storage, if the `device.yaml` stated it; written only then.
    pub storage_bytes_per_s: Option<Rational>,
    /// `false`: it gets no part ([`crate::device_map::DeviceDecl::parts`]). Written only when the `device.yaml` says it.
    pub parts: Option<bool>,
    pub location: Location,
    /// The names of the items that were blank and hold a default, in the order of the file's keys. `pos` and `zone`
    /// have no default: a blank one stays `null`.
    pub defaulted: Vec<&'static str>,
    pub observed: Observed,
}

/// The runtime a device of the classes `cpu` and `gpu` has when its device map names none.
pub const DEFAULT_RUNTIME: &str = "onnxruntime";

impl ResourceDevice {
    /// The runtimes besides Dyne's own that the device has: the list the device map gave, and where it gave none,
    /// the default of the class: a `cpu` and a `gpu` have [`DEFAULT_RUNTIME`], a microcontroller has none. The
    /// default is filled in here, where the device map is read, and is not written to `resource.yaml`.
    pub fn runtimes_in_force(&self) -> Vec<String> {
        match &self.runtimes {
            Some(named) => named.clone(),
            None if matches!(self.class, DeviceClass::Cpu | DeviceClass::Gpu) => alloc::vec![DEFAULT_RUNTIME.into()],
            None => Vec::new(),
        }
    }
}

/// The content of `resource.yaml`. The derived facts are not stored: [`Resource::graph`] computes them and
/// [`Resource::to_yaml`] writes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resource {
    pub version: u32,
    /// 1 when made from a `device.yaml`; one more after every observed change.
    pub revision: u64,
    /// The devices that may have the global model, in order of preference ([`DeviceMap::global_model`]); empty and not
    /// written when the `device.yaml` names none. One that is not in `devices` counts as lost.
    pub global_model: Vec<String>,
    /// In increasing order of id ([`crate::device_map::id_order`]); a network's position here is its index in the [`DeviceGraph`].
    pub networks: Vec<ResourceNetwork>,
    /// In increasing order of id ([`crate::device_map::id_order`]); a device's position here is its index in the [`DeviceGraph`].
    pub devices: Vec<ResourceDevice>,
    /// Whether the file also records, per pair of devices, the path of least power (`power_paths`); set when a
    /// power budget or a weight on energy is in force ([`Resource::with_power_paths`]). Not a fact about the
    /// devices: it is left out when two resources are compared for a change ([`Resource::refresh`]).
    pub power_paths: bool,
}

const NETWORK_ITEMS: [&str; 4] = ["bandwidth_bps", "strength", "latency_s", "energy_j_per_bit"];
const DEVICE_ITEMS: [&str; 6] = ["flops", "memory_bytes", "fpu", "numeric", "sensors", "location"];

fn pos_text(p: &Option<[Signed; 3]>) -> String {
    match p {
        Some(p) => yaml_list(p.iter().map(Signed::text)),
        None => "null".to_string(),
    }
}

fn opt_str(s: &Option<String>) -> String {
    s.as_deref().map(yaml_str).unwrap_or_else(|| "null".to_string())
}

impl Resource {
    /// Fills the blanks and orders the entries. `E_BAD_INPUT` if the numbers do not fit exact 128-bit fractions.
    pub fn from_device_map(map: &DeviceMap) -> Result<Resource, SplitError> {
        let mut networks: Vec<ResourceNetwork> = map
            .networks
            .iter()
            .map(|n| {
                let d = network_defaults(n.kind);
                let blanks = [n.bandwidth_bps.is_none(), n.strength.is_none(), n.latency_s.is_none(), n.energy_j_per_bit.is_none()];
                let mut devices = n.devices.clone();
                devices.sort_by(|a, b| id_order(a, b));
                devices.dedup();
                ResourceNetwork {
                    id: n.id.clone(),
                    kind: n.kind,
                    bandwidth_bps: n.bandwidth_bps.unwrap_or(d.bandwidth_bps),
                    strength: n.strength.unwrap_or(d.strength),
                    latency_s: n.latency_s.unwrap_or(d.latency_s),
                    energy_j_per_bit: n.energy_j_per_bit.unwrap_or(d.energy_j_per_bit),
                    devices,
                    defaulted: NETWORK_ITEMS.into_iter().zip(blanks).filter(|(_, b)| *b).map(|(k, _)| k).collect(),
                    observed_strength: None,
                }
            })
            .collect();
        networks.sort_by(|a, b| id_order(&a.id, &b.id));
        let mut devices: Vec<ResourceDevice> = map
            .devices
            .iter()
            .map(|x| {
                let d = class_defaults(x.class);
                let blanks =
                    [x.flops.is_none(), x.memory_bytes.is_none(), x.fpu.is_none(), x.numeric.is_none(), x.sensors.is_none(), x.location.is_none()];
                let mut sensors = x.sensors.clone().unwrap_or_default();
                sensors.sort();
                sensors.dedup();
                ResourceDevice {
                    id: x.id.clone(),
                    class: x.class,
                    flops: x.flops.unwrap_or(d.flops),
                    memory_bytes: x.memory_bytes.unwrap_or(d.memory_bytes),
                    fpu: x.fpu.unwrap_or(d.fpu),
                    numeric: x.numeric.unwrap_or(d.numeric),
                    pos: x.pos,
                    zone: x.zone.clone(),
                    sensors,
                    runtimes: x.runtimes.clone().map(|mut r| {
                        r.sort();
                        r.dedup();
                        r
                    }),
                    storage_bytes_per_s: x.storage_bytes_per_s,
                    parts: x.parts,
                    location: x.location.unwrap_or(Location::Site),
                    defaulted: DEVICE_ITEMS.into_iter().zip(blanks).filter(|(_, b)| *b).map(|(k, _)| k).collect(),
                    observed: Observed { alive: true, last_heartbeat_s: None, pos: None, zone: None },
                }
            })
            .collect();
        devices.sort_by(|a, b| id_order(&a.id, &b.id));
        let r = Resource { version: FORMAT_VERSION, revision: 1, global_model: map.global_model.clone(), networks, devices, power_paths: false };
        r.validate()?;
        Ok(r)
    }

    /// Everything [`Resource::graph`] and [`Resource::to_yaml`] rely on.
    fn validate(&self) -> Result<(), SplitError> {
        let sorted = |ids: Vec<&String>| ids.windows(2).all(|w| w[0] < w[1]);
        let in_id_order = |ids: Vec<&String>| ids.windows(2).all(|w| id_order(w[0], w[1]) == core::cmp::Ordering::Less);
        if !in_id_order(self.networks.iter().map(|n| &n.id).collect()) || !in_id_order(self.devices.iter().map(|d| &d.id).collect()) {
            return Err(bad_input("", None, "networks and devices must be in increasing order of id, without repeats"));
        }
        if self.devices.is_empty() {
            return Err(bad_input("devices", None, "a device map needs at least one device"));
        }
        if self.devices.iter().all(|d| d.parts == Some(false)) {
            return Err(bad_input("devices", None, crate::device_map::NO_DEVICE_FOR_PARTS));
        }
        for d in &self.devices {
            let place = format!("devices[{}]", d.id);
            if d.flops.is_zero() || d.memory_bytes == 0 {
                return Err(bad_input(&place, None, "flops and memory_bytes must be positive"));
            }
            if !sorted(d.sensors.iter().collect()) {
                return Err(bad_input(&format!("{place}.sensors"), None, "must be in increasing order, without repeats"));
            }
            if d.runtimes.as_ref().is_some_and(|r| !sorted(r.iter().collect())) {
                return Err(bad_input(&format!("{place}.runtimes"), None, "must be in increasing order, without repeats"));
            }
        }
        for n in &self.networks {
            let place = format!("networks[{}]", n.id);
            if !in_id_order(n.devices.iter().collect()) {
                return Err(bad_input(&format!("{place}.devices"), None, "must be in increasing order, without repeats"));
            }
            if let Some(d) = n.devices.iter().find(|d| !self.devices.iter().any(|x| x.id == **d)) {
                return Err(bad_input(&format!("{place}.devices"), None, format!("`{d}` is not a declared device")));
            }
            if n.bandwidth_bps.is_zero() {
                return Err(bad_input(&format!("{place}.bandwidth_bps"), None, "must be positive"));
            }
            if n.strength > Rational::ONE || n.observed_strength.is_some_and(|s| s > Rational::ONE) {
                return Err(bad_input(&format!("{place}.strength"), None, "must be between 0 and 1"));
            }
            if n.bandwidth_bps.checked_mul(n.observed_strength.unwrap_or(n.strength)).is_none() {
                return Err(bad_input(&place, None, "bandwidth_bps × strength does not fit an exact 128-bit fraction"));
            }
        }
        DeviceGraph::check(self)
    }

    /// The device graph of the current state (devices observed as not alive take no part).
    pub fn graph(&self) -> DeviceGraph {
        DeviceGraph::new(self).expect("checked when the resource was made or changed")
    }

    /// [`Resource::graph`] with a sharing model other than the default (REQ-MAP-7's setting).
    pub fn graph_with(&self, sharing: &crate::device_graph::Sharing) -> DeviceGraph {
        DeviceGraph::new_with(self, sharing).expect("checked when the resource was made or changed")
    }

    /// The canonical text of `resource.yaml`.
    pub fn to_yaml(&self) -> String {
        self.to_yaml_with(&self.graph())
    }

    /// [`Resource::to_yaml`] with the resource's device graph given ([`Resource::graph`], or
    /// [`Resource::graph_with`]: the sharing model is not in the text), which takes long to make for many devices.
    pub(crate) fn to_yaml_with(&self, g: &DeviceGraph) -> String {
        let dev = |i: usize| yaml_str(&self.devices[i].id);
        let net = |k: usize| yaml_str(&self.networks[k].id);
        let route = |r: &Route| {
            format!(
                "hops: {}, devices: {}, networks: {}",
                r.hops(),
                yaml_list(r.devices.iter().map(|&i| dev(i))),
                yaml_list(r.networks.iter().map(|&k| net(k)))
            )
        };
        let mut s = format!("version: {}\nrevision: {}\n", self.version, self.revision);
        s.push_str(&crate::device_map::global_model_yaml(&self.global_model));
        s.push_str(if self.networks.is_empty() { "networks: []\n" } else { "networks:\n" });
        for n in &self.networks {
            s.push_str(&format!("  - id: {}\n", yaml_str(&n.id)));
            s.push_str(&format!("    kind: {}\n", n.kind.name()));
            s.push_str(&format!("    bandwidth_bps: {}\n", decimal(n.bandwidth_bps)));
            s.push_str(&format!("    strength: {}\n", decimal(n.strength)));
            s.push_str(&format!("    latency_s: {}\n", decimal(n.latency_s)));
            s.push_str(&format!("    energy_j_per_bit: {}\n", decimal(n.energy_j_per_bit)));
            s.push_str(&format!("    devices: {}\n", yaml_list(n.devices.iter().map(|d| yaml_str(d)))));
            s.push_str(&format!("    defaulted: {}\n", yaml_list(n.defaulted.iter().map(|k| k.to_string()))));
            s.push_str(&format!("    observed_strength: {}\n", n.observed_strength.map(decimal).unwrap_or_else(|| "null".to_string())));
            s.push_str(&format!("    effective_bps: {}\n", decimal(n.effective_bps())));
        }
        s.push_str("devices:\n");
        for (i, d) in self.devices.iter().enumerate() {
            s.push_str(&format!("  - id: {}\n", yaml_str(&d.id)));
            s.push_str(&format!("    class: {}\n", d.class.name()));
            s.push_str(&format!("    flops: {}\n", decimal(d.flops)));
            s.push_str(&format!("    memory_bytes: {}\n", d.memory_bytes));
            s.push_str(&format!("    fpu: {}\n", d.fpu));
            s.push_str(&format!("    numeric: {}\n", d.numeric.name()));
            s.push_str(&format!("    pos: {}\n", pos_text(&d.pos)));
            s.push_str(&format!("    zone: {}\n", opt_str(&d.zone)));
            s.push_str(&format!("    sensors: {}\n", yaml_list(d.sensors.iter().map(|x| yaml_str(x)))));
            if let Some(r) = &d.runtimes {
                s.push_str(&format!("    runtimes: {}\n", yaml_list(r.iter().map(|x| yaml_str(x)))));
            }
            if let Some(v) = d.storage_bytes_per_s {
                s.push_str(&format!("    storage_bytes_per_s: {}\n", decimal(v)));
            }
            if let Some(v) = d.parts {
                s.push_str(&format!("    parts: {v}\n"));
            }
            s.push_str(&format!("    location: {}\n", d.location.name()));
            s.push_str(&format!("    defaulted: {}\n", yaml_list(d.defaulted.iter().map(|k| k.to_string()))));
            s.push_str(&format!(
                "    observed: {{alive: {}, last_heartbeat_s: {}, pos: {}, zone: {}}}\n",
                d.observed.alive,
                d.observed.last_heartbeat_s.map(decimal).unwrap_or_else(|| "null".to_string()),
                pos_text(&d.observed.pos),
                opt_str(&d.observed.zone)
            ));
            s.push_str(&format!("    networks: {}\n", yaml_list(g.devices[i].networks.iter().map(|&k| net(k)))));
        }
        let direct = g.direct_pairs();
        s.push_str(if direct.is_empty() { "direct: []\n" } else { "direct:\n" });
        for (a, b, k) in direct {
            s.push_str(&format!("  - {{a: {}, b: {}, network: {}}}\n", dev(a), dev(b), net(k)));
        }
        s.push_str(&format!("bridges: {}\n", yaml_list(g.bridges().into_iter().map(dev))));
        let n = self.devices.len();
        s.push_str(if n < 2 { "paths: []\n" } else { "paths:\n" });
        for a in 0..n {
            for b in a + 1..n {
                match g.route(a, b) {
                    Some(r) => s.push_str(&format!("  - {{a: {}, b: {}, {}}}\n", dev(a), dev(b), route(r))),
                    None => s.push_str(&format!("  - {{a: {}, b: {}, hops: null, devices: [], networks: []}}\n", dev(a), dev(b))),
                }
            }
        }
        let local: Vec<usize> = (0..n).filter(|&a| self.devices[a].location != Location::Cloud).collect();
        s.push_str(if local.is_empty() { "cloud_paths: []\n" } else { "cloud_paths:\n" });
        for a in local {
            match (g.cloud_of(a), g.cloud_route(a)) {
                (Some(c), Some(r)) => s.push_str(&format!("  - {{device: {}, cloud: {}, {}}}\n", dev(a), dev(c), route(r))),
                _ => s.push_str(&format!("  - {{device: {}, cloud: null, hops: null, devices: [], networks: []}}\n", dev(a))),
            }
        }
        if self.power_paths {
            s.push_str(if n < 2 { "power_paths: []\n" } else { "power_paths:\n" });
            for a in 0..n {
                for b in a + 1..n {
                    match g.power_route(a, b) {
                        Some(r) => s.push_str(&format!("  - {{a: {}, b: {}, {}}}\n", dev(a), dev(b), route(r))),
                        None => s.push_str(&format!("  - {{a: {}, b: {}, hops: null, devices: [], networks: []}}\n", dev(a), dev(b))),
                    }
                }
            }
        }
        s
    }

    /// The same resource with (or without) the paths of least power in its file. Asked for when a power budget or
    /// a positive weight on energy is set; the revision is not raised.
    pub fn with_power_paths(mut self, on: bool) -> Resource {
        self.power_paths = on;
        self
    }

    /// Takes a new `device.yaml` into a running system's resource. What the file declares is replaced; what Dyne
    /// observed (alive or not, last heartbeat, observed position and zone, a network's observed strength) is
    /// carried over for every device and network that is still listed, and a newly listed one starts as observed
    /// from nothing. If anything changed, the revision goes up by one (the numbering continues, it does not start
    /// again at 1) and `true` comes back; a file that declares the same as before changes nothing and returns
    /// `false`. On an error the resource is as it was.
    pub fn refresh(&mut self, map: &DeviceMap) -> Result<bool, SplitError> {
        let mut next = Resource::from_device_map(map)?;
        next.revision = self.revision;
        next.power_paths = self.power_paths;
        for d in &mut next.devices {
            if let Some(old) = self.devices.iter().find(|o| o.id == d.id) {
                d.observed = old.observed.clone();
            }
        }
        for n in &mut next.networks {
            if let Some(old) = self.networks.iter().find(|o| o.id == n.id) {
                n.observed_strength = old.observed_strength;
            }
        }
        if next == *self {
            return Ok(false);
        }
        next.validate()?;
        next.revision += 1;
        *self = next;
        Ok(true)
    }

    /// [`Resource::refresh`] from the text of a `device.yaml`.
    pub fn refresh_from_yaml(&mut self, device_yaml: &str) -> Result<bool, SplitError> {
        self.refresh(&DeviceMap::parse(device_yaml)?)
    }

    /// SHA-256 of [`Resource::to_yaml`], in hexadecimal: the partition plan's `input.devices_sha256`.
    pub fn sha256(&self) -> String {
        sha256_hex(self.to_yaml().as_bytes())
    }

    /// Reads a `resource.yaml` back. `E_BAD_INPUT` if it is not canonical: writing it again must give the same
    /// bytes, derived facts included.
    pub fn parse(text: &str) -> Result<Resource, SplitError> {
        let root = yaml::parse(text).map_err(yaml_error)?;
        let mut top = Fields::new(&root, "")?;
        let version = top.integer("version")?;
        if version != Some(FORMAT_VERSION as u64) {
            return Err(bad_input("version", None, format!("expected version {FORMAT_VERSION}")));
        }
        let revision = top.integer("revision")?.ok_or_else(|| bad_input("revision", None, "this item is required"))?;
        let global_model = top.names("global_model")?;
        fn need<T>(v: Option<T>, place: &str, key: &str) -> Result<T, SplitError> {
            v.ok_or_else(|| bad_input(&format!("{place}.{key}"), None, "this item is required"))
        }
        fn marks(found: Vec<String>, known: &[&'static str], place: &str) -> Result<Vec<&'static str>, SplitError> {
            found
                .iter()
                .map(|f| known.iter().copied().find(|k| k == f).ok_or_else(|| bad_input(place, None, format!("`{f}` is not an item with a default"))))
                .collect()
        }
        let mut networks = Vec::new();
        for (i, node) in top.maps("networks")?.into_iter().enumerate() {
            let place = format!("networks[{i}]");
            let mut f = Fields::new(node, &place)?;
            let n = ResourceNetwork {
                id: f.required_string("id")?,
                kind: need(f.word("kind", NetworkKind::from_name, "`wireless` or `wired`")?, &place, "kind")?,
                bandwidth_bps: need(f.number("bandwidth_bps")?, &place, "bandwidth_bps")?,
                strength: need(f.number("strength")?, &place, "strength")?,
                latency_s: need(f.number("latency_s")?, &place, "latency_s")?,
                energy_j_per_bit: need(f.number("energy_j_per_bit")?, &place, "energy_j_per_bit")?,
                devices: f.strings("devices")?.unwrap_or_default(),
                defaulted: marks(f.strings("defaulted")?.unwrap_or_default(), &NETWORK_ITEMS, &format!("{place}.defaulted"))?,
                observed_strength: f.number("observed_strength")?,
            };
            f.get("effective_bps");
            f.finish()?;
            networks.push(n);
        }
        let mut devices = Vec::new();
        for (i, node) in top.maps("devices")?.into_iter().enumerate() {
            let place = format!("devices[{i}]");
            let mut f = Fields::new(node, &place)?;
            let observed = match f.get("observed") {
                Some(node) => {
                    let mut o = Fields::new(node, &format!("{place}.observed"))?;
                    let v = Observed {
                        alive: need(o.boolean("alive")?, &place, "observed.alive")?,
                        last_heartbeat_s: o.number("last_heartbeat_s")?,
                        pos: o.position("pos")?,
                        zone: o.string("zone")?,
                    };
                    o.finish()?;
                    v
                }
                None => return Err(bad_input(&format!("{place}.observed"), None, "this item is required")),
            };
            let d = ResourceDevice {
                id: f.required_string("id")?,
                class: need(f.word("class", DeviceClass::from_name, "`gpu`, `cpu` or `mcu`")?, &place, "class")?,
                flops: need(f.number("flops")?, &place, "flops")?,
                memory_bytes: need(f.integer("memory_bytes")?, &place, "memory_bytes")?,
                fpu: need(f.boolean("fpu")?, &place, "fpu")?,
                numeric: need(f.word("numeric", Numeric::from_name, "a number format")?, &place, "numeric")?,
                pos: f.position("pos")?,
                zone: f.string("zone")?,
                sensors: f.strings("sensors")?.unwrap_or_default(),
                runtimes: f.strings("runtimes")?,
                storage_bytes_per_s: crate::device_map::storage(f.number("storage_bytes_per_s")?, &place)?,
                parts: f.boolean("parts")?,
                location: need(f.word("location", Location::from_name, "`site`, `robot` or `cloud`")?, &place, "location")?,
                defaulted: marks(f.strings("defaulted")?.unwrap_or_default(), &DEVICE_ITEMS, &format!("{place}.defaulted"))?,
                observed,
            };
            f.get("networks");
            f.finish()?;
            devices.push(d);
        }
        for derived in ["direct", "bridges", "paths", "cloud_paths"] {
            top.get(derived);
        }
        let power_paths = top.get("power_paths").is_some();
        top.finish()?;
        let r = Resource { version: FORMAT_VERSION, revision, global_model, networks, devices, power_paths };
        r.validate()?;
        if r.to_yaml() != text {
            return Err(bad_input("", None, "the text is not the canonical resource.yaml of its content (a derived fact or the layout differs)"));
        }
        Ok(r)
    }

    fn device_mut(&mut self, device: &str) -> Result<&mut ResourceDevice, SplitError> {
        self.devices.iter_mut().find(|d| d.id == device).ok_or_else(|| bad_input("device", None, format!("`{device}` is not a device of the resource")))
    }

    /// Records that a device stopped answering (`false`) or came back (`true`). Raises the revision if this changes
    /// the state, and says whether it did. `E_BAD_INPUT` if there is no such device.
    pub fn set_alive(&mut self, device: &str, alive: bool) -> Result<bool, SplitError> {
        let d = self.device_mut(device)?;
        if d.observed.alive == alive {
            return Ok(false);
        }
        d.observed.alive = alive;
        self.revision += 1;
        Ok(true)
    }

    /// Records a heartbeat's arrival time. Does not raise the revision by itself (only a change of `alive` does),
    /// so that a healthy system does not rewrite its plan at every heartbeat.
    pub fn heartbeat(&mut self, device: &str, at_s: Rational) -> Result<(), SplitError> {
        self.device_mut(device)?.observed.last_heartbeat_s = Some(at_s);
        Ok(())
    }

    /// Records where a device was observed. Raises the revision if this changes the state. (Whether a move is
    /// large enough to record is the caller's rule.)
    pub fn set_observed_position(&mut self, device: &str, pos: Option<[Signed; 3]>, zone: Option<String>) -> Result<bool, SplitError> {
        let d = self.device_mut(device)?;
        if d.observed.pos == pos && d.observed.zone == zone {
            return Ok(false);
        }
        d.observed.pos = pos;
        d.observed.zone = zone;
        self.revision += 1;
        Ok(true)
    }

    /// Records an observed strength of a network (0 to 1). Raises the revision if it changes the state.
    pub fn set_observed_strength(&mut self, network: &str, strength: Rational) -> Result<bool, SplitError> {
        let i = self
            .networks
            .iter()
            .position(|n| n.id == network)
            .ok_or_else(|| bad_input("network", None, format!("`{network}` is not a network of the resource")))?;
        if self.networks[i].observed_strength == Some(strength) {
            return Ok(false);
        }
        let before = self.networks[i].observed_strength.replace(strength);
        if let Err(e) = self.validate() {
            self.networks[i].observed_strength = before;
            return Err(e);
        }
        self.revision += 1;
        Ok(true)
    }
}

/// `dyne resource device.yaml -o resource.yaml` as a function: the text of a `device.yaml` in, the canonical text
/// of `resource.yaml` out.
pub fn device_yaml_to_resource_yaml(device_yaml: &str) -> Result<String, SplitError> {
    Ok(Resource::from_device_map(&DeviceMap::parse(device_yaml)?)?.to_yaml())
}

/// `dyne resource device.yaml -o resource.yaml` on files: reads `device_yaml`, writes the canonical text to `out`
/// and returns the resource. On any failure nothing is left at `out` ([`crate::error::write_file_atomic`]). A file
/// that cannot be read or written is `E_BAD_INPUT` with the path.
#[cfg(feature = "std")]
pub fn write_resource_file(device_yaml: &std::path::Path, out: &std::path::Path) -> Result<Resource, SplitError> {
    let text = std::fs::read_to_string(device_yaml).map_err(|e| SplitError::io(device_yaml, &e))?;
    let resource = Resource::from_device_map(&DeviceMap::parse(&text)?)?;
    crate::error::write_file_atomic(out, resource.to_yaml().as_bytes())?;
    Ok(resource)
}

/// A `device.yaml` that a running system reads again from time to time (the caller's clock says when).
/// [`DeviceFile::poll`] reads the file and, if its content changed since the last look, takes it into the resource
/// ([`Resource::refresh`]) and writes the new `resource.yaml`.
#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct DeviceFile {
    pub path: std::path::PathBuf,
    /// SHA-256 of the content last taken in; `None` before the first look.
    seen: Option<String>,
}

#[cfg(feature = "std")]
impl DeviceFile {
    /// `path` is the `device.yaml`; `current` its text as the running resource was made from it, if known (a first
    /// poll of the same text then changes nothing without parsing it).
    pub fn new(path: &std::path::Path, current: Option<&str>) -> DeviceFile {
        DeviceFile { path: path.to_path_buf(), seen: current.map(|t| sha256_hex(t.as_bytes())) }
    }

    /// Looks at the file once. `Ok(true)`: the file declares something new, the resource has it with the next
    /// revision, and `resource_out` (if given) holds the new `resource.yaml`. `Ok(false)`: nothing changed (also
    /// when only the file's layout or comments changed). An unreadable or invalid file is the usual error, the
    /// resource and `resource_out` stay as they were, and the next poll looks at the file again.
    pub fn poll(&mut self, resource: &mut Resource, resource_out: Option<&std::path::Path>) -> Result<bool, SplitError> {
        let text = std::fs::read_to_string(&self.path).map_err(|e| SplitError::io(&self.path, &e))?;
        let sha = sha256_hex(text.as_bytes());
        if self.seen.as_deref() == Some(&sha) {
            return Ok(false);
        }
        let mut next = resource.clone();
        let changed = next.refresh_from_yaml(&text)?;
        if changed {
            if let Some(out) = resource_out {
                crate::error::write_file_atomic(out, next.to_yaml().as_bytes())?;
            }
            *resource = next;
        }
        self.seen = Some(sha);
        Ok(changed)
    }
}
