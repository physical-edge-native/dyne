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

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::device_graph::{DeviceGraph, Route};
use crate::device_map::{
    decimal, yaml_error, yaml_list, yaml_str, DeviceClass, DeviceMap, Fields, Location, MapError, NetworkKind, Numeric, Signed,
    FORMAT_VERSION,
};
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

/// The defaults of a class. The values and their reasons are in docs/spec-2026-12-27/device-map-mapping.md.
///
/// | class | flops | memory | fpu | numeric |
/// |---|---|---|---|---|
/// | `gpu` | 1e12 | 8 GiB | true | `f32` |
/// | `cpu` | 1e10 | 4 GiB | true | `f64` |
/// | `mcu` | 2e7 | 256 KiB | false | `q15.16` |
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
            numeric: Numeric::Fixed { int_bits: 15, frac_bits: 16 },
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
    pub location: Location,
    /// The names of the items that were blank and hold a default, in the order of the file's keys. `pos` and `zone`
    /// have no default: a blank one stays `null`.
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
    pub fn from_device_map(map: &DeviceMap) -> Result<Resource, MapError> {
        let mut networks: Vec<ResourceNetwork> = map
            .networks
            .iter()
            .map(|n| {
                let d = network_defaults(n.kind);
                let blanks = [n.bandwidth_bps.is_none(), n.strength.is_none(), n.latency_s.is_none(), n.energy_j_per_bit.is_none()];
                let mut devices = n.devices.clone();
                devices.sort();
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
        networks.sort_by(|a, b| a.id.cmp(&b.id));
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
                    location: x.location.unwrap_or(Location::Site),
                    defaulted: DEVICE_ITEMS.into_iter().zip(blanks).filter(|(_, b)| *b).map(|(k, _)| k).collect(),
                    observed: Observed { alive: true, last_heartbeat_s: None, pos: None, zone: None },
                }
            })
            .collect();
        devices.sort_by(|a, b| a.id.cmp(&b.id));
        let r = Resource { version: FORMAT_VERSION, revision: 1, networks, devices };
        r.validate()?;
        Ok(r)
    }

    /// Everything [`Resource::graph`] and [`Resource::to_yaml`] rely on.
    fn validate(&self) -> Result<(), MapError> {
        let sorted = |ids: Vec<&String>| ids.windows(2).all(|w| w[0] < w[1]);
        if !sorted(self.networks.iter().map(|n| &n.id).collect()) || !sorted(self.devices.iter().map(|d| &d.id).collect()) {
            return Err(MapError::bad_input("", None, "networks and devices must be in increasing order of id, without repeats"));
        }
        if self.devices.is_empty() {
            return Err(MapError::bad_input("devices", None, "a device map needs at least one device"));
        }
        for d in &self.devices {
            let place = format!("devices[{}]", d.id);
            if d.flops.is_zero() || d.memory_bytes == 0 {
                return Err(MapError::bad_input(&place, None, "flops and memory_bytes must be positive"));
            }
            if !sorted(d.sensors.iter().collect()) {
                return Err(MapError::bad_input(&format!("{place}.sensors"), None, "must be in increasing order, without repeats"));
            }
        }
        for n in &self.networks {
            let place = format!("networks[{}]", n.id);
            if !sorted(n.devices.iter().collect()) {
                return Err(MapError::bad_input(&format!("{place}.devices"), None, "must be in increasing order, without repeats"));
            }
            if let Some(d) = n.devices.iter().find(|d| !self.devices.iter().any(|x| x.id == **d)) {
                return Err(MapError::bad_input(&format!("{place}.devices"), None, format!("`{d}` is not a declared device")));
            }
            if n.bandwidth_bps.is_zero() {
                return Err(MapError::bad_input(&format!("{place}.bandwidth_bps"), None, "must be positive"));
            }
            if n.strength > Rational::ONE || n.observed_strength.is_some_and(|s| s > Rational::ONE) {
                return Err(MapError::bad_input(&format!("{place}.strength"), None, "must be between 0 and 1"));
            }
            if n.bandwidth_bps.checked_mul(n.observed_strength.unwrap_or(n.strength)).is_none() {
                return Err(MapError::bad_input(&place, None, "bandwidth_bps × strength does not fit an exact 128-bit fraction"));
            }
        }
        DeviceGraph::new(self).map(|_| ())
    }

    /// The device graph of the current state (devices observed as not alive take no part).
    pub fn graph(&self) -> DeviceGraph {
        DeviceGraph::new(self).expect("checked when the resource was made or changed")
    }

    /// The canonical text of `resource.yaml`.
    pub fn to_yaml(&self) -> String {
        let g = self.graph();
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
        s
    }

    /// SHA-256 of [`Resource::to_yaml`], in hexadecimal: the partition plan's `input.devices_sha256`.
    pub fn sha256(&self) -> String {
        sha256_hex(self.to_yaml().as_bytes())
    }

    /// Reads a `resource.yaml` back. `E_BAD_INPUT` if it is not canonical: writing it again must give the same
    /// bytes, derived facts included.
    pub fn parse(text: &str) -> Result<Resource, MapError> {
        let root = yaml::parse(text).map_err(yaml_error)?;
        let mut top = Fields::new(&root, "")?;
        let version = top.integer("version")?;
        if version != Some(FORMAT_VERSION as u64) {
            return Err(MapError::bad_input("version", None, format!("expected version {FORMAT_VERSION}")));
        }
        let revision = top.integer("revision")?.ok_or_else(|| MapError::bad_input("revision", None, "this item is required"))?;
        fn need<T>(v: Option<T>, place: &str, key: &str) -> Result<T, MapError> {
            v.ok_or_else(|| MapError::bad_input(&format!("{place}.{key}"), None, "this item is required"))
        }
        fn marks(found: Vec<String>, known: &[&'static str], place: &str) -> Result<Vec<&'static str>, MapError> {
            found
                .iter()
                .map(|f| known.iter().copied().find(|k| k == f).ok_or_else(|| MapError::bad_input(place, None, format!("`{f}` is not an item with a default"))))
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
                None => return Err(MapError::bad_input(&format!("{place}.observed"), None, "this item is required")),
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
        top.finish()?;
        let r = Resource { version: FORMAT_VERSION, revision, networks, devices };
        r.validate()?;
        if r.to_yaml() != text {
            return Err(MapError::bad_input("", None, "the text is not the canonical resource.yaml of its content (a derived fact or the layout differs)"));
        }
        Ok(r)
    }

    fn device_mut(&mut self, device: &str) -> Result<&mut ResourceDevice, MapError> {
        self.devices.iter_mut().find(|d| d.id == device).ok_or_else(|| MapError::bad_input("device", None, format!("`{device}` is not a device of the resource")))
    }

    /// Records that a device stopped answering (`false`) or came back (`true`). Raises the revision if this changes
    /// the state, and says whether it did. `E_BAD_INPUT` if there is no such device.
    pub fn set_alive(&mut self, device: &str, alive: bool) -> Result<bool, MapError> {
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
    pub fn heartbeat(&mut self, device: &str, at_s: Rational) -> Result<(), MapError> {
        self.device_mut(device)?.observed.last_heartbeat_s = Some(at_s);
        Ok(())
    }

    /// Records where a device was observed. Raises the revision if this changes the state. (Whether a move is
    /// large enough to record is the caller's rule.)
    pub fn set_observed_position(&mut self, device: &str, pos: Option<[Signed; 3]>, zone: Option<String>) -> Result<bool, MapError> {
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
    pub fn set_observed_strength(&mut self, network: &str, strength: Rational) -> Result<bool, MapError> {
        let i = self
            .networks
            .iter()
            .position(|n| n.id == network)
            .ok_or_else(|| MapError::bad_input("network", None, format!("`{network}` is not a network of the resource")))?;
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
pub fn device_yaml_to_resource_yaml(device_yaml: &str) -> Result<String, MapError> {
    Ok(Resource::from_device_map(&DeviceMap::parse(device_yaml)?)?.to_yaml())
}

/// `dyne resource device.yaml -o resource.yaml` on files: reads `device_yaml`, writes the canonical text to `out`
/// and returns the resource. On any failure nothing is left at `out`: the text goes to a temporary file next to it
/// first and is moved into place when complete. A file that cannot be read or written is `E_BAD_INPUT` with the
/// path.
#[cfg(feature = "std")]
pub fn write_resource_file(device_yaml: &std::path::Path, out: &std::path::Path) -> Result<Resource, MapError> {
    let io = |path: &std::path::Path, what: &str, e: std::io::Error| MapError::bad_input(&path.display().to_string(), None, format!("cannot {what}: {e}"));
    let text = std::fs::read_to_string(device_yaml).map_err(|e| io(device_yaml, "read the device map", e))?;
    let resource = Resource::from_device_map(&DeviceMap::parse(&text)?)?;
    let mut name = out.file_name().ok_or_else(|| MapError::bad_input(&out.display().to_string(), None, "not a file name"))?.to_os_string();
    name.push(".tmp");
    let tmp = out.with_file_name(name);
    let written = std::fs::write(&tmp, resource.to_yaml()).and_then(|()| std::fs::rename(&tmp, out));
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(io(out, "write resource.yaml", e));
    }
    Ok(resource)
}
