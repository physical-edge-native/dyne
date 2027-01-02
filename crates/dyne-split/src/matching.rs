//! Splitting by matching the model's structure against the device map (issue #561; the maintainer's instructions
//! of 2026-12-27, section 7.4).
//!
//! The matcher has three steps:
//!
//! 1. **What the model asks for** ([`Demand`]): which values go between which units, how many bytes, how often and
//!    in which direction; which units must share a device (constraint edges, groups, raw-data edges); which fields
//!    reach the whole domain in one step; which units need a sensor.
//! 2. **What the devices offer** ([`Supply`]): each device's speed and memory, each network's effective bandwidth,
//!    latency and energy per bit, and for every pair of devices the path between them (the devices and the networks
//!    it passes).
//! 3. **Laying the first on the second** ([`match_split`]): every unit gets a device. Among the assignments that keep
//!    the hard rules, the one with the smallest estimated step time `T` is chosen (synchronous mode, `exact`):
//!
//!    ```text
//!    T = max over devices [ compute / flops + sum over its interfaces (bytes * 8 / bandwidth) + largest interface latency ]
//!    ```
//!
//!    An interface between devices that cannot talk directly pays the transfer time and the latency of every network
//!    on its path. Interfaces that pass the same wireless network share it: their transfer times on it add up for
//!    every device that uses it. Equal `T` is decided by the smaller sum of `strength * bytes` over the cut edges,
//!    then by fewer bytes per step between devices, then by the assignment that is smaller when read as the list of
//!    device numbers in unit order.
//!
//! The matcher sees only the two descriptions and the [`Settings`]. It does not know which entry (a built-in solver,
//! a vertex model, a network file, a body description) produced the graph.
//!
//! **No floating-point arithmetic decides anything.** Times are whole attoseconds (`u128`), strengths are rationals
//! turned into 64.64 fixed point, each division rounding down. Containers are ordered (`BTreeMap`, sorted vectors).
//! The same inputs give the same result on every platform, whatever the order in which units and edges were
//! registered (the caller hands them over in canonical order: units by number, edges by `(src, dst)`).
//!
//! **How the search works** (the result is deterministic; it is exact for small inputs and a heuristic for large
//! ones):
//!
//! - units that may not be separated are merged into indivisible blocks first;
//! - several *orders* of the blocks are built: by unit number, by each coordinate when every unit has a position, and
//!   by the difference of the hop distances to pairs of far-apart units (on a grid these recover the axes);
//! - candidates: (a) every assignment when the input is tiny; (b) consecutive runs along each order, one run per
//!   device, the devices taken along a chain that follows the networks, with every choice of the run ends when there
//!   are few enough and runs sized to the devices' speeds otherwise; (c) recursive halving: the device chain is cut
//!   where the path between neighbours is the most expensive, the blocks are cut along the order that sends the
//!   fewest bytes across, in proportion to the two halves' speeds;
//! - the best candidates are improved by moving single blocks between neighbouring devices while that lowers the
//!   objective;
//! - the candidate with the smallest objective wins.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

pub use crate::coupling::{Kind, Reach};
mod lists;
mod memory;
mod narrow;
mod packing;
mod step_time;

use lists::Lists;
pub use step_time::StepTime;

use crate::coupling::Timescale;
use crate::error::SplitError;
/// The crate's exact rational number, under the name this module uses for it.
pub use crate::rational::Rational as Ratio;

/// `num / den` (`den` must not be zero).
pub fn ratio(num: u128, den: u128) -> Ratio {
    Ratio::new(num, den).expect("a non-zero denominator")
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// A rational as 64.64 fixed point, rounded down, saturating.
/// `r` in units of 2^-96, rounded down (saturating): for joules per bit and watts.
fn scaled96(r: Ratio) -> u128 {
    let whole = r.num() / r.den();
    if whole >= 1 << 31 {
        return u128::MAX;
    }
    let (mut rest, mut den) = (r.num() % r.den(), r.den());
    while rest > (u128::MAX >> 96) {
        rest >>= 1;
        den >>= 1;
    }
    (whole << 96) | ((rest << 96) / den.max(1))
}

/// The distance between two positions in whole micrometres (rounded down), computed with integers only.
fn distance_um(a: [f64; 3], b: [f64; 3]) -> u128 {
    let mut sum: u128 = 0;
    for k in 0..3 {
        // metres to micrometres, to the nearest
        let d = ((a[k] * 1e6).round() as i128 - (b[k] * 1e6).round() as i128).unsigned_abs();
        sum = sum.saturating_add(d.saturating_mul(d));
    }
    // integer square root
    let mut r = (sum as f64).sqrt() as u128;
    while r.saturating_mul(r) > sum {
        r -= 1;
    }
    while (r + 1).saturating_mul(r + 1) <= sum {
        r += 1;
    }
    r
}

fn fixed(r: Ratio) -> u128 {
    let whole = r.num() / r.den();
    if whole > u64::MAX as u128 {
        return u128::MAX;
    }
    // rest < den; (rest << 64) may overflow for a huge denominator: shift both down first
    let (mut rest, mut den) = (r.num() % r.den(), r.den());
    while rest > (u128::MAX >> 64) {
        rest >>= 1;
        den >>= 1;
    }
    (whole << 64) | ((rest << 64) / den.max(1)).min(u64::MAX as u128)
}

/// One unit of the model, as the matcher sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct DemandUnit {
    /// The field it belongs to (an index into [`Demand::fields`]).
    pub field: usize,
    /// Operations per step.
    pub compute: u64,
    /// Bytes of memory.
    pub memory: u64,
    /// Updates per second.
    pub rate_hz: Ratio,
    /// The device it must run on (a device identifier), if any.
    pub pin: Option<String>,
    /// Units of the same group share a device.
    pub group: Option<u64>,
    /// The kind of sensor whose readings it uses directly, if any.
    pub sensor: Option<String>,
    /// The zone it is in (a room's name), if stated: with a sensor, it goes to a device of that zone.
    pub zone: Option<String>,
    /// Its position in metres, if known. Distances are taken in whole micrometres.
    pub pos: Option<[f64; 3]>,
}

/// One dependency: `dst` needs `src`'s value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DemandEdge {
    pub src: usize,
    pub dst: usize,
    pub kind: Kind,
    /// Bytes of one exchange.
    pub bytes: u64,
    /// `|d dst / d src|` of one step.
    pub strength: Ratio,
    /// The part of the strength the equation's form gives, and the factor the coefficient at this place gives
    /// (`strength = base * factor`), when the graph came from a template; for the reasons of a decision.
    pub base: Option<Ratio>,
    pub factor: Option<Ratio>,
    /// Raw sensor data: never cut.
    pub raw: bool,
    /// How fast the coupling acts, in seconds (REQ-SP-2); used in realtime mode only.
    pub timescale_s: Timescale,
    /// How many units away `src` is from `dst` in the equation's stencil (1 for a direct neighbour, 2 for the second
    /// neighbour of a wide stencil). Decides the halo width.
    pub span: u32,
}

/// The edges of a [`Demand`], in a compact form.
pub type EdgeList = crate::pair_list::PairList<DemandEdge>;

impl crate::pair_list::Pair for DemandEdge {
    fn ends(&self) -> (usize, usize) {
        (self.src, self.dst)
    }

    fn with_ends(self, src: usize, dst: usize) -> DemandEdge {
        DemandEdge { src, dst, ..self }
    }
}

/// One field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemandField {
    /// The field's number in the graph it came from (what the plan writes for it).
    pub id: u64,
    pub name: String,
    pub reach: Reach,
    /// Solved by iterating exchanges until converged within one step (otherwise one exchange per step).
    pub iterative: bool,
    /// The conserved quantity's name, if any.
    pub conserved: Option<String>,
    /// The field's run exchanges in flux form: across a cut face the owner sends one flux and gets the other
    /// side's value. Otherwise (the default) both sides send the values the other reads. It decides how an
    /// interface's bytes are counted, so it must say what the run really does.
    pub flux_form: bool,
}

/// What the model asks for (REQ-MATCH-1). Units in number order, edges sorted by `(src, dst)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Demand {
    pub units: Vec<DemandUnit>,
    pub edges: EdgeList,
    pub fields: Vec<DemandField>,
    /// Weights that several units use (a convolution's kernel): in no unit's `memory`. A device holds each of
    /// them once if it has one of the units.
    pub shared: Vec<DemandShared>,
    /// For units that hold several values of which their readers read different ones: what each sends, in
    /// increasing order of the sending unit. A part gets the sum of a unit's entries that have a reader in it; a
    /// unit without entries sends the largest of its edges into the part.
    pub sends: Vec<DemandSends>,
    /// Values that are held only for a time, in increasing order of unit: they are in no unit's `memory`. A device
    /// needs room for the largest set of them (and of the values it receives, held as long as the unit that sends
    /// them holds its own) alive at one time. Empty: every value is in its unit's `memory` and there all the time.
    pub held: Vec<DemandHeld>,
    /// What devices' sensors say about the units' places, in increasing order of unit and device. The data go over the
    /// network when another device computes the unit.
    pub deliveries: Vec<DemandDelivery>,
    /// The units' `memory` already holds what they receive of values listed in `sends` (the gradient terms of a
    /// training step): a device then needs room for one value per sending unit, not for all of them. `false`: a
    /// device needs room for everything it is sent.
    pub received_in_units: bool,
    /// The units' values are numbers in the format of the device that computes them (a problem's; a network has a
    /// format of its own). The graph counts them with 8 bytes each. Where both sides of an exchange compute in 32-bit
    /// floating point they travel as 4 bytes ([`sent_bytes`]); every other exchange is counted as the graph says, and
    /// so is one with a part that is a module, whose messages hold 64-bit numbers. What a unit holds itself is counted
    /// as the graph says too: the runs keep a value of 32 bits in 64.
    pub values_in_device_format: bool,
}

/// What `bytes` of values of 8 bytes each take between two devices, `single` saying whether both compute in 32-bit
/// floating point: 4 bytes per value then. (A number of bytes that is no number of such values stays.)
pub fn sent_bytes(bytes: u64, single: bool) -> u64 {
    if single && bytes % 8 == 0 {
        bytes / 2
    } else {
        bytes
    }
}

/// Values of one unit that are held from position `first` to position `last` of the run (the places of the operators
/// in the order in which they are computed), both included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DemandHeld {
    pub unit: usize,
    pub bytes: u64,
    pub first: u32,
    pub last: u32,
}

/// Data a unit reads that the device `device` of the map makes from what its sensor sees ([`crate::coupling::Delivery`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemandDelivery {
    pub unit: usize,
    /// The identifier of the device whose sensor sees the unit's place.
    pub device: String,
    /// Bytes per update of the unit, and the updates per second. (Not the unit's own rate: where a solve takes several
    /// rounds in one step, a unit's rate counts all of them, and a sensor is read once.)
    pub bytes: u64,
    pub rate_hz: Ratio,
}

/// Some of the values one unit sends: those that exactly `readers` read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemandSends {
    pub src: usize,
    pub bytes: u64,
    /// The units that read them, as inclusive ranges in increasing order.
    pub readers: Vec<(usize, usize)>,
    /// How many of `bytes` only pass through the receiver ([`crate::coupling::Sends::passing`]).
    pub passing: u64,
    /// How many of `bytes` go the other way ([`crate::coupling::Sends::returned`]). A split is judged by what two parts
    /// exchange, both ways together; only the description of an interface tells the ways apart.
    pub returned: u64,
}

impl Demand {
    /// The entries of `src` in `sends`.
    fn entries(&self, src: usize) -> &[DemandSends] {
        let first = self.sends.partition_point(|x| x.src < src);
        let n = self.sends[first..].iter().take_while(|x| x.src == src).count();
        &self.sends[first..first + n]
    }

    /// The bytes each of `parts` parts needs room for, `part_of_unit[u]` being the part of unit `u`: its units'
    /// memory, the shared weights once, and the largest set alive at one time of the values it holds or receives
    /// ([`Demand::held`]; without rows there, all of them). The figure the matcher holds against a device's memory
    /// and the plan states, for the values form of exchange; a field in flux form sends fluxes in place of some
    /// values, which only the plan's own figure counts.
    pub fn part_memory(&self, part_of_unit: &[usize], parts: usize) -> Vec<u64> {
        let mut m = memory::Memory::new(parts, self.held.iter().map(|h| h.last as usize + 1).max().unwrap_or(0));
        for (u, x) in self.units.iter().enumerate() {
            m.keep(part_of_unit[u], x.memory);
        }
        for h in &self.held {
            m.hold(part_of_unit[h.unit], h.bytes, (h.first, h.last));
        }
        let mut has = vec![usize::MAX; parts]; // the last shared weights a part was seen to use
        for (k, w) in self.shared.iter().enumerate() {
            for u in w.units.iter().flat_map(|&(a, b)| a..=b) {
                let p = part_of_unit[u];
                if has[p] != k {
                    has[p] = k;
                    m.keep(p, w.bytes);
                }
            }
        }
        let spans = memory::spans(self);
        let mut to: Vec<(usize, u64)> = Vec::new(); // the parts a unit sends to, with its largest edge there
        let mut at = 0;
        for u in 0..self.units.len() {
            to.clear();
            while at < self.edges.len() && self.edges.src(at) == u {
                let (p, bytes) = (part_of_unit[self.edges.dst(at)], self.edges.what(at).bytes);
                if p != part_of_unit[u] {
                    match to.iter_mut().find(|x| x.0 == p) {
                        Some(x) => x.1 = x.1.max(bytes),
                        None => to.push((p, bytes)),
                    }
                }
                at += 1;
            }
            for &(p, largest) in &to {
                let mut bytes = if self.received_in_units { largest } else { self.listed_bytes(u, p, &|v| part_of_unit[v]).unwrap_or(largest) };
                if !self.received_in_units {
                    let passing = self.entries(u).iter().filter(|x| x.passing > 0 && x.readers.iter().any(|&(a, b)| (a..=b).any(|v| part_of_unit[v] == p))).map(|x| x.passing).sum();
                    bytes -= passing;
                    m.pass(p, passing);
                }
                match spans.get(u) {
                    Some(Some(span)) => m.hold(p, bytes, *span),
                    _ => m.keep(p, bytes),
                }
            }
        }
        (0..parts).map(|p| m.most(p)).collect()
    }

    /// What unit `src` sends to the place `to`, when it has entries in `sends`: `place` tells where a unit is.
    pub(crate) fn listed_bytes(&self, src: usize, to: usize, place: &dyn Fn(usize) -> usize) -> Option<u64> {
        let own = self.entries(src);
        if own.is_empty() {
            return None;
        }
        Some(own.iter().filter(|x| x.readers.iter().any(|&(a, b)| (a..=b).any(|u| place(u) == to))).map(|x| x.bytes).sum())
    }

    /// What one value of each unit takes on its way to each part that reads it, `(unit, part) -> bytes`, for the units
    /// without entries in `sends`: the largest of its couplings into that part, as the matcher counts it. (One into another
    /// part, or within the unit's own, can be larger.) `reads` leaves out the couplings to units it is false for.
    pub(crate) fn largest_into(&self, part: &[usize], reads: &dyn Fn(usize) -> bool) -> alloc::collections::BTreeMap<(usize, usize), u64> {
        let mut out = alloc::collections::BTreeMap::new();
        for e in self.edges.iter().filter(|e| part[e.src] != part[e.dst] && reads(e.dst)) {
            let largest = out.entry((e.src, part[e.dst])).or_insert(0);
            *largest = e.bytes.max(*largest);
        }
        out
    }

    /// How many of the bytes of [`Demand::listed_bytes`] go from `to` to the unit.
    fn returned_bytes(&self, src: usize, to: usize, place: &dyn Fn(usize) -> usize) -> u64 {
        let own = self.entries(src).iter().filter(|x| x.returned > 0);
        own.filter(|x| x.readers.iter().any(|&(a, b)| (a..=b).any(|u| place(u) == to))).map(|x| x.returned).sum()
    }
}

/// The most bytes of a message that only passes through ([`DemandSends::passing`]) a device needs room for at one time.
/// Such a message is added to what the device holds, or replaces it, in its order, so it can arrive in pieces. This is
/// a condition on the transport of a training step: it hands over at most so many bytes at once. A plan whose figures
/// rest on it says so.
pub const PASSING_PIECE: u64 = 1 << 16;

/// Weights that several units use, held once by every device that has one of the units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemandShared {
    pub bytes: u64,
    /// The units, as inclusive ranges in increasing order.
    pub units: Vec<(usize, usize)>,
}

const RUNTIME_PREFIX: &str = "runtime:";

/// A runtime as a capability of a device, in the list the required rule checks: a device's sensors and its
/// runtimes are both things a unit can require of the device that runs it ([`SupplyDevice::sensors`]).
pub fn runtime_capability(runtime: &str) -> String {
    format!("{RUNTIME_PREFIX}{runtime}")
}

/// One device.
#[derive(Clone, Debug, PartialEq)]
pub struct SupplyDevice {
    pub id: String,
    /// Operations per second.
    pub flops: u64,
    pub memory_bytes: u64,
    /// In the cloud rather than on site.
    pub cloud: bool,
    /// The kinds of sensors it can read.
    pub sensors: Vec<String>,
    /// Its kind and its number format, for the plan's `parts[].target`.
    pub class: crate::device_map::DeviceClass,
    pub numeric: crate::device_map::Numeric,
    /// The zone it is in (a room's name), if stated.
    pub zone: Option<String>,
    /// Its position in metres, if known.
    pub pos: Option<[f64; 3]>,
    /// `false`: observed as not answering; it gets no part.
    pub alive: bool,
    /// `false`: the device map says `parts: false`; it gets no part and passes messages on.
    pub parts: bool,
}

impl SupplyDevice {
    /// Whether a split may put a part on it.
    pub fn takes_parts(&self) -> bool {
        self.alive && self.parts
    }
}

/// One network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupplyNetwork {
    pub id: String,
    /// Wireless networks are shared by all their devices; wired ones give every pair the whole bandwidth.
    pub wireless: bool,
    /// Effective bandwidth in bits per second (`bandwidth * strength`).
    pub capacity_bps: u64,
    pub latency_ns: u64,
    pub energy_j_per_bit: Ratio,
}

/// The way from one device to another: the devices passed (both ends included) and the networks used
/// (`networks.len() == devices.len() - 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupplyPath {
    pub devices: Vec<usize>,
    pub networks: Vec<usize>,
}

/// What the devices offer (REQ-MATCH-2).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Supply {
    pub devices: Vec<SupplyDevice>,
    pub networks: Vec<SupplyNetwork>,
    /// `paths[a][b]`: the path from device `a` to device `b` (`None` if there is none; unused for `a == b`).
    pub paths: Vec<Vec<Option<SupplyPath>>>,
    /// Per device, when its part is a module of its own: what that asks for ([`ModuleSizes`]). Empty: no device's is.
    pub modules: Vec<Option<ModuleSizes>>,
    /// The devices named for the global model, in order of preference; empty: none is named, and every device that takes
    /// parts may have it ([`Supply::named_global`]).
    pub global_model: Vec<String>,
}

/// What a part costs on a device that runs it as a module with memory of its own (a microcontroller's
/// WebAssembly module): not the sum over its units, but what the smallest build that holds it asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleSizes {
    /// `(the most units it holds, the memory it declares, its code)` per build, smallest first; bytes.
    pub builds: Vec<(u64, u64, u64)>,
}

impl ModuleSizes {
    /// The build for a part of `units` units; `None`: no build holds it.
    pub fn of(&self, units: u64) -> Option<(u64, u64, u64)> {
        self.builds.iter().copied().find(|b| units <= b.0)
    }

    /// The most units a device with `limit` bytes to use can have; 0: no build fits it.
    pub fn room(&self, limit: u64) -> u64 {
        self.builds.iter().filter(|b| b.1.saturating_add(b.2) <= limit).map(|b| b.0).max().unwrap_or(0)
    }
}

impl Supply {
    /// The fastest device that is there, the first of several.
    pub(crate) fn fastest(&self) -> Option<usize> {
        (0..self.devices.len()).filter(|&d| self.devices[d].alive).max_by_key(|&d| (self.devices[d].flops, core::cmp::Reverse(d)))
    }

    /// What the part on device `d` asks for as a module, if it is one and a build holds `units` units.
    pub fn module(&self, d: usize, units: u64) -> Option<(u64, u64, u64)> {
        self.modules.get(d)?.as_ref()?.of(units)
    }


    /// The device that the map names for the global model of parts on the devices `parts`; `None`: it names none, and the
    /// caller chooses among the devices that take parts ([`Supply::may_hold_global`]).
    ///
    /// It is the first of the list. While every device of the map is there it must do: one that a part cannot reach is
    /// `E_BAD_INPUT`. Once devices are lost it is the first that is there and that every part reaches; if there is none,
    /// `E_GLOBAL_WITHOUT_COARSE`, and a run goes on without the global model ([`crate::heal`]).
    pub fn named_global(&self, parts: &[usize]) -> Result<Option<usize>, SplitError> {
        let index = |id: &String| self.devices.iter().position(|d| &d.id == id);
        let cut_off = |d: usize| parts.iter().copied().find(|&p| p != d && self.paths[p][d].is_none());
        let Some(first) = self.global_model.first() else { return Ok(None) };
        if let (Some(d), true) = (index(first), self.devices.iter().all(|d| d.alive)) {
            return match cut_off(d) {
                None => Ok(Some(d)),
                Some(p) => Err(bad_input("global_model", format!("`{first}` is named for the global model, and no network leads to it from `{}`, which has a part", self.devices[p].id))),
            };
        }
        let found = self.global_model.iter().filter_map(index).find(|&d| self.devices[d].alive && cut_off(d).is_none());
        found.map(Some).ok_or_else(|| {
            let mut e = SplitError::global_without_coarse("global_model");
            e.message = format!("none of the devices named for the global model ({}) is there and can be reached by every part", self.global_model.join(", "));
            e
        })
    }

    /// For a device in the cloud: the latency in nanoseconds of the way to the nearest device on site that is there,
    /// whether that device gets a part or not (a plan with the cloud alone is no nearer to the site). When the map
    /// has devices on site and none of them is there or can be reached, there is no such way: `u128::MAX`, which no
    /// time scale tolerates. Losing them does not move the site into the cloud. 0 for a map without a device on site:
    /// then the cloud is the site.
    fn way_to_site(&self, c: usize) -> u128 {
        let on_site = || (0..self.devices.len()).filter(|&d| !self.devices[d].cloud);
        let ways = on_site().filter(|&d| self.devices[d].alive).filter_map(|d| self.paths[c][d].as_ref());
        let nearest = ways.map(|p| p.networks.iter().map(|&n| self.networks[n].latency_ns as u128).sum()).min();
        nearest.unwrap_or(if on_site().next().is_none() { 0 } else { u128::MAX })
    }

    /// Whether device `d` may have the global model, where `named` is what [`Supply::named_global`] gave.
    pub fn may_hold_global(&self, d: usize, named: Option<usize>) -> bool {
        named.map_or(self.devices[d].takes_parts(), |n| n == d)
    }

    /// The device map `--nodes N` stands for: `n` identical devices on one wired network.
    pub fn uniform(n: usize, flops: u64, memory_bytes: u64, capacity_bps: u64, latency_ns: u64) -> Supply {
        let devices = (0..n)
            .map(|i| SupplyDevice { id: format!("node{i}"), flops, memory_bytes, cloud: false, sensors: Vec::new(), class: crate::device_map::DeviceClass::Cpu, numeric: crate::device_map::Numeric::F64, zone: None, pos: None, alive: true, parts: true })
            .collect();
        let networks = vec![SupplyNetwork {
            id: "lan".to_string(),
            wireless: false,
            capacity_bps,
            latency_ns,
            energy_j_per_bit: ratio(1, 1_000_000_000),
        }];
        let paths = (0..n)
            .map(|a| (0..n).map(|b| (a != b).then(|| SupplyPath { devices: vec![a, b], networks: vec![0] })).collect())
            .collect();
        Supply { devices, networks, paths, modules: Vec::new(), global_model: Vec::new() }
    }

    /// Paths over the fewest-time route for one byte, from which devices belong to which network
    /// (`members[n]`: the devices of network `n`). A convenience for tests and for callers without a device graph.
    pub fn from_networks(devices: Vec<SupplyDevice>, networks: Vec<SupplyNetwork>, members: &[Vec<usize>]) -> Supply {
        let nd = devices.len();
        let hop = |n: usize| -> u128 { transfer_as(1, networks[n].capacity_bps) + networks[n].latency_ns as u128 * AS_PER_NS };
        let mut paths: Vec<Vec<Option<SupplyPath>>> = vec![vec![None; nd]; nd];
        for (from, row) in paths.iter_mut().enumerate() {
            // Dijkstra from `from`; ties by fewer hops, then lower device, then lower network
            let mut best: Vec<Option<(u128, usize)>> = vec![None; nd];
            let mut prev: Vec<Option<(usize, usize)>> = vec![None; nd];
            let mut done = vec![false; nd];
            best[from] = Some((0, 0));
            loop {
                let mut pick: Option<usize> = None;
                for d in 0..nd {
                    if !done[d] && best[d].is_some() && pick.is_none_or(|p| best[d] < best[p]) {
                        pick = Some(d);
                    }
                }
                let Some(u) = pick else { break };
                done[u] = true;
                let (cost, hops) = best[u].unwrap();
                for (n, m) in members.iter().enumerate() {
                    if !m.contains(&u) {
                        continue;
                    }
                    let mut sorted = m.clone();
                    sorted.sort_unstable();
                    for &v in &sorted {
                        if v == u || done[v] {
                            continue;
                        }
                        let cand = (cost + hop(n), hops + 1);
                        if best[v].is_none_or(|b| cand < b) {
                            best[v] = Some(cand);
                            prev[v] = Some((u, n));
                        }
                    }
                }
            }
            for to in 0..nd {
                if to == from || best[to].is_none() {
                    continue;
                }
                let (mut ds, mut ns) = (vec![to], Vec::new());
                let mut at = to;
                while let Some((p, n)) = prev[at] {
                    ds.push(p);
                    ns.push(n);
                    at = p;
                }
                ds.reverse();
                ns.reverse();
                row[to] = Some(SupplyPath { devices: ds, networks: ns });
            }
        }
        Supply { devices, networks, paths, modules: Vec::new(), global_model: Vec::new() }
    }
}

/// How many devices get a part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Parts {
    /// Every device gets a non-empty part.
    #[default]
    All,
    /// The objective also decides how many devices are used; unused ones are recorded.
    Auto,
}

/// How the split will run (chapter 10 of the instructions).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Every device advances in step; the result equals one device bit for bit. The split with the shortest
    /// step is taken.
    #[default]
    Exact,
    /// Every device advances by its own deadline and uses the newest values that arrived. A cut edge must be
    /// slow against the network's latency, a part must finish within its deadline, the traffic must fit the
    /// networks; among such splits the one with the smallest estimated error of cutting is taken.
    Realtime,
}

/// The matcher's settings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub parts: Parts,
    pub mode: Mode,
    /// Realtime mode: a cut edge needs `timescale_s >= latency_factor * the latency between the two devices`
    /// (REQ-SP-2); 10 by default.
    pub latency_factor: u64,
    /// Realtime mode: the deadline of one step of every device, in seconds; `None`: one over the fastest update
    /// rate of the units on the device (REQ-SP-5).
    pub deadline_s: Option<Ratio>,
    /// How the devices of a network share its bandwidth (REQ-MAP-7): per pair on a wired network and shared on
    /// a wireless one by default. The partition entries build the device graph with it.
    pub sharing: crate::device_graph::Sharing,
    /// The most power the communication may take, in watts (REQ-MAP-6): a split whose interfaces together need
    /// more is not taken (`E_INFEASIBLE_POWER` if none is left). `None`: no limit.
    pub power_budget_w: Option<Ratio>,
    /// When positive, the communication's power times this weight is added to the step time (synchronous mode, in
    /// seconds) or to the error estimate (realtime mode) before splits are compared. 0 by default.
    pub energy_weight: Ratio,
    /// The share of a device's memory a part may use, as `(numerator, denominator)`; 9/10 by default (REQ-SP-5).
    pub memory_share: (u64, u64),
    /// The most assignments, or choices of run ends per order, that are tried one by one.
    pub exhaustive_limit: u64,
    /// The most evaluations the improvement step may spend.
    pub refine_limit: u64,
    /// Also work out which decisions the devices and the capacities caused, by matching again without them
    /// (REQ-SP-8). Costs two more matchings.
    pub explain: bool,
    /// With `parts = all`: how far a device's compute may be from its share by speed, as a fraction of that share
    /// (`(numerator, denominator)`; one tenth by default).
    pub balance_tolerance: (u64, u64),
    /// Not a setting of a search: the split itself, as the device (its number in the supply) of every unit. The
    /// matcher then only works out what it would record about that split, or the rule it breaks
    /// ([`describe_assignment`]). For making a finished plan again (`dyne verify`); [`Settings::canonical`] leaves it
    /// out.
    pub given: Option<alloc::sync::Arc<Vec<usize>>>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { parts: Parts::All, mode: Mode::Exact, latency_factor: 10, deadline_s: None, sharing: crate::device_graph::Sharing { wired: crate::device_graph::Share::PerPair, wireless: crate::device_graph::Share::Shared }, power_budget_w: None, energy_weight: Ratio::ZERO, memory_share: (9, 10), exhaustive_limit: 20_000, refine_limit: 60_000, explain: true, balance_tolerance: (1, 10), given: None }
    }
}

/// A setting's value as an exact fraction: `"1/10"`, `"0.10"` or `"3"`.
fn fraction(key: &str, value: &str) -> Result<(u64, u64), SplitError> {
    let bad = || bad_input(&format!("settings.{key}"), format!("\"{value}\" is not a number such as 0.10 or 1/10"));
    let v = value.trim();
    if let Some((n, d)) = v.split_once('/') {
        let (n, d) = (n.trim().parse::<u64>().map_err(|_| bad())?, d.trim().parse::<u64>().map_err(|_| bad())?);
        if d == 0 {
            return Err(bad());
        }
        return Ok((n, d));
    }
    let (whole, frac) = v.split_once('.').unwrap_or((v, ""));
    if whole.is_empty() && frac.is_empty() || !whole.bytes().chain(frac.bytes()).all(|b| b.is_ascii_digit()) || frac.len() > 18 {
        return Err(bad());
    }
    let den = 10u64.pow(frac.len() as u32);
    let w: u64 = if whole.is_empty() { 0 } else { whole.parse().map_err(|_| bad())? };
    let f: u64 = if frac.is_empty() { 0 } else { frac.parse().map_err(|_| bad())? };
    let num = w.checked_mul(den).and_then(|x| x.checked_add(f)).ok_or_else(bad)?;
    let g = {
        let (mut a, mut b) = (num, den);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.max(1)
    };
    Ok((num / g, den / g))
}

/// A number of seconds, watts or the like, as a device map writes one: `0.10`, `1/10` or `1e-15`, kept exactly.
fn quantity(key: &str, value: &str) -> Result<Ratio, SplitError> {
    Ratio::parse(value).ok_or_else(|| bad_input(&format!("settings.{key}"), format!("\"{value}\" is not a number such as 0.10, 1/10 or 1e-6")))
}

impl Settings {
    /// Sets one setting from text, as a command line or a configuration file gives it: `parts` (`all` or `auto`),
    /// `mode` (`exact` or `realtime`), `balance_tolerance`, `memory_share` and `deadline_s` (a number such as
    /// `0.10` or `1/10`, kept exactly; `deadline_s`, `power_budget_w` and `energy_weight` also `1e-6`; `deadline_s` also `none`), `power_budget_w` (watts, or `none`), `energy_weight`, `latency_factor` (a whole number), `sharing`
    /// (`wired=pair|shared,wireless=pair|shared`). An unknown
    /// key or a value that cannot be read is `E_BAD_INPUT`.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), SplitError> {
        match key {
            "parts" => {
                self.parts = match value.trim() {
                    "all" => Parts::All,
                    "auto" => Parts::Auto,
                    _ => return Err(bad_input("settings.parts", format!("\"{value}\" is neither all nor auto"))),
                }
            }
            "mode" => {
                self.mode = match value.trim() {
                    "exact" => Mode::Exact,
                    "realtime" => Mode::Realtime,
                    _ => return Err(bad_input("settings.mode", format!("\"{value}\" is neither exact nor realtime"))),
                }
            }
            "deadline_s" => {
                self.deadline_s = if value.trim() == "none" {
                    None
                } else {
                    let t = quantity(key, value)?;
                    if t.is_zero() {
                        return Err(bad_input("settings.deadline_s", "the deadline must be positive".to_string()));
                    }
                    Some(t)
                }
            }
            "sharing" => self.sharing = crate::device_graph::Sharing::parse(value)?,
            "power_budget_w" => {
                self.power_budget_w = if value.trim() == "none" {
                    None
                } else {
                    Some(quantity(key, value)?)
                }
            }
            "energy_weight" => self.energy_weight = quantity(key, value)?,
            "latency_factor" => self.latency_factor = value.trim().parse().map_err(|_| bad_input("settings.latency_factor", format!("\"{value}\" is not a whole number")))?,
            "balance_tolerance" => self.balance_tolerance = fraction(key, value)?,
            "memory_share" => self.memory_share = fraction(key, value)?,
            _ => return Err(bad_input(&format!("settings.{key}"), "no such setting".to_string())),
        }
        Ok(())
    }

    /// The settings [`Settings::canonical`] wrote as `text`. `E_BAD_INPUT` for anything else.
    #[cfg(feature = "std")]
    pub fn from_canonical(text: &str) -> Result<Settings, SplitError> {
        use crate::json::Value;
        let bad = |why: &str| bad_input("settings", why.to_string());
        let Ok(Value::Obj(items)) = crate::json::parse(text) else {
            return Err(bad("an object with the settings of a split is expected"));
        };
        let mut s = Settings::default();
        for (key, value) in items.iter() {
            match (key.as_str(), value) {
                ("exhaustive_limit", v) => s.exhaustive_limit = v.as_u64().ok_or_else(|| bad("exhaustive_limit is a whole number"))?,
                ("refine_limit", v) => s.refine_limit = v.as_u64().ok_or_else(|| bad("refine_limit is a whole number"))?,
                (k, v) if v.is_null() => s.set(k, "none")?,
                (k, v) => match (v.as_str(), v.as_u64()) {
                    (Some(t), _) => s.set(k, t)?,
                    (_, Some(n)) => s.set(k, &n.to_string())?,
                    _ => return Err(bad("a setting is a text or a whole number")),
                },
            }
        }
        Ok(s)
    }

    /// The settings as canonical text, for the plan's `config_sha256`.
    pub fn canonical(&self) -> String {
        // the realtime settings appear only when they are not the defaults of synchronous mode, so that the text of
        // a split for the synchronous mode stays what it was
        let mut realtime = String::new();
        if self.mode == Mode::Realtime || self.deadline_s.is_some() || self.latency_factor != 10 {
            realtime = format!(",\"deadline_s\":{},\"latency_factor\":{}", self.deadline_s.map_or("null".to_string(), |d| format!("\"{}\"", d.text())), self.latency_factor);
        }
        if self.power_budget_w.is_some() || !self.energy_weight.is_zero() {
            realtime.push_str(&format!(
                ",\"energy_weight\":\"{}\",\"power_budget_w\":{}",
                self.energy_weight.text(),
                self.power_budget_w.map_or("null".to_string(), |b| format!("\"{}\"", b.text()))
            ));
        }
        if self.sharing != crate::device_graph::Sharing::default() {
            realtime.push_str(&format!(",\"sharing\":\"{}\"", self.sharing.canonical()));
        }
        format!(
            "{{\"balance_tolerance\":\"{}/{}\",\"exhaustive_limit\":{},\"memory_share\":\"{}/{}\",\"mode\":\"{}\",\"parts\":\"{}\",\"refine_limit\":{}{}}}",
            self.balance_tolerance.0,
            self.balance_tolerance.1,
            self.exhaustive_limit,
            self.memory_share.0,
            self.memory_share.1,
            match self.mode {
                Mode::Exact => "exact",
                Mode::Realtime => "realtime",
            },
            match self.parts {
                Parts::All => "all",
                Parts::Auto => "auto",
            },
            self.refine_limit,
            realtime
        )
    }
}

/// The matcher's failures are the crate's structured errors ([`crate::error::SplitError`]).
pub type MatchError = SplitError;

fn bad_input(place: &str, reason: String) -> SplitError {
    SplitError::bad_input(place, reason)
}

/// The objective of an assignment, smaller is better, compared field by field in this order.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Objective {
    /// With `parts = all`: 0 when every device's compute is within the balance tolerance of its share by speed;
    /// otherwise the largest relative deviation, in parts per 10^9 (rounded down). Always 0 with `parts = auto`.
    /// A split within the tolerance comes before any split outside it.
    pub excess: u128,
    /// Empty when `excess` is 0. Otherwise every used device's relative deviation from its share (parts per
    /// 10^9), largest first: when no split is within the tolerance, whatever the reason, the split whose list is
    /// smallest, compared entry by entry, is taken (the largest deviation first, then the second largest, ...).
    pub deviations: Vec<u128>,
    /// 0 unless the setting `energy_weight` is positive. Then: the step time in attoseconds (synchronous mode) or the
    /// error estimate (realtime mode, as `e_cut`) plus the weight times the communication's power, which is what
    /// the splits are compared by; rounded to that unit.
    pub weighted: u128,
    /// Realtime mode: the estimated error of cutting, the sum over the cut edges of `strength * latency /
    /// timescale_s` with the latency between the two devices in nanoseconds; 64.64 fixed point. 0 in synchronous mode.
    pub e_cut: u128,
    /// The estimated step time `T`, exactly.
    pub t_exact: StepTime,
    /// `T` in attoseconds, rounded down; for showing, it decides nothing that `t_exact` has not decided.
    pub t_as: u128,
    /// First tie rule: the sum over the cut edges of `strength * bytes`, or of `strength` alone for an edge of a
    /// field solved by iteration; 64.64 fixed point.
    pub cut_strength_bytes: u128,
    /// Second tie rule: bytes per step between devices (both directions of every interface).
    pub bytes: u64,
    /// Third tie rule: the largest relative deviation of a device's compute from its share by speed, in parts
    /// per 10^9.
    pub deviation: u128,
    /// After the third tie rule, when units and devices have positions: the sum of the distances from every
    /// unit to its device, in micrometres. 0 without positions.
    pub distance: u128,
    /// The exchanges that follow one another within a step: for fields computed one after the other (the layers
    /// of a network), the most cut links between fields on any path through them, at least 1. The latency in
    /// `T` counts this many times. It decides nothing by itself (it is already in `T`); it is the plan's `rounds`.
    pub rounds: u64,
}

/// `a * b` as 256 bits (high, low).
fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    const M: u128 = (1 << 64) - 1;
    let (a1, a0) = (a >> 64, a & M);
    let (b1, b0) = (b >> 64, b & M);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & M) + (p10 & M);
    (p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64), (p00 & M) | ((mid & M) << 64))
}

/// The sum of two 256-bit numbers (saturating; the numbers here stay far below the limit).
fn add_wide(x: (u128, u128), y: (u128, u128)) -> (u128, u128) {
    let (lo, carry) = x.1.overflowing_add(y.1);
    (x.0.saturating_add(y.0).saturating_add(carry as u128), lo)
}

/// One part: the units of one device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartInfo {
    pub id: usize,
    /// The device (an index into [`Supply::devices`]).
    pub device: usize,
    /// Its units as inclusive ranges of consecutive numbers.
    pub units: Vec<(usize, usize)>,
    /// Bytes of its units plus the copies of other parts' values it holds.
    pub memory_bytes: u64,
    /// Operations per step.
    pub compute: u64,
    /// Its share of the step time in attoseconds: compute, transfers, largest latency.
    pub compute_as: u128,
    pub transfer_as: u128,
    pub latency_as: u128,
}

/// One direction of an interface.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Direction {
    /// The units whose values go this way, in increasing order, each once.
    pub units: Vec<usize>,
    /// Bytes of one exchange this way: a flux per cut face that this side owns, plus a value per distinct unit
    /// whose value the other side needs (the owner's units on its own faces are not sent).
    pub bytes: u64,
    /// The units on the other side that read those values, in increasing order, and the bytes their own values
    /// would take if the dependence turned round (a flow that reverses): one value per reading unit.
    pub readers: Vec<usize>,
    pub reader_bytes: u64,
    /// The farthest a sent unit lies behind the border, in units (the halo width the receiver needs).
    pub halo_width: u32,
    /// Steps between exchanges this way.
    pub period_steps: u64,
    /// The exchange happens at the steps `s` with `s % period_steps == phase_steps`: 0 when the sending units are
    /// updated no more often than the receiving ones, `period_steps - 1` when a faster unit feeds a slower one
    /// (the slower one reads in the last step of its period).
    pub phase_steps: u64,
}

/// One interface: two parts that exchange values, `a < b`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceInfo {
    pub id: usize,
    pub a: usize,
    pub b: usize,
    /// `Flux` if a flux edge is cut here, else `Info`.
    pub kind: Kind,
    /// The part that computes the shared flux (the lower-numbered one), for a flux interface.
    pub owner: Option<usize>,
    /// Interface variables: for a flux interface the cut faces (pairs of units joined by a cut flux edge, counted
    /// once whichever way the edges point); otherwise the values exchanged.
    pub variables: u64,
    pub a_to_b: Direction,
    pub b_to_a: Direction,
    /// The fastest update rate among the units on the interface.
    pub rate_hz: Ratio,
    /// What the interface carries on average, both directions together: a value that units of different rates
    /// exchange counts at the slower one's rate.
    pub bytes_per_second: Ratio,
    /// The devices passed, both ends included, and the networks used.
    pub link: Vec<usize>,
    pub networks: Vec<usize>,
    /// The fields whose units exchange here (indices into [`Demand::fields`]), increasing.
    pub fields: Vec<usize>,
    /// Steps between exchanges for every pair of fields that crosses here: `(field of the sending unit, field
    /// of the receiving unit, period)`, field indices, both directions together, in increasing order.
    pub field_periods: Vec<(usize, usize, u64)>,
    /// Whether a field on this interface is solved iteratively.
    pub iterative: bool,
    /// The cut edges: count, sum of `strength * bytes` (64.64 fixed point), smallest and largest strength.
    pub cut_edges: u64,
    pub cut_strength_bytes: u128,
    pub strength_min: Ratio,
    pub strength_max: Ratio,
    /// Among the cut edges that carry a coefficient factor: the smallest and largest factor.
    pub factor_range: Option<(Ratio, Ratio)>,
    /// The smallest time scale of a cut edge, in seconds; `None` when all are without one.
    pub timescale_min: Option<Ratio>,
    /// Among the cut edges that carry a base strength: the smallest and largest.
    pub base_range: Option<(Ratio, Ratio)>,
}

impl InterfaceInfo {
    /// Bytes of one exchange, both directions.
    pub fn bytes(&self) -> u64 {
        self.a_to_b.bytes + self.b_to_a.bytes
    }
}

/// The load of one network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkLoad {
    pub network: usize,
    /// Bits per second that pass it.
    pub load_bps: Ratio,
    pub capacity_bps: u64,
}

/// A candidate the matcher did not choose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alternative {
    pub label: String,
    pub objective: Objective,
    pub reason: String,
}

/// The result of [`match_split`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matching {
    /// `device[u]`: the device of unit `u`.
    pub device: Vec<usize>,
    /// `part[u]`: the part of unit `u`.
    pub part: Vec<usize>,
    pub parts: Vec<PartInfo>,
    pub interfaces: Vec<InterfaceInfo>,
    pub networks: Vec<NetworkLoad>,
    pub objective: Objective,
    /// How the chosen candidate was built.
    pub label: String,
    /// Up to three candidates that lost, best first.
    pub alternatives: Vec<Alternative>,
    /// Devices without a part (`parts = auto`).
    pub unused_devices: Vec<usize>,
    /// Those of `unused_devices` that no network joins to the devices in use.
    pub unreachable_devices: Vec<usize>,
    /// Those of `unused_devices` that the mandatory rules leave without a unit: no unit is allowed on them (the
    /// cloud rule, REQ-MAP-10), or every split tried that keeps the rules leaves them empty.
    pub ruled_out_devices: Vec<usize>,
    /// The devices that would be alive for this model but compute in another number format than the ones used
    /// ([`match_one_format`]), in increasing order.
    pub other_format_devices: Vec<usize>,
    /// With `parts = auto`: why splits over other numbers of devices were not possible, one entry per rule that
    /// stood in the way: the error's code, its message and its details as (name, value in JSON).
    pub refused: Vec<(String, String, Vec<(String, String)>)>,
    /// The fields that reach everywhere in one step and are split over two or more parts.
    pub global_fields: Vec<usize>,
    /// The denominator of [`Objective::t_exact`] where all splits have one in common ([`StepTime::Common`]), else 0.
    pub t_denominator: u128,
    /// The balance tolerance that was in force (`parts = all`), as (numerator, denominator); `None` with
    /// `parts = auto`.
    pub balance_tolerance: Option<(u64, u64)>,
    /// The step rate: the fastest update rate of any unit.
    pub step_rate_hz: Ratio,
    /// One-way couplings between fields, as `(first, then)` pairs of field indices (REQ-SP-9).
    pub order: Vec<(usize, usize)>,
    /// With identical devices on one fully connected wired network the split would have been different
    /// (`None`: not worked out).
    pub device_dependent: Option<bool>,
    /// Without the memory limits the split would have been different (`None`: not worked out).
    pub capacity_dependent: Option<bool>,
}

const AS_PER_S: u128 = 1_000_000_000_000_000_000;
const AS_PER_NS: u128 = 1_000_000_000;

/// The time to send `bytes` over `capacity_bps`, in attoseconds, rounded down.
fn transfer_as(bytes: u64, capacity_bps: u64) -> u128 {
    if capacity_bps == 0 {
        return u128::MAX / 4;
    }
    (bytes as u128 * 8).saturating_mul(AS_PER_S) / capacity_bps as u128
}

struct Ctx<'a> {
    demand: &'a Demand,
    supply: &'a Supply,
    /// devices that may get units (in increasing order)
    used: Vec<usize>,
    /// [`hop_cost`] between the devices in use, `hops[i * used.len() + k]` for `used[i]` and `used[k]`, and every
    /// device's place in `used`
    hops: Vec<u128>,
    place_in_used: Vec<usize>,
    all_used: bool,
    mem_limit: Vec<u64>,
    /// block of every unit, and every block's units
    block_of: Vec<usize>,
    blocks: Lists,
    /// a block's compute per `interval_lcm` steps: every unit's compute times how often it is updated in them
    block_compute: Vec<u128>,
    block_memory: Vec<u64>,
    /// what the block's own values that are held for a time need at most at one time (not in `block_memory`)
    block_held: Vec<u64>,
    /// `held_start[u]..held_start[u + 1]`: unit `u`'s rows in `Demand::held`; when each unit's values are held
    /// ([`memory::Spans`]); one more than the last position. Empty and 0 when nothing is held for a time.
    held_start: Vec<usize>,
    spans: memory::Spans,
    /// `sends_start[u]..sends_start[u + 1]`: unit `u`'s entries in `Demand::sends`; empty without any
    sends_start: Vec<usize>,
    positions: usize,
    /// per device: it computes in 32-bit floating point and the values are in the devices' formats; empty when no two do
    single: Vec<bool>,
    /// a block's memory with all the shared weights it uses: what a device needs that holds only this block
    block_alone: Vec<u64>,
    /// the shared weights: their bytes and the blocks that use them, in increasing order
    shared: Vec<(u64, Vec<usize>)>,
    /// the balance tolerance in force (`parts = all`), as (numerator, denominator)
    balance: Option<(u128, u128)>,
    /// the common denominator of `T` (0: none within 128 bits, and the three after it are not used), and what one unit of each term is worth over it: one unit of a device's
    /// compute per `interval_lcm` steps, one byte per `interval_lcm` steps on a network, one nanosecond
    t_den: u128,
    den_comp: Vec<u128>,
    den_net: Vec<u128>,
    den_ns: u128,
    /// the candidate builders size parts by the number of units instead of by compute while this is set
    by_count: core::cell::Cell<bool>,
    /// the first tie rule's weight of every edge
    edge_tie: Costs,
    /// for a flux edge: 1 when the opposite flux edge exists too (a face read from both sides), 2 when it does
    /// not (a face read from one side only); 0 for any other edge
    edge_face: Vec<u8>,
    /// the device a block is fixed to, the sensors it needs, and, for a block with sensors, the devices that
    /// may read them for it (in its units' zones, or the nearest ones; REQ-MAP-9), in increasing order
    block_pin: Vec<Option<usize>>,
    /// (both only for the blocks that have sensors)
    block_sensors: BTreeMap<usize, Vec<String>>,
    block_devices: BTreeMap<usize, Vec<usize>>,
    /// for a cloud device: the latency in nanoseconds of the way to the nearest device that is not in the
    /// cloud, in use or not (0 for any other device); and for every block the longest such latency it tolerates: the smallest
    /// `timescale_s / latency_factor` over all edges of its units, cut or not
    cloud_lat: Vec<u128>,
    /// (empty without a cloud device)
    block_tolerates: Vec<u128>,
    /// for a group that alone is too much for some device in use (its memory; in realtime mode without a stated
    /// deadline, its compute per second): the devices that can take it, in increasing order. A group that no
    /// device can take is not here, so that the evaluation names the rule it breaks.
    block_fits: BTreeMap<usize, Vec<usize>>,
    /// fields computed one after the other: the links `(before, after)` between them, the fields in an order
    /// that follows the links, and for every edge the link it belongs to (`u32::MAX`: none). Empty without such
    /// links or when they form a cycle.
    links: Vec<(usize, usize)>,
    link_order: Vec<usize>,
    edge_link: Vec<u32>,
    /// when units and devices have positions: for every block and device, the sum of the distances from the
    /// block's units to the device in micrometres, row-major over all devices
    block_dist: Option<Vec<u128>>,
    /// what the first placement goes by where some units or devices have only a zone: the same with 0 between a unit
    /// and a device of its zone and [`OTHER_ZONE`] to any other. `None`: it goes by `block_dist`
    block_place: Option<Vec<u128>>,
    /// undirected neighbours between blocks
    block_nb: Lists,
    /// the block every edge's target is in: what the evaluation reads for every edge, kept apart from the edges
    /// themselves, which it reads only where an edge is cut
    edge_block: Vec<u32>,
    /// every block's neighbours by its outgoing edges, each once, with what cutting the edges to it costs the
    /// halving (bytes, or in realtime mode their weight in the error estimate): `near_start[b]..near_start[b + 1]`
    near_start: Vec<usize>,
    near: Vec<u32>,
    near_cost: Costs,
    /// units whose edges all carry the same bytes, at the same period, between the same two fields, and none a
    /// shared flux, outside realtime mode: the evaluation then reads no edge record but the first
    alike: Vec<bool>,
    /// `edge_start[u]..edge_start[u + 1]`: the edges whose source is unit `u` (edges are sorted by src)
    edge_start: Vec<usize>,
    limit: u64,
    /// what devices' sensors say about the units' places ([`Demand::deliveries`]): the block, the device of the sensor,
    /// the bytes of one reading, and the steps between two
    deliveries: Vec<(usize, usize, u64, u64)>,
    /// every unit's update interval in steps, and the least common multiple of them all
    interval: Vec<u64>,
    interval_lcm: u64,
    /// the step rate: the fastest update rate of any unit
    step_rate: Ratio,
    /// realtime mode, its deadline setting, and for every edge: the weight of the error estimate (strength over
    /// time scale, 64.64 fixed point) and the longest latency in nanoseconds over which it may be cut
    realtime: bool,
    deadline: Option<Ratio>,
    /// joules per bit on the path between two devices, in units of 2^-96, row-major; the power budget in the
    /// same units of watts, and the energy weight as 64.64 fixed point
    pair_energy: Vec<u128>,
    power_budget: Option<(u128, Ratio)>,
    energy_weight: u128,
    edge_e: Vec<u128>,
    edge_max_lat: Vec<u128>,
    /// the latency of the path between two devices in nanoseconds, row-major (0 without a path)
    pair_lat: Vec<u128>,
    evals: core::cell::Cell<u64>,
    /// what trying every choice of run ends gave for an order of the groups and an order of the devices
    #[allow(clippy::type_complexity)]
    runs_memo: core::cell::RefCell<BTreeMap<(Vec<usize>, Vec<usize>), Option<(Vec<usize>, Objective)>>>,
    /// the assignments the candidate builders evaluated, with their objectives (see [`Ctx::key_once`])
    evaluated: core::cell::RefCell<BTreeMap<Vec<u32>, Option<Objective>>>,
    /// storage of the evaluation, empty between evaluations
    exchanged: core::cell::RefCell<Exchanged>,
    /// the failure of the assignment that kept the most rules, in the rules' order (see [`rule_rank`])
    furthest: core::cell::RefCell<Option<(u8, MatchError)>>,
}

/// One number per item, stored once while all are the same.
#[derive(Default)]
struct Costs {
    len: usize,
    same: u128,
    /// empty while all are `same`
    each: Vec<u128>,
}

impl Costs {
    fn push(&mut self, x: u128) {
        if self.len == 0 {
            self.same = x;
        }
        if !self.each.is_empty() || x != self.same {
            self.each.resize(self.len, self.same);
            self.each.push(x);
        }
        self.len += 1;
    }

    fn get(&self, i: usize) -> u128 {
        self.each.get(i).copied().unwrap_or(self.same)
    }
}

impl FromIterator<u128> for Costs {
    fn from_iter<I: IntoIterator<Item = u128>>(items: I) -> Costs {
        let mut c = Costs::default();
        items.into_iter().for_each(|x| c.push(x));
        c
    }
}

/// What pairs of devices exchange under one assignment, both directions together: only the pairs that exchange
/// something are listed, so that a map of many devices costs what the model needs, not the square of the map. Kept
/// between evaluations for its storage.
#[derive(Default)]
struct Exchanged {
    /// for every pair of devices, row-major with the lower number first: 1 + its place in `pairs`, 0 for none
    place: Vec<u32>,
    pairs: Vec<ExchangedPair>,
}

#[derive(Clone, Copy)]
struct ExchangedPair {
    a: usize,
    b: usize,
    /// bytes of one exchange
    bytes: u64,
    /// bytes per `interval_lcm` steps
    rated: u128,
}

impl Exchanged {
    fn add(&mut self, nd: usize, from: usize, to: usize, bytes: u64, rated: u128) {
        let (a, b) = (from.min(to), from.max(to));
        let slot = &mut self.place[a * nd + b];
        if *slot == 0 {
            self.pairs.push(ExchangedPair { a, b, bytes: 0, rated: 0 });
            *slot = self.pairs.len() as u32;
        }
        let p = &mut self.pairs[*slot as usize - 1];
        p.bytes += bytes;
        p.rated += rated;
    }

    fn clear(&mut self, nd: usize) {
        for p in &self.pairs {
            self.place[p.a * nd + p.b] = 0;
        }
        self.pairs.clear();
    }
}

struct Eval {
    objective: Objective,
    /// bytes each device needs room for
    memory: Vec<u64>,
    comp_as: Vec<u128>,
    transfer_as: Vec<u128>,
    latency_as: Vec<u128>,
}

impl<'a> Ctx<'a> {
    /// [`hop_cost`] between two devices in use.
    fn hop(&self, a: usize, b: usize) -> u128 {
        self.hops[self.place_in_used[a] * self.used.len() + self.place_in_used[b]]
    }

    fn allowed(&self, block: usize, dev: usize) -> bool {
        // a group that only some devices can hold, or finish in time, goes to one of those
        self.may_hold(block, dev) && self.block_fits.get(&block).is_none_or(|devs| devs.binary_search(&dev).is_ok())
    }

    /// [`Self::allowed`] but for the device's size and speed: the fixed device, the sensors and the cloud.
    fn may_hold(&self, block: usize, dev: usize) -> bool {
        if self.block_pin[block].is_some_and(|p| p != dev) {
            return false;
        }
        // the cloud: only what is slow against the way there (REQ-MAP-10)
        if self.cloud_lat[dev] > self.tolerates(block) {
            return false;
        }
        match self.block_devices.get(&block) {
            Some(devs) => devs.binary_search(&dev).is_ok(),
            None => true,
        }
    }

    fn tolerates(&self, block: usize) -> u128 {
        self.block_tolerates.get(block).copied().unwrap_or(u128::MAX)
    }

    /// A block's own memory: what is there all the time, and the most of the rest at one time.
    fn memory_of(&self, b: usize) -> u64 {
        self.block_memory[b].saturating_add(self.block_held[b])
    }

    /// What a block weighs when the candidate builders size the parts: its compute, or its number of units.
    fn size(&self, b: usize) -> u128 {
        if self.by_count.get() {
            self.blocks[b].len() as u128
        } else {
            self.block_compute[b]
        }
    }

    /// Moves every block that may not be where `assign` puts it (a fixed unit, a sensor the device lacks) to the
    /// device it is fixed to, or else to the lowest-numbered used device that may hold it.
    fn repair(&self, assign: &mut [usize]) {
        for b in 0..assign.len() {
            if !self.allowed(b, assign[b]) {
                if let Some(d) = self.block_pin[b].filter(|d| self.used.contains(d)).or_else(|| self.used.iter().copied().find(|&d| self.allowed(b, d))) {
                    assign[b] = d;
                }
            }
        }
    }

    /// Whether cut edge `i`, from a unit on side `from` to a unit on side `to` (devices or parts, numbered alike),
    /// stands for a flux that `from` computes and sends (REQ-SP-3, section 9.1 of the instructions).
    fn sends_flux(&self, i: usize, from: usize, to: usize) -> bool {
        let src = self.demand.edges.src(i);
        if !self.demand.fields[self.demand.units[src].field].flux_form {
            return false;
        }
        match self.edge_face[i] {
            1 => from < to,
            2 => true,
            _ => false,
        }
    }

    /// The objective of the assignment `dev_of_block`, or `None` if it breaks a hard rule.
    fn eval(&self, dev_of_block: &[usize]) -> Option<Eval> {
        match self.eval_why(dev_of_block) {
            Ok(e) => Some(e),
            Err(e) => {
                // keep the failure of the assignment that got furthest through the rules, the first such
                let rank = rule_rank(e.code);
                let mut far = self.furthest.borrow_mut();
                if far.as_ref().is_none_or(|(r, _)| rank > *r) {
                    *far = Some((rank, e));
                }
                None
            }
        }
    }

    /// Every used device must get a part, and device `d` gets none.
    fn no_unit_for(&self, d: usize) -> MatchError {
        let mut e = bad_input("settings.parts", format!("device {} would get no unit although every device must get a part", self.supply.devices[d].id));
        if let crate::error::Json::Object(details) = &mut e.details {
            details.insert("empty_device".to_string(), crate::error::Json::UInt(d as u64));
        }
        e
    }

    /// What `bytes` of the graph's values take from device `a` to device `b` ([`Demand::values_in_device_format`]).
    fn wire(&self, bytes: u64, a: usize, b: usize) -> u64 {
        sent_bytes(bytes, self.single.get(a) == Some(&true) && self.single.get(b) == Some(&true))
    }

    /// The first tie rule's figure of cut edge `i` between two devices: strength times bytes sent.
    fn tie(&self, i: usize, a: usize, b: usize) -> u128 {
        let full = self.edge_tie.get(i);
        if self.single.is_empty() {
            return full;
        }
        let e = self.demand.edges.get(i);
        let iterative = [e.src, e.dst].iter().any(|&u| self.demand.fields[self.demand.units[u].field].iterative);
        if iterative || self.wire(e.bytes, a, b) == e.bytes { full } else { full / 2 }
    }

    /// Adds what unit `src` on device `ds` sends to the devices in `seen` (device, bytes, steps between
    /// exchanges): to the bytes per pair of devices, to their rate, and to the receivers' memory.
    fn count_sent(&self, src: usize, ds: usize, dev_of_block: &[usize], seen: &mut [(usize, u64, u64)], exchanged: &mut Exchanged, mem: &mut memory::Memory) {
        let nd = self.supply.devices.len();
        // a unit with a list of what it sends: every entry once to each device with a reader of it
        let own = if self.sends_start.is_empty() || seen.is_empty() { &[][..] } else { &self.demand.sends[self.sends_start[src]..self.sends_start[src + 1]] };
        if !own.is_empty() {
            if self.demand.received_in_units {
                for (dd, b, _) in seen.iter() {
                    self.receive(mem, src, *dd, self.wire(*b, ds, *dd));
                }
            }
            for x in seen.iter_mut() {
                x.1 = 0;
            }
            // of what each device gets, the bytes that it does not keep
            let mut passing: Vec<u64> = vec![0; seen.len()];
            let mut to: Vec<usize> = Vec::new(); // the places in `seen` this entry goes to
            for x in own {
                // one reader only, as every gradient term has: no list is needed
                if let [(a, b)] = x.readers[..] {
                    if a == b {
                        if let Some(k) = seen.iter().position(|y| y.0 == dev_of_block[self.block_of[a]]) {
                            seen[k].1 += x.bytes;
                            passing[k] += x.passing;
                        }
                        continue;
                    }
                }
                to.clear();
                for u in x.readers.iter().flat_map(|&(a, b)| a..=b) {
                    let d = dev_of_block[self.block_of[u]];
                    if d != ds {
                        if let Some(k) = seen.iter().position(|y| y.0 == d) {
                            if !to.contains(&k) {
                                to.push(k);
                                if to.len() == seen.len() {
                                    break;
                                }
                            }
                        }
                    }
                }
                for &k in &to {
                    seen[k].1 += x.bytes;
                    passing[k] += x.passing;
                }
            }
            if !self.demand.received_in_units {
                for ((dd, b, _), p) in seen.iter().zip(&passing) {
                    self.receive(mem, src, *dd, self.wire(*b - p, ds, *dd));
                    mem.pass(*dd, self.wire(*p, ds, *dd));
                }
            }
        }
        for (dd, b, p) in seen.iter() {
            let b = self.wire(*b, ds, *dd);
            exchanged.add(nd, ds, *dd, b, b as u128 * (self.interval_lcm / *p) as u128);
            if own.is_empty() {
                self.receive(mem, src, *dd, b);
            }
        }
    }

    /// Device `d` needs room for `bytes` that unit `src` sends it.
    fn receive(&self, mem: &mut memory::Memory, src: usize, d: usize, bytes: u64) {
        if self.is_module(d) {
            return; // it arrives in the module's own message area
        }
        match self.spans.of_unit(src) {
            Some(k) => mem.hold_over(d, bytes, k, &self.spans),
            None => mem.keep(d, bytes),
        }
    }

    /// Whether the part on device `d` is a module, whose memory is limited by its number of units alone.
    fn is_module(&self, d: usize) -> bool {
        self.supply.modules.get(d).is_some_and(Option::is_some)
    }

    /// Unit `u`'s rows in `Demand::held`.
    fn held_by(&self, u: usize) -> &[DemandHeld] {
        if self.held_start.is_empty() {
            return &[];
        }
        &self.demand.held[self.held_start[u]..self.held_start[u + 1]]
    }

    fn eval_why(&self, dev_of_block: &[usize]) -> Result<Eval, MatchError> {
        self.evals.set(self.evals.get() + 1);
        let mut exchanged = self.exchanged.borrow_mut();
        let result = self.eval_with(dev_of_block, &mut exchanged);
        exchanged.clear(self.supply.devices.len());
        result
    }

    fn eval_with(&self, dev_of_block: &[usize], exchanged: &mut Exchanged) -> Result<Eval, MatchError> {
        let nd = self.supply.devices.len();
        let s = self.supply;
        let mut comp = vec![0u128; nd];
        let mut mem = memory::Memory::new(nd, self.positions);
        let mut count = vec![0usize; nd];
        for (b, &d) in dev_of_block.iter().enumerate() {
            comp[d] = comp[d].saturating_add(self.block_compute[b]);
            mem.keep(d, self.block_memory[b]);
            count[d] += 1;
        }
        if self.all_used {
            if let Some(&d) = self.used.iter().find(|&&d| count[d] == 0) {
                return Err(self.no_unit_for(d));
            }
        }
        for (i, h) in self.demand.held.iter().enumerate() {
            mem.hold_over(dev_of_block[self.block_of[h.unit]], h.bytes, self.spans.of_row(i), &self.spans);
        }
        // shared weights: once on every device that has a unit using them
        for (bytes, users) in &self.shared {
            let mut has = vec![false; nd];
            for &b in users {
                let d = dev_of_block[b];
                if !has[d] {
                    has[d] = true;
                    mem.keep(d, *bytes);
                }
            }
        }
        // values sent: each unit once to every other device that reads it
        let mut cut_sb: u128 = 0;
        // which links between fields computed one after the other are cut
        let mut link_cut: Vec<bool> = vec![false; self.links.len()];
        // realtime mode: the error estimate, and the first cut edge that is too fast for its latency
        let mut e_cut: u128 = 0;
        let mut late: Option<usize> = None;
        let edges = &self.demand.edges;
        // (receiving device, bytes, steps between exchanges)
        let mut seen: Vec<(usize, u64, u64)> = Vec::new();
        for src in 0..self.block_of.len() {
            let ds = dev_of_block[self.block_of[src]];
            seen.clear();
            let own = self.edge_start[src]..self.edge_start[src + 1];
            if self.alike[src] {
                // all edges carry the same and differ in strength at most: the first one tells the rest
                let first = own.start;
                for i in own {
                    let dd = dev_of_block[self.edge_block[i] as usize];
                    if dd != ds {
                        cut_sb = cut_sb.saturating_add(self.tie(i, ds, dd));
                        if !seen.iter().any(|x| x.0 == dd) {
                            seen.push((dd, edges.what(first).bytes, self.interval[src].max(self.interval[edges.dst(first)])));
                        }
                    }
                }
                if let (false, Some(&k)) = (seen.is_empty(), self.edge_link.get(first)) {
                    if k != u32::MAX {
                        link_cut[k as usize] = true;
                    }
                }
                self.count_sent(src, ds, dev_of_block, &mut seen, exchanged, &mut mem);
                continue;
            }
            for i in own {
                let dd = dev_of_block[self.edge_block[i] as usize];
                if dd != ds {
                    let e = &edges.get(i);
                    cut_sb = cut_sb.saturating_add(self.tie(i, ds, dd));
                    if let Some(&k) = self.edge_link.get(i) {
                        if k != u32::MAX {
                            link_cut[k as usize] = true;
                        }
                    }
                    if self.realtime {
                        let lat = self.pair_lat[ds * nd + dd];
                        if lat > self.edge_max_lat[i] && late.is_none() {
                            late = Some(i);
                        }
                        e_cut = e_cut.saturating_add(self.edge_e[i].saturating_mul(lat));
                    }
                    let period = self.interval[src].max(self.interval[e.dst]);
                    // a cut face carries one flux, sent by its owner: the lower-numbered side when both sides
                    // read the face, the reading side's source otherwise. The owner's own value is not sent for
                    // it; the other side's value goes to the owner as any value does (below).
                    if self.sends_flux(i, ds, dd) {
                        let bytes = self.wire(e.bytes, ds, dd);
                        exchanged.add(nd, ds, dd, bytes, bytes as u128 * (self.interval_lcm / period) as u128);
                        self.receive(&mut mem, src, dd, bytes);
                        continue;
                    }
                    match seen.iter_mut().find(|(d, _, _)| *d == dd) {
                        Some((_, b, p)) => {
                            *b = (*b).max(e.bytes);
                            *p = gcd(*p as u128, period as u128) as u64;
                        }
                        None => seen.push((dd, e.bytes, period)),
                    }
                }
            }
            self.count_sent(src, ds, dev_of_block, &mut seen, exchanged, &mut mem);
        }
        // what a sensor says about a place goes to the device that computes it, if that is another one. (A device that is
        // lost says nothing; the units' `memory` counts what they read.)
        for &(b, from, bytes, every) in &self.deliveries {
            let to = dev_of_block[b];
            if to != from && (s.devices[from].alive || s.paths[from][to].is_some()) {
                exchanged.add(nd, from, to, bytes, bytes as u128 * (self.interval_lcm / every) as u128);
            }
        }
        let mem: Vec<u64> = (0..nd).map(|d| mem.most_with(d, &self.spans)).collect();
        for &d in &self.used {
            if mem[d] > self.mem_limit[d] {
                return Err(SplitError::infeasible_memory(mem[d], self.mem_limit[d]));
            }
        }
        if self.realtime {
            // every device finishes its step within its deadline (REQ-SP-5): the compute of its units, each
            // weighted by its rate over the fastest rate on the device, over the device's speed
            let step = self.step_rate;
            for &d in &self.used {
                if count[d] == 0 {
                    continue;
                }
                let f = s.devices[d].flops.max(1) as u128;
                let per_second = mul_wide(comp[d], step.num());
                let ok = match self.deadline {
                    None => per_second <= mul_wide(f * self.interval_lcm as u128, step.den()),
                    Some(_) => false,
                };
                if ok {
                    continue;
                }
                // the fastest rate on the device, the time needed and the deadline, exactly
                let mut fastest = Ratio::ZERO;
                for (b, &db) in dev_of_block.iter().enumerate() {
                    if db == d {
                        for &u in &self.blocks[b] {
                            let r = self.demand.units[u].rate_hz;
                            if r > fastest {
                                fastest = r;
                            }
                        }
                    }
                }
                let required = Ratio::new(comp[d].saturating_mul(step.num()), (self.interval_lcm as u128 * f).saturating_mul(step.den()))
                    .and_then(|x| x.checked_mul(ratio(fastest.den(), fastest.num().max(1))));
                let deadline = self.deadline.unwrap_or(ratio(fastest.den(), fastest.num().max(1)));
                if required.is_none_or(|r| r > deadline) {
                    return Err(SplitError::infeasible_compute(s.devices[d].id.clone(), required.map_or("more than can be written".to_string(), |r| r.text()), deadline.text()));
                }
            }
        }
        // the pairs that exchange something, in the order of the interfaces; per network, what passes it
        exchanged.pairs.sort_unstable_by_key(|p| (p.a, p.b));
        let mut net_rated = vec![0u128; s.networks.len()];
        let mut bytes: u64 = 0;
        for p in exchanged.pairs.iter().filter(|p| p.bytes > 0) {
            bytes += p.bytes;
            let Some(path) = &s.paths[p.a][p.b] else {
                return Err(SplitError::topology_disconnected(components(s)));
            };
            for &n in &path.networks {
                net_rated[n] += p.rated;
            }
        }
        if self.realtime {
            // a cut edge is slow against the latency between its devices (REQ-SP-2)
            if let Some(i) = late {
                let e = &edges.get(i);
                let (a, b) = (dev_of_block[self.block_of[e.src]], dev_of_block[self.block_of[e.dst]]);
                let timescale = match e.timescale_s {
                    Timescale::Seconds(t) => t.text(),
                    Timescale::Inf => "inf".to_string(),
                };
                return Err(SplitError::infeasible_latency(e.src as u64, e.dst as u64, timescale, ratio(self.pair_lat[a * nd + b], 1_000_000_000).text()));
            }
            // the traffic fits: on a wired network the two devices' exchange, both directions together; on a
            // wireless one everything that passes it (REQ-MAP-7)
            let step = self.step_rate;
            let bps = |r: u128| -> u128 { r.saturating_mul(8).saturating_mul(step.num()) / (self.interval_lcm as u128 * step.den()).max(1) };
            let over = |r: u128, cap: u64| -> bool { mul_wide(r.saturating_mul(8), step.num()) > mul_wide(cap as u128 * self.interval_lcm as u128, step.den()) };
            for (interface, p) in exchanged.pairs.iter().filter(|p| p.bytes > 0).enumerate() {
                for &n in &s.paths[p.a][p.b].as_ref().unwrap().networks {
                    let net = &s.networks[n];
                    let load = if net.wireless { net_rated[n] } else { p.rated };
                    if over(load, net.capacity_bps) {
                        return Err(SplitError::infeasible_bandwidth(interface as u64, net.id.clone(), bps(load).min(u64::MAX as u128) as u64, net.capacity_bps));
                    }
                }
            }
        }
        // The step time of every device, exactly (over `t_den`) and in attoseconds for showing. A value exchanged
        // every p-th step counts 1/p of its bytes; a device pays every wired network on the path of each of its
        // interfaces, and once, with all the traffic on it, every wireless network that one of them passes.
        // (The bandwidth of a wireless network is not a limit in synchronous mode: the step only gets longer.)
        // the exchanges that follow one another within a step: the most cut links on a path through the fields
        let mut rounds: u64 = 1;
        if !self.links.is_empty() {
            let mut chain = vec![0u64; self.demand.fields.len()];
            for &f in &self.link_order {
                for (k, &(x, y)) in self.links.iter().enumerate() {
                    if x == f {
                        chain[y] = chain[y].max(chain[f] + link_cut[k] as u64);
                        rounds = rounds.max(chain[y]);
                    }
                }
            }
        }
        let lcm = self.interval_lcm as u128;
        let mut transfer = vec![0u128; nd];
        let mut latency = vec![0u128; nd];
        let common = self.t_den > 0;
        let mut exact = vec![(0u128, 0u128); nd];
        // without a common denominator: the fractions
        let mut sums: Vec<Vec<(u128, u128)>> = vec![Vec::new(); if common { 0 } else { nd }];
        // (device, wireless network it uses)
        let mut uses: Vec<(usize, usize)> = Vec::new();
        let mut lat_ns = vec![0u128; nd];
        for p in exchanged.pairs.iter().filter(|p| p.bytes > 0) {
            let path = s.paths[p.a][p.b].as_ref().unwrap();
            let mut lat = 0u128;
            for &n in &path.networks {
                let net = &s.networks[n];
                lat += net.latency_ns as u128;
                if net.wireless {
                    uses.extend([(p.a, n), (p.b, n)]);
                } else {
                    let den = lcm * net.capacity_bps.max(1) as u128;
                    let shown = (p.rated * 8).saturating_mul(AS_PER_S) / den;
                    let wide = if common { mul_wide(p.rated * 8, self.den_net[n]) } else { (0, 0) };
                    for d in [p.a, p.b] {
                        if common {
                            exact[d] = add_wide(exact[d], wide);
                        } else {
                            StepTime::add(&mut sums[d], p.rated * 8, den);
                        }
                        transfer[d] += shown;
                    }
                }
            }
            for d in [p.a, p.b] {
                lat_ns[d] = lat_ns[d].max(lat);
            }
        }
        uses.sort_unstable();
        uses.dedup();
        for (d, n) in uses {
            let den = lcm * s.networks[n].capacity_bps.max(1) as u128;
            if common {
                exact[d] = add_wide(exact[d], mul_wide(net_rated[n] * 8, self.den_net[n]));
            } else {
                StepTime::add(&mut sums[d], net_rated[n] * 8, den);
            }
            transfer[d] += (net_rated[n] * 8).saturating_mul(AS_PER_S) / den;
        }
        for d in 0..nd {
            // one latency for each exchange that follows another within the step
            let lat = lat_ns[d] * rounds as u128;
            if common {
                exact[d] = add_wide(exact[d], mul_wide(lat, self.den_ns));
            } else {
                StepTime::add(&mut sums[d], lat, 1_000_000_000);
            }
            latency[d] = lat * AS_PER_NS;
        }
        let mut comp_as = vec![0u128; nd];
        let mut t = 0u128;
        let mut t_exact = if common { StepTime::Common((0, 0)) } else { StepTime::Sum(Vec::new()) };
        for d in 0..nd {
            if count[d] == 0 {
                continue;
            }
            let f = s.devices[d].flops.max(1) as u128;
            comp_as[d] = comp[d].saturating_mul(AS_PER_S) / (lcm * f);
            t = t.max(comp_as[d] + transfer[d] + latency[d]);
            t_exact = t_exact.max(if common {
                StepTime::Common(add_wide(exact[d], mul_wide(comp[d], self.den_comp[d])))
            } else {
                StepTime::add(&mut sums[d], comp[d], lcm * f);
                StepTime::Sum(core::mem::take(&mut sums[d]))
            });
        }
        let (excess, deviations, deviation) = self.balance_of(&comp);
        let mut distance = 0u128;
        if let Some(dist) = &self.block_dist {
            for (b, &d) in dev_of_block.iter().enumerate() {
                distance = distance.saturating_add(dist[b * nd + d]);
            }
        }
        // the communication's power: bits per second of every pair of devices times the joules per bit of
        // their path (REQ-MAP-6), in units of 2^-96 W
        let mut weighted = 0u128;
        if self.power_budget.is_some() || self.energy_weight > 0 {
            let step = self.step_rate;
            let mut power = 0u128;
            for p in exchanged.pairs.iter().filter(|p| p.rated > 0) {
                let bits = p.rated.saturating_mul(8).saturating_mul(step.num()) / (self.interval_lcm as u128 * step.den()).max(1);
                power = power.saturating_add(bits.saturating_mul(self.pair_energy[p.a * nd + p.b]));
            }
            if let Some((limit, budget)) = self.power_budget {
                if power > limit {
                    // shown in nanowatts, rounded up
                    let nw = (power >> 66).saturating_mul(1_000_000_000).div_ceil(1 << 30);
                    return Err(SplitError::infeasible_power(ratio(nw, 1_000_000_000).text(), budget.text()));
                }
            }
            if self.energy_weight > 0 {
                // weight (64.64) times power (2^-96 W), as 64.64
                let wp = mul_wide(self.energy_weight, power);
                let wp = (wp.0 << 32) | (wp.1 >> 96);
                weighted = if self.realtime { e_cut.saturating_add(wp) } else { t.saturating_add(mul_wide(wp, AS_PER_S).0 << 64 | mul_wide(wp, AS_PER_S).1 >> 64) };
            }
        }
        Ok(Eval {
            objective: Objective { excess, deviations, weighted, e_cut, t_exact, t_as: t, cut_strength_bytes: cut_sb, bytes, deviation, distance, rounds },
            memory: mem,
            comp_as,
            transfer_as: transfer,
            latency_as: latency,
        })
    }

    /// How far each used device's compute (`comp`, per device) is from its share by speed, `|C_d - s_d C| / (s_d C)` with
    /// `s_d C = f_d * total / speed`: [`Objective::excess`], [`Objective::deviations`] and [`Objective::deviation`].
    fn balance_of(&self, comp: &[u128]) -> (u128, Vec<u128>, u128) {
        let s = self.supply;
        let speed: u128 = self.used.iter().map(|&d| s.devices[d].flops.max(1) as u128).sum();
        let total: u128 = self.used.iter().map(|&d| comp[d]).sum();
        let (mut deviation, mut excess) = (0u128, 0u128);
        let mut rels: Vec<u128> = Vec::with_capacity(self.used.len());
        for &d in &self.used {
            let share = s.devices[d].flops.max(1) as u128 * total;
            let dev = comp[d].saturating_mul(speed).abs_diff(share);
            let rel = dev.saturating_mul(1_000_000_000) / share.max(1);
            deviation = deviation.max(rel);
            rels.push(rel);
            if let Some((num, den)) = self.balance {
                // outside the tolerance: dev / share > num / den
                if mul_wide(dev, den) > mul_wide(share, num) {
                    excess = excess.max(rel.max(1));
                }
            }
        }
        if excess > 0 {
            rels.sort_unstable_by(|a, b| b.cmp(a));
        } else {
            rels.clear();
        }
        (excess, rels, deviation)
    }

    /// Whether the assignment is worse than one with the objective `best` by its compute alone, whatever it
    /// communicates: by the balance, which is compared first, or, in synchronous mode without a weight on energy, by the
    /// time the slowest device computes, which the step time is not below. `false` says nothing.
    fn worse_by_compute(&self, dev_of_block: &[usize], best: &Objective) -> bool {
        let mut comp = vec![0u128; self.supply.devices.len()];
        for (b, &d) in dev_of_block.iter().enumerate() {
            comp[d] = comp[d].saturating_add(self.block_compute[b]);
        }
        let (excess, deviations, _) = self.balance_of(&comp);
        match (excess, &deviations).cmp(&(best.excess, &best.deviations)) {
            core::cmp::Ordering::Less => false,
            core::cmp::Ordering::Greater => true,
            core::cmp::Ordering::Equal => {
                // `t_as` is a sum of figures each rounded down by less than one: the compute, and one per network
                let above = best.t_as.saturating_add(self.supply.networks.len() as u128 + 2);
                !self.realtime && self.energy_weight == 0 && self.used.iter().any(|&d| comp[d].checked_mul(AS_PER_S).is_some_and(|x| x / (self.interval_lcm as u128 * self.supply.devices[d].flops.max(1) as u128) > above))
            }
        }
    }

    fn key(&self, dev_of_block: &[usize]) -> Option<Objective> {
        self.eval(dev_of_block).map(|e| e.objective)
    }

    /// [`Ctx::key`] for the candidate builders, which come to the same assignment by several ways: an assignment
    /// evaluated before is not evaluated again (up to a bounded store, about 32 MB).
    fn key_once(&self, dev_of_block: &[usize]) -> Option<Objective> {
        let packed: Vec<u32> = dev_of_block.iter().map(|&d| d as u32).collect();
        if let Some(o) = self.evaluated.borrow().get(&packed) {
            return o.clone();
        }
        let o = self.key(dev_of_block);
        let mut store = self.evaluated.borrow_mut();
        if (store.len() + 1).saturating_mul(packed.len()) <= 8_000_000 {
            store.insert(packed, o.clone());
        }
        o
    }
}

/// The place of a mandatory rule in the order in which the rules are looked at when no assignment keeps them
/// all: the error reported is that of the first rule which no assignment keeps together with all rules before it.
fn rule_rank(code: crate::error::ErrorCode) -> u8 {
    use crate::error::ErrorCode as E;
    match code {
        E::PinnedConflict => 1,
        E::NoSensorDevice => 2,
        E::ConstraintTooLarge => 3,
        E::InfeasibleMemory => 4,
        E::InfeasibleCompute => 5,
        E::TopologyDisconnected => 6,
        E::InfeasibleLatency => 7,
        E::InfeasibleBandwidth => 8,
        E::InfeasiblePower => 9,
        _ => 0,
    }
}

/// The units that no alive device can take on their own because of time (REQ-SP-5, REQ-MAP-10), in realtime mode:
/// `(unit, reason, text)` in increasing order of unit. The reason is `cloud` when a device in the cloud would
/// finish the unit in time and only the unit's couplings are too fast for the way there, else `deadline`. A unit
/// of a field with the role `global` may be in the cloud whatever its couplings. Sensors, fixed devices and
/// memory are not looked at, nor units that must share a device: this is for a caller that leaves out what cannot
/// run and splits the rest. In synchronous mode there is no deadline and the list is empty.
pub fn units_out_of_time(graph: &crate::coupling::CouplingGraph, supply: &Supply, settings: &Settings) -> Vec<(u64, &'static str, String)> {
    let mut out = Vec::new();
    if settings.mode != Mode::Realtime {
        return out;
    }
    let alive: Vec<usize> = (0..supply.devices.len()).filter(|&d| supply.devices[d].alive).collect();
    let ways: Vec<u128> = (0..supply.devices.len()).map(|d| if supply.devices[d].cloud && supply.devices[d].alive { supply.way_to_site(d) } else { 0 }).collect();
    let k = settings.latency_factor.max(1) as u128;
    let mut tolerates = vec![u128::MAX; graph.len()];
    for c in graph.couplings() {
        if let Timescale::Seconds(t) = c.timescale_s {
            let ns = t.num().saturating_mul(1_000_000_000) / (t.den().saturating_mul(k)).max(1);
            for u in [c.src as usize, c.dst as usize] {
                tolerates[u] = tolerates[u].min(ns);
            }
        }
    }
    let global = graph.global_fields();
    for u in graph.units() {
        let in_time = |d: usize| {
            let flops = supply.devices[d].flops.max(1) as u128;
            match settings.deadline_s {
                Some(t) => mul_wide(u.compute as u128, t.den()) <= mul_wide(flops, t.num()),
                None => mul_wide(u.compute as u128, u.rate_hz.num()) <= mul_wide(flops, u.rate_hz.den()),
            }
        };
        let may = |d: usize| ways[d] <= tolerates[u.id as usize] || global.contains(&u.field);
        // (a unit of a global field is on the global component's device, which need not take parts)
        let taking: Vec<usize> = alive.iter().copied().filter(|&d| supply.devices[d].parts || global.contains(&u.field)).collect();
        if taking.iter().any(|&d| in_time(d) && may(d)) {
            continue;
        }
        let deadline = settings.deadline_s.unwrap_or(ratio(u.rate_hz.den(), u.rate_hz.num().max(1)));
        out.push(match taking.iter().find(|&&d| in_time(d)) {
            Some(&d) => (u.id, "cloud", format!("only {} in the cloud finishes unit {} within {} s, and its couplings are too fast for the way there", supply.devices[d].id, u.id, deadline.text())),
            None => (u.id, "deadline", format!("no alive device that can be reached finishes unit {} within {} s", u.id, deadline.text())),
        });
    }
    out
}

/// The rules about where a unit may be, checked on a finished split against the whole device map, without the
/// tables of the search: every part is on a device of its own that takes parts, within its memory; a fixed unit is on
/// its device; raw sensor data is not cut; a device in the cloud has only what is slow against the way to the site
/// (REQ-MAP-10); and a network leads from every unit to those that read it. One pass over the units and the edges,
/// with nothing kept but a table per pair of parts.
///
/// The search looks at a device map that is cut down in several ways (one number format, one group of devices), and a
/// rule that is right there can be wrong on the whole map (issue #579). `E_PLAN_INVALID` with the rule is an error
/// of Dyne, not of the input; `dyne verify` would find the same in the output.
pub(crate) fn check_placed(demand: &Demand, supply: &Supply, settings: &Settings, m: &Matching) -> Result<(), SplitError> {
    let broken = |rule: &str, place: String, why: String| Err(SplitError::plan_invalid(rule, place, format!("{why} (the split that was found breaks this rule: an error in Dyne, and nothing is written)")));
    let name = |d: usize| &supply.devices[d].id;
    let mut has_part = vec![false; supply.devices.len()];
    for p in &m.parts {
        let d = &supply.devices[p.device];
        if !d.takes_parts() {
            return broken("REQ-MAP-1", format!("parts[{}].device", p.id), format!("{} takes no part", d.id));
        }
        if core::mem::replace(&mut has_part[p.device], true) {
            return broken("REQ-SP-7", format!("parts[{}].device", p.id), format!("{} has two parts", d.id));
        }
        if p.memory_bytes as u128 * settings.memory_share.1.max(1) as u128 > d.memory_bytes as u128 * settings.memory_share.0 as u128 {
            return broken("REQ-SP-5", format!("parts[{}].memory_bytes", p.id), format!("{} bytes are too many for {}", p.memory_bytes, d.id));
        }
    }
    for (u, x) in demand.units.iter().enumerate() {
        if x.pin.as_ref().is_some_and(|pin| pin != name(m.device[u])) {
            return broken("REQ-SP-6", format!("unit {u}"), format!("it is fixed to another device than {}", name(m.device[u])));
        }
    }
    let way: Vec<u128> = (0..supply.devices.len()).map(|d| if has_part[d] && supply.devices[d].cloud { supply.way_to_site(d) } else { 0 }).collect();
    let in_cloud = way.iter().any(|&w| w > 0);
    let k = settings.latency_factor.max(1) as u128;
    for e in &demand.edges {
        let (a, b) = (m.device[e.src], m.device[e.dst]);
        if a != b && e.raw {
            return broken("REQ-MAP-9", format!("unit {}", e.src), format!("its raw sensor data is read on {}", name(b)));
        }
        if a != b && supply.paths[a][b].is_none() {
            return broken("REQ-SP-5", format!("unit {}", e.src), format!("no network leads from {} to {}", name(a), name(b)));
        }
        if let (true, Timescale::Seconds(t)) = (in_cloud, e.timescale_s) {
            let tolerates = t.num().saturating_mul(1_000_000_000) / (t.den().saturating_mul(k)).max(1);
            if let Some((u, d)) = [(e.src, a), (e.dst, b)].into_iter().find(|&(_, d)| way[d] > tolerates) {
                return broken("REQ-MAP-10", format!("unit {u}"), format!("it is on {}: that device is in the cloud, and the unit's couplings are too fast for the way there", name(d)));
            }
        }
    }
    Ok(())
}

/// The groups of devices that no network joins, as lists of device identifiers.
fn components(s: &Supply) -> Vec<Vec<String>> {
    let nd = s.devices.len();
    let mut comp = vec![usize::MAX; nd];
    let mut out: Vec<Vec<String>> = Vec::new();
    for d in 0..nd {
        if comp[d] != usize::MAX {
            continue;
        }
        let c = out.len();
        out.push(Vec::new());
        for e in d..nd {
            if e == d || s.paths[d][e].is_some() {
                comp[e] = c;
                out[c].push(s.devices[e].id.clone());
            }
        }
    }
    out
}

struct Candidate {
    label: String,
    assign: Vec<usize>,
    objective: Objective,
}

/// Whether `(o1, a1)` is strictly better than `(o2, a2)`: objective first, then the assignment read unit by unit.
fn better(ctx: &Ctx, o1: &Objective, a1: &[usize], o2: &Objective, a2: &[usize]) -> bool {
    match o1.cmp(o2) {
        core::cmp::Ordering::Less => true,
        core::cmp::Ordering::Greater => false,
        core::cmp::Ordering::Equal => lower_devices(ctx, a1, a2),
    }
}

/// The last tie rule: the assignment with the lower device at the first unit on which the two differ.
fn lower_devices(ctx: &Ctx, a1: &[usize], a2: &[usize]) -> bool {
    ctx.block_of.iter().find(|&&b| a1[b] != a2[b]).is_some_and(|&b| a1[b] < a2[b])
}

/// How far two sums of strength times bytes can be apart by rounding alone: a strength is rounded down by less than
/// one unit, before it is multiplied by the edge's bytes.
fn rounding_of(ctx: &Ctx) -> u128 {
    ctx.demand.edges.iter().map(|e| e.bytes.max(1) as u128).sum()
}

/// Whether two objectives are equal up to the first tie rule, and in that apart by `rounding` at most.
fn within(rounding: u128, x: &Objective, y: &Objective) -> bool {
    (x.excess, &x.deviations, x.weighted, x.e_cut, &x.t_exact) == (y.excess, &y.deviations, y.weighted, y.e_cut, &y.t_exact) && x.cut_strength_bytes.abs_diff(y.cut_strength_bytes) <= rounding
}

/// What decides after the strengths.
fn after_strength(o: &Objective) -> impl Ord + '_ {
    (o.bytes, o.deviation, o.distance, o.rounds)
}

/// The order of two splits of the same demand over different devices when only the rounding of the strengths may tell
/// them apart: by the exact sums. `None` when it is not so, or there is no exact sum.
fn exactly(x: (&Ctx, &[usize], &Objective), y: (&Ctx, &[usize], &Objective)) -> Option<core::cmp::Ordering> {
    if !within(rounding_of(x.0), x.2, y.2) {
        return None;
    }
    let (a, b) = (cut_strength(x.0, x.1)?, cut_strength(y.0, y.1)?);
    Some(a.cmp(&b).then_with(|| after_strength(x.2).cmp(&after_strength(y.2))))
}

/// Hop distances from `from` over the blocks' neighbour graph (`usize::MAX`: not reachable).
fn bfs(nb: &Lists, from: usize) -> Vec<usize> {
    let mut dist = vec![usize::MAX; nb.len()];
    let mut queue = alloc::collections::VecDeque::new();
    dist[from] = 0;
    queue.push_back(from);
    while let Some(u) = queue.pop_front() {
        for &v in &nb[u] {
            if dist[v] == usize::MAX {
                dist[v] = dist[u] + 1;
                queue.push_back(v);
            }
        }
    }
    dist
}

/// The orders of the blocks the candidates are built along, with a name each, without repeats.
fn orders(ctx: &Ctx) -> Vec<(String, Vec<usize>)> {
    let nb = ctx.blocks.len();
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    let push = |name: String, o: Vec<usize>, out: &mut Vec<(String, Vec<usize>)>| {
        let mut rev = o.clone();
        rev.reverse();
        if !out.iter().any(|(_, x)| *x == o || *x == rev) {
            out.push((name, o));
        }
    };
    push("unit number".to_string(), (0..nb).collect(), &mut out);
    // by coordinate, when every unit has a position (a block takes its first unit's)
    let units = &ctx.demand.units;
    if !units.is_empty() && units.iter().all(|u| u.pos.is_some()) {
        for axis in 0..3 {
            let coord = |b: usize| units[ctx.blocks[b][0]].pos.unwrap()[axis];
            if (0..nb).all(|b| coord(b) == coord(0)) {
                continue;
            }
            let mut o: Vec<usize> = (0..nb).collect();
            o.sort_by(|&x, &y| coord(x).total_cmp(&coord(y)).then(x.cmp(&y)));
            push(format!("position along axis {axis}"), o, &mut out);
        }
    }
    // by the difference of hop distances to pairs of far-apart blocks
    if nb >= 3 && nb <= 200_000 {
        let mut marks: Vec<usize> = Vec::new();
        let mut dists: Vec<Vec<usize>> = Vec::new();
        let far = |d: &[usize]| -> usize {
            let mut best = 0;
            for (i, &x) in d.iter().enumerate() {
                if x != usize::MAX && (d[best] == usize::MAX || x > d[best]) {
                    best = i;
                }
            }
            best
        };
        // when the graph is small enough to afford it: the blocks that are farthest from some other block (the
        // largest eccentricity; on a box these are its corners), lowest numbers first, at most eight
        let edges: usize = ctx.block_nb.iter().map(|v| v.len()).sum();
        if (nb as u128) * (nb + edges) as u128 <= 60_000_000 {
            let all: Vec<Vec<usize>> = (0..nb).map(|b| bfs(&ctx.block_nb, b)).collect();
            let ecc: Vec<usize> = all.iter().map(|d| d.iter().copied().filter(|&x| x != usize::MAX).max().unwrap_or(0)).collect();
            let top = ecc.iter().copied().max().unwrap_or(0);
            for b in 0..nb {
                if ecc[b] == top && top > 0 && marks.len() < 8 {
                    marks.push(b);
                    dists.push(all[b].clone());
                }
            }
        }
        if marks.is_empty() {
            let d0 = bfs(&ctx.block_nb, 0);
            marks.push(far(&d0));
            dists.push(bfs(&ctx.block_nb, marks[0]));
        }
        while marks.len() < 4 {
            // the block farthest from all marks so far (largest smallest distance; lowest number on ties)
            let mut best: Option<(usize, usize)> = None;
            for b in 0..nb {
                let m = dists.iter().map(|d| d[b]).min().unwrap();
                if m != usize::MAX && m > 0 && best.is_none_or(|(_, bm)| m > bm) {
                    best = Some((b, m));
                }
            }
            let Some((b, _)) = best else { break };
            marks.push(b);
            dists.push(bfs(&ctx.block_nb, b));
        }
        for p in 0..marks.len() {
            for q in p + 1..marks.len() {
                let key = |b: usize| -> i64 {
                    let (x, y) = (dists[p][b], dists[q][b]);
                    if x == usize::MAX || y == usize::MAX {
                        i64::MAX
                    } else {
                        x as i64 - y as i64
                    }
                };
                let mut o: Vec<usize> = (0..nb).collect();
                o.sort_by(|&x, &y| key(x).cmp(&key(y)).then(x.cmp(&y)));
                push(format!("hop distance from unit {} minus from unit {}", ctx.blocks[marks[p]][0], ctx.blocks[marks[q]][0]), o, &mut out);
            }
        }
    }
    out
}

/// The cost of sending one byte from device `a` to device `b` plus the path's latency, in attoseconds.
fn hop_cost(s: &Supply, a: usize, b: usize) -> u128 {
    match &s.paths[a][b] {
        None => u128::MAX / 2,
        Some(p) => p.networks.iter().map(|&n| transfer_as(1, s.networks[n].capacity_bps) + s.networks[n].latency_ns as u128 * AS_PER_NS).sum(),
    }
}

/// The used devices as a chain that follows the networks: it starts at the device whose cheapest neighbour is the
/// most expensive (an end of the map; lowest number on ties) and always goes on to the cheapest device not yet taken
/// (lowest number on ties).
fn device_chain(ctx: &Ctx) -> Vec<usize> {
    let used = &ctx.used;
    if used.len() <= 2 {
        return used.clone();
    }
    let total = |a: usize| -> u128 { used.iter().filter(|&&b| b != a).map(|&b| ctx.hop(a, b).min(u128::MAX >> 16)).sum() };
    let mut start = used[0];
    for &d in used {
        if total(d) > total(start) {
            start = d;
        }
    }
    let mut chain = vec![start];
    let mut left: Vec<usize> = used.iter().copied().filter(|&d| d != start).collect();
    while !left.is_empty() {
        let last = *chain.last().unwrap();
        let mut k = 0;
        for i in 1..left.len() {
            if ctx.hop(last, left[i]) < ctx.hop(last, left[k]) {
                k = i;
            }
        }
        chain.push(left.remove(k));
    }
    chain
}

/// Run ends along `order` for `devs` so that each run's compute is in proportion to its device's speed (every run
/// keeps at least one block). Returns the first block position of each run after the first.
fn proportional_cuts(ctx: &Ctx, order: &[usize], devs: &[usize], weight: &[u128]) -> Vec<usize> {
    let total: u128 = order.iter().map(|&b| ctx.size(b)).sum::<u128>().max(1);
    let speed: u128 = devs.iter().map(|&d| weight[d]).sum();
    let mut cuts = Vec::with_capacity(devs.len() - 1);
    let mut acc_speed = 0u128;
    let mut pos = 0usize;
    let mut acc = 0u128;
    for (k, &d) in devs.iter().enumerate().take(devs.len() - 1) {
        acc_speed += weight[d];
        // the first position where the compute so far reaches the share, rounded to the nearer side
        let target = total * acc_speed; // compared against acc * speed
        while pos < order.len() {
            let c = ctx.size(order[pos]);
            if (2 * acc + c) * speed > 2 * target {
                break;
            }
            acc += c;
            pos += 1;
        }
        let lo = k + 1;
        let hi = order.len() - (devs.len() - 1 - k);
        let p = pos.clamp(lo, hi);
        while pos < p {
            acc += ctx.size(order[pos]);
            pos += 1;
        }
        pos = p;
        cuts.push(p);
    }
    cuts
}

fn runs_assign(order: &[usize], devs: &[usize], cuts: &[usize]) -> Vec<usize> {
    let mut a = vec![0usize; order.len()];
    let mut k = 0;
    for (pos, &b) in order.iter().enumerate() {
        while k < cuts.len() && pos >= cuts[k] {
            k += 1;
        }
        a[b] = devs[k];
    }
    a
}

/// `n choose k`, saturating at `limit + 1`.
fn choose_capped(n: u64, k: u64, limit: u64) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut c: u128 = 1;
    for i in 0..k {
        c = c * (n - i) as u128 / (i + 1) as u128;
        if c > limit as u128 {
            return limit + 1;
        }
    }
    c as u64
}

/// The best assignment into consecutive runs along `order`, one per device of `devs` in that order.
fn best_runs(ctx: &Ctx, order: &[usize], devs: &[usize], weight: &[u128]) -> Option<(Vec<usize>, Objective)> {
    let (n, k) = (order.len(), devs.len());
    if k > n {
        return None;
    }
    if k == 1 {
        let a = vec![devs[0]; n];
        return ctx.key(&a).map(|o| (a, o));
    }
    let mut best: Option<(Vec<usize>, Objective)> = None;
    let consider = |cuts: &[usize], best: &mut Option<(Vec<usize>, Objective)>| {
        let mut a = runs_assign(order, devs, cuts);
        ctx.repair(&mut a);
        // most cuts are far from balanced: they are not evaluated once a better one is known. (What an evaluation
        // leaves behind, the reason of a split that breaks a rule, is asked for only when no split keeps them.)
        if best.as_ref().is_some_and(|(_, o)| ctx.worse_by_compute(&a, o)) {
            return;
        }
        if let Some(o) = ctx.key(&a) {
            if best.as_ref().is_none_or(|(ba, bo)| better(ctx, &o, &a, bo, ba)) {
                *best = Some((a, o));
            }
        }
    };
    if choose_capped(n as u64 - 1, k as u64 - 1, ctx_limit(ctx)) <= ctx_limit(ctx) {
        // Every choice of run ends, in increasing order. The result does not depend on the shares the caller
        // sizes parts by, so it is kept for the search: the same order and devices give the same answer again.
        let memo_key = (order.to_vec(), devs.to_vec());
        if let Some(found) = ctx.runs_memo.borrow().get(&memo_key) {
            return found.clone();
        }
        // The cuts by the shares first, so that there is a good split to compare the others with. The result is the
        // same: it is the best of all cuts, and two different splits never compare equal. (Evaluated without a note of
        // a rule it breaks: the note is of the first cut in order that breaks it.)
        let mut near = runs_assign(order, devs, &proportional_cuts(ctx, order, devs, weight));
        ctx.repair(&mut near);
        // (where a unit fits no device at all, every cut is looked at, for the reason it leaves behind)
        if (0..n).all(|b| ctx.allowed(b, near[b])) {
            if let Ok(e) = ctx.eval_why(&near) {
                best = Some((near, e.objective));
            }
        }
        let mut cuts: Vec<usize> = (1..k).collect();
        loop {
            consider(&cuts, &mut best);
            // next combination of k-1 positions out of 1..n
            let mut i = k - 1;
            loop {
                if i == 0 {
                    ctx.runs_memo.borrow_mut().insert(memo_key, best.clone());
                    return best;
                }
                i -= 1;
                if cuts[i] < n - (k - 1 - i) {
                    cuts[i] += 1;
                    for j in i + 1..k - 1 {
                        cuts[j] = cuts[j - 1] + 1;
                    }
                    break;
                }
            }
        }
    }
    let cuts = proportional_cuts(ctx, order, devs, weight);
    let mut a = runs_assign(order, devs, &cuts);
    ctx.repair(&mut a);
    ctx.key_once(&a).map(|o| (a, o))
}

fn ctx_limit(ctx: &Ctx) -> u64 {
    // the settings' limit, scaled down for large graphs so that the work stays bounded
    let e = ctx.demand.edges.len().max(1) as u64;
    ctx.limit.min(40_000_000 / e).max(1)
}

/// What the halving reads of a [`Ctx`]: only tables, so that several threads can read it.
struct Halving<'a> {
    /// what every block weighs ([`Ctx::size`]): its compute, or with `by_count` its number of units
    block_compute: &'a [u128],
    blocks: &'a Lists,
    by_count: bool,
    near_start: &'a [usize],
    near: &'a [u32],
    near_cost: &'a Costs,
    hops: &'a [u128],
    place_in_used: &'a [usize],
    used: usize,
}

impl<'a> Halving<'a> {
    fn of(ctx: &'a Ctx) -> Halving<'a> {
        Halving { block_compute: &ctx.block_compute, blocks: &ctx.blocks, by_count: ctx.by_count.get(), near_start: &ctx.near_start, near: &ctx.near, near_cost: &ctx.near_cost, hops: &ctx.hops, place_in_used: &ctx.place_in_used, used: ctx.used.len() }
    }

    fn size(&self, b: usize) -> u128 {
        if self.by_count {
            self.blocks[b].len() as u128
        } else {
            self.block_compute[b]
        }
    }

    fn hop(&self, a: usize, b: usize) -> u128 {
        self.hops[self.place_in_used[a] * self.used + self.place_in_used[b]]
    }

    /// The cheapest path between two sets of devices.
    fn reach(&self, x: &[usize], y: &[usize]) -> u128 {
        let mut best = u128::MAX;
        for &a in x {
            let from_a = &self.hops[self.place_in_used[a] * self.used..][..self.used];
            for &b in y {
                best = best.min(if a == b { 0 } else { from_a[self.place_in_used[b]] });
            }
        }
        best.min(u128::MAX >> 40)
    }

    /// How many threads are worth starting for work on `blocks` blocks: one unless it takes much longer than
    /// starting them.
    fn threads(&self, blocks: usize) -> usize {
        if blocks < 20_000 {
            return 1;
        }
        #[cfg(feature = "std")]
        return std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        #[cfg(not(feature = "std"))]
        1
    }
}

/// Storage of one thread of the halving, kept between tries.
#[derive(Default)]
struct Scratch {
    /// 0: outside the set being halved, 1: left, 2: right
    side: Vec<u8>,
    slots: Vec<u32>,
    /// the lowest cost this thread has found for the set being halved
    lowest: Option<u128>,
}

/// `work(scratch, i)` for every `i` below `n`, on `threads` threads, in the order of `i`. A thread takes every
/// `threads`-th one, in increasing order; what `work` gives must not depend on the others but through
/// [`Scratch::lowest`], which starts empty.
fn in_threads<T: Send>(threads: usize, n: usize, work: &(dyn Fn(&mut Scratch, usize) -> T + Sync), scratch: &mut Scratch) -> Vec<T> {
    #[cfg(feature = "std")]
    if threads > 1 && n > 1 {
        let k = threads.min(n);
        let mut parts: Vec<alloc::vec::IntoIter<T>> = std::thread::scope(|s| {
            let started: Vec<_> = (0..k)
                .map(|t| {
                    s.spawn(move || {
                        let mut own = Scratch::default();
                        (t..n).step_by(k).map(|i| work(&mut own, i)).collect::<Vec<T>>()
                    })
                })
                .collect();
            started.into_iter().map(|h| h.join().expect("the halving does not panic").into_iter()).collect()
        });
        return (0..n).map(|i| parts[i % k].next().expect("one for every i")).collect();
    }
    let _ = threads;
    scratch.lowest = None;
    (0..n).map(|i| work(scratch, i)).collect()
}

/// A set of blocks to be halved, with the two halves of its devices.
struct Halved<'a> {
    set: &'a [u32],
    left: &'a [usize],
    right: &'a [usize],
    /// the halves' shares, the set's weight, and the cheapest path between the halves
    sl: u128,
    sr: u128,
    total: u128,
    between: u128,
    /// the devices of every group of blocks, and every block's group
    groups: &'a [Vec<usize>],
    group_of: &'a [u32],
}

impl Halved<'_> {
    /// The set along the order in which block `b` has place `p[b]`: by the places, or for a large part of all blocks by
    /// going through the order itself.
    fn sorted(&self, ctx: &Halving, p: &[usize], slots: &mut Vec<u32>) -> Vec<u32> {
        let nb = ctx.block_compute.len();
        if self.set.len() * 8 < nb {
            let mut sorted = self.set.to_vec();
            sorted.sort_unstable_by_key(|&b| p[b as usize]);
            return sorted;
        }
        slots.clear();
        slots.resize(nb, u32::MAX);
        for &b in self.set {
            slots[p[b as usize]] = b;
        }
        let mut sorted = Vec::with_capacity(self.set.len());
        sorted.extend(slots.iter().copied().filter(|&b| b != u32::MAX));
        sorted
    }

    /// The cheaper way round of cutting the set along the order in which block `b` has place `p[b]`: what then has to
    /// travel, whether it goes backwards, and the length of the left half ([`Halved::sorted`] gives the set in that
    /// order). `None` when no way is cheaper than what this thread found before.
    fn along(&self, ctx: &Halving, p: &[usize], scratch: &mut Scratch) -> Option<(u128, bool, usize)> {
        let mut sorted = self.sorted(ctx, p, &mut scratch.slots);
        let nb = ctx.block_compute.len();
        let (set, left, right) = (self.set, self.left, self.right);
        let Scratch { side, lowest, .. } = scratch;
        side.resize(nb, 0);
        // the cheapest path from each half to every outside group, worked out when first needed
        let mut to_group: Vec<[Option<u128>; 2]> = vec![[None; 2]; self.groups.len()];
        let mut best: Option<(u128, bool, usize)> = None;
        for backwards in [false, true] {
            if backwards {
                sorted.reverse();
            }
            // the prefix whose compute is nearest the left half's share
            let mut acc = 0u128;
            let mut cut = 0;
            while cut < sorted.len() {
                let c = ctx.size(sorted[cut] as usize);
                if (2 * acc + c) * (self.sl + self.sr) > 2 * self.total * self.sl {
                    break;
                }
                acc += c;
                cut += 1;
            }
            let cut = cut.clamp(left.len(), sorted.len() - right.len());
            let (l, r) = sorted.split_at(cut);
            for &b in l {
                side[b as usize] = 1;
            }
            for &b in r {
                side[b as usize] = 2;
            }
            let mut cost = 0u128;
            // (counted from both ends when the edges go both ways, which is the same for every choice)
            for &b in set {
                let b = b as usize;
                let own = side[b];
                let range = ctx.near_start[b]..ctx.near_start[b + 1];
                let mut toward = |g: usize| *to_group[g][own as usize - 1].get_or_insert_with(|| ctx.reach(if own == 1 { left } else { right }, &self.groups[g]));
                if ctx.near_cost.each.is_empty() {
                    // all alike: count the neighbours on the other side; those outside one by one
                    let mut across = 0u128;
                    for &ob in &ctx.near[range] {
                        let x = side[ob as usize];
                        if x == 0 {
                            cost = cost.saturating_add(ctx.near_cost.same.saturating_mul(toward(self.group_of[ob as usize] as usize)));
                        } else {
                            across += (x != own) as u128;
                        }
                    }
                    cost = cost.saturating_add((across * ctx.near_cost.same).saturating_mul(self.between));
                } else {
                    for (&ob, &amount) in ctx.near[range.clone()].iter().zip(&ctx.near_cost.each[range]) {
                        let per_byte = match side[ob as usize] {
                            0 => toward(self.group_of[ob as usize] as usize),
                            x if x != own => self.between,
                            _ => continue,
                        };
                        cost = cost.saturating_add(amount.saturating_mul(per_byte));
                    }
                }
                // no better than the best way so far: the rest cannot make it better
                if lowest.is_some_and(|c| cost >= c) {
                    break;
                }
            }
            for &b in set {
                side[b as usize] = 0;
            }
            if lowest.is_none_or(|c| cost < c) {
                *lowest = Some(cost);
                best = Some((cost, backwards, cut));
            }
        }
        best
    }
}

/// Recursive halving of the device chain and of the blocks (see the module documentation).
///
/// At each level the chain of devices is cut where the path between neighbours is the most expensive (nearest the
/// middle on ties; `later` takes the later of equal places). The blocks are cut along one of the orders, either
/// way round, in proportion to the two halves' `weight`. The order and the way round are those with the smallest
/// cost of what then has to travel: the bytes between the two halves times the cheapest path between their
/// devices, plus the bytes between each half and the blocks outside times the cheapest path to those blocks'
/// devices. So a half goes next to the blocks whose devices it reaches cheaply. `only` restricts the choice to
/// one order.
fn bisect(ctx: &Halving, pos: &[Vec<usize>], chain: &[usize], weight: &[u128], only: Option<usize>, later: bool, tied: &mut bool) -> Option<Vec<usize>> {
    let nb = ctx.block_compute.len();
    if chain.len() > nb {
        return None;
    }
    let mut assign = vec![usize::MAX; nb];
    // the devices every block may still go to: groups[group_of[b]]
    let mut groups: Vec<Vec<usize>> = vec![chain.to_vec()];
    let mut group_of = vec![0u32; nb];
    // every set is kept sorted along the order it was last cut by; the first one along the first order
    let mut stack: Vec<(Vec<u32>, usize)> = vec![((0..nb as u32).collect(), 0)];
    let mut scratch = Scratch::default();
    while let Some((set, gid)) = stack.pop() {
        let devs = groups[gid].clone();
        if devs.len() == 1 {
            for &b in &set {
                assign[b as usize] = devs[0];
            }
            continue;
        }
        // cut the chain where the step between neighbours costs the most; nearest the middle on ties
        let mid2 = devs.len(); // twice the middle position
        let mut k = 1;
        for i in 1..devs.len() {
            let (ci, ck) = (ctx.hop(devs[i - 1], devs[i]), ctx.hop(devs[k - 1], devs[k]));
            let (di, dk) = ((2 * i).abs_diff(mid2), (2 * k).abs_diff(mid2));
            // equally expensive and equally near the middle: the earlier place, or the later one when asked
            *tied |= ci == ck && di == dk && i != k;
            if ci > ck || (ci == ck && (di < dk || (later && di == dk))) {
                k = i;
            }
        }
        let (left, right) = devs.split_at(k);
        let speed = |ds: &[usize]| -> u128 { ds.iter().map(|&d| weight[d]).sum() };
        let (sl, sr) = (speed(left), speed(right));
        let total: u128 = set.iter().map(|&b| ctx.size(b as usize)).sum::<u128>().max(1);
        let between = ctx.reach(left, right);
        let halved = Halved { set: &set, left, right, sl, sr, total, between, groups: &groups, group_of: &group_of };
        let tries: Vec<usize> = (0..pos.len()).filter(|&oi| only.is_none_or(|o| o == oi)).collect();
        let best = in_threads(ctx.threads(set.len()), tries.len(), &|scratch: &mut Scratch, i| halved.along(ctx, &pos[tries[i]], scratch), &mut scratch);
        // the first of the cheapest, in the order of the tries
        let best = best.into_iter().enumerate().filter_map(|(i, x)| x.map(|x| (i, x))).reduce(|x, y| if y.1 .0 < x.1 .0 { y } else { x });
        let (i, (_, backwards, cut)) = best?;
        let mut l = halved.sorted(ctx, &pos[tries[i]], &mut scratch.slots);
        drop(set);
        if backwards {
            l.reverse();
        }
        let r = l.split_off(cut);
        l.shrink_to_fit();
        let (gl, gr) = (groups.len(), groups.len() + 1);
        groups.push(left.to_vec());
        groups.push(right.to_vec());
        for &b in &l {
            group_of[b as usize] = gl as u32;
        }
        for &b in &r {
            group_of[b as usize] = gr as u32;
        }
        stack.push((r, gr));
        stack.push((l, gl));
    }
    Some(assign)
}

/// Every assignment of the blocks to the used devices, when there are at most `limit` of them.
fn exhaustive(ctx: &Ctx) -> Option<(Vec<usize>, Objective)> {
    let (nb, k) = (ctx.blocks.len(), ctx.used.len() as u64);
    let mut count: u64 = 1;
    for _ in 0..nb {
        count = count.checked_mul(k)?;
        if count > ctx_limit(ctx) {
            return None;
        }
    }
    let mut digits = vec![0usize; nb];
    let mut assign: Vec<usize> = vec![ctx.used[0]; nb];
    let mut best: Option<(Vec<usize>, Objective)> = None;
    // the exact sum of the best's strengths, once it was needed
    let mut best_sum: Option<Option<StepTime>> = None;
    let rounding = rounding_of(ctx);
    loop {
        if (0..nb).all(|b| ctx.allowed(b, assign[b])) {
            if let Some(o) = ctx.key(&assign) {
                let mut sum = None;
                let is_better = match &best {
                    None => true,
                    // where only the rounding of the strengths may tell the two apart, their exact sums are compared
                    Some((ba, bo)) if within(rounding, &o, bo) => {
                        let theirs = best_sum.get_or_insert_with(|| cut_strength(ctx, ba));
                        let mine = if theirs.is_some() { cut_strength(ctx, &assign) } else { None };
                        let first = match (&mine, &*theirs) {
                            (Some(x), Some(y)) => x.cmp(y).then_with(|| after_strength(&o).cmp(&after_strength(bo))),
                            _ => o.cmp(bo),
                        };
                        sum = Some(mine);
                        first.is_lt() || first.is_eq() && lower_devices(ctx, &assign, ba)
                    }
                    Some((ba, bo)) => better(ctx, &o, &assign, bo, ba),
                };
                if is_better {
                    best = Some((assign.clone(), o));
                    best_sum = sum;
                }
            }
        }
        let mut i = nb;
        loop {
            if i == 0 {
                return best;
            }
            i -= 1;
            if digits[i] + 1 < ctx.used.len() {
                digits[i] += 1;
                assign[i] = ctx.used[digits[i]];
                break;
            }
            digits[i] = 0;
            assign[i] = ctx.used[0];
        }
    }
}

/// Moves single blocks to a neighbouring device while that lowers the objective, in block order, for a bounded
/// number of evaluations.
fn refine(ctx: &Ctx, assign: &mut [usize], objective: &mut Objective, budget: &mut u64) {
    let nb = ctx.blocks.len();
    let nd = ctx.supply.devices.len();
    let mut count = vec![0usize; nd];
    for &d in assign.iter() {
        count[d] += 1;
    }
    loop {
        let mut moved = false;
        for b in 0..nb {
            let from = assign[b];
            if ctx.all_used && count[from] == 1 {
                continue;
            }
            let mut targets: Vec<usize> = ctx.block_nb[b].iter().map(|&x| assign[x]).filter(|&d| d != from).collect();
            targets.sort_unstable();
            targets.dedup();
            let mut best: Option<(usize, Objective)> = None;
            for to in targets {
                if !ctx.allowed(b, to) {
                    continue;
                }
                if *budget == 0 {
                    return;
                }
                *budget -= 1;
                assign[b] = to;
                if let Some(o) = ctx.key(assign) {
                    if o < *objective && best.as_ref().is_none_or(|(_, bo)| o < *bo) {
                        best = Some((to, o));
                    }
                }
                assign[b] = from;
            }
            if let Some((to, o)) = best {
                assign[b] = to;
                count[from] -= 1;
                count[to] += 1;
                *objective = o;
                moved = true;
            }
        }
        if !moved {
            return;
        }
    }
}

/// Builds the blocks that may not be separated and checks what can be checked before any search.
fn context<'a>(demand: &'a Demand, supply: &'a Supply, settings: &Settings, used: Vec<usize>, merge_uncuttable: bool) -> Result<Ctx<'a>, MatchError> {
    let n = demand.units.len();
    let nd = supply.devices.len();
    let bad = |place: &str, reason: String| bad_input(place, reason);
    if n == 0 {
        return Err(bad("graph.units", "the coupling graph has no unit".to_string()));
    }
    if nd == 0 || used.is_empty() {
        return Err(SplitError::no_device_map());
    }
    for (i, e) in demand.edges.iter().enumerate() {
        if e.src >= n || e.dst >= n || e.src == e.dst {
            return Err(bad(&format!("graph.edges[{i}]"), format!("edge ({}, {}) does not join two different units", e.src, e.dst)));
        }
        if i > 0 && (demand.edges.src(i - 1), demand.edges.dst(i - 1)) >= (e.src, e.dst) {
            return Err(bad(&format!("graph.edges[{i}]"), "edges must be sorted by (src, dst) without repeats".to_string()));
        }
    }
    for (u, x) in demand.units.iter().enumerate() {
        if x.field >= demand.fields.len() {
            return Err(bad(&format!("graph.units[{u}].field"), format!("field {} is not declared", x.field)));
        }
    }
    // union-find over units that share a device
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let union = |p: &mut Vec<usize>, a: usize, b: usize| {
        let (ra, rb) = (find(p, a), find(p, b));
        if ra != rb {
            // the lower unit number is the root, so blocks are numbered by their first unit
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            p[hi] = lo;
        }
    };
    // realtime mode: latencies between devices, and what every edge tolerates
    let realtime = settings.mode == Mode::Realtime;
    let nd_all = supply.devices.len();
    let mut pair_lat = vec![0u128; nd_all * nd_all];
    let mut least_lat: Option<u128> = None;
    let mut in_use = vec![false; nd_all];
    used.iter().for_each(|&d| in_use[d] = true);
    for a in 0..nd_all {
        for b in 0..nd_all {
            if let (true, Some(path)) = (a != b, &supply.paths[a][b]) {
                let lat: u128 = path.networks.iter().map(|&n| supply.networks[n].latency_ns as u128).sum();
                pair_lat[a * nd_all + b] = lat;
                if in_use[a] && in_use[b] {
                    least_lat = Some(least_lat.map_or(lat, |l| l.min(lat)));
                }
            }
        }
    }
    let mut pair_energy = vec![0u128; nd_all * nd_all];
    for a in 0..nd_all {
        for b in 0..nd_all {
            if let (true, Some(path)) = (a != b, &supply.paths[a][b]) {
                pair_energy[a * nd_all + b] = path.networks.iter().map(|&n| scaled96(supply.networks[n].energy_j_per_bit)).fold(0u128, |x, y| x.saturating_add(y));
            }
        }
    }
    let k = settings.latency_factor.max(1) as u128;
    let (edge_e, edge_max_lat): (Vec<u128>, Vec<u128>) = if realtime {
        demand
            .edges
            .iter()
            .map(|e| match e.timescale_s {
                Timescale::Inf => (0, u128::MAX),
                Timescale::Seconds(t) => {
                    // strength / timescale, and floor(timescale * 10^9 / k) nanoseconds
                    let w = ratio(e.strength.num().saturating_mul(t.den()), e.strength.den().saturating_mul(t.num()).max(1));
                    (fixed(w), t.num().saturating_mul(1_000_000_000) / (t.den().saturating_mul(k)).max(1))
                }
            })
            .unzip()
    } else {
        (Vec::new(), Vec::new())
    };
    for (i, e) in demand.edges.iter().enumerate() {
        // an edge that is too fast for the shortest latency between any two of the devices cannot be cut at all
        let uncuttable = merge_uncuttable && realtime && least_lat.is_some_and(|l| l > edge_max_lat[i]);
        if e.kind == Kind::Constraint || e.raw || uncuttable {
            union(&mut parent, e.src, e.dst);
        }
    }
    let mut first_of_group: BTreeMap<u64, usize> = BTreeMap::new();
    for (u, x) in demand.units.iter().enumerate() {
        if let Some(g) = x.group {
            match first_of_group.get(&g) {
                Some(&f) => union(&mut parent, f, u),
                None => {
                    first_of_group.insert(g, u);
                }
            }
        }
    }
    let mut block_of = vec![usize::MAX; n];
    let mut nb = 0;
    for u in 0..n {
        let r = find(&mut parent, u);
        if block_of[r] == usize::MAX {
            block_of[r] = nb;
            nb += 1;
        }
        block_of[u] = block_of[r];
    }
    drop(parent);
    let blocks = Lists::of_pairs(nb, || (0..n).map(|u| (block_of[u], u)));
    // a module's memory does not grow with its units, but it holds only so many of them: the matcher counts units'
    // memory, so there the limit is that of the most units (all alike in a problem that has modules)
    let unit_memory = demand.units.iter().map(|u| u.memory).max().unwrap_or(0);
    let mem_limit: Vec<u64> = supply
        .devices
        .iter()
        .enumerate()
        .map(|(d, dev)| {
            let limit = (dev.memory_bytes as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128) as u64;
            match supply.modules.get(d) {
                Some(Some(m)) => m.room(limit).saturating_mul(unit_memory),
                _ => limit,
            }
        })
        .collect();
    let mut block_compute = vec![0u128; nb];
    let mut block_memory = vec![0u64; nb];
    let mut block_pin: Vec<Option<usize>> = vec![None; nb];
    let mut block_sensors: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (b, us) in blocks.iter().enumerate() {
        for &u in us {
            let x = &demand.units[u];
            block_memory[b] = block_memory[b].saturating_add(x.memory);
            if let Some(pin) = &x.pin {
                let Some(d) = supply.devices.iter().position(|d| d.id == *pin) else {
                    return Err(bad(&format!("graph.units[{u}].pin"), format!("device {pin} is not in the device map")));
                };
                if block_pin[b].is_some_and(|p| p != d) {
                    return Err(SplitError::pinned_conflict(us.iter().filter(|&&v| demand.units[v].pin.is_some()).map(|&v| v as u64), [supply.devices[block_pin[b].unwrap()].id.clone(), pin.clone()]));
                }
                if !used.contains(&d) {
                    return Err(bad(&format!("graph.units[{u}].pin"), format!("device {pin} is not among the devices in use")));
                }
                block_pin[b] = Some(d);
            }
            if let Some(s) = &x.sensor {
                let of_block = block_sensors.entry(b).or_default();
                if !of_block.contains(s) {
                    of_block.push(s.clone());
                }
            }
        }
    }
    let shared: Vec<(u64, Vec<usize>)> = demand
        .shared
        .iter()
        .map(|w| {
            let mut users: Vec<usize> = w.units.iter().flat_map(|&(a, b)| a..=b).map(|u| block_of[u]).collect();
            users.sort_unstable();
            users.dedup();
            (w.bytes, users)
        })
        .collect();
    let mut held_start: Vec<usize> = Vec::new();
    if !demand.held.is_empty() {
        for (i, h) in demand.held.iter().enumerate() {
            if h.unit >= n || h.first > h.last || (i > 0 && demand.held[i - 1].unit > h.unit) {
                return Err(bad(&format!("graph.held[{i}]"), "a row needs an existing unit and a last position not before the first, in increasing order of unit".to_string()));
            }
        }
        held_start = (0..=n).map(|u| demand.held.partition_point(|h| h.unit < u)).collect();
    }
    let block_held: Vec<u64> = if held_start.is_empty() {
        vec![0; nb]
    } else {
        blocks.iter().map(|us| memory::peak(us.iter().flat_map(|&u| &demand.held[held_start[u]..held_start[u + 1]]).map(|h| (h.bytes, h.first, h.last)))).collect()
    };
    let mut block_alone: Vec<u64> = block_memory.iter().zip(&block_held).map(|(&m, &h)| m.saturating_add(h)).collect();
    for (bytes, users) in &shared {
        for &b in users {
            block_alone[b] = block_alone[b].saturating_add(*bytes);
        }
    }
    // the rules are looked at in the order in which their errors are reported: units fixed to different devices
    // (above), then sensors, then groups too large for any device
    // A unit with a sensor goes to a device that can read it: one in the unit's zone if it has a zone, else the
    // nearest one if positions are known, else any (REQ-MAP-9). Every unit and sensor without such a device is
    // named in the error.
    let mut block_devices: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut missing: Vec<(usize, String)> = Vec::new();
    for (b, us) in blocks.iter().enumerate() {
        for &u in us {
            let x = &demand.units[u];
            let Some(s) = &x.sensor else { continue };
            let mut devs: Vec<usize> = used.iter().copied().filter(|&d| supply.devices[d].sensors.contains(s) && block_pin[b].is_none_or(|p| p == d)).collect();
            if let Some(zone) = &x.zone {
                devs.retain(|&d| supply.devices[d].zone.as_ref() == Some(zone));
            } else if let Some(at) = x.pos {
                let near: Vec<(u128, usize)> = devs.iter().filter_map(|&d| supply.devices[d].pos.map(|p| (distance_um(at, p), d))).collect();
                if let Some(&(least, _)) = near.iter().min() {
                    devs = near.iter().filter(|&&(dist, _)| dist == least).map(|&(_, d)| d).collect();
                }
            }
            // the block's devices suit all its units
            let all = match block_devices.remove(&b) {
                Some(before) => before.into_iter().filter(|d| devs.contains(d)).collect::<Vec<usize>>(),
                None => devs,
            };
            if all.is_empty() {
                missing.push((u, s.clone()));
            }
            block_devices.insert(b, all);
        }
    }
    if let Some((u, s)) = missing.first() {
        // a runtime that no device has is reported as what it is
        if let Some(runtime) = s.strip_prefix(RUNTIME_PREFIX) {
            return Err(SplitError::no_runtime_device(*u as u64, runtime));
        }
        let mut e = SplitError::no_sensor_device(*u as u64, s.clone());
        if let Some(zone) = demand.units[*u].zone.as_ref().filter(|_| used.iter().any(|&d| supply.devices[d].sensors.contains(s))) {
            e.message = format!("unit {u} needs a sensor of kind {s:?} in zone {zone:?}, and the devices that have one are in other zones");
        }
        if let crate::error::Json::Object(details) = &mut e.details {
            use crate::error::Json;
            details.insert(
                "missing".to_string(),
                Json::Array(missing.iter().map(|(u, s)| Json::object([("unit", Json::UInt(*u as u64)), ("sensor", Json::Str(s.clone()))])).collect()),
            );
        }
        return Err(e);
    }
    for (b, us) in blocks.iter().enumerate() {
        // a block of more than one unit must fit some device (REQ-SP-1)
        let largest = used.iter().map(|&d| mem_limit[d]).max().unwrap_or(0);
        if !merge_uncuttable && us.len() > 1 && block_alone[b] > largest {
            // (one that is not among the devices chosen can: then it is the choice that does not do)
            if (0..nd).any(|d| supply.devices[d].takes_parts() && block_alone[b] <= mem_limit[d]) {
                return Err(SplitError::infeasible_memory(block_alone[b], largest));
            }
            let group = us.iter().find_map(|&u| demand.units[u].group);
            return Err(SplitError::constraint_too_large(group.unwrap_or(us[0] as u64), block_alone[b], largest));
        }
    }
    // one-way couplings between fields, and an order of the fields that follows them
    let nf = demand.fields.len();
    let mut between: alloc::collections::BTreeSet<(usize, usize)> = Default::default();
    if nf > 1 {
        for e in &demand.edges {
            let (fs, fd) = (demand.units[e.src].field, demand.units[e.dst].field);
            if fs != fd {
                between.insert((fs, fd));
            }
        }
    }
    let mut links: Vec<(usize, usize)> = between.iter().copied().filter(|&(x, y)| !between.contains(&(y, x))).collect();
    let mut link_order: Vec<usize> = Vec::new();
    {
        let mut waits = vec![0usize; nf];
        for &(_, y) in &links {
            waits[y] += 1;
        }
        let mut ready: Vec<usize> = (0..nf).filter(|&f| waits[f] == 0).collect();
        while let Some(f) = ready.pop() {
            link_order.push(f);
            for &(x, y) in &links {
                if x == f {
                    waits[y] -= 1;
                    if waits[y] == 0 {
                        ready.push(y);
                    }
                }
            }
        }
        if link_order.len() != nf {
            // a cycle: no order, one exchange per step
            links.clear();
            link_order.clear();
        }
    }
    let edge_link: Vec<u32> = if links.is_empty() {
        Vec::new()
    } else {
        demand.edges.iter().map(|e| links.binary_search(&(demand.units[e.src].field, demand.units[e.dst].field)).map_or(u32::MAX, |k| k as u32)).collect()
    };
    let mut cloud_lat = vec![0u128; nd_all];
    let mut block_tolerates = Vec::new();
    if used.iter().any(|&d| supply.devices[d].cloud) {
        block_tolerates.resize(nb, u128::MAX);
        for &c in used.iter().filter(|&&d| supply.devices[d].cloud) {
            cloud_lat[c] = supply.way_to_site(c);
        }
        for e in &demand.edges {
            if let Timescale::Seconds(t) = e.timescale_s {
                let tolerates = t.num().saturating_mul(1_000_000_000) / (t.den().saturating_mul(k)).max(1);
                for u in [e.src, e.dst] {
                    let b = block_of[u];
                    block_tolerates[b] = block_tolerates[b].min(tolerates);
                }
            }
        }
    }
    let block_dist = if demand.units.iter().any(|u| u.pos.is_some()) && used.iter().any(|&d| supply.devices[d].pos.is_some()) {
        let mut dist = vec![0u128; nb * nd_all];
        for (b, us) in blocks.iter().enumerate() {
            for &u in us {
                let Some(at) = demand.units[u].pos else { continue };
                for &d in &used {
                    if let Some(p) = supply.devices[d].pos {
                        dist[b * nd_all + d] = dist[b * nd_all + d].saturating_add(distance_um(at, p));
                    }
                }
            }
        }
        Some(dist)
    } else {
        None
    };
    // units and devices of which one has no position are near when their zones are the same (REQ-MAP-4)
    let by_zone = |u: &DemandUnit, d: &SupplyDevice| (u.pos.is_none() || d.pos.is_none()) && u.zone.is_some() && d.zone.is_some();
    let zoned = demand.units.iter().any(|u| u.zone.is_some()) && used.iter().any(|&d| supply.devices[d].zone.is_some());
    let block_place = if zoned && demand.units.iter().any(|u| used.iter().any(|&d| by_zone(u, &supply.devices[d]))) {
        let mut place = block_dist.clone().unwrap_or_else(|| vec![0u128; nb * nd_all]);
        for (u, x) in demand.units.iter().enumerate().filter(|(_, x)| x.zone.is_some()) {
            for &d in used.iter().filter(|&&d| by_zone(x, &supply.devices[d]) && supply.devices[d].zone != x.zone) {
                let p = &mut place[block_of[u] * nd_all + d];
                *p = p.saturating_add(OTHER_ZONE);
            }
        }
        Some(place)
    } else {
        None
    };
    let block_nb = Lists::of_pairs(nb, || {
        (0..demand.edges.len()).map(|i| (block_of[demand.edges.src(i)], block_of[demand.edges.dst(i)])).filter(|(a, b)| a != b).flat_map(|(a, b)| [(a, b), (b, a)])
    })
    .sorted();
    let mut edge_start = vec![0usize; n + 1];
    for e in &demand.edges {
        edge_start[e.src + 1] += 1;
    }
    for u in 0..n {
        edge_start[u + 1] += edge_start[u];
    }
    let step_rate = demand.units.iter().map(|u| u.rate_hz).fold(Ratio::ZERO, |m, r| if r > m { r } else { m });
    let mut interval = Vec::with_capacity(n);
    let mut interval_lcm: u64 = 1;
    // (the sensors' rates after the units')
    for (u, r) in demand.units.iter().map(|x| x.rate_hz).enumerate().chain(demand.deliveries.iter().map(|d| (d.unit, d.rate_hz))) {
        // step rate / the unit's rate, which must be a whole number of steps
        let (num, den) = (step_rate.num() * r.den(), step_rate.den() * r.num());
        if den == 0 || num % den != 0 || num / den > 1_000_000 {
            return Err(bad(
                &format!("graph.units[{u}].rate_hz"),
                format!("unit {u} updates {} times per second, which does not divide the step rate {}", r.text(), step_rate.text()),
            ));
        }
        let k = (num / den) as u64;
        interval.push(k);
        interval_lcm = interval_lcm / (gcd(interval_lcm as u128, k as u128) as u64) * k;
        if interval_lcm > 1_000_000_000 {
            return Err(bad(&format!("graph.units[{u}].rate_hz"), "the update rates have no common period below 10^9 steps".to_string()));
        }
    }
    let mut deliveries = Vec::with_capacity(demand.deliveries.len());
    for (d, every) in demand.deliveries.iter().zip(interval.split_off(n)) {
        let from = supply.devices.iter().position(|x| x.id == d.device).ok_or_else(|| bad(&format!("deliveries of unit {}", d.unit), format!("`{}` is not a device of the device map", d.device)))?;
        deliveries.push((block_of[d.unit], from, d.bytes, every));
    }
    for (b, us) in blocks.iter().enumerate() {
        for &u in us {
            block_compute[b] += demand.units[u].compute as u128 * (interval_lcm / interval[u]) as u128;
        }
    }
    // the first tie rule: strength times bytes, or strength alone for an edge of a field solved by iteration
    let edge_tie: Costs = demand
        .edges
        .iter()
        .map(|e| {
            let f = fixed(e.strength);
            if demand.fields[demand.units[e.src].field].iterative || demand.fields[demand.units[e.dst].field].iterative {
                f
            } else {
                f.saturating_mul(e.bytes as u128)
            }
        })
        .collect();
    // the common denominator of the step time: compute is in operations per `interval_lcm` steps over flops,
    // transfer in bits per `interval_lcm` steps over bits per second, latency in nanoseconds
    let lcm128 = interval_lcm as u128;
    let dens = || supply.devices.iter().map(|d| d.flops).chain(supply.networks.iter().map(|n| n.capacity_bps)).map(|x| lcm128 * x.max(1) as u128);
    let t_den: u128 = dens().try_fold(1_000_000_000u128, |t, x| (t / gcd(t, x)).checked_mul(x)).unwrap_or(0);
    let over = |x: u128| if t_den > 0 { t_den / x } else { 0 };
    let den_comp: Vec<u128> = supply.devices.iter().map(|d| over(lcm128 * d.flops.max(1) as u128)).collect();
    let den_net: Vec<u128> = supply.networks.iter().map(|n| over(lcm128 * n.capacity_bps.max(1) as u128)).collect();
    let den_ns = over(1_000_000_000);
    let balance = (settings.parts == Parts::All).then(|| (settings.balance_tolerance.0 as u128, settings.balance_tolerance.1.max(1) as u128));
    let edge_face: Vec<u8> = demand
        .edges
        .iter()
        .map(|e| {
            if e.kind != Kind::Flux {
                return 0;
            }
            let back = demand.edges.find(e.dst, e.src).is_some_and(|k| demand.edges.what(k).kind == Kind::Flux);
            if back {
                1
            } else {
                2
            }
        })
        .collect();
    let edge_block: Vec<u32> = demand.edges.iter().map(|e| block_of[e.dst] as u32).collect();
    let mut near_start = Vec::with_capacity(nb + 1);
    let mut near: Vec<u32> = Vec::with_capacity(demand.edges.len());
    let mut near_cost = Costs::default();
    near_start.push(0);
    let mut row: Vec<(u32, u128)> = Vec::new();
    for (b, us) in blocks.iter().enumerate() {
        row.clear();
        for &u in us {
            for i in edge_start[u]..edge_start[u + 1] {
                if edge_block[i] as usize != b {
                    row.push((edge_block[i], if realtime { 1 + (edge_e[i] >> 32) } else { demand.edges.what(i).bytes as u128 }));
                }
            }
        }
        row.sort_unstable_by_key(|&(o, _)| o);
        for of_one in row.chunk_by(|x, y| x.0 == y.0) {
            near.push(of_one[0].0);
            near_cost.push(of_one.iter().fold(0u128, |x, y| x.saturating_add(y.1)));
        }
        near_start.push(near.len());
    }
    let alike: Vec<bool> = (0..n)
        .map(|u| {
            let own = edge_start[u]..edge_start[u + 1];
            let first = own.start;
            !realtime
                && own.into_iter().all(|i| {
                    let (e, f) = (demand.edges.what(i), demand.edges.what(first));
                    (edge_face[i] == 0 || !demand.fields[demand.units[u].field].flux_form) && e.bytes == f.bytes && interval[demand.edges.dst(i)] == interval[demand.edges.dst(first)] && edge_link.get(i) == edge_link.get(first)
                })
        })
        .collect();
    // (a module's messages hold 64-bit numbers, whatever it computes in)
    let module = |d: usize| supply.modules.get(d).is_some_and(Option::is_some);
    let mut single: Vec<bool> = supply.devices.iter().enumerate().map(|(d, x)| demand.values_in_device_format && x.numeric == crate::device_map::Numeric::F32 && !module(d)).collect();
    if single.iter().filter(|&&x| x).count() < 2 {
        single.clear();
    }
    let mut block_fits: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for b in 0..nb {
        let fits = |d: usize| {
            // units added to a device only raise its compute per second, so what is too much alone stays so
            let in_time = !realtime
                || settings.deadline_s.is_some()
                || mul_wide(block_compute[b], step_rate.num()) <= mul_wide(supply.devices[d].flops.max(1) as u128 * interval_lcm as u128, step_rate.den());
            in_time && block_alone[b] <= mem_limit[d]
        };
        if used.iter().any(|&d| !fits(d)) {
            let devs: Vec<usize> = used.iter().copied().filter(|&d| fits(d)).collect();
            if !devs.is_empty() {
                block_fits.insert(b, devs);
            }
        }
    }
    let hops = used.iter().flat_map(|&a| used.iter().map(move |&b| hop_cost(supply, a, b))).collect();
    let mut place_in_used = vec![usize::MAX; nd];
    for (k, &d) in used.iter().enumerate() {
        place_in_used[d] = k;
    }
    Ok(Ctx {
        hops,
        place_in_used,
        by_count: core::cell::Cell::new(false),
        edge_face,
        balance,
        t_den,
        den_comp,
        den_net,
        den_ns,
        edge_tie,
        demand,
        supply,
        all_used: settings.parts == Parts::All,
        used,
        mem_limit,
        block_of,
        blocks,
        block_compute,
        block_memory,
        block_alone,
        block_held,
        held_start,
        spans: memory::Spans::of(demand),
        sends_start: if demand.sends.is_empty() { Vec::new() } else { (0..=n).map(|u| demand.sends.partition_point(|x| x.src < u)).collect() },
        positions: demand.held.iter().map(|h| h.last as usize + 1).max().unwrap_or(0),
        single,
        shared,
        block_pin,
        block_sensors,
        block_devices,
        cloud_lat,
        block_tolerates,
        block_fits,
        links,
        link_order,
        edge_link,
        block_dist,
        block_place,
        block_nb,
        edge_block,
        near_start,
        near,
        near_cost,
        alike,
        edge_start,
        limit: settings.exhaustive_limit,
        deliveries,
        interval,
        interval_lcm,
        step_rate,
        realtime,
        deadline: settings.deadline_s,
        pair_energy,
        power_budget: settings.power_budget_w.map(|b| (scaled96(b), b)),
        energy_weight: fixed(settings.energy_weight),
        edge_e,
        edge_max_lat,
        pair_lat,
        evals: core::cell::Cell::new(0),
        exchanged: core::cell::RefCell::new(Exchanged { place: vec![0; nd_all * nd_all], pairs: Vec::new() }),
        runs_memo: core::cell::RefCell::new(BTreeMap::new()),
        evaluated: core::cell::RefCell::new(BTreeMap::new()),
        furthest: core::cell::RefCell::new(None),
    })
}

/// A walk over the used devices that only steps between devices sharing a network and visits every device, when
/// that needs coming back through a device (a star, a tree): depth first from the device with the fewest direct
/// neighbours, lower numbers first. `None` when a simple chain exists along the walk already (no device twice)
/// or the direct links do not join all devices.
fn device_walk(ctx: &Ctx) -> Option<Vec<usize>> {
    let s = ctx.supply;
    let used = &ctx.used;
    let direct = |a: usize, b: usize| s.paths[a][b].as_ref().is_some_and(|p| p.networks.len() == 1);
    let degree = |a: usize| used.iter().filter(|&&b| b != a && direct(a, b)).count();
    let start = *used.iter().min_by_key(|&&d| (degree(d), d))?;
    let mut seen = vec![false; s.devices.len()];
    let mut walk = Vec::new();
    // (device, next neighbour to try)
    let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
    seen[start] = true;
    walk.push(start);
    while let Some(&mut (d, ref mut next)) = stack.last_mut() {
        let child = used.iter().copied().skip(*next).find(|&c| !seen[c] && direct(d, c));
        match child {
            Some(c) => {
                *next = used.iter().position(|&x| x == c).unwrap() + 1;
                if *walk.last().unwrap() != d {
                    walk.push(d);
                }
                seen[c] = true;
                walk.push(c);
                stack.push((c, 0));
            }
            None => {
                stack.pop();
            }
        }
    }
    if used.iter().any(|&d| !seen[d]) || walk.len() == used.len() {
        return None;
    }
    Some(walk)
}

/// Consecutive runs of `order` for the visits of `walk`: a device's share of the compute by speed is divided
/// evenly among its visits.
fn walk_runs(ctx: &Ctx, order: &[usize], walk: &[usize]) -> Vec<usize> {
    let s = ctx.supply;
    let visits = |d: usize| walk.iter().filter(|&&x| x == d).count() as u128;
    // every visit's share as a numerator over one common denominator
    let common: u128 = ctx.used.iter().map(|&d| visits(d)).fold(1u128, |l, v| l / gcd(l, v) * v);
    let share: Vec<u128> = walk.iter().map(|&d| s.devices[d].flops.max(1) as u128 * (common / visits(d))).collect();
    let speed: u128 = share.iter().sum::<u128>().max(1);
    let total: u128 = order.iter().map(|&b| ctx.size(b)).sum::<u128>().max(1);
    let mut a = vec![walk[0]; ctx.blocks.len()];
    let (mut k, mut acc, mut upto) = (0usize, 0u128, share[0]);
    for &b in order {
        let c = ctx.size(b);
        // move on when the middle of this group lies past the end of the visit's share
        while k + 1 < walk.len() && (2 * acc + c).saturating_mul(speed) > (2 * total).saturating_mul(upto) {
            k += 1;
            upto += share[k];
        }
        a[b] = walk[k];
        acc += c;
    }
    a
}

/// A used device that cannot get a group of its own whatever the assignment, when every used device must get one:
/// the devices are given groups they may hold, each group to one device, the fastest devices first (lower number
/// first among equals). `None` when all of them can have one.
fn device_without_group(ctx: &Ctx) -> Option<usize> {
    let nb = ctx.blocks.len();
    let mut holder = vec![usize::MAX; nb];
    let mut devices = ctx.used.clone();
    devices.sort_by(|&a, &b| ctx.supply.devices[b].flops.cmp(&ctx.supply.devices[a].flops).then(a.cmp(&b)));
    let mut seen = vec![usize::MAX; nb]; // the round in which a group was looked at
    let mut first_free = 0; // no group before it is free
    for (round, &d) in devices.iter().enumerate() {
        while first_free < nb && holder[first_free] != usize::MAX {
            first_free += 1;
        }
        if first_free < nb && ctx.allowed(first_free, d) {
            holder[first_free] = d;
            continue;
        }
        // breadth first over groups: a free one, or one whose holder can move on
        let mut from = vec![usize::MAX; nb]; // the group whose holder would take this one
        let mut queue: Vec<(usize, usize)> = vec![(d, usize::MAX)]; // (device that needs a group, the one it gives up)
        let mut at = 0;
        let mut end = None;
        'search: while at < queue.len() {
            let (dev, gives) = queue[at];
            at += 1;
            for b in 0..nb {
                if seen[b] == round || !ctx.allowed(b, dev) {
                    continue;
                }
                seen[b] = round;
                from[b] = gives;
                if holder[b] == usize::MAX {
                    end = Some(b);
                    break 'search;
                }
                queue.push((holder[b], b));
            }
        }
        let Some(mut b) = end else { return Some(d) };
        // hand the groups on along the way back
        while from[b] != usize::MAX {
            holder[b] = holder[from[b]];
            b = from[b];
        }
        holder[b] = d;
    }
    None
}

/// The candidates built from orders of the groups of units: consecutive runs along each, and halvings along them,
/// for parts sized to the devices' speeds, by units, and to what the communication leaves of the step. Only the
/// orders from `first` on are used alone; the halving that picks the best order at every level looks at all.
fn build_by_orders(ctx: &Ctx, orders: &[(String, Vec<usize>)], first: usize, chain: &[usize], cands: &mut Vec<Candidate>) {
    let nb = ctx.blocks.len();
    let pinned_ok = |a: &[usize]| (0..nb).all(|b| ctx.allowed(b, a[b]));
    let add = |label: String, assign: Vec<usize>, objective: Objective, cands: &mut Vec<Candidate>| {
        if !cands.iter().any(|c| c.assign == assign) {
            cands.push(Candidate { label, assign, objective });
            keep_best(ctx, cands, IMPROVED);
        }
    };
    let mut dev_orders: Vec<(&str, Vec<usize>)> = vec![("devices along the networks", chain.to_vec())];
    if ctx.used != *chain {
        dev_orders.push(("devices in map order", ctx.used.clone()));
    }
    let nd = ctx.supply.devices.len();
    // every candidate built with the given shares of the compute per device
    // position of every block in every order
    let pos: Vec<Vec<usize>> = orders
        .iter()
        .map(|(_, o)| {
            let mut p = vec![0; nb];
            for (i, &b) in o.iter().enumerate() {
                p[b] = i;
            }
            p
        })
        .collect();
    let built: core::cell::RefCell<Vec<(Vec<u128>, bool)>> = core::cell::RefCell::new(Vec::new());
    let build = |weight: &[u128], sized: &str, cands: &mut Vec<Candidate>| {
        // the same shares again would give the same candidates again
        let shares = (weight.to_vec(), ctx.by_count.get());
        if built.borrow().contains(&shares) {
            return;
        }
        built.borrow_mut().push(shares);
        for (oname, order) in &orders[first..] {
            let mut rev = order.clone();
            rev.reverse();
            for (way, o) in [("", order), (", backwards", &rev)] {
                for (dname, devs) in &dev_orders {
                    if let Some((a, obj)) = best_runs(ctx, o, devs, weight) {
                        if pinned_ok(&a) {
                            add(format!("consecutive runs by {oname}{way}, {dname}, {sized}"), a, obj, cands);
                        }
                    }
                }
            }
        }
        for (dname, devs) in &dev_orders {
            // halving along the order with the fewest bytes across at each level, and along each order alone
            let tables = Halving::of(ctx);
            let halve = |only: Option<usize>| -> Vec<(bool, Option<Vec<usize>>)> {
                let mut tied = false;
                let mut found = vec![(false, bisect(&tables, &pos, devs, weight, only, false, &mut tied))];
                // without equal places to choose between it would be the same halving again
                if tied {
                    found.push((true, bisect(&tables, &pos, devs, weight, only, true, &mut tied)));
                }
                found
            };
            // the first uses the threads itself, the others are one order each
            let all = halve(None);
            let alone = in_threads(tables.threads(nb), orders.len() - first, &|_, i| halve(Some(first + i)), &mut Scratch::default());
            for (only, found) in core::iter::once(None).chain((first..orders.len()).map(Some)).zip(core::iter::once(all).chain(alone)) {
                for (later, a) in found {
                    if let Some(mut a) = a {
                        ctx.repair(&mut a);
                        if pinned_ok(&a) {
                            if let Some(o) = ctx.key_once(&a) {
                                let along = only.map_or("the order with the fewest bytes across".to_string(), |k| orders[k].0.clone());
                                let side = if later { ", device chain cut at the later of equal places" } else { "" };
                                add(format!("recursive halving by {along}{side}, {dname}, {sized}"), a, o, cands);
                            }
                        }
                    }
                }
            }
        }
    };
    let mut weight = vec![1u128; nd];
    for &d in &ctx.used {
        weight[d] = ctx.supply.devices[d].flops.max(1) as u128;
    }
    build(&weight, "sized to the devices' speeds", cands);
    // the same with parts sized by their number of units: units of unequal compute (fewer inputs at a
    // border) otherwise bend an otherwise straight cut
    ctx.by_count.set(true);
    build(&weight, "units counted, sized to the devices' speeds", cands);
    ctx.by_count.set(false);
    // then sized to what each device has left of the step after its communication: from the best candidate so
    // far, the time T* at which the devices' remaining times, times their speeds, add up to the whole compute
    let total: u128 = ctx.block_compute.iter().map(|&c| c as u128).sum();
    for round in 1..=3 {
        let best = cands.iter().min_by(|x, y| x.objective.cmp(&y.objective).then_with(|| x.assign.cmp(&y.assign)));
        let Some(best) = best else { break };
        let Some(ev) = ctx.eval(&best.assign) else { break };
        // communication time of each device in nanoseconds
        let comm: Vec<u128> = (0..nd).map(|d| (ev.transfer_as[d] + ev.latency_as[d]) / AS_PER_NS).collect();
        let flops = |d: usize| ctx.supply.devices[d].flops.max(1) as u128;
        // compute done by time t (ns): sum of flops * (t - comm) / 1e9
        let done = |t: u128| -> u128 { ctx.used.iter().map(|&d| flops(d) * t.saturating_sub(comm[d]) / 1_000_000_000).sum() };
        let (mut lo, mut hi) = (0u128, 1u128);
        while done(hi) < total && hi < u128::MAX >> 70 {
            hi *= 2;
        }
        while lo < hi {
            let mid = (lo + hi) / 2;
            if done(mid) >= total {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        // both sets of shares on one scale (parts per 2^40 of the whole compute), then four steps from the
        // shares in use towards the shares by time left: a device whose communication alone fills the step
        // would otherwise get nothing at once, and a part too thin to separate its neighbours sends their
        // traffic through it
        const WHOLE: u128 = 1 << 40;
        let scaled = |v: &[u128]| -> Vec<u128> {
            let sum: u128 = ctx.used.iter().map(|&d| v[d]).sum::<u128>().max(1);
            (0..nd).map(|d| if ctx.used.contains(&d) { (v[d] * WHOLE / sum).max(1) } else { 1 }).collect()
        };
        let mut left = vec![0u128; nd];
        for &d in &ctx.used {
            left[d] = flops(d) * lo.saturating_sub(comm[d]) / 1_000_000;
        }
        let (from, to) = (scaled(&weight), scaled(&left));
        if from == to {
            break;
        }
        for step in 1..=4u128 {
            let mixed: Vec<u128> = (0..nd).map(|d| ((from[d] * (4 - step) + to[d] * step) / 4).max(1)).collect();
            build(&mixed, &format!("sized {step}/4 of the way to the time left after communication (round {round})"), cands);
        }
        weight = to;
    }
}

/// The axes of a regular grid, as orders of the groups of units, when the couplings show one: units numbered line
/// by line, whose couplings join numbers that differ by 1 along a line, by the line's length across lines, by the
/// plane's size across planes. Empty when the numbers show less than two axes.
fn grid_axes(ctx: &Ctx) -> Vec<Vec<usize>> {
    let nb = ctx.blocks.len();
    // the differences of the numbers of coupled groups
    let mut steps: alloc::collections::BTreeSet<usize> = Default::default();
    for (b, near) in ctx.block_nb.iter().enumerate() {
        for &o in near.iter().filter(|&&o| o > b) {
            steps.insert(o - b);
            if steps.len() > 64 {
                // no stencil on a grid
                return Vec::new();
            }
        }
    }
    let mut strides = vec![1usize];
    for &d in &steps {
        let last = *strides.last().unwrap();
        // the next axis: whole lines of the axis before, and no coupling along the axes found leaves its line (a
        // diagonal one may)
        let inside = |b: usize, o: usize| o <= b || !strides.contains(&(o - b)) || o / d == b / d;
        if d > last && d % last == 0 && nb % d == 0 && nb > d && ctx.block_nb.iter().enumerate().all(|(b, near)| near.iter().all(|&o| inside(b, o))) {
            strides.push(d);
        }
    }
    if strides.len() < 2 {
        return Vec::new();
    }
    let ends: Vec<usize> = strides.iter().skip(1).copied().chain([nb]).collect();
    strides
        .iter()
        .zip(ends)
        .map(|(&stride, end)| {
            let mut o: Vec<usize> = (0..nb).collect();
            // (stable: equal places stay in the order of their numbers)
            o.sort_by_key(|&b| b % end / stride);
            o
        })
        .collect()
}

/// Why a group of units has no device: those that may hold it (its fixed device, those with its sensors) are all too
/// small for it, or in realtime mode too slow, while others that may not are not. `None` when every group has one.
fn homeless(ctx: &Ctx) -> Option<MatchError> {
    let mut slow = None;
    for b in (0..ctx.blocks.len()).filter(|b| ctx.block_fits.contains_key(b) && !ctx.used.iter().any(|&d| ctx.allowed(*b, d))) {
        let may = || ctx.used.iter().copied().filter(|&d| ctx.may_hold(b, d));
        let Some(most) = may().map(|d| ctx.mem_limit[d]).max() else { continue };
        if ctx.block_alone[b] > most {
            return Some(SplitError::infeasible_memory(ctx.block_alone[b], most));
        }
        if slow.is_none() {
            // the fastest of them; seconds of work per second against one second
            let d = may().filter(|&d| ctx.block_alone[b] <= ctx.mem_limit[d]).max_by(|&x, &y| ctx.supply.devices[x].flops.cmp(&ctx.supply.devices[y].flops).then(y.cmp(&x)))?;
            let work = ctx.blocks[b].iter().map(|&u| &ctx.demand.units[u]).fold(Ratio::ZERO, |x, u| u.rate_hz.checked_mul(Ratio::from_int(u.compute)).and_then(|y| x.checked_add(y)).unwrap_or(x));
            let needs = work.checked_div(Ratio::from_int(ctx.supply.devices[d].flops.max(1))).unwrap_or(work);
            slow = Some(SplitError::infeasible_compute(ctx.supply.devices[d].id.clone(), needs.text(), "1"));
        }
    }
    slow
}

/// All candidates for the used devices of `ctx`, best first.
fn search(ctx: &Ctx, settings: &Settings) -> Result<Vec<Candidate>, MatchError> {
    let nb = ctx.blocks.len();
    if ctx.all_used && ctx.used.len() > nb {
        let reason = format!(
            "{} devices must each get a part but only {} groups of units can be separated; use parts = auto or fewer devices",
            ctx.used.len(),
            nb
        );
        return Err(bad_input("settings.parts", reason));
    }
    if ctx.all_used {
        // no search can find what does not exist
        if let Some(d) = device_without_group(ctx) {
            return Err(ctx.no_unit_for(d));
        }
    }
    if let Some(e) = homeless(ctx) {
        return Err(e);
    }
    let mut cands: Vec<Candidate> = Vec::new();
    let add = |label: String, assign: Vec<usize>, objective: Objective, cands: &mut Vec<Candidate>| {
        if !cands.iter().any(|c| c.assign == assign) {
            cands.push(Candidate { label, assign, objective });
        }
    };
    let pinned_ok = |a: &[usize]| (0..nb).all(|b| ctx.allowed(b, a[b]));
    if let Some((a, o)) = exhaustive(ctx) {
        // every assignment was tried: nothing else can be better
        add("every assignment tried".to_string(), a, o, &mut cands);
    }
    let exhaustive_done = !cands.is_empty();
    let orders = orders(ctx);
    let chain = device_chain(ctx);
    if !exhaustive_done {
        // the first solution when units and devices have positions: every group on its nearest device that may
        // hold it (REQ-MAP-4); the steps below start from it as from any other candidate
        if let Some(dist) = ctx.block_place.as_ref().or(ctx.block_dist.as_ref()) {
            let nd = ctx.supply.devices.len();
            let mut a = vec![ctx.used[0]; nb];
            // with zones: the groups that are equally near to the same several devices (all those of a zone)
            let mut shared: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
            for (b, x) in a.iter_mut().enumerate() {
                let near = |d: usize| dist[b * nd + d];
                let located = |d: usize| ctx.supply.devices[d].pos.is_some() || (ctx.block_place.is_some() && ctx.supply.devices[d].zone.is_some());
                let may: Vec<usize> = ctx.used.iter().copied().filter(|&d| located(d) && ctx.allowed(b, d)).collect();
                let Some(least) = may.iter().map(|&d| near(d)).min() else { continue };
                let nearest: Vec<usize> = may.into_iter().filter(|&d| near(d) == least).collect();
                *x = nearest[0];
                if ctx.block_place.is_some() && nearest.len() > 1 {
                    shared.entry(nearest).or_default().push(b);
                }
            }
            // they are divided among those devices in their order, by the devices' speeds
            for (devs, groups) in shared {
                let speed: u128 = devs.iter().map(|&d| ctx.supply.devices[d].flops.max(1) as u128).sum();
                let total: u128 = groups.iter().map(|&b| ctx.size(b)).sum::<u128>().max(1);
                let (mut k, mut share, mut before) = (0, ctx.supply.devices[devs[0]].flops.max(1) as u128, 0u128);
                for b in groups {
                    let size = ctx.size(b);
                    // the middle of the group decides whose it is
                    while k + 1 < devs.len() && mul_wide(2 * before + size, speed) > mul_wide(2 * total, share) {
                        k += 1;
                        share += ctx.supply.devices[devs[k]].flops.max(1) as u128;
                    }
                    a[b] = devs[k];
                    before += size;
                }
            }
            ctx.repair(&mut a);
            if pinned_ok(&a) {
                if let Some(o) = ctx.key(&a) {
                    // it is corrected by the rules whatever its rank: it often is a little out of balance, and
                    // would come last among the candidates for that
                    let (mut b, mut k) = (a.clone(), o.clone());
                    let mut budget = (150_000_000 / ctx.demand.edges.len().max(1) as u64).min(settings.refine_limit).max(64) / 4;
                    refine(ctx, &mut b, &mut k, &mut budget);
                    add("every unit on its nearest device".to_string(), a, o, &mut cands);
                    add("every unit on its nearest device, then single moves".to_string(), b, k, &mut cands);
                }
            }
        }
        // devices that are not all joined directly: runs along a walk that only steps between devices sharing a
        // network, coming back through a device where it must (REQ-MAP-2), so that no interface is relayed
        if let Some(walk) = device_walk(ctx) {
            for (oname, order) in &orders {
                let mut rev = order.clone();
                rev.reverse();
                for (way, o) in [("", order), (", backwards", &rev)] {
                    let mut a = walk_runs(ctx, o, &walk);
                    ctx.repair(&mut a);
                    if pinned_ok(&a) {
                        if let Some(obj) = ctx.key(&a) {
                            add(format!("consecutive runs by {oname}{way}, along a walk over directly joined devices"), a, obj, &mut cands);
                        }
                    }
                }
            }
        }
    }
    if !exhaustive_done && ctx.used.len() <= nb {
        build_by_orders(ctx, &orders, 0, &chain, &mut cands);
    }
    if exhaustive_done {
        sort_candidates(ctx, &mut cands);
    } else {
        improve(ctx, settings, &mut cands);
        // A regular grid whose units have no positions: its axes, read from the numbers of the units that are
        // coupled, are orders of their own. Their candidates are built and improved apart, so that the result is
        // the better of the two.
        let mut more = orders.clone();
        for (axis, o) in grid_axes(ctx).into_iter().enumerate() {
            let mut rev = o.clone();
            rev.reverse();
            if !more.iter().any(|(_, x)| *x == o || *x == rev) {
                more.push((format!("axis {axis} of the grid that the couplings show"), o));
            }
        }
        if more.len() > orders.len() && ctx.used.len() <= nb {
            let mut along: Vec<Candidate> = Vec::new();
            build_by_orders(ctx, &more, orders.len(), &chain, &mut along);
            improve(ctx, settings, &mut along);
            for c in along {
                if !cands.iter().any(|x| x.assign == c.assign) {
                    cands.push(c);
                }
            }
            sort_candidates(ctx, &mut cands);
        }
    }
    let too_narrow = ctx.furthest.borrow().as_ref().is_some_and(|(_, e)| e.code == crate::error::ErrorCode::InfeasibleBandwidth);
    if cands.is_empty() && ctx.all_used && ctx.balance.is_some() && too_narrow {
        // the bandwidth comes before the balance: splits out of balance that the networks carry
        cands = narrow::candidates(ctx, &orders, &chain);
        improve(ctx, settings, &mut cands);
    }
    if cands.is_empty() {
        // Say why. Every assignment tried so far left its first broken rule behind; two more are tried that
        // look only at the memory (largest groups first, each on the allowed device with the most room left, or
        // on the first that still has room), so that a later rule is named when the memory can be kept.
        let mut by_memory: Vec<usize> = (0..nb).collect();
        by_memory.sort_by(|&x, &y| ctx.memory_of(y).cmp(&ctx.memory_of(x)).then(x.cmp(&y)));
        // (with shared weights: which of them each group uses, and which each device has already)
        let mut uses: Vec<Vec<usize>> = vec![Vec::new(); if ctx.shared.is_empty() { 0 } else { nb }];
        for (w, (_, users)) in ctx.shared.iter().enumerate() {
            for &b in users {
                uses[b].push(w);
            }
        }
        for most_room in [true, false] {
            let mut room: Vec<u64> = ctx.mem_limit.clone();
            let mut has: Vec<Vec<bool>> = vec![vec![false; ctx.shared.len()]; ctx.supply.devices.len()];
            let mut a = vec![ctx.used[0]; nb];
            for &b in &by_memory {
                // what the group needs on a device: its own memory and the shared weights not there yet
                let needs = |d: usize, has: &[Vec<bool>]| -> u64 {
                    let more = uses.get(b).map_or(0, |ws| ws.iter().filter(|&&w| !has[d][w]).fold(0u64, |x, &w| x.saturating_add(ctx.shared[w].0)));
                    ctx.memory_of(b).saturating_add(more)
                };
                let allowed: Vec<usize> = ctx.used.iter().copied().filter(|&d| ctx.allowed(b, d)).collect();
                let left = |d: usize| room[d] as i128 - needs(d, &has) as i128;
                let pick = if most_room {
                    allowed.iter().copied().max_by(|&x, &y| left(x).cmp(&left(y)).then(y.cmp(&x)))
                } else {
                    allowed.iter().copied().find(|&d| left(d) >= 0).or(allowed.first().copied())
                };
                if let Some(d) = pick {
                    a[b] = d;
                    room[d] = room[d].saturating_sub(needs(d, &has));
                    for &w in uses.get(b).into_iter().flatten() {
                        has[d][w] = true;
                    }
                }
            }
            if let Some(e) = ctx.eval(&a).filter(|_| pinned_ok(&a)) {
                return Ok(vec![Candidate { label: "groups placed by memory, largest first".to_string(), assign: a, objective: e.objective }]);
            }
        }
        return Err(match ctx.furthest.borrow_mut().take() {
            Some((_, e)) => e,
            None => bad_input("graph.units.pin", "the units fixed to devices and the sensors leave no assignment".to_string()),
        });
    }
    Ok(cands)
}

/// The first tie rule over again, exactly, for the last candidates (at most three) of the same step time (24.4 item 3
/// of the instructions). The search compares sums of strength times bytes that were rounded down to 64.64 fixed
/// point edge by edge; over many edges that can tell equal sums apart, or take the larger for the smaller.
fn exact_strengths(ctx: &Ctx, cands: &mut [Candidate]) {
    let n = {
        let Some(first) = cands.first().map(|c| &c.objective) else { return };
        let same = |o: &Objective| (o.excess, &o.deviations, o.weighted, o.e_cut, &o.t_exact) == (first.excess, &first.deviations, first.weighted, first.e_cut, &first.t_exact);
        cands.iter().take(3).take_while(|c| same(&c.objective)).count()
    };
    if n < 2 {
        return;
    }
    let Some(sums) = cands[..n].iter().map(|c| cut_strength(ctx, &c.assign)).collect::<Option<Vec<StepTime>>>() else {
        cands[0].label.push_str(" (equal step times told apart by rounded sums of the strengths: too many different fractions for exact ones)");
        return;
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| {
        sums[x].cmp(&sums[y]).then_with(|| {
            let key = |k: usize| {
                let o = &cands[k].objective;
                (after_strength(o), &cands[k].assign)
            };
            key(x).cmp(&key(y))
        })
    });
    for i in 0..n {
        // bring the i-th of the order to its place; what stood there moves to where that one was
        let mut from = order[i];
        while from < i {
            from = order[from];
        }
        cands.swap(i, from);
    }
}

/// The exact sum over the cut edges of strength times bytes (of strength alone for a field solved by iteration), as
/// fractions; `None` when one of them leaves 128 bits.
fn cut_strength(ctx: &Ctx, assign: &[usize]) -> Option<StepTime> {
    let mut by_den: BTreeMap<u128, u128> = BTreeMap::new();
    let mut sum: Vec<(u128, u128)> = Vec::new();
    for e in &ctx.demand.edges {
        if assign[ctx.block_of[e.src]] == assign[ctx.block_of[e.dst]] {
            continue;
        }
        let iterative = [e.src, e.dst].iter().any(|&u| ctx.demand.fields[ctx.demand.units[u].field].iterative);
        // the bytes in pieces that keep the product within 128 bits: one piece, but for a very fine fraction
        let mut bytes = if iterative { 1 } else { ctx.wire(e.bytes, assign[ctx.block_of[e.src]], assign[ctx.block_of[e.dst]]) as u128 };
        let piece = u128::MAX / e.strength.num().max(1);
        if bytes / piece > 64 {
            return None;
        }
        while bytes > 0 {
            let num = e.strength.num() * bytes.min(piece);
            bytes -= bytes.min(piece);
            let slot = by_den.entry(e.strength.den()).or_insert(0);
            match slot.checked_add(num) {
                Some(x) => *slot = x,
                None => sum.push((core::mem::replace(slot, num), e.strength.den())),
            }
        }
        // many different denominators would make one very long number
        if by_den.len() > 256 {
            return None;
        }
    }
    sum.extend(by_den.into_iter().map(|(den, num)| (num, den)));
    Some(StepTime::Sum(sum))
}

/// How far a device of another zone counts for the first placement, in micrometres: a million kilometres, farther
/// than any position.
const OTHER_ZONE: u128 = 1_000_000_000_000_000;

/// The most candidates that are looked at again ([`improve`]), and that are in the result: the chosen one and three
/// alternatives.
const IMPROVED: usize = 12;
const SHOWN: usize = 4;

/// For a large model, where every candidate is a large list: only the best `n` stay. The others would not be looked
/// at again.
fn keep_best(ctx: &Ctx, cands: &mut Vec<Candidate>, n: usize) {
    if ctx.blocks.len() > 100_000 && cands.len() > n {
        sort_candidates(ctx, cands);
        cands.truncate(n);
    }
}

/// Best first.
fn sort_candidates(ctx: &Ctx, cands: &mut [Candidate]) {
    cands.sort_by(|x, y| {
        if better(ctx, &x.objective, &x.assign, &y.objective, &y.assign) {
            core::cmp::Ordering::Less
        } else if x.assign == y.assign {
            core::cmp::Ordering::Equal
        } else {
            core::cmp::Ordering::Greater
        }
    })
}

/// Improves the best candidates by exchanging devices and moving single groups, and sorts them all, best first.
fn improve(ctx: &Ctx, settings: &Settings, cands: &mut Vec<Candidate>) {
    sort_candidates(ctx, cands);
    // where devices say something about the units: every part to the device whose sensor sees most of it
    to_who_sees(ctx, cands);
    // the same parts on other devices: which device holds which part is tried pair by pair (devices that
    // are alike on their networks differ in where they stand, and parts in whom they exchange with)
    swap_devices(ctx, cands);
    sort_candidates(ctx, cands);
    keep_best(ctx, cands, IMPROVED);
    // improve the twelve best, each with an equal share of the budget
    let e = ctx.demand.edges.len().max(1) as u64;
    // bounded work: an evaluation visits every edge once
    let total = settings.refine_limit.min(150_000_000 / e).max(64);
    let top = cands.len().min(IMPROVED);
    let mut improved: Vec<Candidate> = Vec::new();
    for c in cands.iter().take(top) {
        let mut a = c.assign.clone();
        let mut o = c.objective.clone();
        let mut budget = total / top as u64;
        refine(ctx, &mut a, &mut o, &mut budget);
        if a != c.assign {
            improved.push(Candidate { label: format!("{}, then single moves", c.label), assign: a, objective: o });
            keep_best(ctx, &mut improved, SHOWN);
        }
    }
    keep_best(ctx, cands, SHOWN);
    for c in improved {
        if !cands.iter().any(|x| x.assign == c.assign) {
            cands.push(c);
        }
    }
    sort_candidates(ctx, cands);
    // single moves change whom the parts exchange with and where they lie: where the distance between units and devices
    // decides among equals, another choice of device for the parts can now be the better one
    if ctx.block_dist.is_some() {
        swap_devices(ctx, cands);
        sort_candidates(ctx, cands);
        keep_best(ctx, cands, SHOWN);
    }
}

/// [`search`] for a model whose memory is the difficulty: the devices are filled by memory ([`packing`]), and the
/// splits that keep all rules are improved like the first search's.
fn search_by_memory(ctx: &Ctx, settings: &Settings) -> Result<Vec<Candidate>, MatchError> {
    if ctx.all_used {
        if let Some(d) = device_without_group(ctx) {
            return Err(ctx.no_unit_for(d));
        }
    }
    let (mut cands, tried) = packing::pack(ctx);
    improve(ctx, settings, &mut cands);
    if !cands.is_empty() {
        return Ok(cands);
    }
    // the rule that a filled split got as far as; without one, the memory
    let furthest = ctx.furthest.borrow_mut().take().map(|(_, e)| e);
    Err(packing::not_found(furthest.unwrap_or_else(|| SplitError::infeasible_memory(0, 0)), &tried))
}

/// Matches the model against the device map and returns the chosen split with everything the partition plan
/// records about it. See the module documentation for the objective and the search.
pub fn match_split(demand: &Demand, supply: &Supply, settings: &Settings) -> Result<Matching, MatchError> {
    let found = match_or_say_why(demand, supply, settings);
    #[cfg(test)]
    let found = found.map(crate::planted::misplaced);
    found
}

fn match_or_say_why(demand: &Demand, supply: &Supply, settings: &Settings) -> Result<Matching, MatchError> {
    if let Some(device) = &settings.given {
        return describe_assignment(demand, supply, &Settings { given: None, explain: false, ..settings.clone() }, device);
    }
    let e = match match_groups(demand, supply, settings, false) {
        Err(e) if e.code == crate::error::ErrorCode::InfeasibleMemory => e,
        other => return other,
    };
    // the search found no split that keeps the memory: is there none? Where a bound does not say so, a second
    // search looks at the memory first.
    let alive: Vec<usize> = (0..supply.devices.len()).filter(|&d| supply.devices[d].takes_parts()).collect();
    if let Some(proved) = context(demand, supply, settings, alive, false).ok().and_then(|ctx| packing::proof(&ctx)) {
        return Err(proved);
    }
    match match_groups(demand, supply, settings, true) {
        // the first search's numbers, with what the second one tried
        Err(second) if rule_rank(second.code) <= rule_rank(e.code) => Err(packing::not_found(e, &packing::tried(&second))),
        other => other,
    }
}

/// Whether two devices can take part in one synchronous run: their formats give the same bits (REQ-DET-2), or one is a
/// fixed-point format, whose synchronous run goes with 64-bit floating point under a stated bound.
pub(crate) fn formats_go_together(a: crate::device_map::Numeric, b: crate::device_map::Numeric) -> bool {
    use crate::device_map::Numeric as N;
    let wide = |n: N| matches!(n, N::F64 | N::Fixed { .. });
    a == b || (wide(a) && wide(b))
}

/// [`match_split`] in synchronous mode for a model that has no number format of its own, so that every device computes in
/// its own: only devices whose formats go together get parts. Of several such groups the one with the shortest step
/// is taken (the one with the first device among equals); the devices of the others are recorded.
///
/// Errors: `E_MODE_UNSUPPORTED` when only a split over devices of different formats keeps the rules; the error of
/// [`match_split`] when none does.
pub fn match_one_format(demand: &Demand, supply: &Supply, settings: &Settings) -> Result<Matching, MatchError> {
    if let Some(device) = &settings.given {
        let mixed = settings.mode != Mode::Realtime && device.iter().any(|&d| d < supply.devices.len() && !formats_go_together(supply.devices[device[0]].numeric, supply.devices[d].numeric));
        if mixed {
            return Err(SplitError::plan_invalid("REQ-DET-2", "parts", "a split for the synchronous mode (`exact`) over devices whose number formats do not give the same bits"));
        }
        return match_split(demand, supply, settings);
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (d, x) in supply.devices.iter().enumerate().filter(|(_, x)| x.takes_parts()) {
        match groups.iter_mut().find(|g| formats_go_together(supply.devices[g[0]].numeric, x.numeric)) {
            Some(g) => g.push(d),
            None => groups.push(vec![d]),
        }
    }
    if groups.len() < 2 || settings.mode == Mode::Realtime {
        return match_split(demand, supply, settings);
    }
    let mut best: Option<Matching> = None;
    for g in &groups {
        let mut only = supply.clone();
        // (the others get no part, and are still there: a way to the site may lead to one of them)
        only.devices.iter_mut().enumerate().for_each(|(d, x)| x.parts &= g.contains(&d));
        let Ok(mut m) = match_split(demand, &only, settings) else { continue };
        m.other_format_devices = groups.iter().filter(|o| *o != g).flatten().copied().collect();
        m.other_format_devices.sort_unstable();
        // A format that no run of Dyne computes in comes last. (The time before the balance: a group of one device
        // is always in balance.)
        let no_run = |m: &Matching| m.parts.iter().any(|p| supply.devices[p.device].numeric == crate::device_map::Numeric::F16);
        let key = |m: &Matching| (no_run(m), m.objective.weighted, m.objective.t_exact.clone(), m.objective.clone());
        if best.as_ref().is_none_or(|b| key(&m) < key(b)) {
            best = Some(m);
        }
    }
    if let Some(m) = best {
        return Ok(m);
    }
    let mixed = match_split(demand, supply, settings)?;
    let of = |p: &PartInfo| &supply.devices[p.device];
    let first = of(&mixed.parts[0]);
    let other = mixed.parts.iter().map(of).find(|d| !formats_go_together(d.numeric, first.numeric));
    let Some(other) = other else { return Ok(mixed) };
    Err(SplitError::mode_unsupported(
        "exact",
        format!(
            "the model needs devices of different number formats together (`{}` computes in {}, `{}` in {}), and no run in the synchronous mode (`exact`) gives the bits of one device over them: use one format on all of them (`numeric` in the device map) or the realtime mode",
            first.id,
            first.numeric.name(),
            other.id,
            other.numeric.name()
        ),
    ))
}

/// [`match_split`] with the first search, or with `by_memory` the second one ([`packing`]).
fn match_groups(demand: &Demand, supply: &Supply, settings: &Settings, by_memory: bool) -> Result<Matching, MatchError> {
    let alive: Vec<usize> = (0..supply.devices.len()).filter(|&d| supply.devices[d].takes_parts()).collect();
    // Devices that no network joins fall into groups. The group with the largest sum of speeds is used (the one
    // with the lowest device number among equals); the devices outside it get no part and are recorded, without
    // an error. Only when that group alone cannot keep the rules is the whole map tried, whose failure then names
    // the rule that stands in the way (the missing network, if the memory of all devices together would do).
    let mut group: Vec<usize> = vec![usize::MAX; supply.devices.len()];
    let mut groups: Vec<(u128, Vec<usize>)> = Vec::new();
    for &d in &alive {
        if group[d] != usize::MAX {
            continue;
        }
        let members: Vec<usize> = alive.iter().copied().filter(|&o| o == d || supply.paths[d][o].is_some()).collect();
        for &o in &members {
            group[o] = groups.len();
        }
        groups.push((members.iter().map(|&o| supply.devices[o].flops as u128).sum(), members));
    }
    if groups.len() > 1 {
        let mut best = 0;
        for (g, x) in groups.iter().enumerate() {
            if x.0 > groups[best].0 {
                best = g;
            }
        }
        let inside = groups.swap_remove(best).1;
        match match_within(demand, supply, settings, inside.clone(), by_memory) {
            Ok(mut m) => {
                m.unreachable_devices = alive.iter().copied().filter(|d| !inside.contains(d)).collect();
                return Ok(m);
            }
            Err(first) => {
                return match match_within(demand, supply, settings, alive, by_memory) {
                    Ok(m) => Ok(m),
                    Err(e) if rule_rank(e.code) > 0 => Err(e),
                    Err(_) => Err(first),
                }
            }
        }
    }
    match_within(demand, supply, settings, alive, by_memory)
}

/// [`match_split`] with the devices `all` only.
fn match_within<'a>(demand: &'a Demand, supply: &'a Supply, settings: &Settings, all: Vec<usize>, by_memory: bool) -> Result<Matching, MatchError> {
    // a device on which the mandatory rules allow no unit at all (a cloud device when every coupling is too fast
    // for the way to it, a device too small for any group of units) is not used: recorded, not an error
    {
        let probe = context(demand, supply, settings, all.clone(), false)?;
        if let Some(e) = homeless(&probe) {
            return Err(e);
        }
        let usable: Vec<usize> = all.iter().copied().filter(|&d| (0..probe.blocks.len()).any(|b| probe.allowed(b, d) && probe.block_alone[b] <= probe.mem_limit[d])).collect();
        if usable.len() < all.len() && !usable.is_empty() {
            drop(probe);
            let mut m = match_within(demand, supply, settings, usable.clone(), by_memory)?;
            m.ruled_out_devices.extend(all.iter().copied().filter(|d| !usable.contains(d)));
            m.ruled_out_devices.sort_unstable();
            return Ok(m);
        }
    }
    let nd = all.len();
    let realtime = settings.mode == Mode::Realtime;
    let search = if by_memory { search_by_memory } else { search };
    let run = |used: Vec<usize>| -> Result<(Ctx<'a>, Vec<Candidate>), MatchError> {
        if realtime {
            // first with the edges that no pair of these devices can cut held together, which finds the splits
            // that exist; if that finds none, without, so that the error names the rule that stands in the way
            let held = context(demand, supply, settings, used.clone(), true);
            if let Ok(ctx) = held {
                match search(&ctx, settings) {
                    Ok(cands) => return Ok((ctx, cands)),
                    Err(e) => {
                        // when no edge had to be held, the search without would be the same one
                        let ctx2 = context(demand, supply, settings, used, false)?;
                        if ctx2.blocks == ctx.blocks {
                            return Err(e);
                        }
                        let cands = search(&ctx2, settings)?;
                        return Ok((ctx2, cands));
                    }
                }
            }
        }
        let ctx = context(demand, supply, settings, used, false)?;
        let cands = search(&ctx, settings)?;
        Ok((ctx, cands))
    };
    // how many groups of units can be separated: with fewer than devices, the spare devices are not used even
    // with parts = all (REQ-SP-7). Kept are, first, the devices the hard rules name (REQ-SP-6: a device units are
    // fixed to; for units that need sensors, or more memory or speed than some device has, and are fixed nowhere, the
    // fastest device that can take them), then the fastest of the others, lower number first among equals. When no
    // split over devices chosen this way keeps the memory, those with the most memory are taken in place of the
    // fastest.
    let whole = context(demand, supply, settings, all.clone(), false)?;
    let mut by_speed = all.clone();
    by_speed.sort_by(|&a, &b| supply.devices[b].flops.cmp(&supply.devices[a].flops).then(a.cmp(&b)));
    let mut needed: Vec<usize> = Vec::new();
    for b in 0..whole.blocks.len() {
        if let Some(d) = whole.block_pin[b] {
            if all.contains(&d) && !needed.contains(&d) {
                needed.push(d);
            }
        }
    }
    let pinned_devices = needed.len();
    let mut free_blocks = 0usize;
    for b in 0..whole.blocks.len() {
        if whole.block_pin[b].is_some() {
            continue;
        }
        free_blocks += 1;
        if (whole.block_sensors.contains_key(&b) || whole.block_fits.contains_key(&b)) && !needed.iter().any(|&d| whole.allowed(b, d)) {
            if let Some(&d) = by_speed.iter().find(|&&d| whole.allowed(b, d)) {
                needed.push(d);
            }
        }
    }
    // blocks fixed to one device cannot be separated from each other
    let groups = free_blocks + pinned_devices;
    let mut by_room = by_speed.clone();
    by_room.sort_by(|&a, &b| whole.mem_limit[b].cmp(&whole.mem_limit[a]));
    drop(whole);
    let of_memory = |e: &MatchError| matches!(e.code, crate::error::ErrorCode::InfeasibleMemory | crate::error::ErrorCode::ConstraintTooLarge);
    // When no split over the devices chosen keeps the memory, unless there is none at all: fewer devices, some of which
    // the memory leaves empty (24.1 item 6). All choices for a small problem, else those with the most memory.
    let smaller = |e: &MatchError| -> Vec<Vec<usize>> {
        if nd < 2 || !of_memory(e) || context(demand, supply, settings, all.clone(), false).ok().is_none_or(|c| packing::proof(&c).is_some()) {
            return Vec::new();
        }
        let mut out: Vec<Vec<usize>> = if nd <= 6 && demand.edges.len() <= 20_000 {
            (1..(1usize << nd) - 1).map(|mask| all.iter().enumerate().filter(|(i, _)| mask >> i & 1 == 1).map(|(_, &d)| d).collect()).collect()
        } else {
            let sizes = core::iter::successors(Some(nd / 2), |k| (*k > 1).then_some(k / 2));
            sizes
                .map(|k| {
                    let mut used = needed.clone();
                    used.extend(by_room.iter().copied().filter(|d| !needed.contains(d)).take(k.saturating_sub(needed.len())));
                    used.sort_unstable();
                    used
                })
                .filter(|used| used.len() < nd)
                .collect()
        };
        out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        out.dedup();
        out
    };
    // the devices used when `k` are asked for: the needed ones, then the fastest others (more than `k` only when
    // the hard rules need more)
    let pick = |k: usize, others: &[usize]| -> Vec<usize> {
        let mut used = needed.clone();
        for &d in others {
            if used.len() >= k {
                break;
            }
            if !used.contains(&d) {
                used.push(d);
            }
        }
        used.sort_unstable();
        used
    };
    let mut left_empty: Vec<usize> = Vec::new();
    // the best split over the most devices of the `choices` (in decreasing number), with the devices it leaves empty
    let over_fewer = |choices: &[Vec<usize>], split: &dyn Fn(Vec<usize>) -> Result<(Ctx<'a>, Vec<Candidate>), MatchError>| {
        let mut best: Option<(Ctx<'a>, Vec<Candidate>)> = None;
        for used in choices {
            if best.as_ref().is_some_and(|(c, _)| c.used.len() > used.len()) {
                break;
            }
            if let Ok((c, s)) = split(used.clone()) {
                if best.as_ref().is_none_or(|(_, b)| s[0].objective < b[0].objective) {
                    best = Some((c, s));
                }
            }
        }
        best.map(|r| {
            let empty = all.iter().copied().filter(|d| !r.0.used.contains(d)).collect::<Vec<usize>>();
            (r, empty)
        })
    };
    // parts = auto: why other numbers of devices were not possible, one failure per rule
    let mut refused: Vec<MatchError> = Vec::new();
    let (ctx, cands) = match settings.parts {
        Parts::All if groups < nd => {
            // fewer devices when the hard rules put several groups on one device
            let mut found = None;
            let mut first_err: Option<MatchError> = None;
            let mut k = groups.max(1);
            let mut others = &by_speed;
            loop {
                let used = pick(k, others);
                let n = used.len();
                match run(used) {
                    Ok(r) => {
                        found = Some(r);
                        break;
                    }
                    Err(e) => {
                        // of the failures with different devices, the one that got furthest through the rules
                        if first_err.as_ref().is_none_or(|f| rule_rank(e.code) > rule_rank(f.code)) {
                            first_err = Some(e);
                        }
                    }
                }
                if k <= 1 || n > k {
                    if core::ptr::eq(others, &by_room) || by_room == by_speed || !first_err.as_ref().is_some_and(of_memory) {
                        break;
                    }
                    (others, k) = (&by_room, groups.max(1));
                    continue;
                }
                k -= 1;
            }
            match found {
                Some(r) => r,
                None => {
                    let e = first_err.unwrap();
                    let (r, empty) = over_fewer(&smaller(&e), &run).ok_or(e)?;
                    left_empty = empty;
                    r
                }
            }
        }
        Parts::All => {
            // a device that the rules leave without a unit in every split tried is left out, and recorded
            let mut used = all.clone();
            loop {
                match run(used.clone()) {
                    Ok(r) => break r,
                    Err(e) => {
                        let empty = match &e.details {
                            crate::error::Json::Object(d) => match d.get("empty_device") {
                                Some(crate::error::Json::UInt(x)) => Some(*x as usize),
                                _ => None,
                            },
                            _ => None,
                        };
                        match empty {
                            Some(d) if used.len() > 1 && used.contains(&d) => {
                                used.retain(|&x| x != d);
                                left_empty.push(d);
                            }
                            _ => {
                                let (r, empty) = over_fewer(&smaller(&e), &run).ok_or(e)?;
                                left_empty = empty;
                                break r;
                            }
                        }
                    }
                }
            }
        }
        Parts::Auto => {
            // the devices the hard rules name and the fastest others, for several counts k; the best objective wins, fewer
            // devices on ties
            let mut best: Option<(Ctx, Vec<Candidate>)> = None;
            let mut first_err: Option<MatchError> = None;
            let mut auto = settings.clone();
            auto.parts = Parts::All;
            // every count up to 8, then counts growing by half, then all devices
            let mut counts: Vec<usize> = Vec::new();
            let mut k = 1;
            while k < nd {
                counts.push(k);
                k = if k < 8 { k + 1 } else { k + k / 2 };
            }
            counts.push(nd);
            let mut tried: Vec<Vec<usize>> = Vec::new();
            let choices = counts.iter().map(|&k| (k, &by_speed)).chain(counts.iter().map(|&k| (k, &by_room)));
            for (k, others) in choices {
                if core::ptr::eq(others, &by_room) && (best.is_some() || !first_err.as_ref().is_some_and(of_memory)) {
                    break;
                }
                let used = pick(k, others);
                if tried.contains(&used) {
                    continue;
                }
                tried.push(used.clone());
                let attempt = |merge: bool| {
                    context(demand, supply, &auto, used.clone(), merge).and_then(|mut c| {
                        // the fastest split (in realtime mode: the smallest error): no balance tolerance
                        c.balance = None;
                        search(&c, &auto).map(|s| (c, s))
                    })
                };
                let r = match realtime.then(|| attempt(true)) {
                    Some(Ok(x)) => Ok(x),
                    _ => attempt(false),
                };
                match r {
                    Ok((c, s)) => {
                        if best.as_ref().is_none_or(|(b, bs)| match exactly((&c, &s[0].assign, &s[0].objective), (b, &bs[0].assign, &bs[0].objective)) {
                            Some(o) => o.is_lt(),
                            None => s[0].objective < bs[0].objective,
                        }) {
                            best = Some((c, s));
                        }
                    }
                    Err(e) => {
                        // of the failures with different devices, the one that got furthest through the rules
                        if !refused.iter().any(|r: &MatchError| r.code == e.code) {
                            refused.push(e.clone());
                        }
                        if first_err.as_ref().is_none_or(|f| rule_rank(e.code) > rule_rank(f.code)) {
                            first_err = Some(e);
                        }
                    }
                }
            }
            match best {
                Some(b) => b,
                None => {
                    let e = first_err.unwrap();
                    let free = |used: Vec<usize>| {
                        let mut c = context(demand, supply, &auto, used, false)?;
                        c.balance = None;
                        search(&c, &auto).map(|s| (c, s))
                    };
                    let (r, empty) = over_fewer(&smaller(&e), &free).ok_or(e)?;
                    left_empty = empty;
                    r
                }
            }
        }
    };
    let mut cands = cands;
    exact_strengths(&ctx, &mut cands);
    let mut m = describe(&ctx, &cands)?;
    // for a large model these are most of the memory in use, and a second matching may follow
    let used = ctx.used.clone();
    drop((ctx, cands));
    left_empty.sort_unstable();
    m.ruled_out_devices = left_empty;
    m.refused = refused
        .iter()
        .filter(|e| rule_rank(e.code) > 0)
        .map(|e| {
            let mut evidence = Vec::new();
            if let crate::error::Json::Object(d) = &e.details {
                for (k, v) in d {
                    evidence.push((k.clone(), v.to_json()));
                }
            }
            (e.code.as_str().to_string(), e.message.clone(), evidence)
        })
        .collect();
    if settings.explain {
        let mut plain = settings.clone();
        plain.explain = false;
        // the same number of devices, all as fast as the slowest... no: as device 0, on one wired network
        if used.len() > 1 {
            let d0 = &supply.devices[used[0]];
            let n0 = supply.networks.first();
            let mut flat = Supply::uniform(
                used.len(),
                d0.flops,
                d0.memory_bytes,
                n0.map_or(100_000_000, |n| n.capacity_bps),
                n0.map_or(1_000_000, |n| n.latency_ns),
            );
            flat.devices.iter_mut().for_each(|d| d.numeric = d0.numeric);
            // (the model without fixed units and sensors: a copy only when it has some)
            let free;
            let d2: &Demand = if demand.units.iter().any(|u| u.pin.is_some() || u.sensor.is_some()) {
                let mut copy = demand.clone();
                for u in copy.units.iter_mut() {
                    u.pin = None;
                    u.sensor = None;
                }
                free = copy;
                &free
            } else {
                demand
            };
            let mut p2 = plain.clone();
            p2.parts = Parts::All;
            // When the device map already is that one (every alive device used, all of them alike, one wired network
            // joining them all, nothing in the model or the settings that tells devices apart), the second
            // matching would repeat the first: its answer is known without running it.
            // (devices that do not answer take no part in either; the others keep their order)
            let there: Vec<usize> = (0..supply.devices.len()).filter(|&d| supply.devices[d].takes_parts()).collect();
            let same_map = settings.parts == Parts::All
                && used == there
                && supply.networks.len() == 1
                && !supply.networks[0].wireless
                && there.iter().map(|&d| &supply.devices[d]).all(|d| !d.cloud && d.flops == d0.flops && d.memory_bytes == d0.memory_bytes && d.numeric == d0.numeric && d.class == d0.class)
                && there.iter().all(|&a| there.iter().all(|&b| a == b || supply.paths[a][b].as_ref().is_some_and(|p| p.networks.len() == 1)))
                && demand.units.iter().all(|u| u.pin.is_none() && u.sensor.is_none())
                && (there.iter().all(|&d| supply.devices[d].pos.is_none()) || demand.units.iter().all(|u| u.pos.is_none()))
                && settings.power_budget_w.is_none()
                && settings.energy_weight.is_zero();
            m.device_dependent = Some(if same_map {
                false
            } else {
                match match_groups(d2, &flat, &p2, by_memory) {
                    Ok(f) => f.device.iter().map(|&d| used[d]).collect::<Vec<_>>() != m.device,
                    Err(_) => true,
                }
            });
            let mut roomy = supply.clone();
            for d in roomy.devices.iter_mut() {
                d.memory_bytes = u64::MAX;
            }
            // When everything together (every unit and every value that could be received) fits the smallest
            // device, no memory limit decides anything and the matching without them would repeat the first.
            let everything = demand.units.iter().fold(0u64, |x, u| x.saturating_add(u.memory)).saturating_add(demand.held.iter().fold(0u64, |x, h| x.saturating_add(h.bytes))).saturating_add(demand.edges.iter().fold(0u64, |x, e| x.saturating_add(e.bytes))).saturating_add(demand.shared.iter().fold(0u64, |x, w| x.saturating_add(w.bytes)));
            let share = |d: &SupplyDevice| (d.memory_bytes as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128) as u64;
            let roomy_already = supply.devices.iter().filter(|d| d.takes_parts()).all(|d| everything <= share(d));
            m.capacity_dependent = Some(if roomy_already {
                false
            } else {
                match match_groups(demand, &roomy, &plain, by_memory) {
                    Ok(f) => f.device != m.device,
                    Err(_) => true,
                }
            });
        } else {
            m.device_dependent = Some(false);
            m.capacity_dependent = Some(false);
        }
    }
    Ok(m)
}

/// For the best candidates, when something is known of what the devices' sensors see ([`Demand::deliveries`]): the same
/// parts, each on the device that delivers most of what is read there. All devices change at once: two at a time
/// ([`swap_devices`]) would often pass through a worse split, as where every board looks at the other side of a room and
/// only neighbours have a link. New assignments are added to `cands`, which is sorted again.
fn to_who_sees(ctx: &Ctx, cands: &mut Vec<Candidate>) {
    if ctx.deliveries.is_empty() || ctx.used.len() < 2 {
        return;
    }
    let nd = ctx.supply.devices.len();
    let mut found: Vec<Candidate> = Vec::new();
    for c in cands.iter().take(4) {
        // what every device delivers into every part, per `interval_lcm` steps; a part has the number of its device
        let mut seen = vec![0u128; nd * nd];
        for &(b, from, bytes, every) in &ctx.deliveries {
            seen[c.assign[b] * nd + from] += bytes as u128 * (ctx.interval_lcm / every) as u128;
        }
        // the largest first, then exchanges of two as long as more is delivered without a network
        let mut pairs: Vec<(core::cmp::Reverse<u128>, usize, usize)> = ctx.used.iter().flat_map(|&p| ctx.used.iter().map(move |&d| (p, d))).map(|(p, d)| (core::cmp::Reverse(seen[p * nd + d]), p, d)).collect();
        pairs.sort_unstable();
        let (mut to, mut taken) = (vec![usize::MAX; nd], vec![false; nd]);
        for (_, p, d) in pairs {
            if to[p] == usize::MAX && !taken[d] {
                (to[p], taken[d]) = (d, true);
            }
        }
        let mut moved = true;
        while moved {
            moved = false;
            for (i, &p) in ctx.used.iter().enumerate() {
                for &q in &ctx.used[i + 1..] {
                    if seen[p * nd + to[q]] + seen[q * nd + to[p]] > seen[p * nd + to[p]] + seen[q * nd + to[q]] {
                        to.swap(p, q);
                        moved = true;
                    }
                }
            }
        }
        let a: Vec<usize> = c.assign.iter().map(|&p| to[p]).collect();
        if a == c.assign || !(0..a.len()).all(|b| ctx.allowed(b, a[b])) {
            continue;
        }
        if let Some(o) = ctx.key(&a) {
            found.push(Candidate { label: format!("{}, every part on the device whose sensor sees most of it", c.label), assign: a, objective: o });
        }
    }
    for c in found {
        if !cands.iter().any(|x| x.assign == c.assign) {
            cands.push(c);
        }
    }
    sort_candidates(ctx, cands);
}

/// For the best candidates: exchanges the devices of two parts as long as that is better, pair after pair in
/// device order, with a bounded number of evaluations. New assignments are added to `cands`.
fn swap_devices(ctx: &Ctx, cands: &mut Vec<Candidate>) {
    let nb = ctx.blocks.len();
    let e = ctx.demand.edges.len().max(1) as u64;
    // at most 2000 evaluations and 3e7 edge visits over all candidates looked at
    let top = cands.len().min(4);
    if ctx.used.len() < 2 || top == 0 {
        return;
    }
    let each = (30_000_000 / e).min(2000) / top as u64;
    let mut found: Vec<Candidate> = Vec::new();
    for c in cands.iter().take(top) {
        let (mut a, mut o, mut budget) = (c.assign.clone(), c.objective.clone(), each);
        let mut moved = true;
        while moved && budget > 0 {
            moved = false;
            for (i, &x) in ctx.used.iter().enumerate() {
                for &y in &ctx.used[i + 1..] {
                    if budget == 0 {
                        break;
                    }
                    let swapped: Vec<usize> = a.iter().map(|&d| if d == x { y } else if d == y { x } else { d }).collect();
                    if !(0..nb).all(|b| ctx.allowed(b, swapped[b])) {
                        continue;
                    }
                    budget -= 1;
                    if let Some(k) = ctx.key(&swapped) {
                        if better(ctx, &k, &swapped, &o, &a) {
                            (a, o, moved) = (swapped, k, true);
                        }
                    }
                }
            }
        }
        if a != c.assign {
            found.push(Candidate { label: format!("{}, then devices exchanged", c.label), assign: a, objective: o });
        }
    }
    for c in found {
        if !cands.iter().any(|x| x.assign == c.assign) {
            cands.push(c);
        }
    }
}

/// Turns the chosen candidate into the description the partition plan is written from.
fn describe(ctx: &Ctx, cands: &[Candidate]) -> Result<Matching, MatchError> {
    let (demand, supply) = (ctx.demand, ctx.supply);
    let n = demand.units.len();
    let nd = supply.devices.len();
    let chosen = &cands[0];
    let ev = ctx.eval_why(&chosen.assign)?;
    let device: Vec<usize> = (0..n).map(|u| chosen.assign[ctx.block_of[u]]).collect();
    // parts are numbered in device order
    let mut part_of_device = vec![usize::MAX; nd];
    let mut parts: Vec<PartInfo> = Vec::new();
    for d in 0..nd {
        if device.contains(&d) {
            part_of_device[d] = parts.len();
            parts.push(PartInfo {
                id: parts.len(),
                device: d,
                units: Vec::new(),
                memory_bytes: 0,
                compute: 0,
                compute_as: ev.comp_as[d],
                transfer_as: ev.transfer_as[d],
                latency_as: ev.latency_as[d],
            });
        }
    }
    let part: Vec<usize> = device.iter().map(|&d| part_of_device[d]).collect();
    for u in 0..n {
        let p = &mut parts[part[u]];
        p.compute += demand.units[u].compute;
        p.memory_bytes += demand.units[u].memory;
        match p.units.last_mut() {
            Some(last) if last.1 + 1 == u => last.1 = u,
            _ => p.units.push((u, u)),
        }
    }
    for w in &demand.shared {
        let mut has = vec![false; parts.len()];
        for u in w.units.iter().flat_map(|&(a, b)| a..=b) {
            if !has[part[u]] {
                has[part[u]] = true;
                parts[part[u]].memory_bytes += w.bytes;
            }
        }
    }
    let unused_devices: Vec<usize> = (0..nd).filter(|&d| part_of_device[d] == usize::MAX).collect();
    let step_rate = ctx.step_rate;
    // interfaces
    struct Acc {
        dirs: [BTreeMap<usize, (u64, u32)>; 2], // unit -> (bytes, smallest span of its cut edges)
        // bytes of the fluxes sent each way, and of the values: unit -> bytes
        flux_bytes: [u64; 2],
        values: [BTreeMap<usize, u64>; 2],
        pair_period: BTreeMap<(usize, usize), u64>,
        readers: [BTreeMap<usize, u64>; 2],
        // per direction: the period of every unit whose value is sent, and the fluxes' bytes per common period
        unit_period: [BTreeMap<usize, u64>; 2],
        flux_rated: [u128; 2],
        // a face read from both sides, and faces read from one side only, by the direction of the reading
        two_way_face: bool,
        one_way_face: [bool; 2],
        period: [Option<u64>; 2],
        // an edge from a faster to a slower unit, and one from a slower to a faster
        fast_to_slow: [bool; 2],
        slow_to_fast: [bool; 2],
        faces: alloc::collections::BTreeSet<(usize, usize)>,
        flux: bool,
        fields: alloc::collections::BTreeSet<usize>,
        cut_edges: u64,
        cut_sb: u128,
        strength: Option<(Ratio, Ratio)>,
        timescale: Option<Ratio>,
        factor: Option<(Ratio, Ratio)>,
        base: Option<(Ratio, Ratio)>,
        rate: Ratio,
    }
    let widen = |r: &mut Option<(Ratio, Ratio)>, x: Ratio| match r {
        None => *r = Some((x, x)),
        Some((lo, hi)) => {
            if x < *lo {
                *lo = x;
            }
            if x > *hi {
                *hi = x;
            }
        }
    };
    let mut acc: BTreeMap<(usize, usize), Acc> = BTreeMap::new();
    for (i, e) in demand.edges.iter().enumerate() {
        let (ps, pd) = (part[e.src], part[e.dst]);
        if ps == pd {
            continue;
        }
        let key = (ps.min(pd), ps.max(pd));
        let dir = usize::from(ps > pd); // 0: a -> b
        let a = acc.entry(key).or_insert_with(|| Acc {
            dirs: [BTreeMap::new(), BTreeMap::new()],
            flux_bytes: [0, 0],
            values: [BTreeMap::new(), BTreeMap::new()],
            pair_period: BTreeMap::new(),
            readers: [BTreeMap::new(), BTreeMap::new()],
            unit_period: [BTreeMap::new(), BTreeMap::new()],
            flux_rated: [0, 0],
            two_way_face: false,
            one_way_face: [false, false],
            period: [None, None],
            fast_to_slow: [false, false],
            slow_to_fast: [false, false],
            faces: Default::default(),
            flux: false,
            fields: Default::default(),
            cut_edges: 0,
            cut_sb: 0,
            strength: None,
            timescale: None,
            factor: None,
            base: None,
            rate: Ratio::ZERO,
        });
        let entry = a.dirs[dir].entry(e.src).or_insert((0, u32::MAX));
        let bytes = ctx.wire(e.bytes, parts[ps].device, parts[pd].device);
        entry.0 = entry.0.max(bytes);
        entry.1 = entry.1.min(e.span.max(1));
        // an edge between units of different rates is exchanged at the slower one's
        let p = ctx.interval[e.src].max(ctx.interval[e.dst]);
        if ctx.sends_flux(i, ps, pd) {
            a.flux_bytes[dir] += bytes;
            a.flux_rated[dir] += bytes as u128 * (ctx.interval_lcm / p) as u128;
        } else {
            let up = a.unit_period[dir].entry(e.src).or_insert(p);
            *up = gcd(*up as u128, p as u128) as u64;
            let v = a.values[dir].entry(e.src).or_insert(0);
            *v = (*v).max(bytes);
        }
        match ctx.edge_face[i] {
            1 => a.two_way_face = true,
            2 => a.one_way_face[dir] = true,
            _ => {}
        }
        let (is, id) = (ctx.interval[e.src], ctx.interval[e.dst]);
        a.period[dir] = Some(a.period[dir].map_or(p, |q| gcd(q as u128, p as u128) as u64));
        let rd = a.readers[dir].entry(e.dst).or_insert(0);
        *rd = (*rd).max(bytes);
        let pp = a.pair_period.entry((demand.units[e.src].field, demand.units[e.dst].field)).or_insert(p);
        *pp = gcd(*pp as u128, p as u128) as u64;
        a.fast_to_slow[dir] |= is < id;
        a.slow_to_fast[dir] |= is > id;
        if e.kind == Kind::Flux {
            a.flux = true;
            a.faces.insert((e.src.min(e.dst), e.src.max(e.dst)));
        }
        a.fields.insert(demand.units[e.src].field);
        a.fields.insert(demand.units[e.dst].field);
        a.cut_edges += 1;
        a.cut_sb = a.cut_sb.saturating_add(fixed(e.strength).saturating_mul(bytes as u128));
        widen(&mut a.strength, e.strength);
        if let Timescale::Seconds(t) = e.timescale_s {
            if a.timescale.is_none_or(|x| t < x) {
                a.timescale = Some(t);
            }
        }
        if let Some(f) = e.factor {
            widen(&mut a.factor, f);
        }
        if let Some(b) = e.base {
            widen(&mut a.base, b);
        }
        for u in [e.src, e.dst] {
            if demand.units[u].rate_hz > a.rate {
                a.rate = demand.units[u].rate_hz;
            }
        }
    }
    let mut interfaces: Vec<InterfaceInfo> = Vec::new();
    let mut net_bits: Vec<Ratio> = vec![Ratio::ZERO; supply.networks.len()];
    if !demand.sends.is_empty() {
        for (&(a, b), x) in acc.iter_mut() {
            for (dir, to) in [(0, b), (1, a)] {
                for (&u, v) in x.values[dir].iter_mut() {
                    if let Some(bytes) = demand.listed_bytes(u, to, &|w| part[w]) {
                        *v = ctx.wire(bytes, parts[a].device, parts[b].device);
                    }
                }
            }
        }
    }
    let any_returned = demand.sends.iter().any(|x| x.returned > 0);
    let counted = !demand.held.is_empty() || demand.sends.iter().any(|x| x.passing > 0);
    if counted {
        // values held for a time, or only passing through, do not add up: the evaluation has the device's figure
        parts.iter_mut().for_each(|p| p.memory_bytes = ev.memory[p.device]);
    }
    for ((a, b), x) in acc {
        let (da, db) = (parts[a].device, parts[b].device);
        let path = supply.paths[da][db].as_ref().expect("checked by the evaluation");
        let direction = |k: usize| -> Direction {
            let m = &x.dirs[k];
            // both kinds of edges in one direction need the exchange at two different moments: every step then
            let mixed = x.fast_to_slow[k] && x.slow_to_fast[k];
            let period_steps = if mixed { 1 } else { x.period[k].unwrap_or(1) };
            Direction {
                units: m.keys().copied().collect(),
                readers: x.readers[k].keys().copied().collect(),
                reader_bytes: x.readers[k].values().sum(),
                bytes: x.flux_bytes[k] + x.values[k].values().sum::<u64>(),
                halo_width: m.values().map(|v| v.1).max().unwrap_or(0),
                period_steps,
                phase_steps: if x.fast_to_slow[k] { period_steps - 1 } else { 0 },
            }
        };
        let (mut a_to_b, mut b_to_a) = (direction(0), direction(1));
        // room for what a part is sent (one value per sender where the units' memory holds the rest)
        let room = |k: usize, d: &Direction| -> u64 {
            if demand.received_in_units {
                x.flux_bytes[k] + x.values[k].iter().map(|(u, &v)| if demand.entries(*u).is_empty() { v } else { x.dirs[k][u].0 }).sum::<u64>()
            } else {
                d.bytes
            }
        };
        if !counted {
            parts[b].memory_bytes += room(0, &a_to_b);
            parts[a].memory_bytes += room(1, &b_to_a);
        }
        // what goes the other way than the values it is listed with
        if any_returned {
            let returned = |k: usize, to: usize| x.values[k].keys().map(|&u| demand.returned_bytes(u, to, &|w| part[w])).sum::<u64>();
            let (from_b, from_a) = (returned(0, b), returned(1, a));
            a_to_b.bytes = a_to_b.bytes - from_b + from_a;
            b_to_a.bytes = b_to_a.bytes - from_a + from_b;
        }
        let variables = if x.flux { x.faces.len() as u64 } else { (a_to_b.units.len() + b_to_a.units.len()) as u64 };
        // bits per second on every network of the path, per direction: every value at its own period
        let mut bytes_per_second = Ratio::ZERO;
        for k in 0..2 {
            let rated = x.flux_rated[k] + x.values[k].iter().map(|(u, &v)| v as u128 * (ctx.interval_lcm / x.unit_period[k][u]) as u128).sum::<u128>();
            if rated == 0 {
                continue;
            }
            let add = ratio(rated * 8 * step_rate.num(), step_rate.den() * ctx.interval_lcm as u128);
            bytes_per_second = bytes_per_second.checked_add(ratio(rated * step_rate.num(), step_rate.den() * ctx.interval_lcm as u128)).expect("an interface's load fits");
            for &nw in &path.networks {
                let cur = net_bits[nw];
                net_bits[nw] = cur.checked_add(add).expect("a network's load fits");
            }
        }
        let (smin, smax) = x.strength.unwrap_or((Ratio::ZERO, Ratio::ZERO));
        interfaces.push(InterfaceInfo {
            id: interfaces.len(),
            a,
            b,
            kind: if x.flux { Kind::Flux } else { Kind::Info },
            // the owner of the interface's fluxes: the lower part when a face is read from both sides; when faces
            // are read from one side only, the part that sends (the upstream one)
            owner: if !x.flux {
                None
            } else if x.two_way_face || x.one_way_face[0] || !x.one_way_face[1] {
                Some(a)
            } else {
                Some(b)
            },
            variables,
            a_to_b,
            b_to_a,
            rate_hz: x.rate,
            bytes_per_second,
            link: path.devices.clone(),
            networks: path.networks.clone(),
            field_periods: x.pair_period.iter().map(|(&(fs, fd), &p)| (fs, fd, p)).collect(),
            iterative: x.fields.iter().any(|&f| demand.fields[f].iterative),
            fields: x.fields.into_iter().collect(),
            cut_edges: x.cut_edges,
            cut_strength_bytes: x.cut_sb,
            strength_min: smin,
            strength_max: smax,
            factor_range: x.factor,
            timescale_min: x.timescale,
            base_range: x.base,
        });
    }
    // what sensors say about the places goes over the networks as well: it is between devices, and no interface of two parts
    for &(b, from, bytes, every) in &ctx.deliveries {
        let to = parts[part[ctx.blocks[b][0]]].device;
        if let Some(path) = supply.paths[from][to].as_ref().filter(|_| from != to) {
            let add = ratio(bytes as u128 * 8 * step_rate.num(), step_rate.den() * every as u128);
            for &nw in &path.networks {
                net_bits[nw] = net_bits[nw].checked_add(add).expect("a network's load fits");
            }
        }
    }
    // a part that is a module takes what the module asks for: the units' values and what arrives are inside it
    for p in parts.iter_mut() {
        let units = p.units.iter().map(|&(a, b)| (b - a + 1) as u64).sum();
        if let Some((_, linear, code)) = supply.module(p.device, units) {
            p.memory_bytes = linear + code;
        }
    }
    let mut networks: Vec<NetworkLoad> = Vec::new();
    for (nw, net) in supply.networks.iter().enumerate() {
        let load = net_bits[nw];
        networks.push(NetworkLoad { network: nw, load_bps: load, capacity_bps: net.capacity_bps });
    }
    // fields that reach everywhere and are split
    let mut global_fields = Vec::new();
    for (f, field) in demand.fields.iter().enumerate() {
        if field.reach == Reach::Global {
            let mut ps = (0..n).filter(|&u| demand.units[u].field == f).map(|u| part[u]);
            if let Some(first) = ps.next() {
                if ps.any(|p| p != first) {
                    global_fields.push(f);
                }
            }
        }
    }
    // one-way couplings between fields
    let mut between: alloc::collections::BTreeSet<(usize, usize)> = Default::default();
    for e in &demand.edges {
        let (fs, fd) = (demand.units[e.src].field, demand.units[e.dst].field);
        if fs != fd {
            between.insert((fs, fd));
        }
    }
    let order: Vec<(usize, usize)> = between.iter().copied().filter(|&(x, y)| !between.contains(&(y, x))).collect();
    let alternatives = cands
        .iter()
        .skip(1)
        .take(3)
        .map(|c| {
            let o = &c.objective;
            let w = &chosen.objective;
            let reason = if o.excess > w.excess {
                format!("a device's compute is {} parts per 10^9 from its share by speed, outside the balance tolerance", o.excess)
            } else if o.deviations > w.deviations {
                "the same largest deviation from the shares by speed, but a larger one among the next largest".to_string()
            } else if o.e_cut > w.e_cut {
                "a larger estimated error of cutting (strength times latency over time scale, summed over the cut edges)".to_string()
            } else if o.t_exact == w.t_exact && o.cut_strength_bytes == w.cut_strength_bytes && o.bytes == w.bytes && o.deviation > w.deviation {
                "the same step time, cut strength and bytes, but further from the shares by speed".to_string()
            } else if o.t_exact > w.t_exact && o.t_as == w.t_as {
                "its step time is longer by less than an attosecond".to_string()
            } else if o.t_as > w.t_as {
                format!("its step time is longer by {} ns", (o.t_as - w.t_as).div_ceil(1_000_000_000))
            } else if o.cut_strength_bytes > w.cut_strength_bytes {
                "the same step time, but it cuts stronger edges (a larger sum of strength times bytes)".to_string()
            } else if o.t_exact == w.t_exact && o.cut_strength_bytes == w.cut_strength_bytes && o.bytes == w.bytes && o.deviation == w.deviation && o.distance > w.distance {
                "equal in everything else, but its units are further from their devices".to_string()
            } else if o.bytes > w.bytes {
                "the same step time and cut strength, but more bytes per step between devices".to_string()
            } else {
                "the same objective; the chosen one puts the lower-numbered units on the lower-numbered devices".to_string()
            };
            Alternative { label: c.label.clone(), objective: o.clone(), reason }
        })
        .collect();
    Ok(Matching {
        device,
        part,
        parts,
        interfaces,
        networks,
        objective: chosen.objective.clone(),
        label: chosen.label.clone(),
        alternatives,
        unused_devices,
        unreachable_devices: Vec::new(),
        ruled_out_devices: Vec::new(),
        other_format_devices: Vec::new(),
        refused: Vec::new(),
        global_fields,
        t_denominator: ctx.t_den,
        balance_tolerance: ctx.balance.map(|(n, d)| (n as u64, d as u64)),
        step_rate_hz: step_rate,
        order,
        device_dependent: None,
        capacity_dependent: None,
    })
}

impl Demand {
    /// Every unit is updated `n` times as often: a solve by iteration that takes `n` rounds in one step.
    pub(crate) fn count_rounds(&mut self, n: u64) -> Result<(), SplitError> {
        for (u, x) in self.units.iter_mut().enumerate() {
            x.rate_hz = x.rate_hz.checked_mul(Ratio::from_int(n)).ok_or_else(|| bad_input(&format!("graph.units[{u}].rate_hz"), format!("{n} times the rate does not fit an exact 128-bit fraction")))?;
        }
        Ok(())
    }

    /// What a coupling graph asks for. Fields are numbered by their position in the graph's field list; a field's
    /// name here is its number, never its label, so that a label cannot change a decision or the plan.
    pub fn from_graph(graph: &crate::coupling::CouplingGraph) -> Demand {
        let fields = graph.fields();
        let index = |id: crate::coupling::FieldId| fields.iter().position(|f| f.id == id).expect("checked by the graph");
        Demand {
            units: graph
                .units()
                .iter()
                .map(|u| DemandUnit {
                    field: index(u.field),
                    compute: u.compute,
                    memory: u.memory,
                    rate_hz: u.rate_hz,
                    pin: u.pin.clone(),
                    group: u.group,
                    // a runtime the unit requires is a capability of the device, checked as a sensor is
                    sensor: u.sensor.clone().or_else(|| u.requires.as_deref().map(runtime_capability)),
                    zone: u.zone.clone(),
                    pos: u.pos,
                })
                .collect(),
            edges: graph
                .couplings()
                .iter()
                .map(|c| DemandEdge {
                    src: c.src as usize,
                    dst: c.dst as usize,
                    kind: c.kind,
                    bytes: c.bytes,
                    strength: c.strength(),
                    base: Some(c.base),
                    factor: Some(c.factor),
                    raw: c.raw,
                    timescale_s: c.timescale_s,
                    span: c.span,
                })
                .collect(),
            fields: fields
                .iter()
                .map(|f| DemandField {
                    id: f.id as u64,
                    name: format!("field {}", f.id),
                    reach: f.reach,
                    iterative: f.solve == crate::coupling::Solve::Iterative,
                    conserved: f.conserved.clone(),
                    flux_form: f.form == crate::coupling::ExchangeForm::Flux,
                })
                .collect(),
            shared: graph.shared().iter().map(|w| DemandShared { bytes: w.bytes, units: w.units.iter().map(|&(a, b)| (a as usize, b as usize)).collect() }).collect(),
            held: graph.held().iter().map(|h| DemandHeld { unit: h.unit as usize, bytes: h.bytes, first: h.first, last: h.last }).collect(),
            sends: graph.sends().iter().map(|x| DemandSends { src: x.src as usize, bytes: x.bytes, readers: x.readers.iter().map(|&(a, b)| (a as usize, b as usize)).collect(), passing: x.passing, returned: x.returned }).collect(),
            deliveries: graph.deliveries().iter().map(|d| DemandDelivery { unit: d.unit as usize, device: d.device.clone(), bytes: d.bytes, rate_hz: graph.unit(d.unit).rate_hz }).collect(),
            received_in_units: false,
            values_in_device_format: false,
        }
    }
}

impl Supply {
    /// What a device graph offers. Speeds and bandwidths are rounded down to whole operations and bits per second,
    /// latencies to whole nanoseconds. A device observed as not answering stays in the list (so that numbers keep
    /// their meaning) but gets no part.
    /// [`Supply::from_device_graph`] with, between every two devices, the path that spends the least energy per
    /// bit instead of the fastest one (REQ-MAP-6).
    pub fn from_device_graph_least_power(graph: &crate::device_graph::DeviceGraph) -> Supply {
        let mut s = Supply::from_device_graph(graph);
        let nd = graph.devices.len();
        for a in 0..nd {
            for b in 0..nd {
                if a != b {
                    s.paths[a][b] = graph.power_route(a, b).map(|r| SupplyPath { devices: r.devices.clone(), networks: r.networks.clone() });
                }
            }
        }
        s
    }

    pub fn from_device_graph(graph: &crate::device_graph::DeviceGraph) -> Supply {
        let whole = |r: Ratio| -> u64 { (r.num() / r.den()).min(u64::MAX as u128) as u64 };
        let nd = graph.devices.len();
        let devices = graph
            .devices
            .iter()
            .map(|d| SupplyDevice {
                id: d.id.clone(),
                flops: whole(d.flops).max(1),
                memory_bytes: d.memory_bytes,
                cloud: d.location == crate::device_map::Location::Cloud,
                sensors: d.sensors.iter().cloned().chain(d.runtimes.iter().map(|r| runtime_capability(r))).collect(),
                class: d.class,
                numeric: d.numeric,
                zone: d.zone.clone(),
                pos: d.pos.map(|p| p.map(|c| if c.negative { -c.abs.to_f64() } else { c.abs.to_f64() })),
                alive: d.alive,
                parts: d.parts,
            })
            .collect();
        let networks = graph
            .networks
            .iter()
            .map(|n| SupplyNetwork {
                id: n.id.clone(),
                // whether the network's users share its bandwidth: wireless by default, by the graph's sharing model
                wireless: n.shared,
                capacity_bps: whole(n.effective_bps),
                // (rounded up: a part of a nanosecond must not make a coupling look slow enough)
                latency_ns: n.latency_s.num().saturating_mul(1_000_000_000).div_ceil(n.latency_s.den()).min(u64::MAX as u128) as u64,
                energy_j_per_bit: n.energy_j_per_bit,
            })
            .collect();
        let paths = (0..nd)
            .map(|a| {
                (0..nd)
                    .map(|b| {
                        if a == b {
                            return None;
                        }
                        graph.route(a, b).map(|r| SupplyPath { devices: r.devices.clone(), networks: r.networks.clone() })
                    })
                    .collect()
            })
            .collect();
        Supply { devices, networks, paths, modules: Vec::new(), global_model: graph.global_model.clone() }
    }
}

impl Demand {
    /// The same graph in the crate's first form, for the executors: `inputs[v]` are the sources of `v`'s edges in
    /// increasing order, and a vertex's `out_bytes` is the largest `bytes` among its outgoing edges.
    pub fn problem(&self) -> crate::Problem {
        let mut p = crate::Problem::default();
        let mut out = vec![0u64; self.units.len()];
        for e in &self.edges {
            out[e.src] = out[e.src].max(e.bytes);
        }
        for (u, x) in self.units.iter().enumerate() {
            p.add(crate::Vertex { ops: x.compute as f64, memory: x.memory, out_bytes: out[u], raw_owner: None });
        }
        let mut by_dst: Vec<(usize, usize)> = self.edges.iter().map(|e| (e.dst, e.src)).collect();
        by_dst.sort_unstable();
        for (dst, src) in by_dst {
            p.inputs[dst].push(src);
        }
        p
    }

    /// Every unit's update interval in steps: the step rate (the fastest unit's rate) over its own rate.
    pub fn intervals(&self) -> Result<Vec<u64>, SplitError> {
        let step = self.units.iter().map(|u| u.rate_hz).fold(Ratio::ZERO, |m, r| if r > m { r } else { m });
        let mut out = Vec::with_capacity(self.units.len());
        for (u, x) in self.units.iter().enumerate() {
            let (num, den) = (step.num() * x.rate_hz.den(), step.den() * x.rate_hz.num());
            if den == 0 || num % den != 0 || num / den > 1_000_000 {
                return Err(bad_input(&format!("graph.units[{u}].rate_hz"), format!("unit {u}'s update rate {} does not divide the step rate {}", x.rate_hz.text(), step.text())));
            }
            out.push((num / den) as u64);
        }
        Ok(out)
    }
}

/// The objective of a given assignment (`device[u]`: the device of unit `u`), by the same evaluation the matcher
/// uses, or the hard rule it breaks. For checking a split from elsewhere, and for comparing splits by hand.
pub fn evaluate_assignment(demand: &Demand, supply: &Supply, settings: &Settings, device: &[usize]) -> Result<Objective, SplitError> {
    with_assignment(demand, supply, settings, device, |ctx, of_block| ctx.eval_why(&of_block).map(|e| e.objective))
}

/// What the matcher would report had it chosen the assignment `device` ([`evaluate_assignment`]): the parts with
/// their memory and compute, and the interfaces with their bytes; or the hard rule the assignment breaks.
pub fn describe_assignment(demand: &Demand, supply: &Supply, settings: &Settings, device: &[usize]) -> Result<Matching, SplitError> {
    with_assignment(demand, supply, settings, device, |ctx, assign| {
        // the rules about where a unit may be, which the search keeps by never trying anything else
        if let Some(b) = (0..assign.len()).find(|&b| !ctx.allowed(b, assign[b])) {
            let (dev, unit) = (assign[b], ctx.blocks[b][0]);
            let (rule, why) = if ctx.block_pin[b].is_some_and(|p| p != dev) {
                ("REQ-SP-6", "it is fixed to another device")
            } else if ctx.cloud_lat[dev] > ctx.tolerates(b) {
                ("REQ-MAP-10", "that device is in the cloud, and the unit's couplings are too fast for the way there")
            } else if ctx.block_devices.get(&b).is_some_and(|devs| devs.binary_search(&dev).is_err()) {
                ("REQ-MAP-9", "it needs a sensor or a runtime of another device")
            } else {
                ("REQ-SP-5", "that device cannot hold its group or finish it in time")
            };
            return Err(SplitError::plan_invalid(rule, format!("unit {unit}"), format!("it is on {}: {why}", supply.devices[dev].id)));
        }
        let objective = ctx.eval_why(&assign)?.objective;
        describe(ctx, &[Candidate { label: "given".to_string(), assign, objective }])
    })
}

/// Whether the bandwidth of a network is what keeps the split `device` (per unit) from a better balance, in the real-time
/// mode: moving one group of units to a neighbour's device would be closer to the shares, and a network would not carry it.
pub(crate) fn bandwidth_in_the_way(demand: &Demand, supply: &Supply, settings: &Settings, device: &[usize]) -> bool {
    settings.mode == Mode::Realtime && with_assignment(demand, supply, settings, device, |ctx, assign| Ok(narrow::in_the_way(ctx, &assign))).unwrap_or(false)
}

/// Calls `f` with the assignment (`device[u]`: the device of unit `u`) as one device per block of units.
fn with_assignment<T>(demand: &Demand, supply: &Supply, settings: &Settings, device: &[usize], f: impl FnOnce(&Ctx, Vec<usize>) -> Result<T, SplitError>) -> Result<T, SplitError> {
    if device.len() != demand.units.len() || device.iter().any(|&d| d >= supply.devices.len()) {
        return Err(bad_input("assignment", "one device of the device map per unit is expected".to_string()));
    }
    if let Some(&d) = device.iter().find(|&&d| !supply.devices[d].parts) {
        return Err(SplitError::plan_invalid("REQ-MAP-1", "parts[].device", format!("a part is on {}, for which the device map says `parts: false`", supply.devices[d].id)));
    }
    let mut used: Vec<usize> = device.to_vec();
    used.sort_unstable();
    used.dedup();
    let ctx = context(demand, supply, settings, used, false)?;
    let mut of_block = vec![usize::MAX; ctx.blocks.len()];
    for (u, &d) in device.iter().enumerate() {
        let b = ctx.block_of[u];
        if of_block[b] != usize::MAX && of_block[b] != d {
            return Err(SplitError::plan_invalid("REQ-SP-1", format!("unit {u}"), "units that must share a device are on different devices"));
        }
        of_block[b] = d;
    }
    f(&ctx, of_block)
}

/// Every candidate the search built for all devices of the map, best first: how it was built, its objective and
/// its assignment (device per unit). For looking at what the matcher weighed.
pub fn candidates(demand: &Demand, supply: &Supply, settings: &Settings) -> Result<Vec<(String, Objective, Vec<usize>)>, SplitError> {
    let all: Vec<usize> = (0..supply.devices.len()).filter(|&d| supply.devices[d].takes_parts()).collect();
    let ctx = context(demand, supply, settings, all, false)?;
    let cands = search(&ctx, settings)?;
    Ok(cands.into_iter().map(|c| (c.label, c.objective, ctx.block_of.iter().map(|&b| c.assign[b]).collect())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path of units of unequal compute, some computed half as often, coupled with strengths that differ.
    fn path(n: usize) -> Demand {
        let units = (0..n).map(|u| DemandUnit { field: 0, compute: 1_000 + (u as u64 * 7_919) % 4_001, memory: 16, rate_hz: ratio(if u % 5 == 0 { 500 } else { 1000 }, 1), pin: None, group: None, sensor: None, zone: None, pos: None }).collect();
        let field = DemandField { id: 0, name: "u".to_string(), reach: Reach::Finite { hops: 1 }, iterative: false, conserved: None, flux_form: false };
        let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units, edges: Default::default(), fields: vec![field] };
        for u in 0..n - 1 {
            let strength = ratio(1, 2 + (u as u128 * 5) % 7);
            for (src, dst) in [(u, u + 1), (u + 1, u)] {
                d.edges.push(DemandEdge { src, dst, kind: Kind::Info, bytes: 4 + (u as u64 * 13) % 90, strength, base: None, factor: None, raw: false, timescale_s: crate::coupling::Timescale::Seconds(ratio(1, 1)), span: 1 });
            }
        }
        d.edges.sort();
        d
    }

    /// Cuts that lose by their compute alone are not evaluated: the best cut is the one that evaluating all of them
    /// gives, and nothing is called worse that is not.
    /// A split that breaks a rule about where a unit may be is found on its way out of the search.
    #[test]
    fn a_finished_split_is_checked_against_the_whole_map() {
        let mut demand = path(8);
        demand.edges.edit(|e| e.timescale_s = Timescale::Seconds(ratio(1, 1000)));
        let mut supply = Supply::uniform(2, 1_000_000_000, 1 << 20, 100_000_000, 200_000);
        let settings = Settings::default();
        let found = match_split(&demand, &supply, &settings).unwrap();
        assert_eq!(found.parts.len(), 2);
        let rule = |demand: &Demand, supply: &Supply, m: &Matching| check_placed(demand, supply, &settings, m).err().map(|e| e.to_json());
        assert_eq!(rule(&demand, &supply, &found), None);
        let says = |said: Option<String>, rule: &str| assert!(said.as_ref().is_some_and(|s| s.contains(rule)), "{rule}: {said:?}");
        // a way of 0.2 ms to the site, and couplings of 1 ms that ask for a tenth of it
        supply.devices[1].cloud = true;
        says(rule(&demand, &supply, &found), "REQ-MAP-10");
        demand.edges.edit(|e| e.timescale_s = Timescale::Seconds(ratio(1, 100)));
        assert_eq!(rule(&demand, &supply, &found), None);
        // the site is lost: no way there is short enough, and the lost device has a part
        supply.devices[0].alive = false;
        says(rule(&demand, &supply, &found), "REQ-MAP-1\"");
        let alone = Matching { device: vec![1; 8], parts: vec![PartInfo { device: 1, ..found.parts[1].clone() }], ..found.clone() };
        says(rule(&demand, &supply, &alone), "REQ-MAP-10");
        supply.devices[0].alive = true;
        demand.units[0].pin = Some("node1".to_string());
        says(rule(&demand, &supply, &found), "REQ-SP-6");
        demand.units[0].pin = None;
        supply.devices[0].memory_bytes = 8;
        says(rule(&demand, &supply, &found), "REQ-SP-5");
        supply.devices[0].memory_bytes = 1 << 20;
        supply.paths[0][1] = None;
        says(rule(&demand, &supply, &found), "REQ-SP-5");
    }

    /// The search and the check of a finished split both ask for the way from a device in the cloud to the site, so a wrong
    /// way is seen by neither: its length is stated here.
    #[test]
    fn the_way_to_the_site_is_the_latency_to_the_nearest_device_there() {
        let device = |id: &str, cloud: bool| SupplyDevice { id: id.to_string(), cloud, ..Supply::uniform(1, 1, 1, 1, 1).devices[0].clone() };
        let network = |id: &str, latency_ns: u64| SupplyNetwork { id: id.to_string(), latency_ns, ..Supply::uniform(1, 1, 1, 1_000_000, 1).networks[0].clone() };
        // far - (30 ms) - gate - (2 ms) - near, and far - (50 ms) - near
        let map = |gate: bool| Supply::from_networks(vec![device("far", true), device("gate", gate), device("near", false)], vec![network("a", 30_000_000), network("b", 2_000_000), network("c", 50_000_000)], &[vec![0, 1], vec![1, 2], vec![0, 2]]);
        assert_eq!(map(false).way_to_site(0), 30_000_000);
        // the gate is in the cloud too: the way goes through it
        let mut supply = map(true);
        assert_eq!((supply.way_to_site(0), supply.way_to_site(1)), (32_000_000, 2_000_000));
        // the only device on site is lost: there is no way, and the cloud does not become the site
        supply.devices[2].alive = false;
        assert_eq!(supply.way_to_site(0), u128::MAX);
        supply.devices.iter_mut().for_each(|d| d.cloud = true);
        assert_eq!(supply.way_to_site(0), 0);
    }

    #[test]
    fn the_cuts_that_are_not_evaluated_are_not_the_best() {
        let (mut skipped, mut slowest) = (0, 0);
        for flops in [&[400_000_000u64, 400_000_000][..], &[400_000_000, 120_000_000], &[600_000_000, 300_000_000, 210_000_000]] {
            for (mode, parts, energy) in [(Mode::Exact, Parts::All, false), (Mode::Exact, Parts::Auto, false), (Mode::Realtime, Parts::All, false), (Mode::Realtime, Parts::Auto, false), (Mode::Exact, Parts::Auto, true)] {
                let (n, k) = (23, flops.len());
                let demand = path(n);
                let mut supply = Supply::uniform(k, 1, 1 << 20, 10_000_000, 1_000);
                supply.devices.iter_mut().zip(flops).for_each(|(d, &f)| d.flops = f);
                let settings = Settings { mode, parts, energy_weight: if energy { ratio(1, 1000) } else { Ratio::ZERO }, ..Settings::default() };
                let ctx = context(&demand, &supply, &settings, (0..k).collect(), false).unwrap();
                assert!(ctx.interval_lcm > 1);
                let blocks = ctx.blocks.len();
                for order in [(0..blocks).collect::<Vec<_>>(), (0..blocks).map(|i| i * 7 % blocks).collect()] {
                    let devs: Vec<usize> = (0..k).rev().collect();
                    let mut all: Vec<(Vec<usize>, Objective)> = Vec::new();
                    for a in 1..blocks {
                        for b in if k == 2 { blocks..blocks + 1 } else { a + 1..blocks } {
                            let cuts = [a, b];
                            let assign = runs_assign(&order, &devs, &cuts[..k - 1]);
                            all.extend(ctx.key(&assign).map(|o| (assign, o)));
                        }
                    }
                    let mut best = all[0].clone();
                    for (a, o) in &all[1..] {
                        if better(&ctx, o, a, &best.1, &best.0) {
                            best = (a.clone(), o.clone());
                        }
                    }
                    // from good and from bad shares
                    for weight in [vec![1u128; k], (0..k).map(|d| 1 + 1000 * d as u128).collect()] {
                        ctx.runs_memo.borrow_mut().clear();
                        assert_eq!(best_runs(&ctx, &order, &devs, &weight), Some(best.clone()), "{flops:?} {mode:?} {parts:?} {energy}");
                    }
                    for (_, other) in all.iter().step_by(5) {
                        for (a, o) in &all {
                            if ctx.worse_by_compute(a, other) {
                                assert!(o > other, "{flops:?} {mode:?} {parts:?} {energy}");
                                skipped += 1;
                                slowest += usize::from((o.excess, &o.deviations) == (other.excess, &other.deviations));
                            }
                        }
                    }
                }
            }
        }
        // both reasons to skip were met
        assert!(skipped > slowest && slowest > 0, "{skipped} {slowest}");
    }
}
