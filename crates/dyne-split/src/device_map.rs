//! The device map: the user's `device.yaml` (issue #561; requirement REQ-MAP-1 and section 7.2 of the maintainer's
//! instructions of 2026-12-27).
//!
//! A split needs two inputs: a model and a **device map**, the user's statement of the devices and networks at
//! hand. This module holds the map as the user wrote it ([`DeviceMap`]): blanks stay blank here and are filled with
//! defaults in [`crate::resource`], which also derives what the split uses. Dyne never writes `device.yaml`.
//!
//! Without a device map nothing is split ([`DeviceMapInput::resolve`] stops with `E_NO_DEVICE_MAP`). A bare number
//! of devices (`--nodes N`, `--parts NxMxK`) is kept only as a shorthand that **generates** a device map of N
//! identical devices on one wired network ([`DeviceMap::identical`]); the generated text is kept so that the
//! partition plan can record it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::string::String;
use alloc::vec::Vec;

use crate::rational::Rational;

/// The input has a wrong form (`details`: where and why).
pub const E_BAD_INPUT: &str = "E_BAD_INPUT";
/// No device map was given.
pub const E_NO_DEVICE_MAP: &str = "E_NO_DEVICE_MAP";
/// The devices are not connected (`details`: the connected components).
pub const E_TOPOLOGY_DISCONNECTED: &str = "E_TOPOLOGY_DISCONNECTED";
/// A network's bandwidth is not enough (`details`: the network, the needed and the available bandwidth).
pub const E_INFEASIBLE_BANDWIDTH: &str = "E_INFEASIBLE_BANDWIDTH";

/// A structured error of the device map, with the codes of section 16 of the instructions. It carries the same
/// three fields as the JSON form `{ "code", "message", "details" }`; the crate-wide error type takes it over once
/// that is merged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapError {
    pub code: &'static str,
    pub message: String,
    /// Key and value pairs, in a fixed order.
    pub details: Vec<(String, String)>,
}

/// How a network carries data, which decides how its bandwidth is shared (REQ-MAP-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NetworkKind {
    /// Each pair of devices has the network's bandwidth to itself.
    Wired,
    /// All devices on the network share its bandwidth.
    Wireless,
}

/// The class of a device; it selects the defaults of the blanks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeviceClass {
    Gpu,
    Cpu,
    Mcu,
}

/// Where a device is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Location {
    Site,
    Robot,
    Cloud,
}

/// The number format a device computes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Numeric {
    /// 64-bit floating point: the format of Dyne's built-in solvers (accepted in addition to the formats the
    /// instructions list).
    F64,
    F32,
    F16,
    /// Signed fixed point `q<int_bits>.<frac_bits>`, for example `q15.16`.
    Fixed { int_bits: u8, frac_bits: u8 },
}

/// An exact number with a sign (a coordinate in metres); [`Rational`] itself is never negative. Zero is never
/// negative, so equal values are equal fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signed {
    pub negative: bool,
    pub abs: Rational,
}

/// One network as the user wrote it. `None` is a blank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetworkDecl {
    pub id: String,
    pub kind: NetworkKind,
    pub bandwidth_bps: Option<Rational>,
    /// 0 to 1; what a radio's signal strength leaves of the bandwidth.
    pub strength: Option<Rational>,
    pub latency_s: Option<Rational>,
    pub energy_j_per_bit: Option<Rational>,
    /// The ids of the devices on this network, as written.
    pub devices: Vec<String>,
}

/// One device as the user wrote it. `None` is a blank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceDecl {
    pub id: String,
    pub class: DeviceClass,
    /// Floating-point operations per second.
    pub flops: Option<Rational>,
    pub memory_bytes: Option<u64>,
    pub fpu: Option<bool>,
    pub numeric: Option<Numeric>,
    /// Rough position in metres.
    pub pos: Option<[Signed; 3]>,
    pub zone: Option<String>,
    /// The kinds of sensor the device can read.
    pub sensors: Option<Vec<String>>,
    pub location: Option<Location>,
}

/// A parsed `device.yaml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceMap {
    pub version: u32,
    pub networks: Vec<NetworkDecl>,
    pub devices: Vec<DeviceDecl>,
}

impl DeviceMap {
    /// Reads the text of a `device.yaml`. `E_BAD_INPUT` with the line and the reason if the text is not the YAML
    /// subset Dyne reads, a key is unknown, a value has the wrong type or range, an id is repeated, or a network
    /// names a device that is not declared.
    pub fn parse(text: &str) -> Result<DeviceMap, MapError> {
        let _ = text;
        todo!("561: device.yaml parser")
    }

    /// What `--nodes n` stands for: `n` identical devices (`node-0000`, …; class `cpu`, every other item blank)
    /// on one wired network `wired-0`. `E_BAD_INPUT` if `n` is zero.
    pub fn identical(n: usize) -> Result<DeviceMap, MapError> {
        let _ = n;
        todo!("561: generated device map")
    }

    /// The map as `device.yaml` text, blanks left out. [`DeviceMap::parse`] reads it back to the same map.
    pub fn to_yaml(&self) -> String {
        todo!("561: device.yaml writer")
    }
}

/// The device map a split was given, with what the partition plan records about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceMapInput {
    pub map: DeviceMap,
    /// The text of the `device.yaml`: the user's file byte for byte, or the generated text.
    pub yaml: String,
    /// SHA-256 of `yaml` (the plan's `input.device_yaml_sha256`).
    pub device_yaml_sha256: String,
    /// `Some(n)` if the map was generated from a bare number of devices; the plan then records `yaml`.
    pub generated_from_nodes: Option<usize>,
}

impl DeviceMapInput {
    /// From the text of the user's `device.yaml`.
    pub fn from_yaml(text: &str) -> Result<DeviceMapInput, MapError> {
        let _ = text;
        todo!("561")
    }

    /// From a bare number of devices (`--nodes N`; for `--parts NxMxK`, the product).
    pub fn from_nodes(n: usize) -> Result<DeviceMapInput, MapError> {
        let _ = n;
        todo!("561")
    }

    /// The rule of REQ-MAP-1 for a command's arguments: the device map if one is given; else the map generated
    /// from the number of devices; else `E_NO_DEVICE_MAP`. If both are given, the device map is used and the number
    /// must equal its number of devices (`E_BAD_INPUT` otherwise).
    pub fn resolve(device_yaml: Option<&str>, nodes: Option<usize>) -> Result<DeviceMapInput, MapError> {
        let _ = (device_yaml, nodes);
        todo!("561")
    }
}
