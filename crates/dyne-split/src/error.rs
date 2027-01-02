//! The structured error of the split (issue #561).
//!
//! Every failure of the split, the analysis and the assignment is a [`SplitError`]: one of a fixed list of codes
//! ([`ErrorCode`]), a message for a person, and `details` for a program. On the command line it is one line of
//! JSON on standard error, `{"code":"E_…","message":"…","details":{…}}`, and a non-zero exit status
//! ([`EXIT_FAILURE`]); in Rust the same information is the `Err` value. The JSON is canonical: the three top-level
//! keys keep that order, the keys inside `details` are sorted, there is no optional white space and there are no
//! floating-point numbers (a quantity that is not an integer is written as a string such as `"1/4"`), so the same
//! error is always the same bytes.
//!
//! There is one constructor per code (for example [`SplitError::unsupported_op`]); each fixes the names of the
//! keys in `details`. A failure must leave no partial output: with the `std` feature, [`StagedDir`] and
//! [`write_file_atomic`] write under a temporary name and rename at the end.
//!
//! `no_std` with `alloc`, apart from the output helpers and [`SplitError::exit`].
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

/// The exit status of a command that stops with a [`SplitError`].
pub const EXIT_FAILURE: i32 = 1;

/// A JSON value without floating-point numbers. An object keeps its keys sorted (by bytes), so writing is canonical.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    /// An object from `(key, value)` pairs (a repeated key keeps the last value).
    pub fn object<K: Into<String>>(pairs: impl IntoIterator<Item = (K, Json)>) -> Json {
        Json::Object(pairs.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    /// An array of strings.
    pub fn strings<S: AsRef<str>>(items: impl IntoIterator<Item = S>) -> Json {
        Json::Array(items.into_iter().map(|s| Json::Str(s.as_ref().to_owned())).collect())
    }

    /// An array of unsigned integers.
    pub fn uints(items: impl IntoIterator<Item = u64>) -> Json {
        Json::Array(items.into_iter().map(Json::UInt).collect())
    }

    /// The value of `key` if this is an object that has it.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Appends the canonical text of the value to `out`.
    pub fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Int(n) => out.push_str(&n.to_string()),
            Json::UInt(n) => out.push_str(&n.to_string()),
            Json::Str(s) => write_json_string(s, out),
            Json::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Object(map) => {
                out.push('{');
                for (i, (key, value)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_string(key, out);
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }

    /// The canonical text of the value.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }
}

impl From<&str> for Json {
    fn from(s: &str) -> Json {
        Json::Str(s.to_owned())
    }
}

impl From<String> for Json {
    fn from(s: String) -> Json {
        Json::Str(s)
    }
}

impl From<u64> for Json {
    fn from(n: u64) -> Json {
        Json::UInt(n)
    }
}

impl From<i64> for Json {
    fn from(n: i64) -> Json {
        Json::Int(n)
    }
}

impl From<bool> for Json {
    fn from(b: bool) -> Json {
        Json::Bool(b)
    }
}

/// Appends `s` as a JSON string: `"` and `\` escaped, control characters as `\n`, `\r`, `\t` or `\u00XX`, and
/// everything else (including non-ASCII characters) as it is, in UTF-8.
pub fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(HEX[(c as usize) >> 4] as char);
                out.push(HEX[(c as usize) & 15] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

macro_rules! codes {
    ($( $(#[$doc:meta])* $variant:ident = $text:literal ),* $(,)?) => {
        /// The codes of the errors. The text of a code ([`ErrorCode::as_str`]) is part of the public form.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum ErrorCode {
            $( $(#[$doc])* $variant, )*
        }

        impl ErrorCode {
            /// Every code, in the order of the table.
            pub const ALL: &'static [ErrorCode] = &[ $( ErrorCode::$variant, )* ];

            /// The code as written in the JSON, for example `E_UNSUPPORTED_OP`.
            pub const fn as_str(self) -> &'static str {
                match self { $( ErrorCode::$variant => $text, )* }
            }

            /// The code with this text, if there is one.
            pub fn parse(text: &str) -> Option<ErrorCode> {
                match text { $( $text => Some(ErrorCode::$variant), )* _ => None }
            }
        }
    };
}

codes! {
    /// The input is not in the right form.
    BadInput = "E_BAD_INPUT",
    /// No device map was given.
    NoDeviceMap = "E_NO_DEVICE_MAP",
    /// No device has access to a sensor that a unit needs.
    NoSensorDevice = "E_NO_SENSOR_DEVICE",
    /// The ONNX model uses operators that are not supported.
    UnsupportedOp = "E_UNSUPPORTED_OP",
    /// The ONNX model's opset version is not supported.
    UnsupportedOpset = "E_UNSUPPORTED_OPSET",
    /// A data type is not supported.
    UnsupportedDtype = "E_UNSUPPORTED_DTYPE",
    /// An input has a dynamic shape that cannot be handled.
    DynamicShape = "E_DYNAMIC_SHAPE",
    /// A constraint group fits on no device.
    ConstraintTooLarge = "E_CONSTRAINT_TOO_LARGE",
    /// Units of one constraint group are pinned to different devices.
    PinnedConflict = "E_PINNED_CONFLICT",
    /// A part does not fit in its device's memory.
    InfeasibleMemory = "E_INFEASIBLE_MEMORY",
    /// A part's step does not finish before the deadline.
    InfeasibleCompute = "E_INFEASIBLE_COMPUTE",
    /// No cut satisfies the latency rule.
    InfeasibleLatency = "E_INFEASIBLE_LATENCY",
    /// A network's bandwidth is not enough.
    InfeasibleBandwidth = "E_INFEASIBLE_BANDWIDTH",
    /// The devices are not connected.
    TopologyDisconnected = "E_TOPOLOGY_DISCONNECTED",
    /// A global component is needed and cannot be placed.
    GlobalWithoutCoarse = "E_GLOBAL_WITHOUT_COARSE",
    /// A stability condition does not hold.
    Unstable = "E_UNSTABLE",
    /// Stability cannot be verified.
    StabilityUnverified = "E_STABILITY_UNVERIFIED",
    /// The model's receptive field is too small.
    ReceptiveField = "E_RECEPTIVE_FIELD",
    /// The forms of an interface do not match.
    InterfaceMismatch = "E_INTERFACE_MISMATCH",
    /// No fallback plan can be made for a device.
    NoFallback = "E_NO_FALLBACK",
    /// The requested mode cannot be provided.
    ModeUnsupported = "E_MODE_UNSUPPORTED",
    /// The partition plan's version is not supported.
    PlanVersion = "E_PLAN_VERSION",
    /// The partition plan contradicts a rule or the coupling graph.
    PlanInvalid = "E_PLAN_INVALID",
    /// The communication power exceeds the budget.
    InfeasiblePower = "E_INFEASIBLE_POWER",
    /// A converted model did not reach the threshold of its measure within the training steps allowed.
    TaskMetric = "E_TASK_METRIC",
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The codes of the warnings. A warning does not stop anything: it goes into the plan's `decisions` and onto
/// standard error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WarningCode {
    /// An edge stronger than its surroundings was cut.
    StrongCut,
    /// Running with reduced accuracy.
    Degraded,
    /// The latency margin is small.
    LatencyMargin,
    /// No split keeps every device's compute within the balance margin of its share by speed; the split with
    /// the smallest largest deviation was taken.
    Imbalance,
    /// A part of the model has no implementation of Dyne's own and is run by ONNX Runtime: the split is equal to
    /// one device within a tolerance, not bit for bit.
    Fallback,
    /// There are devices whose loss no fallback plan is prepared for.
    NoFallback,
    /// The stability of the split's run was not verified although the split was made.
    StabilityUnverified,
}

impl WarningCode {
    /// The code as written, for example `W_STRONG_CUT`.
    pub const fn as_str(self) -> &'static str {
        match self {
            WarningCode::StrongCut => "W_STRONG_CUT",
            WarningCode::Degraded => "W_DEGRADED",
            WarningCode::LatencyMargin => "W_LATENCY_MARGIN",
            WarningCode::Imbalance => "W_IMBALANCE",
            WarningCode::Fallback => "W_FALLBACK",
            WarningCode::NoFallback => "W_NO_FALLBACK",
            WarningCode::StabilityUnverified => "W_STABILITY_UNVERIFIED",
        }
    }
}

impl fmt::Display for WarningCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A warning in the same form as an error: `{"code":"W_…","message":"…","details":{…}}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    pub code: WarningCode,
    pub message: String,
    pub details: Json,
}

impl Warning {
    pub fn new(code: WarningCode, message: impl Into<String>, details: Json) -> Warning {
        Warning { code, message: message.into(), details }
    }

    /// The canonical JSON of the warning, on one line.
    pub fn to_json(&self) -> String {
        envelope(self.code.as_str(), &self.message, &self.details)
    }
}

fn envelope(code: &str, message: &str, details: &Json) -> String {
    let mut out = String::from("{\"code\":");
    write_json_string(code, &mut out);
    out.push_str(",\"message\":");
    write_json_string(message, &mut out);
    out.push_str(",\"details\":");
    details.write(&mut out);
    out.push('}');
    out
}

/// One unsupported ONNX operator: its name (with its domain when that is not the default one, as `domain::Op`),
/// how many nodes use it, and the first of those nodes in the order of the model's graph: its name (empty if the
/// node has none) and its position (the count of nodes before it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnsupportedOp {
    pub op: String,
    pub count: u64,
    pub first_node: String,
    pub first_node_index: u64,
}

/// A failure of the split: a code, a message for a person, and details for a program (always a JSON object).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitError {
    pub code: ErrorCode,
    pub message: String,
    pub details: Json,
}

/// `Result` with a [`SplitError`].
pub type SplitResult<T> = Result<T, SplitError>;

impl SplitError {
    /// An error with the given details, which must be a JSON object (anything else is wrapped as
    /// `{"value": …}`). Prefer the constructor of the code, which fixes the names of the keys.
    pub fn new(code: ErrorCode, message: impl Into<String>, details: Json) -> SplitError {
        let details = match details {
            Json::Object(_) => details,
            other => Json::object([("value", other)]),
        };
        SplitError { code, message: message.into(), details }
    }

    /// The canonical JSON of the error, on one line and without a line end:
    /// `{"code":"…","message":"…","details":{…}}`.
    pub fn to_json(&self) -> String {
        envelope(self.code.as_str(), &self.message, &self.details)
    }

    /// `E_BAD_INPUT`. `location`: where (a file, a line, a key); `reason`: what is wrong there.
    pub fn bad_input(location: impl Into<String>, reason: impl Into<String>) -> SplitError {
        let (location, reason) = (location.into(), reason.into());
        let message = alloc::format!("bad input at {location}: {reason}");
        SplitError::new(
            ErrorCode::BadInput,
            message,
            Json::object([("location", Json::Str(location)), ("reason", Json::Str(reason))]),
        )
    }

    /// `E_NO_DEVICE_MAP`. The details are empty.
    pub fn no_device_map() -> SplitError {
        SplitError::new(
            ErrorCode::NoDeviceMap,
            "no device map was given: a split needs a model and a device map (device.yaml)",
            Json::Object(BTreeMap::new()),
        )
    }

    /// The error of a split of some of a graph's units, with the units' numbers in the whole graph: `old[u]` is the number
    /// of unit `u` there (`crate::suspend::without`). `is_group` says whether a number names a constraint group of the
    /// graph: a group that only couplings hold together is named by its first unit.
    pub(crate) fn with_unit_numbers(mut self, old: &[u64], is_group: impl Fn(u64) -> bool) -> SplitError {
        let to = |u: u64| old.get(u as usize).copied().unwrap_or(u);
        let Json::Object(details) = &mut self.details else { return self };
        let renumber = |j: &mut Json| {
            if let Json::UInt(u) = j {
                *j = Json::UInt(to(*u));
            }
        };
        // the message and the reason name a unit as the details do: (the words there, the words now)
        let mut words: Vec<(String, String)> = Vec::new();
        if let Some(Json::UInt(u)) = details.get("unit") {
            words.push((alloc::format!("unit {u} "), alloc::format!("unit {} ", to(*u))));
        }
        let named = match details.get("group") {
            Some(Json::UInt(g)) if self.code == ErrorCode::ConstraintTooLarge && !is_group(*g) => Some(*g),
            _ => None,
        };
        if let Some(g) = named {
            words.push((alloc::format!("group {g} "), alloc::format!("group {} ", to(g))));
            details.insert("group".to_string(), Json::UInt(to(g)));
        }
        if let Some(j) = details.get_mut("unit") {
            renumber(j);
        }
        for key in ["units", "edge"] {
            if let Some(Json::Array(list)) = details.get_mut(key) {
                let text = |list: &[Json]| match list {
                    [a, b] if key == "edge" => alloc::format!("edge ({},{}) ", a.to_json(), b.to_json()),
                    _ => alloc::format!("units {} ", Json::Array(list.to_vec()).to_json()),
                };
                let before = text(list);
                list.iter_mut().for_each(renumber);
                words.push((before, text(list)));
            }
        }
        if let Some(Json::Array(list)) = details.get_mut("missing") {
            for item in list {
                if let Json::Object(o) = item {
                    o.get_mut("unit").into_iter().for_each(renumber);
                }
            }
        }
        for (before, now) in words {
            self.message = self.message.replace(&before, &now);
            if let Some(Json::Str(s)) = details.get_mut("reason") {
                *s = s.replace(&before, &now);
            }
        }
        self
    }

    /// `E_NO_SENSOR_DEVICE`. `unit`: the unit that reads the sensor; `sensor`: the kind of sensor.
    /// A unit requires a runtime that no device in use has: `E_UNSUPPORTED_OP` with the unit, the runtime and the
    /// reason (the unit stands for a part of the model that only that runtime runs).
    pub fn no_runtime_device(unit: u64, runtime: impl Into<String>) -> SplitError {
        let runtime = runtime.into();
        let message = alloc::format!("no device can run unit {unit}: it needs the runtime {runtime}");
        let reason = alloc::format!("unit {unit} is a part of the model that {runtime} runs, and no device in use has that runtime");
        let details = Json::object([("ops", Json::Array(Vec::new())), ("reason", Json::Str(reason)), ("runtime", Json::Str(runtime)), ("unit", Json::UInt(unit))]);
        SplitError::new(ErrorCode::UnsupportedOp, message, details)
    }

    pub fn no_sensor_device(unit: u64, sensor: impl Into<String>) -> SplitError {
        let sensor = sensor.into();
        let message = alloc::format!("unit {unit} needs a sensor of kind {sensor:?}, and no device has one");
        SplitError::new(
            ErrorCode::NoSensorDevice,
            message,
            Json::object([("unit", Json::UInt(unit)), ("sensor", Json::Str(sensor))]),
        )
    }

    /// `E_UNSUPPORTED_OP`. Every unsupported operator, each with its count and its first node. The list is
    /// written sorted by operator name, whatever order it is given in.
    pub fn unsupported_op(ops: impl IntoIterator<Item = UnsupportedOp>) -> SplitError {
        let mut ops: Vec<UnsupportedOp> = ops.into_iter().collect();
        ops.sort_by(|a, b| a.op.cmp(&b.op));
        let names: Vec<&str> = ops.iter().map(|o| o.op.as_str()).collect();
        let message = alloc::format!(
            "the model uses {} unsupported ONNX operator{}: {}",
            ops.len(),
            if ops.len() == 1 { "" } else { "s" },
            names.join(", ")
        );
        let list = ops
            .iter()
            .map(|o| {
                Json::object([
                    ("op", Json::Str(o.op.clone())),
                    ("count", Json::UInt(o.count)),
                    ("first_node", Json::Str(o.first_node.clone())),
                    ("first_node_index", Json::UInt(o.first_node_index)),
                ])
            })
            .collect();
        SplitError::new(ErrorCode::UnsupportedOp, message, Json::object([("ops", Json::Array(list))]))
    }

    /// `E_UNSUPPORTED_OPSET`. `version`: the model's; `min`..=`max`: the supported range.
    pub fn unsupported_opset(version: i64, min: i64, max: i64) -> SplitError {
        let message = alloc::format!("opset version {version} is not supported (supported: {min} to {max})");
        SplitError::new(
            ErrorCode::UnsupportedOpset,
            message,
            Json::object([
                ("version", Json::Int(version)),
                ("supported", Json::object([("min", Json::Int(min)), ("max", Json::Int(max))])),
            ]),
        )
    }

    /// `E_UNSUPPORTED_DTYPE`. `dtype`: the data type; `location`: where it appears (a tensor or node name).
    pub fn unsupported_dtype(dtype: impl Into<String>, location: impl Into<String>) -> SplitError {
        let (dtype, location) = (dtype.into(), location.into());
        let message = alloc::format!("data type {dtype} at {location} is not supported");
        SplitError::new(
            ErrorCode::UnsupportedDtype,
            message,
            Json::object([("dtype", Json::Str(dtype)), ("location", Json::Str(location))]),
        )
    }

    /// `E_DYNAMIC_SHAPE`. `input`: the name of the model input whose shape is dynamic.
    pub fn dynamic_shape(input: impl Into<String>) -> SplitError {
        let input = input.into();
        let message = alloc::format!("input {input:?} has a dynamic shape, which is not supported");
        SplitError::new(ErrorCode::DynamicShape, message, Json::object([("input", Json::Str(input))]))
    }

    /// `E_CONSTRAINT_TOO_LARGE`. `group`: the constraint group; `required_bytes`: its memory;
    /// `largest_device_bytes`: the usable memory of the largest device.
    pub fn constraint_too_large(group: u64, required_bytes: u64, largest_device_bytes: u64) -> SplitError {
        let message = alloc::format!(
            "constraint group {group} needs {required_bytes} bytes; the largest device offers {largest_device_bytes}"
        );
        SplitError::new(
            ErrorCode::ConstraintTooLarge,
            message,
            Json::object([
                ("group", Json::UInt(group)),
                ("required_bytes", Json::UInt(required_bytes)),
                ("largest_device_bytes", Json::UInt(largest_device_bytes)),
            ]),
        )
    }

    /// `E_PINNED_CONFLICT`. `units`: units that must share a part; `devices`: the different devices they are
    /// pinned to (both in the order given).
    pub fn pinned_conflict<S: AsRef<str>>(
        units: impl IntoIterator<Item = u64>,
        devices: impl IntoIterator<Item = S>,
    ) -> SplitError {
        let (units, devices) = (Json::uints(units), Json::strings(devices));
        let message =
            alloc::format!("units {} must share a part but are pinned to devices {}", units.to_json(), devices.to_json());
        SplitError::new(ErrorCode::PinnedConflict, message, Json::object([("units", units), ("devices", devices)]))
    }

    /// `E_INFEASIBLE_MEMORY`. `required_bytes` against `available_bytes` (the device's usable memory).
    pub fn infeasible_memory(required_bytes: u64, available_bytes: u64) -> SplitError {
        let message = alloc::format!("{required_bytes} bytes are needed and {available_bytes} are available");
        SplitError::new(
            ErrorCode::InfeasibleMemory,
            message,
            Json::object([
                ("required_bytes", Json::UInt(required_bytes)),
                ("available_bytes", Json::UInt(available_bytes)),
            ]),
        )
    }

    /// `E_INFEASIBLE_COMPUTE`. `device`: its id; `required_s` and `deadline_s`: exact decimal or rational text
    /// such as `"3/1000"`.
    pub fn infeasible_compute(
        device: impl Into<String>,
        required_s: impl Into<String>,
        deadline_s: impl Into<String>,
    ) -> SplitError {
        let (device, required_s, deadline_s) = (device.into(), required_s.into(), deadline_s.into());
        let message =
            alloc::format!("device {device} needs {required_s} s per step; the deadline is {deadline_s} s");
        SplitError::new(
            ErrorCode::InfeasibleCompute,
            message,
            Json::object([
                ("device", Json::Str(device)),
                ("required_s", Json::Str(required_s)),
                ("deadline_s", Json::Str(deadline_s)),
            ]),
        )
    }

    /// `E_INFEASIBLE_LATENCY`. `src`, `dst`: the edge; `timescale_s`, `latency_s`: exact text.
    pub fn infeasible_latency(
        src: u64,
        dst: u64,
        timescale_s: impl Into<String>,
        latency_s: impl Into<String>,
    ) -> SplitError {
        let (timescale_s, latency_s) = (timescale_s.into(), latency_s.into());
        let message = alloc::format!(
            "edge ({src},{dst}) has time scale {timescale_s} s, too short for a network latency of {latency_s} s"
        );
        SplitError::new(
            ErrorCode::InfeasibleLatency,
            message,
            Json::object([
                ("edge", Json::uints([src, dst])),
                ("timescale_s", Json::Str(timescale_s)),
                ("latency_s", Json::Str(latency_s)),
            ]),
        )
    }

    /// `E_INFEASIBLE_BANDWIDTH`. `interface`: its number; `network`: the network's id; `required_bps` against
    /// `network_bps` (the effective bandwidth).
    pub fn infeasible_bandwidth(
        interface: u64,
        network: impl Into<String>,
        required_bps: u64,
        network_bps: u64,
    ) -> SplitError {
        let network = network.into();
        let message = alloc::format!(
            "interface {interface} needs {required_bps} bit/s on network {network}, which offers {network_bps}"
        );
        SplitError::new(
            ErrorCode::InfeasibleBandwidth,
            message,
            Json::object([
                ("interface", Json::UInt(interface)),
                ("network", Json::Str(network)),
                ("required_bps", Json::UInt(required_bps)),
                ("network_bps", Json::UInt(network_bps)),
            ]),
        )
    }

    /// `E_TOPOLOGY_DISCONNECTED`. `components`: the connected components, each a list of device ids.
    pub fn topology_disconnected<S: AsRef<str>>(components: impl IntoIterator<Item = Vec<S>>) -> SplitError {
        let components: Vec<Json> = components.into_iter().map(Json::strings).collect();
        let message = alloc::format!("the devices form {} groups with no network between them", components.len());
        SplitError::new(
            ErrorCode::TopologyDisconnected,
            message,
            Json::object([("components", Json::Array(components))]),
        )
    }

    /// `E_GLOBAL_WITHOUT_COARSE`. `field`: the field that needs a global component.
    pub fn global_without_coarse(field: impl Into<String>) -> SplitError {
        let field = field.into();
        let message = alloc::format!("field {field:?} needs a global component, and none can be placed");
        SplitError::new(ErrorCode::GlobalWithoutCoarse, message, Json::object([("field", Json::Str(field))]))
    }

    /// `E_UNSTABLE`. `condition`: the condition as text (for example `alpha*dt/dx^2 <= 1/(2*d)`); `actual` and
    /// `limit`: exact text.
    pub fn unstable(
        condition: impl Into<String>,
        actual: impl Into<String>,
        limit: impl Into<String>,
    ) -> SplitError {
        let (condition, actual, limit) = (condition.into(), actual.into(), limit.into());
        let message = alloc::format!("stability condition {condition} does not hold: {actual} against {limit}");
        SplitError::new(
            ErrorCode::Unstable,
            message,
            Json::object([
                ("condition", Json::Str(condition)),
                ("actual", Json::Str(actual)),
                ("limit", Json::Str(limit)),
            ]),
        )
    }

    /// `E_STABILITY_UNVERIFIED`.
    pub fn stability_unverified(reason: impl Into<String>) -> SplitError {
        let reason = reason.into();
        let message = alloc::format!("stability cannot be verified: {reason}");
        SplitError::new(ErrorCode::StabilityUnverified, message, Json::object([("reason", Json::Str(reason))]))
    }

    /// `E_RECEPTIVE_FIELD`. `reach`: how far the model looks in one step; `required`: how far it must (both in
    /// grid points).
    pub fn receptive_field(reach: u64, required: u64) -> SplitError {
        let message = alloc::format!("the model looks {reach} points away in one step; {required} are needed");
        SplitError::new(
            ErrorCode::ReceptiveField,
            message,
            Json::object([("reach", Json::UInt(reach)), ("required", Json::UInt(required))]),
        )
    }

    /// `E_INTERFACE_MISMATCH`. `expected` and `actual`: the two forms, as JSON objects of the caller's choosing
    /// (kind, variables, numeric form, rate).
    pub fn interface_mismatch(expected: Json, actual: Json) -> SplitError {
        let message =
            alloc::format!("interface form {} was expected, {} was given", expected.to_json(), actual.to_json());
        SplitError::new(
            ErrorCode::InterfaceMismatch,
            message,
            Json::object([("expected", expected), ("actual", actual)]),
        )
    }

    /// `E_NO_FALLBACK`. `device`: the device whose failure has no fallback plan.
    pub fn no_fallback(device: impl Into<String>, reason: impl Into<String>) -> SplitError {
        let (device, reason) = (device.into(), reason.into());
        let message = alloc::format!("no fallback plan for the failure of device {device}: {reason}");
        SplitError::new(
            ErrorCode::NoFallback,
            message,
            Json::object([("device", Json::Str(device)), ("reason", Json::Str(reason))]),
        )
    }

    /// `E_MODE_UNSUPPORTED`.
    pub fn mode_unsupported(mode: impl Into<String>, reason: impl Into<String>) -> SplitError {
        let (mode, reason) = (mode.into(), reason.into());
        // (the value `exact` means the run mode here, not the exact partition)
        let named = if mode == "exact" { "the synchronous mode (`exact`)".to_string() } else { alloc::format!("mode {mode}") };
        let message = alloc::format!("{named} cannot be provided: {reason}");
        SplitError::new(
            ErrorCode::ModeUnsupported,
            message,
            Json::object([("mode", Json::Str(mode)), ("reason", Json::Str(reason))]),
        )
    }

    /// `E_PLAN_VERSION`. `version`: the version found in the plan.
    pub fn plan_version(version: u64) -> SplitError {
        let message = alloc::format!("partition plan version {version} is not supported");
        SplitError::new(ErrorCode::PlanVersion, message, Json::object([("version", Json::UInt(version))]))
    }

    /// `E_PLAN_INVALID`. `rule`: the rule that is broken (for example `REQ-EXC-2`); `location`: where in the
    /// plan (for example `interfaces[3].exchange.halo_width`).
    pub fn plan_invalid(rule: impl Into<String>, location: impl Into<String>, reason: impl Into<String>) -> SplitError {
        let (rule, location, reason) = (rule.into(), location.into(), reason.into());
        let message = alloc::format!("the partition plan breaks {rule} at {location}: {reason}");
        SplitError::new(
            ErrorCode::PlanInvalid,
            message,
            Json::object([
                ("rule", Json::Str(rule)),
                ("location", Json::Str(location)),
                ("reason", Json::Str(reason)),
            ]),
        )
    }

    /// `E_INFEASIBLE_POWER`. `required_w` and `limit_w`: exact text.
    pub fn infeasible_power(required_w: impl Into<String>, limit_w: impl Into<String>) -> SplitError {
        let (required_w, limit_w) = (required_w.into(), limit_w.into());
        let message = alloc::format!("communication needs {required_w} W; the budget is {limit_w} W");
        SplitError::new(
            ErrorCode::InfeasiblePower,
            message,
            Json::object([("required_w", Json::Str(required_w)), ("limit_w", Json::Str(limit_w))]),
        )
    }
}

impl fmt::Display for SplitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SplitError {}

#[cfg(feature = "std")]
mod output {
    use super::{SplitError, SplitResult, EXIT_FAILURE};
    use std::format;
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::string::{String, ToString};
    use std::sync::atomic::{AtomicU64, Ordering};

    impl SplitError {
        /// An `E_BAD_INPUT` for a file that cannot be read or written.
        pub fn io(path: &Path, err: &std::io::Error) -> SplitError {
            SplitError::bad_input(path.display().to_string(), err.to_string())
        }

        /// Writes the JSON and a line end to standard error.
        pub fn report(&self) {
            let mut line = self.to_json();
            line.push('\n');
            // nothing sensible is left to do if standard error is closed
            let _ = std::io::stderr().lock().write_all(line.as_bytes());
        }

        /// Writes the JSON to standard error and ends the process with [`EXIT_FAILURE`]. For the `main` of a
        /// command only; drop any [`StagedDir`] first (or return the error out of the scope that owns it).
        pub fn exit(&self) -> ! {
            self.report();
            std::process::exit(EXIT_FAILURE)
        }
    }

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temporary_sibling(dest: &Path) -> PathBuf {
        let name = dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| String::from("out"));
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = format!(".{name}.tmp-{}-{n}", std::process::id());
        match dest.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp),
            _ => PathBuf::from(tmp),
        }
    }

    /// What Dyne writes into an output directory besides the copy of the input: made by a split or by a later command.
    const GENERATED: [&str; 25] = [
        "schedule.json",
        "plan.json",
        "boards",
        "resource.yaml",
        "device.yaml",
        "graph.dcg",
        "parts",
        "settings.txt",
        "task.json",
        "training.json",
        "model.shapes",
        "model.parameters",
        "model.units",
        "healing.yaml",
        "fallback",
        "replans",
        "layout.json",
        "neighbors.json",
        "global.json",
        "inherit.json",
        "conversion.json",
        "conversion",
        "original.json",
        "replaced.json",
        "replaced",
    ];

    /// The copies of a split's input. The input itself can be one of them (`-o .`), so Dyne removes none.
    const INPUTS: [&str; 5] = ["problem.toml", "model.dynm", "body.xml", "model.onnx", "model"];

    /// Removes a file or a folder, if there is one.
    fn remove(path: &Path) -> SplitResult<()> {
        let done = if path.is_dir() {
            fs::remove_dir_all(path)
        } else if path.exists() {
            fs::remove_file(path)
        } else {
            return Ok(());
        };
        done.map_err(|e| SplitError::io(path, &e))
    }

    /// An output directory that appears only when everything in it is written.
    ///
    /// [`StagedDir::begin`] creates a temporary directory next to the destination. Write every output under
    /// [`StagedDir::path`], then call [`StagedDir::commit`]. If the value is dropped without `commit` (an error
    /// returned with `?`, a panic), the temporary directory is removed and the destination is as it was.
    pub struct StagedDir {
        dest: PathBuf,
        tmp: PathBuf,
        done: bool,
    }

    impl StagedDir {
        /// Starts staging the outputs of `dest` (which may or may not exist yet).
        pub fn begin(dest: impl AsRef<Path>) -> SplitResult<StagedDir> {
            let dest = dest.as_ref().to_path_buf();
            if let Some(parent) = dest.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| SplitError::io(parent, &e))?;
                }
            }
            let tmp = temporary_sibling(&dest);
            fs::create_dir(&tmp).map_err(|e| SplitError::io(&tmp, &e))?;
            Ok(StagedDir { dest, tmp, done: false })
        }

        /// The temporary directory to write into.
        pub fn path(&self) -> &Path {
            &self.tmp
        }

        /// The destination.
        pub fn dest(&self) -> &Path {
            &self.dest
        }

        /// Writes `bytes` to `relative` under the temporary directory, creating its parent directories.
        pub fn write(&self, relative: impl AsRef<Path>, bytes: &[u8]) -> SplitResult<()> {
            let path = self.tmp.join(relative);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| SplitError::io(parent, &e))?;
            }
            fs::write(&path, bytes).map_err(|e| SplitError::io(&path, &e))
        }

        /// [`StagedDir::write`] of a text that `pieces` hands over piece by piece.
        pub fn write_pieces(&self, relative: impl AsRef<Path>, pieces: impl FnOnce(&mut dyn FnMut(&str))) -> SplitResult<()> {
            use std::io::Write;
            self.write(&relative, &[])?;
            let path = self.tmp.join(relative);
            let io = |e: &std::io::Error| SplitError::io(&path, e);
            let mut file = fs::File::create(&path).map_err(|e| io(&e))?;
            let mut written = Ok(());
            pieces(&mut |text| {
                if written.is_ok() {
                    written = file.write_all(text.as_bytes());
                }
            });
            written.map_err(|e| io(&e))
        }

        /// [`StagedDir::commit`] of a whole output directory (a plan and all that goes with it). Files that an earlier
        /// split left there would be taken for this one's, so the destination loses them first: every name of
        /// `GENERATED` that was not written now, if there is a `plan.json`. Files of other names stay.
        ///
        /// `E_BAD_INPUT`, with nothing changed, where that could take away something that is not Dyne's: the directory
        /// holds the input of another split (`INPUTS`), or it holds no plan but a folder of a name written now.
        pub fn commit_output(self) -> SplitResult<()> {
            let is_output = ["plan.json", "schedule.json"].iter().any(|n| self.dest.join(n).exists());
            let other = "give another directory, or remove it if it is not needed";
            if is_output {
                if let Some(name) = INPUTS.iter().find(|n| self.dest.join(n).exists() && !self.tmp.join(n).exists()) {
                    return Err(SplitError::bad_input(self.dest.join(name).display().to_string(), format!("the output directory holds the input of another split; {other}")));
                }
                for name in GENERATED.iter().filter(|n| !self.tmp.join(n).exists()) {
                    remove(&self.dest.join(name))?;
                }
            } else if self.dest.exists() {
                for entry in fs::read_dir(&self.tmp).map_err(|e| SplitError::io(&self.tmp, &e))? {
                    let to = self.dest.join(entry.map_err(|e| SplitError::io(&self.tmp, &e))?.file_name());
                    if to.is_dir() {
                        return Err(SplitError::bad_input(to.display().to_string(), format!("this folder is not from a split, and the output has one of the same name; {other}")));
                    }
                }
            }
            self.commit()
        }

        /// Moves the outputs to the destination. If the destination does not exist, the temporary directory is
        /// renamed to it (one step). If it exists, each top-level entry of the temporary directory replaces the
        /// entry of the same name there, and entries of other names stay.
        pub fn commit(mut self) -> SplitResult<()> {
            if !self.dest.exists() {
                fs::rename(&self.tmp, &self.dest).map_err(|e| SplitError::io(&self.dest, &e))?;
                self.done = true;
                return Ok(());
            }
            let mut names = std::vec::Vec::new();
            for entry in fs::read_dir(&self.tmp).map_err(|e| SplitError::io(&self.tmp, &e))? {
                names.push(entry.map_err(|e| SplitError::io(&self.tmp, &e))?.file_name());
            }
            names.sort();
            for name in names {
                let (from, to) = (self.tmp.join(&name), self.dest.join(&name));
                remove(&to)?;
                fs::rename(&from, &to).map_err(|e| SplitError::io(&to, &e))?;
            }
            Ok(())
            // Drop removes the now empty temporary directory
        }
    }

    impl Drop for StagedDir {
        fn drop(&mut self) {
            if !self.done {
                let _ = fs::remove_dir_all(&self.tmp);
            }
        }
    }

    /// Writes one file so that it is either complete or absent: the bytes go to a temporary file next to `path`,
    /// which is then renamed to `path` (replacing an existing file). On an error the temporary file is removed.
    pub fn write_file_atomic(path: impl AsRef<Path>, bytes: &[u8]) -> SplitResult<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| SplitError::io(parent, &e))?;
            }
        }
        let tmp = temporary_sibling(path);
        let result = fs::write(&tmp, bytes).and_then(|()| fs::rename(&tmp, path));
        if let Err(e) = result {
            let _ = fs::remove_file(&tmp);
            return Err(SplitError::io(path, &e));
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
pub use output::{write_file_atomic, StagedDir};

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn every_code_has_its_text_and_parses_back() {
        assert_eq!(ErrorCode::ALL.len(), 25);
        for &code in ErrorCode::ALL {
            assert!(code.as_str().starts_with("E_"));
            assert_eq!(ErrorCode::parse(code.as_str()), Some(code));
        }
        assert_eq!(ErrorCode::parse("E_NOT_A_CODE"), None);
    }

    #[test]
    fn the_json_is_canonical() {
        let e = SplitError::unsupported_op(vec![
            UnsupportedOp { op: "Resize".into(), count: 1, first_node: "/up/Resize".into(), first_node_index: 4 },
            UnsupportedOp { op: "Einsum".into(), count: 3, first_node: "node \"7\"".into(), first_node_index: 7 },
        ]);
        assert_eq!(
            e.to_json(),
            "{\"code\":\"E_UNSUPPORTED_OP\",\"message\":\"the model uses 2 unsupported ONNX operators: Einsum, Resize\",\
             \"details\":{\"ops\":[{\"count\":3,\"first_node\":\"node \\\"7\\\"\",\"first_node_index\":7,\"op\":\"Einsum\"},\
             {\"count\":1,\"first_node\":\"/up/Resize\",\"first_node_index\":4,\"op\":\"Resize\"}]}}"
        );
        assert_eq!(
            SplitError::no_device_map().to_json(),
            "{\"code\":\"E_NO_DEVICE_MAP\",\"message\":\"no device map was given: a split needs a model and a device \
             map (device.yaml)\",\"details\":{}}"
        );
    }

    #[test]
    fn strings_are_escaped() {
        let mut out = String::new();
        write_json_string("a\"b\\c\n\u{1}\u{1f}é", &mut out);
        assert_eq!(out, "\"a\\\"b\\\\c\\n\\u0001\\u001fé\"");
    }

    #[test]
    fn details_are_always_an_object() {
        let e = SplitError::new(ErrorCode::BadInput, "m", Json::UInt(3));
        assert_eq!(e.details, Json::object([("value", Json::UInt(3))]));
        assert_eq!(e.details.get("value"), Some(&Json::UInt(3)));
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_dropped_staged_directory_leaves_nothing() {
        let base = std::env::temp_dir().join(alloc::format!("dyne-split-error-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dest = base.join("out");
        {
            let staged = StagedDir::begin(&dest).unwrap();
            staged.write("parts/part-0000.bin", b"half").unwrap();
            assert!(staged.path().join("parts/part-0000.bin").exists());
        }
        assert!(!dest.exists());
        assert_eq!(std::fs::read_dir(&base).unwrap().count(), 0);

        let staged = StagedDir::begin(&dest).unwrap();
        staged.write("plan.json", b"{}").unwrap();
        staged.commit().unwrap();
        assert_eq!(std::fs::read(dest.join("plan.json")).unwrap(), b"{}");

        // a second run into the existing directory replaces its own files and keeps the others
        std::fs::write(dest.join("keep.txt"), b"k").unwrap();
        let staged = StagedDir::begin(&dest).unwrap();
        staged.write("plan.json", b"{\"version\":1}").unwrap();
        staged.commit().unwrap();
        assert_eq!(std::fs::read(dest.join("plan.json")).unwrap(), b"{\"version\":1}");
        assert!(dest.join("keep.txt").exists());
        assert_eq!(std::fs::read_dir(&base).unwrap().count(), 1);

        write_file_atomic(base.join("graph.dcg"), b"g").unwrap();
        assert_eq!(std::fs::read(base.join("graph.dcg")).unwrap(), b"g");
        assert_eq!(std::fs::read_dir(&base).unwrap().count(), 2);
        std::fs::remove_dir_all(&base).unwrap();
    }
}
