//! The device map: the user's `device.yaml` (issue #561; requirement REQ-MAP-1 and section 7.2 of the maintainer's
//! instructions of 2026-12-27).
//!
//! A split needs two inputs: a model and a **device map**, the user's statement of the devices and networks at
//! hand. This module holds the map as the user wrote it ([`DeviceMap`]): blanks stay blank here and are filled with
//! defaults in [`crate::resource`], which also derives what the split uses. Dyne never writes `device.yaml`.
//!
//! Two items say what a device is for (issue #584); without them nothing changes:
//!
//! - `parts: false` on a device: it gets no part of a split (no small model, no subdomain), also when another device is
//!   lost. It still passes messages on.
//! - `global_model: server`, or `global_model: [server, pc]` in order of preference, at the top: the devices that may have
//!   the global model, or a solver's global component. The first is used; the next ones are for when it is lost while
//!   running. When none is left, the small models go on without corrections and the run reports it (`W_DEGRADED`). A
//!   device in the list has a part as well unless it says `parts: false`. Without the list, Dyne chooses among the devices that
//!   may have a part.
//!
//! Without a device map nothing is split ([`DeviceMapInput::resolve`] stops with `E_NO_DEVICE_MAP`). A bare number
//! of devices (`--nodes N`, `--parts NxMxK`) is kept only as a shorthand that **generates** a device map of N
//! identical devices on one wired network ([`DeviceMap::identical`]); the generated text is kept so that the
//! partition plan can record it (`input.generated_device_yaml`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::error::SplitError;
use crate::rational::Rational;
use crate::resource::Resource;
use crate::sha256::sha256_hex;
use crate::yaml::{self, Node, Value};

/// `E_BAD_INPUT` at `place` (a key such as `devices[2].flops`; empty for the text as a whole), with the line if
/// it is known. The error's `location` reads `devices[2].flops (line 17)`.
pub(crate) fn bad_input(place: &str, line: Option<usize>, reason: impl Into<String>) -> SplitError {
    let location = match (place.is_empty(), line) {
        (false, Some(l)) => format!("{place} (line {l})"),
        (false, None) => place.to_string(),
        (true, Some(l)) => format!("line {l}"),
        (true, None) => "the device map".to_string(),
    };
    SplitError::bad_input(location, reason)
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
    /// The runtimes besides Dyne's own that the device can run a part with (the word `onnxruntime` is the one
    /// in use). Blank: decided by the device's class where it is asked ([`crate::device_graph::GraphDevice::runs`]).
    pub runtimes: Option<Vec<String>>,
    /// How fast the device reads its storage (a disk, a flash memory), in bytes per second: for parts that are computed
    /// one after another ([`crate::schedule`]). Blank: a round figure by class, where it is needed.
    pub storage_bytes_per_s: Option<Rational>,
    /// `false`: the device gets no part of a split (no small model, no subdomain). It still passes messages on, and
    /// it has the global model if [`DeviceMap::global_model`] names it.
    pub parts: Option<bool>,
    pub location: Option<Location>,
}

/// A parsed `device.yaml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceMap {
    pub version: u32,
    /// The devices that may have the global model (or a solver's global component), in order of preference, as
    /// written: one id or a list. Empty: not given, and Dyne chooses among the devices that may have a part.
    pub global_model: Vec<String>,
    pub networks: Vec<NetworkDecl>,
    pub devices: Vec<DeviceDecl>,
}

impl NetworkKind {
    pub fn name(self) -> &'static str {
        match self {
            NetworkKind::Wired => "wired",
            NetworkKind::Wireless => "wireless",
        }
    }

    pub fn from_name(s: &str) -> Option<NetworkKind> {
        [NetworkKind::Wired, NetworkKind::Wireless].into_iter().find(|k| k.name() == s)
    }
}

impl DeviceClass {
    pub fn name(self) -> &'static str {
        match self {
            DeviceClass::Gpu => "gpu",
            DeviceClass::Cpu => "cpu",
            DeviceClass::Mcu => "mcu",
        }
    }

    pub fn from_name(s: &str) -> Option<DeviceClass> {
        [DeviceClass::Gpu, DeviceClass::Cpu, DeviceClass::Mcu].into_iter().find(|k| k.name() == s)
    }
}

impl Location {
    pub fn name(self) -> &'static str {
        match self {
            Location::Site => "site",
            Location::Robot => "robot",
            Location::Cloud => "cloud",
        }
    }

    pub fn from_name(s: &str) -> Option<Location> {
        [Location::Site, Location::Robot, Location::Cloud].into_iter().find(|k| k.name() == s)
    }
}

impl Numeric {
    /// `f64`, `f32`, `f16` or `q<int_bits>.<frac_bits>`.
    pub fn name(self) -> String {
        match self {
            Numeric::F64 => "f64".to_string(),
            Numeric::F32 => "f32".to_string(),
            Numeric::F16 => "f16".to_string(),
            Numeric::Fixed { int_bits, frac_bits } => format!("q{int_bits}.{frac_bits}"),
        }
    }

    /// Reads [`Numeric::name`] back. A fixed-point format has at most 63 bits besides the sign.
    pub fn from_name(s: &str) -> Option<Numeric> {
        match s {
            "f64" => Some(Numeric::F64),
            "f32" => Some(Numeric::F32),
            "f16" => Some(Numeric::F16),
            _ => {
                let (i, f) = s.strip_prefix('q')?.split_once('.')?;
                let digits = |t: &str| !t.is_empty() && t.bytes().all(|c| c.is_ascii_digit());
                if !digits(i) || !digits(f) {
                    return None;
                }
                let (int_bits, frac_bits) = (i.parse::<u8>().ok()?, f.parse::<u8>().ok()?);
                (int_bits as u32 + frac_bits as u32 <= 63 && int_bits as u32 + frac_bits as u32 > 0)
                    .then_some(Numeric::Fixed { int_bits, frac_bits })
            }
        }
    }
}

impl Signed {
    pub const ZERO: Signed = Signed { negative: false, abs: Rational::ZERO };

    /// Reads a number with an optional sign, exactly.
    pub fn parse(s: &str) -> Option<Signed> {
        let (negative, body) = match s.strip_prefix('-') {
            Some(b) => (true, b),
            None => (false, s),
        };
        let abs = Rational::parse(body)?;
        Some(Signed { negative: negative && !abs.is_zero(), abs })
    }

    /// The canonical text ([`decimal`] with a sign).
    pub fn text(&self) -> String {
        format!("{}{}", if self.negative { "-" } else { "" }, decimal(self.abs))
    }

    /// The nearest `f64`. Not for decisions.
    pub fn to_f64(&self) -> f64 {
        if self.negative {
            -self.abs.to_f64()
        } else {
            self.abs.to_f64()
        }
    }
}

/// The canonical text of an exact number in `device.yaml` and `resource.yaml`: a whole number (`100000000`), else
/// an exact decimal if the value has one (`0.005`, `0.00000005`), else a fraction (`1/3`). [`Rational::parse`] reads
/// all three back to the same value.
pub fn decimal(r: Rational) -> String {
    if r.den() == 1 {
        return format!("{}", r.num());
    }
    // den = 2^a 5^b divides 10^k with k = max(a, b); the decimal is then num × (10^k / den) with k places
    let (mut d, mut twos, mut fives) = (r.den(), 0u32, 0u32);
    while d % 2 == 0 {
        d /= 2;
        twos += 1;
    }
    while d % 5 == 0 {
        d /= 5;
        fives += 1;
    }
    let k = twos.max(fives);
    let digits = if d == 1 { 10u128.checked_pow(k).and_then(|p| r.num().checked_mul(p / r.den()).map(|n| (n, p))) } else { None };
    match digits {
        Some((n, p)) => format!("{}.{:0width$}", n / p, n % p, width = k as usize),
        None => r.text(),
    }
}

/// The order of ids in `resource.yaml` and of indices in the device graph: like the order of bytes, except that a
/// run of digits is compared as a number, so `node2` comes before `node10`. Ids that differ only in leading zeros
/// (`a1`, `a01`) are told apart by their bytes.
pub fn id_order(a: &str, b: &str) -> core::cmp::Ordering {
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0, 0);
    while i < x.len() && j < y.len() {
        if x[i].is_ascii_digit() && y[j].is_ascii_digit() {
            let run = |s: &[u8], from: usize| (from..s.len()).find(|&k| !s[k].is_ascii_digit()).unwrap_or(s.len());
            let (ie, je) = (run(x, i), run(y, j));
            let strip = |s: &[u8]| -> usize { s.iter().position(|&c| c != b'0').unwrap_or(s.len()) };
            let (dx, dy) = (&x[i..ie][strip(&x[i..ie])..], &y[j..je][strip(&y[j..je])..]);
            let ord = dx.len().cmp(&dy.len()).then_with(|| dx.cmp(dy));
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
            (i, j) = (ie, je);
        } else {
            if x[i] != y[j] {
                return x[i].cmp(&y[j]);
            }
            i += 1;
            j += 1;
        }
    }
    (x.len() - i).cmp(&(y.len() - j)).then_with(|| a.cmp(b))
}

/// A string as YAML: plain if that reads back as the same string, else in double quotes.
pub(crate) fn yaml_str(s: &str) -> String {
    let plain = s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
        && !matches!(s, "null" | "true" | "false");
    if plain {
        return s.to_string();
    }
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `[a, b, c]`.
pub(crate) fn yaml_list(items: impl Iterator<Item = String>) -> String {
    let mut s = String::from("[");
    for (i, x) in items.enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&x);
    }
    s.push(']');
    s
}

/// Why a device map whose devices all say `parts: false` is refused.
pub(crate) const NO_DEVICE_FOR_PARTS: &str = "every device says `parts: false`: at least one must be able to have a part";

/// The line `global_model` of `device.yaml` and `resource.yaml`; nothing when no device is named.
pub(crate) fn global_model_yaml(named: &[String]) -> String {
    match named {
        [] => String::new(),
        [one] => format!("global_model: {}\n", yaml_str(one)),
        more => format!("global_model: {}\n", yaml_list(more.iter().map(|d| yaml_str(d)))),
    }
}

/// The entries of one YAML mapping while its keys are read: every key must be asked for, so that a key Dyne does
/// not know is an error and not silently dropped.
pub(crate) struct Fields<'a> {
    place: String,
    line: usize,
    entries: &'a [(String, Node)],
    used: Vec<bool>,
}

impl<'a> Fields<'a> {
    pub(crate) fn new(node: &'a Node, place: &str) -> Result<Fields<'a>, SplitError> {
        match &node.value {
            Value::Map(entries) => Ok(Fields { place: place.to_string(), line: node.line, entries, used: alloc::vec![false; entries.len()] }),
            _ => Err(bad_input(place, Some(node.line), "expected a mapping (`key: value` lines)")),
        }
    }

    fn at(&self, key: &str) -> String {
        if self.place.is_empty() {
            key.to_string()
        } else {
            format!("{}.{key}", self.place)
        }
    }

    /// The node of `key`; `None` if the key is absent or blank.
    pub(crate) fn get(&mut self, key: &str) -> Option<&'a Node> {
        let i = self.entries.iter().position(|(k, _)| k == key)?;
        self.used[i] = true;
        let node = &self.entries[i].1;
        (node.value != Value::Null).then_some(node)
    }

    fn required(&mut self, key: &str) -> Result<&'a Node, SplitError> {
        let line = self.line;
        self.get(key).ok_or_else(|| bad_input(&self.at(key), Some(line), "this item is required"))
    }

    /// A scalar as text (quoted or not).
    pub(crate) fn string(&mut self, key: &str) -> Result<Option<String>, SplitError> {
        let Some(node) = self.get(key) else { return Ok(None) };
        match &node.value {
            Value::Scalar { text, .. } if !text.is_empty() && !text.chars().any(char::is_control) => Ok(Some(text.clone())),
            _ => Err(bad_input(&self.at(key), Some(node.line), "expected a non-empty text")),
        }
    }

    pub(crate) fn required_string(&mut self, key: &str) -> Result<String, SplitError> {
        self.required(key)?;
        Ok(self.string(key)?.expect("present"))
    }

    /// One of a fixed set of words.
    pub(crate) fn word<T>(&mut self, key: &str, from: impl Fn(&str) -> Option<T>, allowed: &str) -> Result<Option<T>, SplitError> {
        let Some(node) = self.get(key) else { return Ok(None) };
        let v = match &node.value {
            Value::Scalar { text, .. } => from(text),
            _ => None,
        };
        v.map(Some).ok_or_else(|| bad_input(&self.at(key), Some(node.line), format!("expected {allowed}")))
    }

    /// A non-negative exact number.
    pub(crate) fn number(&mut self, key: &str) -> Result<Option<Rational>, SplitError> {
        let Some(node) = self.get(key) else { return Ok(None) };
        let v = match &node.value {
            Value::Scalar { text, quoted: false } => Rational::parse(text),
            _ => None,
        };
        v.map(Some).ok_or_else(|| {
            bad_input(&self.at(key), Some(node.line), "expected a non-negative number (`42`, `0.005`, `5.0e-8` or `1/3`) that fits 128 bits")
        })
    }

    pub(crate) fn integer(&mut self, key: &str) -> Result<Option<u64>, SplitError> {
        let Some(node) = self.get(key) else { return Ok(None) };
        let v = match &node.value {
            Value::Scalar { text, quoted: false } => Rational::parse(text).filter(|r| r.den() == 1).and_then(|r| u64::try_from(r.num()).ok()),
            _ => None,
        };
        v.map(Some).ok_or_else(|| bad_input(&self.at(key), Some(node.line), if key.ends_with("_bytes") { "expected a whole number of bytes, without a unit" } else { "expected a whole number" }))
    }

    pub(crate) fn boolean(&mut self, key: &str) -> Result<Option<bool>, SplitError> {
        self.word(key, |s| match s {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }, "`true` or `false`")
    }

    /// A list of texts (a flow or block sequence).
    pub(crate) fn strings(&mut self, key: &str) -> Result<Option<Vec<String>>, SplitError> {
        let Some(node) = self.get(key) else { return Ok(None) };
        let Value::Seq(items) = &node.value else {
            return Err(bad_input(&self.at(key), Some(node.line), "expected a list (`[a, b]`)"));
        };
        let mut out = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            match &item.value {
                Value::Scalar { text, .. } if !text.is_empty() && !text.chars().any(char::is_control) => out.push(text.clone()),
                _ => return Err(bad_input(&format!("{}[{i}]", self.at(key)), Some(item.line), "expected a non-empty text")),
            }
        }
        Ok(Some(out))
    }

    /// Three numbers with signs.
    /// One text or a list of at least one; empty when the key is not there.
    pub(crate) fn names(&mut self, key: &str) -> Result<Vec<String>, SplitError> {
        let found = match self.entries.iter().find(|(k, _)| k == key).map(|(_, n)| &n.value) {
            Some(Value::Seq(_)) => self.strings(key)?,
            _ => return Ok(self.string(key)?.into_iter().collect()),
        };
        found.filter(|f| !f.is_empty()).ok_or_else(|| bad_input(&self.at(key), None, "expected the id of a device, or a list of at least one"))
    }

    pub(crate) fn position(&mut self, key: &str) -> Result<Option<[Signed; 3]>, SplitError> {
        let Some(node) = self.get(key) else { return Ok(None) };
        let bad = || bad_input(&self.at(key), Some(node.line), "expected three numbers in metres (`[x, y, z]`)");
        let Value::Seq(items) = &node.value else { return Err(bad()) };
        if items.len() != 3 {
            return Err(bad());
        }
        let mut out = [Signed::ZERO; 3];
        for (o, item) in out.iter_mut().zip(items) {
            *o = match &item.value {
                Value::Scalar { text, quoted: false } => Signed::parse(text).ok_or_else(bad)?,
                _ => return Err(bad()),
            };
        }
        Ok(Some(out))
    }

    /// A list of mappings.
    pub(crate) fn maps(&mut self, key: &str) -> Result<Vec<&'a Node>, SplitError> {
        let Some(node) = self.get(key) else { return Ok(Vec::new()) };
        match &node.value {
            Value::Seq(items) => Ok(items.iter().collect()),
            _ => Err(bad_input(&self.at(key), Some(node.line), "expected a list of entries (`- id: …`)")),
        }
    }

    /// An error for the first key that was never asked for.
    pub(crate) fn finish(self) -> Result<(), SplitError> {
        match self.used.iter().position(|u| !u) {
            Some(i) => {
                let key = &self.entries[i].0;
                Err(bad_input(&self.at(key), Some(self.entries[i].1.line), format!("unknown key `{key}`")))
            }
            None => Ok(()),
        }
    }
}

pub(crate) fn yaml_error(e: yaml::YamlError) -> SplitError {
    bad_input("", Some(e.line), e.reason)
}

pub(crate) fn storage(x: Option<Rational>, place: &str) -> Result<Option<Rational>, SplitError> {
    match x {
        Some(x) if x.is_zero() => Err(bad_input(&format!("{place}.storage_bytes_per_s"), None, "must be positive")),
        x => Ok(x),
    }
}

/// The version of the `device.yaml` and `resource.yaml` formats this crate reads and writes.
pub const FORMAT_VERSION: u32 = 1;

impl DeviceMap {
    /// Reads the text of a `device.yaml`. `E_BAD_INPUT` with the place, the line and the reason if the text is
    /// not the part of YAML Dyne reads (see `yaml.rs`), a key is unknown, a value has the wrong type or range, an id
    /// is given twice, or a network names a device that is not declared. A missing `version` is read as 1.
    pub fn parse(text: &str) -> Result<DeviceMap, SplitError> {
        let root = yaml::parse(text).map_err(yaml_error)?;
        if root.value == Value::Null {
            return Err(bad_input("", None, "the device map is empty"));
        }
        let mut top = Fields::new(&root, "")?;
        let version = match top.integer("version")? {
            None => FORMAT_VERSION,
            Some(v) if v == FORMAT_VERSION as u64 => FORMAT_VERSION,
            Some(v) => {
                return Err(bad_input("version", None, format!("version {v} is not supported (supported: {FORMAT_VERSION})")))
            }
        };
        let mut devices: Vec<DeviceDecl> = Vec::new();
        for (i, node) in top.maps("devices")?.into_iter().enumerate() {
            let place = format!("devices[{i}]");
            let mut f = Fields::new(node, &place)?;
            let id = f.required_string("id")?;
            if devices.iter().any(|d| d.id == id) {
                return Err(bad_input(&format!("{place}.id"), Some(node.line), format!("the device id `{id}` is given twice")));
            }
            f.required("class")?;
            let class = f.word("class", DeviceClass::from_name, "`gpu`, `cpu` or `mcu`")?.expect("present");
            let flops = f.number("flops")?;
            if flops.is_some_and(|x| x.is_zero()) {
                return Err(bad_input(&format!("{place}.flops"), Some(node.line), "must be positive"));
            }
            let memory_bytes = f.integer("memory_bytes")?;
            if memory_bytes == Some(0) {
                return Err(bad_input(&format!("{place}.memory_bytes"), Some(node.line), "must be positive"));
            }
            let d = DeviceDecl {
                id,
                class,
                flops,
                memory_bytes,
                fpu: f.boolean("fpu")?,
                numeric: f.word("numeric", Numeric::from_name, "`f64`, `f32`, `f16` or a fixed-point format such as `q15.16`")?,
                pos: f.position("pos")?,
                zone: f.string("zone")?,
                sensors: f.strings("sensors")?,
                runtimes: f.strings("runtimes")?,
                storage_bytes_per_s: storage(f.number("storage_bytes_per_s")?, &place)?,
                parts: f.boolean("parts")?,
                location: f.word("location", Location::from_name, "`site`, `robot` or `cloud`")?,
            };
            f.finish()?;
            devices.push(d);
        }
        if devices.is_empty() {
            return Err(bad_input("devices", None, "a device map needs at least one device"));
        }
        if devices.iter().all(|d| d.parts == Some(false)) {
            return Err(bad_input("devices", None, NO_DEVICE_FOR_PARTS));
        }
        let global_model = top.names("global_model")?;
        for (i, id) in global_model.iter().enumerate() {
            if !devices.iter().any(|d| &d.id == id) {
                let known: Vec<&str> = devices.iter().map(|d| d.id.as_str()).collect();
                return Err(bad_input("global_model", None, format!("`{id}` is not a declared device (declared: {})", known.join(", "))));
            }
            if global_model[..i].contains(id) {
                return Err(bad_input("global_model", None, format!("`{id}` is listed twice")));
            }
        }
        let mut networks: Vec<NetworkDecl> = Vec::new();
        for (i, node) in top.maps("networks")?.into_iter().enumerate() {
            let place = format!("networks[{i}]");
            let mut f = Fields::new(node, &place)?;
            let id = f.required_string("id")?;
            if networks.iter().any(|n| n.id == id) {
                return Err(bad_input(&format!("{place}.id"), Some(node.line), format!("the network id `{id}` is given twice")));
            }
            f.required("kind")?;
            let kind = f.word("kind", NetworkKind::from_name, "`wireless` or `wired`")?.expect("present");
            let n = NetworkDecl {
                id,
                kind,
                bandwidth_bps: f.number("bandwidth_bps")?,
                strength: f.number("strength")?,
                latency_s: f.number("latency_s")?,
                energy_j_per_bit: f.number("energy_j_per_bit")?,
                devices: f.strings("devices")?.unwrap_or_default(),
            };
            f.finish()?;
            if n.bandwidth_bps.is_some_and(|x| x.is_zero()) {
                return Err(bad_input(&format!("{place}.bandwidth_bps"), Some(node.line), "must be positive"));
            }
            if n.strength.is_some_and(|x| x > Rational::ONE) {
                return Err(bad_input(&format!("{place}.strength"), Some(node.line), "must be between 0 and 1"));
            }
            for (k, d) in n.devices.iter().enumerate() {
                if !devices.iter().any(|x| x.id == *d) {
                    return Err(bad_input(&format!("{place}.devices[{k}]"), Some(node.line), format!("`{d}` is not a declared device")));
                }
                if n.devices[..k].contains(d) {
                    return Err(bad_input(&format!("{place}.devices[{k}]"), Some(node.line), format!("`{d}` is listed twice")));
                }
            }
            networks.push(n);
        }
        top.finish()?;
        Ok(DeviceMap { version, global_model, networks, devices })
    }

    /// What `--nodes n` stands for: `n` identical devices `node0` … `node{n-1}` (class `cpu`, every other item
    /// blank) on one wired network `lan` (every item blank), as the instructions fix it. `E_BAD_INPUT` if `n` is
    /// zero.
    pub fn identical(n: usize) -> Result<DeviceMap, SplitError> {
        if n == 0 {
            return Err(bad_input("nodes", None, "the number of devices must be at least 1"));
        }
        let ids: Vec<String> = (0..n).map(|i| format!("node{i}")).collect();
        let devices = ids
            .iter()
            .map(|id| DeviceDecl {
                id: id.clone(),
                class: DeviceClass::Cpu,
                flops: None,
                memory_bytes: None,
                fpu: None,
                numeric: None,
                pos: None,
                zone: None,
                sensors: None,
                runtimes: None,
                storage_bytes_per_s: None,
                parts: None,
                location: None,
            })
            .collect();
        let network = NetworkDecl {
            id: "lan".to_string(),
            kind: NetworkKind::Wired,
            bandwidth_bps: None,
            strength: None,
            latency_s: None,
            energy_j_per_bit: None,
            devices: ids,
        };
        Ok(DeviceMap { version: FORMAT_VERSION, global_model: Vec::new(), networks: alloc::vec![network], devices })
    }

    /// The map as `device.yaml` text, in the order it holds, blanks left out. [`DeviceMap::parse`] reads it back
    /// to the same map.
    pub fn to_yaml(&self) -> String {
        let mut s = format!("version: {}\n", self.version);
        s.push_str(&global_model_yaml(&self.global_model));
        if self.networks.is_empty() {
            s.push_str("networks: []\n");
        } else {
            s.push_str("networks:\n");
        }
        for n in &self.networks {
            s.push_str(&format!("  - id: {}\n    kind: {}\n", yaml_str(&n.id), n.kind.name()));
            for (key, v) in [
                ("bandwidth_bps", n.bandwidth_bps),
                ("strength", n.strength),
                ("latency_s", n.latency_s),
                ("energy_j_per_bit", n.energy_j_per_bit),
            ] {
                if let Some(v) = v {
                    s.push_str(&format!("    {key}: {}\n", decimal(v)));
                }
            }
            s.push_str(&format!("    devices: {}\n", yaml_list(n.devices.iter().map(|d| yaml_str(d)))));
        }
        s.push_str("devices:\n");
        for d in &self.devices {
            s.push_str(&format!("  - id: {}\n    class: {}\n", yaml_str(&d.id), d.class.name()));
            if let Some(v) = d.flops {
                s.push_str(&format!("    flops: {}\n", decimal(v)));
            }
            if let Some(v) = d.memory_bytes {
                s.push_str(&format!("    memory_bytes: {v}\n"));
            }
            if let Some(v) = d.fpu {
                s.push_str(&format!("    fpu: {v}\n"));
            }
            if let Some(v) = d.numeric {
                s.push_str(&format!("    numeric: {}\n", v.name()));
            }
            if let Some(v) = &d.pos {
                s.push_str(&format!("    pos: {}\n", yaml_list(v.iter().map(Signed::text))));
            }
            if let Some(v) = &d.zone {
                s.push_str(&format!("    zone: {}\n", yaml_str(v)));
            }
            if let Some(v) = &d.sensors {
                s.push_str(&format!("    sensors: {}\n", yaml_list(v.iter().map(|x| yaml_str(x)))));
            }
            if let Some(v) = &d.runtimes {
                s.push_str(&format!("    runtimes: {}\n", yaml_list(v.iter().map(|x| yaml_str(x)))));
            }
            if let Some(v) = d.storage_bytes_per_s {
                s.push_str(&format!("    storage_bytes_per_s: {}\n", decimal(v)));
            }
            if let Some(v) = d.parts {
                s.push_str(&format!("    parts: {v}\n"));
            }
            if let Some(v) = d.location {
                s.push_str(&format!("    location: {}\n", v.name()));
            }
        }
        s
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
    /// The resource as it was observed while running (a device that stopped answering, an observed strength), if
    /// the split is made for that state and not for the map as the user wrote it. `None` for a first split.
    pub observed: Option<Resource>,
}

impl DeviceMapInput {
    /// The same device map, to be split for the observed state `resource` (which must have been made from this
    /// map): [`DeviceMapInput::resource`] then gives `resource`.
    pub fn with_observed(&self, resource: Resource) -> DeviceMapInput {
        DeviceMapInput { observed: Some(resource), ..self.clone() }
    }

    /// From the text of the user's `device.yaml`.
    pub fn from_yaml(text: &str) -> Result<DeviceMapInput, SplitError> {
        let map = DeviceMap::parse(text)?;
        Ok(DeviceMapInput { map, yaml: text.to_string(), device_yaml_sha256: sha256_hex(text.as_bytes()), generated_from_nodes: None, observed: None })
    }

    /// From a bare number of devices (`--nodes N`; for `--parts NxMxK`, the product).
    pub fn from_nodes(n: usize) -> Result<DeviceMapInput, SplitError> {
        let map = DeviceMap::identical(n)?;
        let yaml = map.to_yaml();
        let device_yaml_sha256 = sha256_hex(yaml.as_bytes());
        Ok(DeviceMapInput { map, yaml, device_yaml_sha256, generated_from_nodes: Some(n), observed: None })
    }

    /// The rule of REQ-MAP-1 for a command's arguments: the device map if one is given; else the map generated
    /// from the number of devices; else `E_NO_DEVICE_MAP`. If both are given, the device map is used and the number
    /// must equal its number of devices (`E_BAD_INPUT` otherwise).
    pub fn resolve(device_yaml: Option<&str>, nodes: Option<usize>) -> Result<DeviceMapInput, SplitError> {
        match (device_yaml, nodes) {
            (Some(text), nodes) => {
                let input = DeviceMapInput::from_yaml(text)?;
                match nodes {
                    Some(n) if n != input.map.devices.len() => Err(bad_input(
                        "nodes",
                        None,
                        format!("{n} devices were asked for but the device map has {}", input.map.devices.len()),
                    )),
                    _ => Ok(input),
                }
            }
            (None, Some(n)) => DeviceMapInput::from_nodes(n),
            (None, None) => Err(SplitError::no_device_map()),
        }
    }

    /// For a tool whose own option gives the number of devices (`--nodes N`, `--parts NxMxK`): `devices` is the
    /// value of its `--devices` option if given, where a whole number is the shorthand and anything else is the
    /// text the caller read from that `device.yaml`, passed as `device_yaml`. The device map's number of devices
    /// must equal `count` when the tool's own option was given (`E_BAD_INPUT` otherwise); with no `--devices`,
    /// `count` generates the map.
    pub fn for_count(devices_number: Option<usize>, device_yaml: Option<&str>, count: Option<usize>) -> Result<DeviceMapInput, SplitError> {
        match (device_yaml, devices_number) {
            (Some(text), _) => DeviceMapInput::resolve(Some(text), count),
            (None, Some(n)) => match count {
                Some(c) if c != n => Err(bad_input("devices", None, format!("--devices {n} does not agree with the {c} devices the other options give"))),
                _ => DeviceMapInput::from_nodes(n),
            },
            (None, None) => DeviceMapInput::resolve(None, count),
        }
    }

    /// The device map of this input with its blanks filled ([`Resource::from_device_map`]), or the observed state
    /// if one was given ([`DeviceMapInput::with_observed`]).
    pub fn resource(&self) -> Result<Resource, SplitError> {
        if let Some(r) = &self.observed {
            return Ok(r.clone());
        }
        Resource::from_device_map(&self.map)
    }

    /// The value of a command's `--devices` (also `--nodes`): a whole number is the shorthand that generates a
    /// device map of that many identical devices; anything else is the path of a `device.yaml`. `None` (the option
    /// was not given) is `E_NO_DEVICE_MAP`. A file that cannot be read is `E_BAD_INPUT` with the path.
    #[cfg(feature = "std")]
    pub fn from_arg(value: Option<&str>) -> Result<DeviceMapInput, SplitError> {
        let Some(value) = value else { return Err(SplitError::no_device_map()) };
        if !value.is_empty() && value.bytes().all(|c| c.is_ascii_digit()) {
            let n = value.parse::<usize>().map_err(|_| bad_input("devices", None, "the number of devices is too large"))?;
            return DeviceMapInput::from_nodes(n);
        }
        let path = std::path::Path::new(value);
        let text = std::fs::read_to_string(path).map_err(|e| SplitError::io(path, &e))?;
        DeviceMapInput::from_yaml(&text)
    }

    /// Writes what a split's output keeps of the device map into its staged output directory: `device.yaml`
    /// (the user's text, or the generated one) and `resource.yaml` (the canonical text of `resource`). Their hashes
    /// are the plan's `input.device_yaml_sha256` and `input.devices_sha256`.
    #[cfg(feature = "std")]
    pub fn record(&self, dir: &crate::error::StagedDir, resource: &Resource) -> Result<(), SplitError> {
        dir.write("device.yaml", self.yaml.as_bytes())?;
        dir.write("resource.yaml", resource.to_yaml().as_bytes())
    }
}
