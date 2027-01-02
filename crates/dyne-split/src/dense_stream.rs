//! A dense network whose weights stay in their file: read in a stream, split and run by offset (issue #561).
//!
//! [`crate::dense::Network`] holds every weight in memory, which a large model does not allow. A
//! [`DenseStream`] holds the model's shape, its biases and, for each layer, where the weights are: in the ONNX
//! file itself or in a separate file the model names (ONNX "external data"). Everything that needs the weights
//! reads them a band of rows at a time, so the memory used does not grow with the size of the weights:
//!
//! - [`DenseStream::from_onnx_file`] reads the model without reading the weights (it seeks past them). It reads
//!   the forms [`crate::dense::Network::from_onnx`] reads, and one more place for the weights: a separate file.
//! - [`DenseStream::analyse`] makes the coupling graph with the couplings as blocks ([`crate::blocks::Block`]),
//!   one per layer, in one pass over the weights: the SHA-256 of each layer's weights and the exact sum of the
//!   magnitudes of each row. The graph and its hash are those of [`crate::blocks::dense_graph`] for the same
//!   model held in memory; a block's weight reference names the file and the position.
//! - [`partition`] splits it over a device map. Up to [`Limits::edge_limit`] couplings it is the split of
//!   [`crate::plan::partition_graph_with_weights`], couplings one by one. Above it the matcher is given **runs of
//!   consecutive rows** as its units (at most [`Limits::runs_per_layer`] per layer; a point may be a group of
//!   output elements of a summing operator), and its result is written out row by row for the plan. Between two
//!   runs the matcher sees one coupling that stands for all of theirs: it carries one value per sending row, and
//!   its strength is the sum of the magnitudes of the weights between the runs divided by the number of sending
//!   rows, so that strength times bytes is the sum over the couplings it stands for. The plan's figures per
//!   interface (bytes, the units sent, the number of cut couplings, the smallest and largest strength cut) are
//!   those of the rows. A row is never divided.
//! - [`infer`] runs the model on one device and [`infer_split`] over devices. There every device is a thread with
//!   values of its own: it reads the rows it has by their position in the file and gets the values of other
//!   devices as messages ([`Sends`]). Both have the bits of [`crate::dense::infer`].
//!
//! **Memory.** A band is at most [`Limits::memory_bytes`] / 16 bytes of values and never more than 1 MiB (at
//! least one row); the devices of a split run share that memory, each with a band of its own. Besides the bands, memory grows with the number of rows (units, row sums, activations) and
//! with the number of runs the matcher sees, not with the number of weights; that part is not limited here.
//! `tests/dense_stream_memory.rs` measures the peak for a model of 225 MiB of weights.
//!
//! **Where the weights may be.** Raw bytes or packed numbers inside the ONNX file, or a file named by the
//! tensor's external data (`location`, `offset`, `length`), which must lie in the model's directory or below
//! it: an absolute path or one with `..` is refused. Little-endian 32- or 64-bit floating point.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::BTreeMap;
use std::format;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::string::{String, ToString};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::vec;
use std::vec::Vec;

use mlp_core::{ACT_ELU, ACT_LEAKY_RELU, ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_TANH, LEAKY_RELU_ALPHA};

use crate::blocks::{Block, WeightRef};
use crate::coupling::{CouplingGraph, Field, Kind, Reach, Timescale, Unit};
use crate::dense::{Arithmetic, DenseLayer, Network, SplitRun};
use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::matching::{Demand, DemandEdge, DemandUnit, Matching, Settings, Supply};
use crate::num::Format;
use crate::onnx_ops::Reader;
use crate::onnx_run::Node;
use crate::plan::{Partitioned, PlanInput, PlanOptions, Provenance};
use crate::rational::Rational;
use crate::sha256::Sha256;

/// The default of [`Limits::memory_bytes`]: 2 GiB.
pub const DEFAULT_MEMORY_BYTES: u64 = 2 << 30;
/// The default of [`Limits::edge_limit`].
pub const DEFAULT_EDGE_LIMIT: u64 = 1 << 20;
/// The default of [`Limits::runs_per_layer`]. The matcher's memory and time grow with the square of it, and most
/// of the peak of a split is the matcher's: with 64 instead of 32 the peak was about 1.5 times as high and the time
/// about twice. The price of fewer runs is that a cut falls only at every 32nd part of a layer.
pub const DEFAULT_RUNS_PER_LAYER: usize = 32;
/// The most bytes of values one band holds, whatever the limit.
const BAND_MAX_BYTES: u64 = 1 << 20;

/// What the streamed import, split and run may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The memory the work is given. The bands of weights are sized from it (see the module documentation); what
    /// grows with the number of rows is not limited by it.
    pub memory_bytes: u64,
    /// A model with at most this many couplings (weights) is split coupling by coupling, as a model held in
    /// memory is; a larger one with runs of rows as the matcher's units.
    pub edge_limit: u64,
    /// The most runs the matcher sees per layer for a model above the limit.
    pub runs_per_layer: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { memory_bytes: DEFAULT_MEMORY_BYTES, edge_limit: DEFAULT_EDGE_LIMIT, runs_per_layer: DEFAULT_RUNS_PER_LAYER }
    }
}

impl Limits {
    /// How many rows of `n_in` weights one band holds.
    fn band_rows(&self, n_in: usize) -> usize {
        let bytes = (self.memory_bytes / 16).min(BAND_MAX_BYTES);
        ((bytes / 8) as usize / n_in.max(1)).max(1)
    }
}

/// Where a layer's weights are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightSource {
    /// The file to open.
    pub path: PathBuf,
    /// The file's name as the model gives it, relative to the model's directory (the model file's own name when
    /// the weights are inside it). This is what a block's weight reference records.
    pub file: String,
    /// The byte position of the first value.
    pub offset: u64,
    /// The stored type.
    pub dtype: Format,
    /// `true`: stored row by row for the receiving units (`[outputs][inputs]`); `false`: the other way round
    /// (`[inputs][outputs]`, as `MatMul` stores its matrix).
    pub by_rows: bool,
}

/// One dense layer whose weights are in a file.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamLayer {
    pub n_in: usize,
    pub n_out: usize,
    /// The activation, as [`crate::dense::DenseLayer::act`].
    pub act: u32,
    pub bias: Vec<f64>,
    pub weights: WeightSource,
}

/// What was read from a model's weights once ([`DenseStream::analysed`]), for the settings it was read with. It says
/// nothing that the model does not, so two models are the same whatever either has read.
#[derive(Clone, Debug, Default)]
pub struct Once(alloc::sync::Arc<std::sync::Mutex<Option<((bool, bool), alloc::sync::Arc<Analysed>)>>>);

impl PartialEq for Once {
    fn eq(&self, _: &Once) -> bool {
        true
    }
}

/// A dense network whose weights stay in their file.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseStream {
    pub layers: Vec<StreamLayer>,
    /// As [`crate::dense::Network::weights_f32`].
    pub weights_f32: bool,
    /// As [`crate::dense::Network::arithmetic`].
    pub arithmetic: Arithmetic,
    /// The files that hold the model's weights and biases, each once, sorted: `(path, name relative to the
    /// model's directory)`. The model file itself is among them when values are inside it.
    pub files: Vec<(PathBuf, String)>,
    /// `prune_zero_weights`: a weight of exactly zero gives no coupling, and no run, on one device or split, reads the
    /// value it would multiply. `false` after reading a file.
    pub prune_zero_weights: bool,
    /// See [`DenseStream::analysed`]; shared by the clones of a model.
    pub once: Once,
}

fn bad(at: &str, reason: impl Into<String>) -> SplitError {
    SplitError::bad_input(at, reason)
}

// ---- reading the model without its weights ----

/// Where a tensor's values are.
#[derive(Clone, Debug)]
enum Data {
    None,
    /// Inside the model file: raw bytes or packed numbers.
    Inside { offset: u64, len: u64 },
    /// In another file.
    External { location: String, offset: u64, length: Option<u64> },
    /// Numbers stored one per field (small tensors only).
    Values(Vec<f64>),
}

#[derive(Clone, Debug)]
struct TensorInfo {
    name: String,
    data_type: u64,
    dims: Vec<u64>,
    data: Data,
}

/// The most numbers a tensor may store one per field (the unpacked form); larger ones are raw or packed.
const UNPACKED_MAX: usize = 1 << 16;
/// The longest node read (a node holds names and attributes; weights inside a `Constant` node are not read here).
const NODE_MAX: u64 = 1 << 20;

fn tensor_info<R: Read + Seek>(r: &mut Reader<R>, end: u64) -> SplitResult<TensorInfo> {
    let mut t = TensorInfo { name: String::new(), data_type: 0, dims: Vec::new(), data: Data::None };
    let (mut location, mut offset, mut length, mut external) = (None, 0u64, None, false);
    let mut unpacked: Vec<f64> = Vec::new();
    while let Some((field, wire)) = r.tag(end)? {
        match (field, wire) {
            (1, 0) => t.dims.push(r.varint()?),
            (1, 2) => {
                let n = r.len(end)?;
                let stop = r.pos + n;
                while r.pos < stop {
                    t.dims.push(r.varint()?);
                }
            }
            (2, 0) => t.data_type = r.varint()?,
            (8, 2) => {
                let n = r.len(end)?;
                t.name = r.text(n)?;
            }
            // raw bytes, packed 32-bit numbers, packed 64-bit numbers: the same bytes in the file
            (9, 2) | (4, 2) | (10, 2) => {
                let n = r.len(end)?;
                t.data = Data::Inside { offset: r.pos, len: n };
                r.skip(n)?;
            }
            (4, 5) | (10, 1) => {
                if unpacked.len() >= UNPACKED_MAX {
                    return Err(bad(&format!("tensor {}", t.name), "more than 65536 numbers stored one per field: store them as raw data"));
                }
                let n = if wire == 5 { 4 } else { 8 };
                let b = r.small(n)?;
                unpacked.push(if wire == 5 { f64::from(f32::from_le_bytes(b[..4].try_into().unwrap())) } else { f64::from_le_bytes(b[..8].try_into().unwrap()) });
            }
            (13, 2) => {
                external = true;
                let n = r.len(end)?;
                let entry = r.small(n)?;
                let mut p = crate::onnx_run::Pb::new(&entry);
                let (mut key, mut value) = (String::new(), String::new());
                while let Some((f, v)) = p.next()? {
                    match (f, v) {
                        (1, crate::onnx_run::Val::Bytes(b)) => key = crate::onnx_run::text(b),
                        (2, crate::onnx_run::Val::Bytes(b)) => value = crate::onnx_run::text(b),
                        _ => {}
                    }
                }
                let number = |v: &str| v.parse::<u64>().map_err(|_| bad(&format!("tensor {}", t.name), format!("external data: {key} is {v:?}, not a whole number")));
                match key.as_str() {
                    "location" => location = Some(value),
                    "offset" => offset = number(&value)?,
                    "length" => length = Some(number(&value)?),
                    _ => {}
                }
            }
            (14, 0) => external |= r.varint()? == 1,
            _ => r.skip_value(wire, end)?,
        }
    }
    if external {
        let location = location.ok_or_else(|| bad(&format!("tensor {}", t.name), "external data without a location"))?;
        t.data = Data::External { location, offset, length };
    } else if !unpacked.is_empty() {
        t.data = Data::Values(unpacked);
    }
    Ok(t)
}

struct Skeleton {
    nodes: Vec<Node>,
    tensors: BTreeMap<String, TensorInfo>,
    inputs: Vec<String>,
    outputs: Vec<String>,
}

fn skeleton(path: &Path) -> SplitResult<Skeleton> {
    let file = File::open(path).map_err(|e| SplitError::io(path, &e))?;
    let len = file.metadata().map_err(|e| SplitError::io(path, &e))?.len();
    let mut r = Reader::new(file);
    let mut s = Skeleton { nodes: Vec::new(), tensors: BTreeMap::new(), inputs: Vec::new(), outputs: Vec::new() };
    let mut graphs = 0;
    while let Some((field, wire)) = r.tag(len)? {
        if field != 7 || wire != 2 {
            r.skip_value(wire, len)?;
            continue;
        }
        graphs += 1;
        let n = r.len(len)?;
        let end = r.pos + n;
        while let Some((field, wire)) = r.tag(end)? {
            match (field, wire) {
                (1, 2) => {
                    let n = r.len(end)?;
                    if n > NODE_MAX {
                        return Err(bad(&format!("ONNX file, byte {}", r.pos), "a node of more than 1 MiB: weights inside a Constant node are not read; store them as initializers"));
                    }
                    s.nodes.push(crate::onnx_run::node(&r.small(n)?)?);
                }
                (5, 2) => {
                    let n = r.len(end)?;
                    let stop = r.pos + n;
                    let t = tensor_info(&mut r, stop)?;
                    s.tensors.insert(t.name.clone(), t);
                }
                (11, 2) | (12, 2) => {
                    let n = r.len(end)?;
                    let name = crate::onnx_run::value_name(&r.small(n)?)?;
                    if field == 11 { &mut s.inputs } else { &mut s.outputs }.push(name);
                }
                _ => r.skip_value(wire, end)?,
            }
        }
    }
    if graphs != 1 {
        return Err(bad("ONNX file", "the file has no graph"));
    }
    let tensors = &s.tensors;
    s.inputs.retain(|name| !tensors.contains_key(name));
    Ok(s)
}

/// A constant of floating-point numbers, located: its shape, stored type, file and position.
struct Located {
    dims: Vec<usize>,
    dtype: Format,
    path: PathBuf,
    file: String,
    offset: u64,
    /// `Some`: the values themselves (stored one per field).
    values: Option<Vec<f64>>,
}

fn locate(model: &Path, at: &str, name: &str, t: &TensorInfo) -> SplitResult<Located> {
    let place = format!("{at}: constant {name}");
    let dtype = match t.data_type {
        1 => Format::F32,
        11 => Format::F64,
        other => return Err(SplitError::unsupported_dtype(crate::onnx_run::onnx_type_name(other), format!("constant {name}"))),
    };
    let mut dims = Vec::with_capacity(t.dims.len());
    let mut count: u64 = 1;
    for &d in &t.dims {
        let d = usize::try_from(d).ok().filter(|&d| (d as u64) < (1 << 40)).ok_or_else(|| bad(&place, format!("a dimension of {d}")))?;
        count = count.checked_mul(d as u64).ok_or_else(|| bad(&place, "the shape holds more elements than can be counted"))?;
        dims.push(d);
    }
    let bytes = count.checked_mul(dtype.bytes()).ok_or_else(|| bad(&place, "the shape holds more bytes than can be counted"))?;
    let model_name = model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    match &t.data {
        Data::None if count == 0 => Ok(Located { dims, dtype, path: model.to_path_buf(), file: model_name, offset: 0, values: Some(Vec::new()) }),
        Data::None => Err(bad(&place, "the constant has no values")),
        Data::Values(v) => {
            if v.len() as u64 != count {
                return Err(bad(&place, format!("shape {dims:?} holds {count} elements and the data hold {}", v.len())));
            }
            Ok(Located { dims, dtype, path: model.to_path_buf(), file: model_name, offset: 0, values: Some(v.clone()) })
        }
        Data::Inside { offset, len } => {
            if *len != bytes {
                return Err(bad(&place, format!("shape {dims:?} needs {bytes} bytes and the data are {len}")));
            }
            Ok(Located { dims, dtype, path: model.to_path_buf(), file: model_name, offset: *offset, values: None })
        }
        Data::External { location, offset, length } => {
            let rel = Path::new(location);
            let inside = !location.is_empty() && rel.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
            if !inside {
                return Err(bad(&place, format!("external data at {location:?}: the file must be in the model's directory or below it")));
            }
            if length.is_some_and(|l| l != bytes) {
                return Err(bad(&place, format!("shape {dims:?} needs {bytes} bytes and the external data are {}", length.unwrap())));
            }
            let path = model.parent().unwrap_or(Path::new("")).join(rel);
            let size = std::fs::metadata(&path).map_err(|e| SplitError::io(&path, &e))?.len();
            if offset.checked_add(bytes).is_none_or(|end| end > size) {
                return Err(bad(&place, format!("external data: {bytes} bytes at offset {offset} of a file of {size} bytes")));
            }
            Ok(Located { dims, dtype, path, file: location.clone(), offset: *offset, values: None })
        }
    }
}

fn decode(raw: &[u8], dtype: Format, out: &mut Vec<f64>) {
    match dtype {
        Format::F32 => out.extend(raw.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap())))),
        Format::F64 => out.extend(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()))),
    }
}

fn read_at(file: &mut File, path: &Path, offset: u64, raw: &mut [u8]) -> SplitResult<()> {
    file.seek(SeekFrom::Start(offset)).map_err(|e| SplitError::io(path, &e))?;
    file.read_exact(raw).map_err(|e| SplitError::io(path, &e))
}

impl Located {
    /// All the values (a bias: one value per output).
    fn all(&self) -> SplitResult<Vec<f64>> {
        if let Some(v) = &self.values {
            return Ok(v.clone());
        }
        let count: usize = self.dims.iter().product();
        let mut raw = vec![0u8; count * self.dtype.bytes() as usize];
        let mut file = File::open(&self.path).map_err(|e| SplitError::io(&self.path, &e))?;
        read_at(&mut file, &self.path, self.offset, &mut raw)?;
        let mut out = Vec::with_capacity(count);
        decode(&raw, self.dtype, &mut out);
        Ok(out)
    }

    fn source(&self, at: &str, by_rows: bool) -> SplitResult<WeightSource> {
        if self.values.is_some() {
            return Err(bad(at, "the weights are stored one number per field: store them as raw data"));
        }
        Ok(WeightSource { path: self.path.clone(), file: self.file.clone(), offset: self.offset, dtype: self.dtype, by_rows })
    }
}

impl DenseStream {
    /// Reads a dense network from an ONNX file without reading its weights. The forms read are those of
    /// [`crate::dense::Network::from_onnx`]; the weights may also be in a separate file (see the module
    /// documentation). The checks of [`crate::onnx_ops::check_model`] come first, with their own codes.
    pub fn from_onnx_file(path: impl AsRef<Path>) -> SplitResult<DenseStream> {
        let path = path.as_ref();
        crate::onnx_ops::check_model(path)?;
        let model = skeleton(path)?;
        if model.inputs.len() != 1 || model.outputs.len() != 1 {
            return Err(bad("ONNX model", format!("{} inputs and {} outputs: a dense network has one of each", model.inputs.len(), model.outputs.len())));
        }
        let mut readers: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (k, n) in model.nodes.iter().enumerate() {
            for name in &n.inputs {
                if !name.is_empty() && !model.tensors.contains_key(name) {
                    readers.entry(name.as_str()).or_default().push(k);
                }
            }
        }
        let files = core::cell::RefCell::new(Vec::new());
        let constant = |at: &str, name: &str| -> SplitResult<Located> {
            let t = model.tensors.get(name).ok_or_else(|| bad(at, format!("{name} is not a constant")))?;
            let found = locate(path, at, name, t)?;
            files.borrow_mut().push((found.path.clone(), found.file.clone()));
            Ok(found)
        };
        let matrix = |at: &str, t: &Located| -> SplitResult<(usize, usize)> {
            match t.dims[..] {
                [r, c] => Ok((r, c)),
                _ => Err(bad(at, format!("the weights have shape {:?}: two dimensions are needed", t.dims))),
            }
        };
        let bias_of = |at: &str, t: &Located, n_out: usize| -> SplitResult<Vec<f64>> {
            let flat = matches!(&t.dims[..], [n] if *n == n_out) || matches!(&t.dims[..], [1, n] if *n == n_out);
            if !flat {
                return Err(bad(at, format!("the bias has shape {:?}: one value per output ({n_out}) is needed", t.dims)));
            }
            t.all()
        };
        let mut layers: Vec<StreamLayer> = Vec::new();
        let mut all_f32 = true;
        let mut cur: &str = model.inputs[0].as_str();
        let mut used = 0usize;
        while cur != model.outputs[0] {
            let next = readers.get(cur).map(|v| v.as_slice()).unwrap_or(&[]);
            if next.len() != 1 {
                return Err(bad("ONNX model", format!("value {cur} is read by {} nodes: only a chain is read here", next.len())));
            }
            let n = &model.nodes[next[0]];
            let at = n.at();
            used += 1;
            let out = n.outputs.first().filter(|s| !s.is_empty()).ok_or_else(|| bad(&at, "the node has no output"))?;
            match n.op.as_str() {
                "Identity" => {}
                "Gemm" => {
                    if n.inputs.first().map(String::as_str) != Some(cur) || n.inputs.len() < 2 {
                        return Err(bad(&at, "the first input must be the value of the layer below"));
                    }
                    if n.int("transA", 0)? != 0 || n.float("alpha", 1.0)? != 1.0 || n.float("beta", 1.0)? != 1.0 {
                        return Err(bad(&at, "transA must be 0 and alpha and beta 1 here (scripts/onnx_import.py converts the other forms)"));
                    }
                    let b = constant(&at, &n.inputs[1])?;
                    let (r, c) = matrix(&at, &b)?;
                    all_f32 &= b.dtype == Format::F32;
                    // stored [outputs][inputs] with transB = 1, [inputs][outputs] otherwise
                    let by_rows = n.int("transB", 0)? != 0;
                    let (n_out, n_in) = if by_rows { (r, c) } else { (c, r) };
                    let bias = match n.inputs.get(2).filter(|s| !s.is_empty()) {
                        None => vec![0.0; n_out],
                        Some(name) => {
                            let t = constant(&at, name)?;
                            all_f32 &= t.dtype == Format::F32;
                            bias_of(&at, &t, n_out)?
                        }
                    };
                    layers.push(StreamLayer { n_in, n_out, act: ACT_NONE, bias, weights: b.source(&at, by_rows)? });
                }
                "MatMul" => {
                    if n.inputs.len() != 2 || n.inputs[0] != cur {
                        return Err(bad(&at, "MatMul must be (the value of the layer below) times (a constant matrix)"));
                    }
                    let b = constant(&at, &n.inputs[1])?;
                    let (r, c) = matrix(&at, &b)?;
                    all_f32 &= b.dtype == Format::F32;
                    layers.push(StreamLayer { n_in: r, n_out: c, act: ACT_NONE, bias: vec![0.0; c], weights: b.source(&at, false)? });
                }
                "Add" => {
                    let other: Vec<&String> = n.inputs.iter().filter(|s| s.as_str() != cur).collect();
                    let last = layers.last_mut().filter(|l| l.act == ACT_NONE && l.bias.iter().all(|&v| v == 0.0));
                    let (Some(last), [name]) = (last, &other[..]) else {
                        return Err(bad(&at, "Add is read only as the bias of the dense layer before it (scripts/onnx_import.py converts a normalisation of the inputs)"));
                    };
                    let t = constant(&at, name)?;
                    all_f32 &= t.dtype == Format::F32;
                    last.bias = bias_of(&at, &t, last.n_out)?;
                }
                "Tanh" | "Relu" | "Sigmoid" | "Elu" | "LeakyRelu" => {
                    let act = match n.op.as_str() {
                        "Tanh" => ACT_TANH,
                        "Relu" => ACT_RELU,
                        "Sigmoid" => ACT_SIGMOID,
                        "Elu" => ACT_ELU,
                        _ => ACT_LEAKY_RELU,
                    };
                    if act == ACT_ELU && n.float("alpha", 1.0)? != 1.0 {
                        return Err(bad(&at, "Elu is read with alpha 1 only"));
                    }
                    if act == ACT_LEAKY_RELU && n.float("alpha", f64::from(0.01f32))? != f64::from(LEAKY_RELU_ALPHA as f32) {
                        return Err(bad(&at, "LeakyRelu is read with alpha 0.01 only"));
                    }
                    match layers.last_mut() {
                        Some(l) if l.act == ACT_NONE => l.act = act,
                        Some(_) => return Err(bad(&at, "two activations in a row")),
                        None => return Err(bad(&at, "an activation before the first dense layer")),
                    }
                }
                other => {
                    return Err(bad(&at, format!("{other} is not read here: a chain of dense layers and activations only (scripts/onnx_import.py converts more forms)")));
                }
            }
            cur = out.as_str();
        }
        let chained = model.nodes.iter().filter(|n| n.op != "Constant").count();
        if used != chained {
            return Err(bad("ONNX model", format!("{} nodes are not on the way from the input to the output", chained - used)));
        }
        let mut files = files.into_inner();
        files.sort();
        files.dedup();
        let net = DenseStream { layers, weights_f32: all_f32, arithmetic: Arithmetic::of(if all_f32 { Format::F32 } else { Format::F64 }), files, prune_zero_weights: false, once: Once::default() };
        net.check()?;
        Ok(net)
    }

    fn check(&self) -> SplitResult<()> {
        if self.layers.is_empty() {
            return Err(bad("network", "the network has no layer"));
        }
        for (l, ly) in self.layers.iter().enumerate() {
            let at = format!("network.layers[{l}]");
            if ly.n_in == 0 || ly.n_out == 0 || ly.bias.len() != ly.n_out {
                return Err(bad(&at, format!("{} inputs, {} outputs and {} biases do not fit", ly.n_in, ly.n_out, ly.bias.len())));
            }
            if l > 0 && self.layers[l - 1].n_out != ly.n_in {
                return Err(bad(&at, format!("{} inputs after a layer of {} outputs", ly.n_in, self.layers[l - 1].n_out)));
            }
        }
        Ok(())
    }

    /// The layer widths, inputs first.
    pub fn widths(&self) -> Vec<usize> {
        let mut w = vec![self.layers.first().map_or(0, |l| l.n_in)];
        w.extend(self.layers.iter().map(|l| l.n_out));
        w
    }

    /// The number of units: the inputs and every row.
    pub fn units(&self) -> usize {
        self.widths().iter().sum()
    }

    /// The number of weights, which is the number of couplings.
    pub fn edges(&self) -> u128 {
        self.layers.iter().map(|l| l.n_in as u128 * l.n_out as u128).sum()
    }

    /// 4 for 32-bit weights, 8 otherwise.
    pub fn bytes_per_weight(&self) -> u64 {
        if self.weights_f32 {
            4
        } else {
            8
        }
    }

    /// Reads rows `first .. first + count` of layer `layer` into `out` (cleared first): `count * n_in` weights,
    /// row by row for the receiving units, read from the file by their position.
    pub fn read_rows(&self, layer: usize, first: usize, count: usize, out: &mut Vec<f64>) -> SplitResult<()> {
        let ly = self.layers.get(layer).ok_or_else(|| bad("layer", format!("layer {layer} of {}", self.layers.len())))?;
        if first.checked_add(count).is_none_or(|end| end > ly.n_out) {
            return Err(bad("rows", format!("rows {first}..{} of a layer of {} rows", first.saturating_add(count), ly.n_out)));
        }
        let src = &ly.weights;
        let width = src.dtype.bytes() as usize;
        let mut file = File::open(&src.path).map_err(|e| SplitError::io(&src.path, &e))?;
        out.clear();
        out.reserve(count * ly.n_in);
        if src.by_rows {
            // in pieces, so that the raw bytes never take more than a fraction of the band
            let step = ((1usize << 20) / (ly.n_in * width)).max(1);
            let mut raw = vec![0u8; step.min(count.max(1)) * ly.n_in * width];
            let mut row = first;
            while row < first + count {
                let rows = step.min(first + count - row);
                let piece = &mut raw[..rows * ly.n_in * width];
                read_at(&mut file, &src.path, src.offset + (row * ly.n_in * width) as u64, piece)?;
                decode(piece, src.dtype, out);
                row += rows;
            }
        } else {
            // stored [inputs][outputs]: for every input, the piece of its line that belongs to these rows
            out.resize(count * ly.n_in, 0.0);
            let mut raw = vec![0u8; count * width];
            let mut line = Vec::with_capacity(count);
            for j in 0..ly.n_in {
                read_at(&mut file, &src.path, src.offset + ((j * ly.n_out + first) * width) as u64, &mut raw)?;
                line.clear();
                decode(&raw, src.dtype, &mut line);
                for (i, &v) in line.iter().enumerate() {
                    out[i * ly.n_in + j] = v;
                }
            }
        }
        Ok(())
    }

    /// The whole network in memory, for a model small enough ([`crate::dense::Network`]).
    pub fn to_network(&self) -> SplitResult<Network> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for (l, ly) in self.layers.iter().enumerate() {
            let mut w = Vec::new();
            self.read_rows(l, 0, ly.n_out, &mut w)?;
            layers.push(DenseLayer { n_in: ly.n_in, n_out: ly.n_out, act: ly.act, w, bias: ly.bias.clone() });
        }
        Ok(Network { layers, weights_f32: self.weights_f32, clip: None, arithmetic: self.arithmetic })
    }
}

// ---- exact sums of magnitudes ----

/// `|x|` as an odd whole number times a power of two, under the limits of [`Rational::from_f64`].
fn magnitude(x: f64) -> Option<(u64, i32)> {
    if !x.is_finite() {
        return None;
    }
    let bits = x.to_bits() & !(1u64 << 63);
    if bits == 0 {
        return Some((0, 0));
    }
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut mant, mut exp) = if exp_bits == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp_bits - 1075) };
    let tz = mant.trailing_zeros() as i32;
    mant >>= tz;
    exp += tz;
    let fits = if exp >= 0 { exp as u32 <= (mant as u128).leading_zeros() } else { -exp <= 127 };
    fits.then_some((mant, exp))
}

/// A sum of magnitudes, exactly: `m * 2^e`.
#[derive(Clone, Copy, Debug)]
struct Dyadic {
    m: u128,
    e: i32,
}

impl Dyadic {
    const ZERO: Dyadic = Dyadic { m: 0, e: 0 };

    /// Adds `m * 2^e`; `false` if the sum does not fit 128 bits at its smallest power.
    fn add(&mut self, m: u128, e: i32) -> bool {
        if m == 0 {
            return true;
        }
        if self.m == 0 {
            *self = Dyadic { m, e };
            return true;
        }
        let ((hm, he), (lm, le)) = if self.e >= e { ((self.m, self.e), (m, e)) } else { ((m, e), (self.m, self.e)) };
        let shift = (he - le) as u32;
        if shift > hm.leading_zeros() {
            return false;
        }
        match (hm << shift).checked_add(lm) {
            Some(v) => {
                *self = Dyadic { m: v, e: le };
                true
            }
            None => false,
        }
    }

    fn rational(&self) -> Option<Rational> {
        if self.m == 0 {
            return Some(Rational::ZERO);
        }
        let tz = self.m.trailing_zeros();
        let (m, e) = (self.m >> tz, self.e + tz as i32);
        if e >= 0 {
            (e as u32 <= m.leading_zeros()).then(|| Rational::new(m << e, 1)).flatten()
        } else if -e <= 127 {
            Rational::new(m, 1u128 << (-e))
        } else {
            None
        }
    }
}

/// [`crate::plan::strength_fixed`] of `m * 2^e` (a magnitude from [`magnitude`]), without a division.
fn fixed_of(m: u64, e: i32) -> u128 {
    if e >= 0 {
        return (((m as u128) << e).min(u64::MAX as u128)) << 64;
    }
    let k = (-e) as u32;
    let whole = if k >= 64 { 0 } else { (m >> k) as u128 };
    let rest = (m as u128) & ((1u128 << k) - 1);
    // rest < 2^53, so the shift fits
    (whole << 64) | ((rest << 64) >> k).min(u64::MAX as u128)
}

// ---- the graph with blocks, from one pass over the weights ----

/// The sum, the smallest and the largest magnitude of the weights between two runs of rows.
#[derive(Clone, Copy, Debug)]
struct Pair {
    /// how many couplings
    count: u64,
    sum: Dyadic,
    min: f64,
    max: f64,
}

/// What [`DenseStream::analyse`] gives.
#[derive(Clone, Debug)]
pub struct Analysed {
    /// The coupling graph with one block per layer and no single coupling.
    pub graph: alloc::sync::Arc<CouplingGraph>,
    /// Whether the model is above [`Limits::edge_limit`], so that the matcher works on runs of rows.
    pub coarse: bool,
    /// For every level (the inputs, then each layer): the number of rows in each run. One run of one row each
    /// unless `coarse`.
    runs: Vec<Vec<usize>>,
    /// For every layer: `pairs[layer][receiving run * sending runs + sending run]`. Empty unless `coarse`.
    pairs: Vec<Vec<Pair>>,
    /// The number of couplings.
    edges: u128,
    /// With pruned weights, for every layer and sending run: how many of its rows exactly these runs of the layer
    /// read. Empty unless `coarse` and pruned.
    senders: Vec<Vec<BTreeMap<Vec<usize>, u64>>>,
    /// The mean strength of all couplings, 64.64 fixed point, as the plan's decisions count it.
    mean_strength: u128,
}

impl Analysed {
    /// The number of rows in each run of rows the matcher sees, for every level (the inputs, then each layer);
    /// empty unless [`Analysed::coarse`].
    pub fn runs(&self) -> &[Vec<usize>] {
        &self.runs
    }
}

fn run_lengths(n: usize, most: usize) -> Vec<usize> {
    let g = n.div_ceil(most.max(1)).max(1);
    let mut out = vec![g; n / g];
    if n % g != 0 {
        out.push(n % g);
    }
    out
}

impl DenseStream {
    /// With `prune_zero_weights`: which weights of every layer are not zero, one bit each, from one pass over the
    /// weights. `E_BAD_INPUT` before reading them if the tables take more than [`Limits::memory_bytes`].
    fn marks(&self, limits: &Limits) -> SplitResult<Option<Vec<crate::blocks::WeightMarks>>> {
        if !self.prune_zero_weights {
            return Ok(None);
        }
        let bytes = self.layers.iter().fold(0u64, |sum, ly| sum.saturating_add(crate::blocks::WeightMarks::bytes_of(ly.n_out as u64, ly.n_in as u64)));
        if bytes > limits.memory_bytes {
            return Err(bad("prune_zero_weights", format!("the table of one bit per weight takes {bytes} bytes, more than the limit of {}", limits.memory_bytes)));
        }
        let mut band = Vec::new();
        let mut out = Vec::with_capacity(self.layers.len());
        for (l, ly) in self.layers.iter().enumerate() {
            let mut marks = crate::blocks::WeightMarks::new(ly.n_in as u64);
            for first in (0..ly.n_out).step_by(limits.band_rows(ly.n_in)) {
                self.read_rows(l, first, limits.band_rows(ly.n_in).min(ly.n_out - first), &mut band)?;
                band.chunks_exact(ly.n_in).for_each(|row| marks.push_row(row.iter().copied()));
            }
            out.push(marks);
        }
        Ok(Some(out))
    }

    /// [`DenseStream::analyse`] for one evaluation per second and the default limits, made once: the splits for the loss
    /// of every device need the same.
    pub fn analysed(&self) -> SplitResult<alloc::sync::Arc<Analysed>> {
        let mut kept = self.once.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, a)) = kept.as_ref().filter(|k| k.0 == (self.prune_zero_weights, self.weights_f32)) {
            return Ok(a.clone());
        }
        let made = alloc::sync::Arc::new(self.analyse(Rational::ONE, &Limits::default())?);
        *kept = Some(((self.prune_zero_weights, self.weights_f32), made.clone()));
        Ok(made)
    }

    /// The model's coupling graph in block form, from one pass over the weights (see the module documentation).
    /// `rate_hz`: how often the network is evaluated. A weight that is not finite, or a row whose sum of
    /// magnitudes is not an exact rational of 128 bits, is `E_BAD_INPUT`, as for a model held in memory.
    pub fn analyse(&self, rate_hz: Rational, limits: &Limits) -> SplitResult<Analysed> {
        self.check()?;
        let widths = self.widths();
        let off = crate::build::mlp_offsets(&widths);
        let marks = self.marks(limits)?;
        let edges = marks.as_ref().map_or(self.edges(), |m| m.iter().map(|m| u128::from(m.count())).sum()).max(1);
        let coarse = edges > limits.edge_limit as u128;
        let runs: Vec<Vec<usize>> = if coarse { widths.iter().map(|&w| run_lengths(w, limits.runs_per_layer)).collect() } else { Vec::new() };
        let dtype = if self.weights_f32 { Format::F32 } else { Format::F64 };
        let mut blocks = Vec::with_capacity(self.layers.len());
        let mut pairs = Vec::new();
        let mut senders = Vec::new();
        let mut mean: u128 = 0;
        let mut band: Vec<f64> = Vec::new();
        let mut bytes: Vec<u8> = Vec::new();
        for (l, ly) in self.layers.iter().enumerate() {
            // the sending runs as the run of each column, and the receiving run of each row
            let src_runs: Vec<usize> = if coarse { runs[l].clone() } else { vec![ly.n_in] };
            let dst_run_of: Vec<usize> = if coarse { runs[l + 1].iter().enumerate().flat_map(|(k, &n)| core::iter::repeat(k).take(n)).collect() } else { Vec::new() };
            let mut layer_pairs = if coarse { vec![Pair { sum: Dyadic::ZERO, min: f64::INFINITY, max: 0.0, count: 0 }; runs[l + 1].len() * src_runs.len()] } else { Vec::new() };
            let mut hash = Sha256::new();
            let mut row_abs_sum = Vec::with_capacity(ly.n_out);
            let rows_per_band = limits.band_rows(ly.n_in);
            let mut first = 0;
            while first < ly.n_out {
                let count = rows_per_band.min(ly.n_out - first);
                self.read_rows(l, first, count, &mut band)?;
                for (k, row) in band.chunks_exact(ly.n_in).enumerate() {
                    let r = first + k;
                    bytes.clear();
                    match dtype {
                        Format::F32 => row.iter().for_each(|&v| bytes.extend_from_slice(&(v as f32).to_le_bytes())),
                        Format::F64 => row.iter().for_each(|&v| bytes.extend_from_slice(&v.to_le_bytes())),
                    }
                    hash.update(&bytes);
                    let mut total = Dyadic::ZERO;
                    let mut fits = true;
                    let mut c = 0;
                    for (a, &n) in src_runs.iter().enumerate() {
                        let mut part = Dyadic::ZERO;
                        let (mut lo, mut hi, mut count) = (f64::INFINITY, 0.0f64, 0);
                        for &w in &row[c..c + n] {
                            let (m, e) = magnitude(w).ok_or_else(|| bad(&format!("block weight[{r}][{c}]"), "the weight is not finite or is not an exact rational of 128 bits"))?;
                            fits &= part.add(m as u128, e);
                            mean += fixed_of(m, e) / edges;
                            c += 1;
                            if self.prune_zero_weights && w == 0.0 {
                                continue;
                            }
                            count += 1;
                            let x = w.abs();
                            lo = lo.min(x);
                            hi = hi.max(x);
                        }
                        fits &= total.add(part.m, part.e);
                        if coarse {
                            let p = &mut layer_pairs[dst_run_of[r] * src_runs.len() + a];
                            if !fits || !p.sum.add(part.m, part.e) {
                                return Err(bad(&format!("block weight[{r}][{}]", c - 1), "the sum of the magnitudes between two runs of rows is not an exact rational of 128 bits"));
                            }
                            p.count += count;
                            p.min = p.min.min(lo);
                            p.max = p.max.max(hi);
                        }
                    }
                    let sum = match fits.then(|| total.rational()).flatten() {
                        Some(s) => s,
                        // the sum did not fit at its smallest power of two: add the rationals in lowest terms, one by one
                        None => {
                            let mut sum = Rational::ZERO;
                            for (c, &w) in row.iter().enumerate() {
                                let at = || format!("block weight[{r}][{c}]");
                                let w = Rational::from_f64_abs(w).ok_or_else(|| bad(&at(), "the weight is not finite or is not an exact rational of 128 bits"))?;
                                sum = sum.checked_add(w).ok_or_else(|| bad(&at(), "the sum of the row's magnitudes is not an exact rational of 128 bits"))?;
                            }
                            sum
                        }
                    };
                    row_abs_sum.push(sum);
                }
                first += count;
            }
            blocks.push(Block {
                src_first: off[l] as u64,
                src_count: ly.n_in as u64,
                dst_first: off[l + 1] as u64,
                dst_count: ly.n_out as u64,
                kind: Kind::Info,
                bytes: self.arithmetic.format.bytes(),
                timescale_s: Timescale::Inf,
                weights: WeightRef { file: ly.weights.file.clone(), offset: ly.weights.offset, shape: [ly.n_out as u64, ly.n_in as u64], dtype, sha256: hash.finish_hex() },
                row_abs_sum,
                conv: None,
                nonzero: marks.as_ref().map(|m| m[l].clone()),
            });
            if let (true, Some(m)) = (coarse, &marks) {
                // which runs of this layer read each row of the layer below
                let mut first = 0u64;
                let read: Vec<Vec<bool>> = runs[l + 1].iter().map(|&n| { first += n as u64; m[l].columns_read(first - n as u64..first) }).collect();
                let mut at = 0;
                senders.push(runs[l].iter().map(|&n| {
                    let mut of_run: BTreeMap<Vec<usize>, u64> = BTreeMap::new();
                    for c in at..at + n {
                        *of_run.entry((0..read.len()).filter(|&b| read[b][c]).collect()).or_insert(0) += 1;
                    }
                    at += n;
                    of_run
                }).collect::<Vec<_>>());
            }
            if coarse {
                pairs.push(layer_pairs);
            }
        }
        drop((band, bytes, marks));
        // the fields and units of `crate::blocks::dense_graph`
        let mut fields = Vec::with_capacity(widths.len());
        let mut units = Vec::with_capacity(off[widths.len()]);
        for (l, &w) in widths.iter().enumerate() {
            let mut f = Field::new(l as u32, Reach::Finite { hops: 1 });
            f.label = if l == 0 { "inputs".to_string() } else { format!("layer {l}") };
            fields.push(f);
            let n_in = if l == 0 { 0 } else { widths[l - 1] as u64 };
            for i in 0..w {
                units.push(Unit::new((off[l] + i) as u64, l as u32, 2 * n_in, if l == 0 { 8 } else { self.bytes_per_weight() * (n_in + 1) }, rate_hz));
            }
        }
        let graph = CouplingGraph::with_blocks(fields, units, Vec::new(), blocks)?;
        Ok(Analysed { graph: alloc::sync::Arc::new(graph), coarse, runs, pairs, edges, senders, mean_strength: mean })
    }
}

// ---- the split ----

/// Splits the model over a device map (see the module documentation for the two ways, by the number of
/// couplings). `analysed` must come from [`DenseStream::analyse`] of `net`. The plan records the hash of the
/// graph with its blocks.
pub fn partition(net: &DenseStream, analysed: &Analysed, devices: &DeviceMapInput, settings: &Settings, provenance: &Provenance, options: &PlanOptions) -> Result<Partitioned, SplitError> {
    let graph = &analysed.graph;
    if graph.blocks().len() != net.layers.len() {
        return Err(bad("analysed", "the graph was not made from this model"));
    }
    if !analysed.coarse {
        let full = net.to_network()?;
        return crate::plan::partition_graph_with_weights(graph, devices, settings, provenance, options, &|block, row, col| full.weight(block, row as usize, col as usize));
    }
    let resource = devices.resource()?;
    let resource_yaml = resource.to_yaml();
    let supply = Supply::from_device_graph(&resource.graph());
    // the rows as the plan's units; not held while the matcher works
    let rows_of_graph = || {
        let mut rows = Demand::from_graph(graph);
        for f in rows.fields.iter_mut() {
            f.flux_form = f.flux_form || options.flux_form;
        }
        rows
    };
    let rows = rows_of_graph();
    // the matcher's view: one unit per run of rows, one edge per pair of runs of neighbouring levels
    let value_bytes = net.arithmetic.format.bytes();
    let mut first_run = Vec::with_capacity(analysed.runs.len()); // the number of the first run of each level
    let mut run_first = Vec::new(); // the first row (unit number) of each run
    let mut run_len = Vec::new();
    let mut coarse = Demand { units: Vec::new(), edges: Default::default(), fields: rows.fields.clone(), shared: Vec::new(), sends: Vec::new(), held: Vec::new(), ..Default::default() };
    let mut unit = 0usize;
    for level in &analysed.runs {
        first_run.push(run_first.len());
        for &n in level {
            let members = &rows.units[unit..unit + n];
            coarse.units.push(DemandUnit {
                field: members[0].field,
                compute: members.iter().map(|u| u.compute).sum(),
                memory: members.iter().map(|u| u.memory).sum(),
                rate_hz: members[0].rate_hz,
                pin: None,
                group: None,
                sensor: None,
                zone: None,
                pos: None,
            });
            run_first.push(unit);
            run_len.push(n);
            unit += n;
        }
    }
    // (the runs are single rows for a narrow model: their list is as long)
    drop(rows);
    // (sending run, receiving run) -> (number of couplings, smallest and largest strength)
    let mut of_pair: BTreeMap<(usize, usize), (u64, Rational, Rational)> = BTreeMap::new();
    for (l, pairs) in analysed.pairs.iter().enumerate() {
        let (ns, nd) = (analysed.runs[l].len(), analysed.runs[l + 1].len());
        for a in 0..ns {
            for b in 0..nd {
                let p = &pairs[b * ns + a];
                let (src, dst) = (first_run[l] + a, first_run[l + 1] + b);
                if p.count == 0 {
                    continue;
                }
                let at = || format!("layer {l}, runs {a} and {b}");
                let not_exact = || bad(&at(), "the strength between two runs of rows is not an exact rational of 128 bits");
                let strength = p.sum.rational().and_then(|s| s.checked_div(Rational::from_int(run_len[src] as u64))).ok_or_else(not_exact)?;
                let (lo, hi) = (Rational::from_f64(p.min).ok_or_else(not_exact)?, Rational::from_f64(p.max).ok_or_else(not_exact)?);
                let sent = analysed.senders.get(l).map_or(run_len[src] as u64, |s| s[a].iter().filter(|(to, _)| to.contains(&b)).map(|x| x.1).sum());
                of_pair.insert((src, dst), (p.count, lo, hi));
                coarse.edges.push(DemandEdge { src, dst, kind: Kind::Info, bytes: sent * value_bytes, strength, base: Some(strength), factor: Some(Rational::ONE), raw: false, span: 1, timescale_s: Timescale::Inf });
            }
        }
    }
    coarse.edges.sort();
    // different runs may read different rows of one run: which, so that a device is sent each once
    for (l, runs) in analysed.senders.iter().enumerate() {
        for (a, groups) in runs.iter().enumerate() {
            for (to, &rows) in groups.iter().filter(|(to, _)| !to.is_empty()) {
                let readers = to.iter().map(|&b| (first_run[l + 1] + b, first_run[l + 1] + b)).collect();
                coarse.sends.push(crate::matching::DemandSends { src: first_run[l] + a, bytes: rows * value_bytes, readers, passing: 0, returned: 0 });
            }
        }
    }
    let found = crate::matching::match_split(&coarse, &supply, settings)?;
    crate::matching::check_placed(&coarse, &supply, settings, &found)?;
    let matching = expand(&found, &coarse, &run_first, &run_len, &of_pair, value_bytes, graph.blocks());
    drop((coarse, of_pair));
    let rows = rows_of_graph();
    let mut options = options.clone();
    options.input = PlanInput {
        graph_sha256: crate::dcg::sha256_hex(graph),
        template_sha256: provenance.template_sha256.clone(),
        instance_sha256: provenance.instance_sha256.clone(),
        device_yaml_sha256: Some(devices.device_yaml_sha256.clone()),
        devices_sha256: resource.sha256(),
        config_sha256: crate::sha256::sha256_hex(settings.canonical().as_bytes()),
        generated_device_yaml: devices.generated_from_nodes.map(|_| devices.yaml.clone()),
    };
    options.field_ids = Some(graph.fields().iter().map(|f| f.id as u64).collect());
    if provenance.stability != crate::plan::Stability::default() {
        options.stability = provenance.stability.clone();
    }
    options.analysis.notes.extend(provenance.notes.iter().cloned());
    options.analysis.notes.push(format!(
        "{} couplings held as blocks: the matcher worked on runs of consecutive rows (at most {} rows in a run), a row is never divided",
        analysed.edges,
        run_len.iter().max().copied().unwrap_or(1)
    ));
    // every coupling has the coefficient factor 1; its mean as the decisions count it
    let edges = analysed.edges;
    let mean_factor = ((1u128 << 64) / edges).saturating_mul(edges);
    let mut files = crate::plan::build_plan_with_means(&rows, &supply, settings, &matching, &options, Some((analysed.mean_strength, Some(mean_factor))))?;
    // the interfaces' bytes per second (the plan counts them on single couplings, which are not listed here)
    let step = matching.step_rate_hz;
    for i in &matching.interfaces {
        for d in [&i.a_to_b, &i.b_to_a] {
            if d.bytes == 0 {
                continue;
            }
            let per_second = crate::matching::ratio(d.bytes as u128 * step.num(), step.den() * d.period_steps.max(1) as u128);
            let plus = |x: &mut Rational| *x = x.checked_add(per_second).unwrap_or(*x);
            plus(&mut files.plan.traffic.total.interface);
            for &n in &i.networks {
                plus(&mut files.plan.traffic.networks[n].1.interface);
            }
        }
    }
    debug_assert!(crate::plan::traffic_disagrees(&files.plan, &matching).is_none(), "{:?}", crate::plan::traffic_disagrees(&files.plan, &matching));
    Ok(Partitioned { plan: files.plan, artifacts: files.artifacts, modules: Vec::new(), fallback_files: Vec::new(), operators: None, graph: None, resource_yaml, matching, demand: alloc::sync::Arc::new(rows), supply })
}

/// The matcher's result on runs of rows, written out for the rows.
fn expand(found: &Matching, coarse: &Demand, run_first: &[usize], run_len: &[usize], of_pair: &BTreeMap<(usize, usize), (u64, Rational, Rational)>, value_bytes: u64, blocks: &[Block]) -> Matching {
    let mut m = found.clone();
    let rows_of = |runs: &[usize]| -> Vec<usize> { runs.iter().flat_map(|&c| run_first[c]..run_first[c] + run_len[c]).collect() };
    m.device = found.device.iter().enumerate().flat_map(|(c, &d)| core::iter::repeat(d).take(run_len[c])).collect();
    m.part = found.part.iter().enumerate().flat_map(|(c, &p)| core::iter::repeat(p).take(run_len[c])).collect();
    for p in m.parts.iter_mut() {
        for r in p.units.iter_mut() {
            *r = (run_first[r.0], run_first[r.1] + run_len[r.1] - 1);
        }
    }
    // what is cut between each pair of parts, counted on the rows
    let mut cut: BTreeMap<(usize, usize), (u64, Rational, Rational)> = BTreeMap::new();
    for e in &coarse.edges {
        let (ps, pd) = (found.part[e.src], found.part[e.dst]);
        if ps == pd {
            continue;
        }
        let &(n, lo, hi) = &of_pair[&(e.src, e.dst)];
        cut.entry((ps.min(pd), ps.max(pd)))
            .and_modify(|c| {
                c.0 += n;
                c.1 = c.1.min(lo);
                c.2 = c.2.max(hi);
            })
            .or_insert((n, lo, hi));
    }
    for i in m.interfaces.iter_mut() {
        for (d, from, to) in [(&mut i.a_to_b, i.a, i.b), (&mut i.b_to_a, i.b, i.a)] {
            d.units = rows_of(&d.units);
            d.readers = rows_of(&d.readers);
            if blocks.iter().any(|b| b.nonzero.is_some()) {
                // of a run only the rows that are read across, and that read across
                (d.units, d.readers) = crossing_rows(blocks, &m.part, from, to);
            }
            d.reader_bytes = d.readers.len() as u64 * value_bytes;
        }
        i.variables = (i.a_to_b.units.len() + i.b_to_a.units.len()) as u64;
        if let Some(&(n, lo, hi)) = cut.get(&(i.a, i.b)) {
            i.cut_edges = n;
            i.strength_min = lo;
            i.strength_max = hi;
            i.base_range = Some((lo, hi));
        }
    }
    m
}

/// The rows of part `from` that a row of part `to` reads, and those that read them, from the tables of the blocks.
fn crossing_rows(blocks: &[Block], part: &[usize], from: usize, to: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut units, mut readers) = (Vec::new(), Vec::new());
    for b in blocks {
        let Some(marks) = &b.nonzero else { continue };
        let of = |first: u64, count: u64, p: usize| (0..count).filter(move |&k| part[(first + k) as usize] == p);
        let read = marks.columns_read(of(b.dst_first, b.dst_count, to));
        units.extend(of(b.src_first, b.src_count, from).filter(|&c| read[c as usize]).map(|c| (b.src_first + c) as usize));
        readers.extend(of(b.dst_first, b.dst_count, to).filter(|&r| of(b.src_first, b.src_count, from).any(|c| marks.has(r, c))).map(|r| (b.dst_first + r) as usize));
    }
    (units, readers)
}

/// Checks a plan against a graph whose couplings are blocks, without writing the blocks out: every unit is in
/// one part, and for every pair of parts the bytes the plan's interface sends each way are the bytes the blocks
/// send across (one value per distinct sending unit, [`Block::cut`]). `E_PLAN_INVALID` naming the place.
pub fn verify_plan(graph: &CouplingGraph, plan: &crate::plan::PartitionPlan) -> SplitResult<()> {
    let part = plan.part_of_units(graph.units().len())?;
    let mut crossing: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    for b in graph.blocks() {
        for (pair, n) in b.cut(&|u| part[u as usize]) {
            *crossing.entry(pair).or_insert(0) += n * b.bytes;
        }
    }
    for i in &plan.interfaces {
        for (pair, said) in [((i.a, i.b), i.exchange.bytes_a_to_b), ((i.b, i.a), i.exchange.bytes_b_to_a)] {
            let counted = crossing.remove(&pair).unwrap_or(0);
            if counted != said {
                return Err(SplitError::plan_invalid("REQ-EXC-2", format!("interfaces[{}].exchange", i.id), format!("{said} bytes from part {} to part {}, and the graph's blocks send {counted}", pair.0, pair.1)));
            }
        }
    }
    if let Some(((from, to), bytes)) = crossing.into_iter().find(|&(_, bytes)| bytes > 0) {
        return Err(SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("the graph's blocks send {bytes} bytes from part {from} to part {to}, and the plan has no interface for them")));
    }
    Ok(())
}

// ---- running ----

fn check_inputs(net: &DenseStream, inputs: &[Vec<f64>]) -> SplitResult<()> {
    net.check()?;
    let n_in = net.layers[0].n_in;
    for (s, x) in inputs.iter().enumerate() {
        if x.len() != n_in {
            return Err(bad(&format!("inputs[{s}]"), format!("{} values for a network of {n_in} inputs", x.len())));
        }
    }
    Ok(())
}

/// Rows `first .. first + count` of layer `l` applied to every sample of `below`, into `above`.
/// `missing`: the values of `below` that the device does not have; a row that reads one is an error.
#[allow(clippy::too_many_arguments)]
fn apply_rows(net: &DenseStream, l: usize, first: usize, count: usize, limits: &Limits, band: &mut Vec<f64>, missing: &[usize], below: &[Vec<f64>], above: &mut [Vec<f64>]) -> SplitResult<()> {
    let ly = &net.layers[l];
    let n = net.arithmetic.format;
    let step = limits.band_rows(ly.n_in);
    let mut row = first;
    while row < first + count {
        let rows = step.min(first + count - row);
        net.read_rows(l, row, rows, band)?;
        for (k, w) in band.chunks_exact(ly.n_in).enumerate() {
            if let Some(j) = missing.iter().find(|&&j| !net.prune_zero_weights || w[j] != 0.0) {
                return Err(bad("a divided run", format!("row {} of layer {l} reads value {j} of the layer below, which its device does not have and was not sent", row + k)));
            }
        }
        for (a, next) in below.iter().zip(above.iter_mut()) {
            for (k, w) in band.chunks_exact(ly.n_in).enumerate() {
                let mut acc = 0.0f64;
                for (w, v) in w.iter().zip(a) {
                    if net.prune_zero_weights && *w == 0.0 {
                        continue;
                    }
                    acc = n.add(acc, n.mul(*w, *v));
                }
                acc = n.add(acc, ly.bias[row + k]);
                next[row + k] = net.arithmetic.activate(ly.act, acc);
            }
        }
        row += rows;
    }
    Ok(())
}

/// The values of every level (the inputs as the format holds them, then each layer's rows) for every input
/// vector, on one device.
fn levels(net: &DenseStream, inputs: &[Vec<f64>], limits: &Limits) -> SplitResult<Vec<Vec<Vec<f64>>>> {
    check_inputs(net, inputs)?;
    let n = net.arithmetic.format;
    let mut all: Vec<Vec<Vec<f64>>> = vec![inputs.iter().map(|x| x.iter().map(|&v| n.round(v)).collect()).collect()];
    let mut band = Vec::new();
    for (l, ly) in net.layers.iter().enumerate() {
        let mut next = vec![vec![0.0; ly.n_out]; inputs.len()];
        apply_rows(net, l, 0, ly.n_out, limits, &mut band, &[], &all[l], &mut next)?;
        all.push(next);
    }
    Ok(all)
}

/// What the devices of a split run send each other: for every layer, from which device to which, and which values of the
/// layer below (`[first, end)`, in order). Made by [`Sends::of`]; [`infer_with_sends`] sends these and nothing else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sends(pub Vec<Vec<(usize, usize, Vec<(usize, usize)>)>>);

impl Sends {
    /// Every value goes once to each other device with a row of the next layer (that reads it, if zero weights are pruned).
    pub fn of(net: &DenseStream, device_of_unit: &[usize], limits: &Limits) -> SplitResult<Sends> {
        net.check()?;
        check_assignment(net, device_of_unit)?;
        let off = crate::build::mlp_offsets(&net.widths());
        let marks = net.marks(limits)?;
        let of_layer = |(l, ly): (usize, &StreamLayer)| {
            let owners = &device_of_unit[off[l + 1]..off[l + 2]];
            let have = &device_of_unit[off[l]..off[l + 1]];
            let mut readers = owners.to_vec();
            readers.sort_unstable();
            readers.dedup();
            let mut sent: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
            for to in readers {
                let read = marks.as_ref().map(|m| m[l].columns_read((0..ly.n_out as u64).filter(|&r| owners[r as usize] == to)));
                for (j, &from) in have.iter().enumerate() {
                    if from != to && read.as_ref().is_none_or(|r| r[j]) {
                        let stretches = sent.entry((from, to)).or_default();
                        match stretches.last_mut() {
                            Some(last) if last.1 == j => last.1 = j + 1,
                            _ => stretches.push((j, j + 1)),
                        }
                    }
                }
            }
            sent.into_iter().map(|((from, to), stretches)| (from, to, stretches)).collect()
        };
        let sends: Vec<Vec<_>> = net.layers.iter().enumerate().map(of_layer).collect();
        #[cfg(test)]
        let sends = crate::planted::shortened(sends);
        Ok(Sends(sends))
    }
}

fn check_assignment(net: &DenseStream, device_of_unit: &[usize]) -> SplitResult<()> {
    if device_of_unit.len() != net.units() {
        return Err(bad("device_of_unit", format!("{} entries for a network of {} units", device_of_unit.len(), net.units())));
    }
    Ok(())
}

/// The stretches of `owners` that are device `d`'s.
fn stretches_of(owners: &[usize], d: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, _) in owners.iter().enumerate().filter(|x| *x.1 == d) {
        match out.last_mut() {
            Some(last) if last.1 == i => last.1 = i + 1,
            _ => out.push((i, i + 1)),
        }
    }
    out
}

/// What a device says when it waits for one that has ended: the error of the other one is the one to report.
const GONE: &str = "another device of the run has stopped";

/// What one device ends with.
struct Done {
    /// its own values of every level that was asked for, stretch after stretch and input vector after input vector
    values: Vec<Vec<f64>>,
    /// bytes sent to every device
    sent: Vec<u64>,
    memory_bytes: u64,
}

/// One device of a split run.
struct Device<'a> {
    net: &'a DenseStream,
    sends: &'a Sends,
    d: usize,
    /// its own units, level by level
    own: Vec<Vec<(usize, usize)>>,
    to: BTreeMap<usize, Sender<Vec<f64>>>,
    from: BTreeMap<usize, Receiver<Vec<f64>>>,
}

impl Device<'_> {
    /// Computes this device's rows from its own values and those it is sent. Of `inputs` it reads its own units only.
    fn run(self, inputs: &[Vec<f64>], from_level: usize, limits: &Limits) -> SplitResult<Done> {
        let (net, n) = (self.net, self.net.arithmetic.format);
        let gone = || bad("a divided run", GONE);
        let count = |of: &[(usize, usize)]| of.iter().map(|x| x.1 - x.0).sum::<usize>();
        let take = |level: &[Vec<f64>], of: &[(usize, usize)]| level.iter().flat_map(|x| of.iter().flat_map(move |&(a, b)| x[a..b].iter().copied())).collect::<Vec<f64>>();
        let mut done = Done { values: Vec::new(), sent: vec![0; self.to.keys().last().map_or(0, |&d| d + 1)], memory_bytes: count(&self.own[0]) as u64 * n.bytes() };
        // (a number that the device does not have is NaN, and noted as missing below)
        let mut below = vec![vec![f64::NAN; net.layers[0].n_in]; inputs.len()];
        for (mine, x) in below.iter_mut().zip(inputs) {
            self.own[0].iter().for_each(|&(a, b)| (a..b).for_each(|j| mine[j] = n.round(x[j])));
        }
        if from_level == 0 {
            done.values.push(take(&below, &self.own[0]));
        }
        let mut band = Vec::new();
        for (l, ly) in net.layers.iter().enumerate() {
            for (_, to, stretches) in self.sends.0[l].iter().filter(|x| x.0 == self.d) {
                let message = take(&below, stretches);
                done.sent[*to] += message.len() as u64 * n.bytes();
                self.to[to].send(message).map_err(|_| gone())?;
            }
            let mut have = vec![false; ly.n_in];
            self.own[l].iter().for_each(|&(a, b)| have[a..b].fill(true));
            for (from, _, stretches) in self.sends.0[l].iter().filter(|x| x.1 == self.d) {
                let message = self.from[from].recv().map_err(|_| gone())?;
                if message.len() != count(stretches) * inputs.len() {
                    return Err(bad("a divided run", format!("device {from} sent {} numbers for layer {l}, not {}", message.len(), count(stretches) * inputs.len())));
                }
                let mut next = message.into_iter();
                for x in below.iter_mut() {
                    stretches.iter().for_each(|&(a, b)| x[a..b].iter_mut().zip(&mut next).for_each(|(x, v)| *x = v));
                }
                stretches.iter().for_each(|&(a, b)| have[a..b].fill(true));
                done.memory_bytes += count(stretches) as u64 * n.bytes();
            }
            let rows = &self.own[l + 1];
            done.memory_bytes += count(rows) as u64 * net.bytes_per_weight() * (ly.n_in as u64 + 1);
            let missing: Vec<usize> = (0..ly.n_in).filter(|&j| !have[j]).collect();
            let mut next = vec![vec![f64::NAN; ly.n_out]; inputs.len()];
            for &(a, b) in rows {
                apply_rows(net, l, a, b - a, limits, &mut band, &missing, &below, &mut next)?;
            }
            below = next;
            if l + 1 >= from_level {
                done.values.push(take(&below, rows));
            }
        }
        Ok(done)
    }
}

/// The values of every level from `from_level` on, with every device by itself, and what the devices sent and keep.
fn levels_split(net: &DenseStream, device_of_unit: &[usize], sends: &Sends, inputs: &[Vec<f64>], from_level: usize, limits: &Limits) -> SplitResult<(Vec<Vec<Vec<f64>>>, SplitRun)> {
    check_inputs(net, inputs)?;
    check_assignment(net, device_of_unit)?;
    let widths = net.widths();
    let off = crate::build::mlp_offsets(&widths);
    let nd = device_of_unit.iter().max().map_or(1, |&d| d + 1);
    let within = |&(from, to, ref of): &(usize, usize, Vec<(usize, usize)>), n_in: usize| from != to && from.max(to) < nd && of.iter().all(|&(a, b)| a <= b && b <= n_in);
    if sends.0.len() != net.layers.len() || sends.0.iter().zip(&net.layers).any(|(of, ly)| !of.iter().all(|x| within(x, ly.n_in))) {
        return Err(bad("sends", "what the devices send is not of this model and assignment"));
    }
    let mut devices: Vec<Device<'_>> = (0..nd)
        .map(|d| Device { net, sends, d, own: (0..widths.len()).map(|l| stretches_of(&device_of_unit[off[l]..off[l + 1]], d)).collect(), to: BTreeMap::new(), from: BTreeMap::new() })
        .collect();
    for &(from, to, _) in sends.0.iter().flatten() {
        if !devices[from].to.contains_key(&to) {
            let (tx, rx) = channel();
            devices[from].to.insert(to, tx);
            devices[to].from.insert(from, rx);
        }
    }
    // (the devices compute at the same time and share the memory for bands)
    let each = Limits { memory_bytes: limits.memory_bytes / nd as u64, ..*limits };
    let results: Vec<SplitResult<Done>> = std::thread::scope(|scope| {
        let threads: Vec<_> = devices.into_iter().map(|device| scope.spawn(move || device.run(inputs, from_level, &each))).collect();
        threads.into_iter().map(|t| t.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
    });
    if let Some(e) = results.iter().filter_map(|r| r.as_ref().err()).min_by_key(|e| e.message.contains(GONE)) {
        return Err(e.clone());
    }
    let mut run = SplitRun { outputs: Vec::new(), devices: nd, bytes: vec![0; nd * nd], memory_bytes: vec![0; nd] };
    let mut all: Vec<Vec<Vec<f64>>> = widths[from_level..].iter().map(|&w| vec![vec![f64::NAN; w]; inputs.len()]).collect();
    for (d, done) in results.into_iter().flatten().enumerate() {
        run.memory_bytes[d] = done.memory_bytes;
        run.bytes[d * nd..][..done.sent.len()].copy_from_slice(&done.sent);
        for (k, (level, values)) in all.iter_mut().zip(done.values).enumerate() {
            let own = stretches_of(&device_of_unit[off[from_level + k]..off[from_level + k + 1]], d);
            let mut next = values.into_iter();
            for x in level.iter_mut() {
                own.iter().for_each(|&(a, b)| x[a..b].iter_mut().zip(&mut next).for_each(|(x, v)| *x = v));
            }
        }
    }
    run.outputs = all.last().cloned().unwrap_or_default();
    Ok((all, run))
}

/// Runs the network on one device, reading the weights a band of rows at a time: one output vector per input
/// vector, with the bits of [`crate::dense::infer`] for the same model held in memory.
pub fn infer(net: &DenseStream, inputs: &[Vec<f64>], limits: &Limits) -> SplitResult<Vec<Vec<f64>>> {
    Ok(levels(net, inputs, limits)?.pop().unwrap_or_default())
}

/// Runs the network with the units spread over devices: `device_of_unit[u]` is the device of unit `u` (inputs
/// first, then the rows layer by layer). Every device is a thread by itself: it reads the rows it has from the file,
/// by their position, and computes them from its own values and those it was sent as messages; a row that needs
/// another value stops the run. The result (outputs, bytes between devices, memory per device) is that of
/// [`crate::dense::infer_split`] for the same model held in memory; the outputs have the bits of [`infer`] for
/// every assignment.
pub fn infer_split(net: &DenseStream, device_of_unit: &[usize], inputs: &[Vec<f64>], limits: &Limits) -> SplitResult<SplitRun> {
    infer_with_sends(net, device_of_unit, &Sends::of(net, device_of_unit, limits)?, inputs, limits)
}

/// [`infer_split`] with the messages given: a test can leave one out and see that it is noticed (issue #636).
pub fn infer_with_sends(net: &DenseStream, device_of_unit: &[usize], sends: &Sends, inputs: &[Vec<f64>], limits: &Limits) -> SplitResult<SplitRun> {
    Ok(levels_split(net, device_of_unit, sends, inputs, net.layers.len(), limits)?.1)
}

/// The value of every unit after one inference of `input` on one device: the inputs (as the model's format holds
/// them), then each layer's rows, in unit order.
pub fn unit_values(net: &DenseStream, input: &[f64], limits: &Limits) -> SplitResult<Vec<f64>> {
    Ok(levels(net, &[input.to_vec()], limits)?.into_iter().flat_map(|mut level| level.swap_remove(0)).collect())
}

/// [`unit_values`] with the units spread over devices as in [`infer_split`], and that run's exchanges.
pub fn unit_values_split(net: &DenseStream, device_of_unit: &[usize], input: &[f64], limits: &Limits) -> SplitResult<(Vec<f64>, SplitRun)> {
    let (all, run) = levels_split(net, device_of_unit, &Sends::of(net, device_of_unit, limits)?, &[input.to_vec()], 0, limits)?;
    Ok((all.into_iter().flat_map(|mut level| level.swap_remove(0)).collect(), run))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_magnitude_in_fixed_point_is_the_plans_and_sums_are_exact() {
        let mut s = 7u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        let mut sum = Dyadic::ZERO;
        let mut exact = Rational::ZERO;
        for k in 0..2000 {
            // 32-bit values over many sizes, and some 64-bit ones
            let x = if k % 5 == 0 { f64::from_bits(next() >> 2) % 1e6 } else { f64::from(f32::from_bits((next() >> 33) as u32 | 0x3000_0000) % 100.0) * if k % 2 == 0 { 1.0 } else { -1e-3 } };
            let Some(r) = Rational::from_f64_abs(x) else {
                assert!(magnitude(x).is_none());
                continue;
            };
            let (m, e) = magnitude(x).unwrap();
            assert_eq!(fixed_of(m, e), crate::plan::strength_fixed(r), "{x}");
            if x.abs() < 1e3 && x.abs() > 1e-9 {
                if let Some(t) = exact.checked_add(r) {
                    assert!(sum.add(m as u128, e));
                    exact = t;
                    assert_eq!(sum.rational(), Some(exact));
                }
            }
        }
        assert!(magnitude(f64::NAN).is_none() && magnitude(f64::INFINITY).is_none() && magnitude(1e-300).is_none());
        assert_eq!(magnitude(-0.75), Some((3, -2)));
        // a sum that leaves 128 bits is reported, not wrapped
        let mut big = Dyadic { m: u128::MAX, e: 0 };
        assert!(!big.add(1, 0) && !big.add(1, -1));
    }

    #[test]
    fn runs_cover_a_level_with_at_most_the_number_asked() {
        assert_eq!(run_lengths(10, 64), vec![1; 10]);
        assert_eq!(run_lengths(10, 4), vec![3, 3, 3, 1]);
        assert_eq!(run_lengths(4096, 64), vec![64; 64]);
        assert_eq!(run_lengths(100, 64), vec![2; 50]);
        assert_eq!(run_lengths(7, 1), vec![7]);
    }
}
