//! Running the supported ONNX operators on one computer (issue #561).
//!
//! [`Model`] reads an ONNX file whole (graph, constants, attributes) and [`Model::run`] evaluates it node by node
//! for given inputs. It is the reference for what "supported" means in [`crate::onnx_ops::SUPPORTED_OPS`]: every
//! operator of that list is implemented here, in its plain forms, so it can be checked against the ONNX project's
//! own test data for single nodes and against other runtimes. It is not a way to split a model and it is not
//! fast.
//!
//! - **Numbers.** Tensors of 32-bit and 64-bit floating point and of 64-bit integers (for the target shape of
//!   `Reshape`). A 32-bit tensor is computed in 32-bit arithmetic, a 64-bit one in 64 bits ([`crate::num::Format`]:
//!   single IEEE operations, no fused multiply-add). Sums start from zero and add one product at a time in
//!   increasing index order. `tanh`, `exp` and `sigmoid` are Dyne's own ([`crate::num`]), so the same input gives
//!   the same bits on every platform.
//! - **Forms.** `Add`, `Sub`, `Mul`, `Div` with the usual broadcasting of shapes; `MatMul` of tensors of one or two
//!   dimensions; `Gemm` with `alpha`, `beta`, `transA`, `transB` and an optional third input; `Relu`, `Tanh`,
//!   `Sigmoid`, `Elu`, `LeakyRelu` element by element; `Clip` with its limits as inputs or as attributes;
//!   `Identity`; `Constant` with a tensor, a number or a list of numbers; `Flatten`; `Reshape`.
//! - **Refusals.** A model with another operator stops with `E_UNSUPPORTED_OP` (all of them listed, as
//!   [`crate::onnx_ops`] does); another data type stops with `E_UNSUPPORTED_DTYPE`; a form outside the list above,
//!   shapes that do not fit, or weights kept in a separate file stop with `E_BAD_INPUT`.
//!
//! The reader of the file format is written by hand, as in [`crate::onnx_ops`] (field numbers from `onnx.proto`).
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::BTreeMap;
use std::format;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::onnx_ops;

/// The type of a tensor's elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// 32-bit floating point (ONNX `FLOAT`).
    F32,
    /// 64-bit floating point (ONNX `DOUBLE`).
    F64,
    /// 64-bit integers (ONNX `INT64`); only as shapes.
    I64,
}

/// A tensor: its shape and its elements in row-major order (the last index varies fastest), as `f64`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    /// The name in the file it was read from (empty if none).
    pub name: String,
    pub dtype: Dtype,
    pub dims: Vec<usize>,
    pub data: Vec<f64>,
}

fn bad(location: &str, reason: impl Into<String>) -> SplitError {
    SplitError::bad_input(location, reason)
}

// ---- the wire format, over bytes in memory ----

pub(crate) enum Val<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

pub(crate) struct Pb<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Pb<'a> {
    pub(crate) fn new(b: &'a [u8]) -> Self {
        Pb { b, i: 0 }
    }

    fn err(&self, reason: &str) -> SplitError {
        bad("ONNX data", format!("{reason} (at byte {} of a message of {} bytes)", self.i, self.b.len()))
    }

    fn varint(&mut self) -> SplitResult<u64> {
        let mut value = 0u64;
        for k in 0..10 {
            let byte = *self.b.get(self.i).ok_or_else(|| self.err("the data end inside a number"))?;
            self.i += 1;
            value |= u64::from(byte & 0x7f) << (7 * k);
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(self.err("a number is longer than 10 bytes"))
    }

    fn take(&mut self, n: usize) -> SplitResult<&'a [u8]> {
        let end = self.i.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or_else(|| self.err("a field is longer than what contains it"))?;
        let s = &self.b[self.i..end];
        self.i = end;
        Ok(s)
    }

    pub(crate) fn next(&mut self) -> SplitResult<Option<(u64, Val<'a>)>> {
        if self.i >= self.b.len() {
            return Ok(None);
        }
        let tag = self.varint()?;
        let field = tag >> 3;
        if field == 0 {
            return Err(self.err("field number 0: this is not ONNX data"));
        }
        let val = match tag & 7 {
            0 => Val::Varint(self.varint()?),
            1 => Val::Fixed64(u64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            2 => {
                let n = usize::try_from(self.varint()?).map_err(|_| self.err("a field is too long"))?;
                Val::Bytes(self.take(n)?)
            }
            5 => Val::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            _ => return Err(self.err("an unknown wire type: this is not ONNX data")),
        };
        Ok(Some((field, val)))
    }
}

pub(crate) fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// Appends integers that come one per field or packed in one field.
fn ints(val: Val<'_>, out: &mut Vec<i64>) -> SplitResult<()> {
    match val {
        Val::Varint(v) => out.push(v as i64),
        Val::Bytes(b) => {
            let mut p = Pb::new(b);
            while p.i < b.len() {
                out.push(p.varint()? as i64);
            }
        }
        _ => return Err(bad("ONNX data", "a list of whole numbers has the wrong wire type")),
    }
    Ok(())
}

fn floats32(val: Val<'_>, out: &mut Vec<f64>) -> SplitResult<()> {
    match val {
        Val::Fixed32(v) => out.push(f64::from(f32::from_bits(v))),
        Val::Bytes(b) if b.len() % 4 == 0 => {
            out.extend(b.chunks_exact(4).map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap()))));
        }
        _ => return Err(bad("ONNX data", "a list of 32-bit numbers has the wrong wire type or length")),
    }
    Ok(())
}

fn floats64(val: Val<'_>, out: &mut Vec<f64>) -> SplitResult<()> {
    match val {
        Val::Fixed64(v) => out.push(f64::from_bits(v)),
        Val::Bytes(b) if b.len() % 8 == 0 => {
            out.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())));
        }
        _ => return Err(bad("ONNX data", "a list of 64-bit numbers has the wrong wire type or length")),
    }
    Ok(())
}

impl Tensor {
    /// A tensor of the given type and shape. `data.len()` must be the product of `dims`.
    pub fn new(dtype: Dtype, dims: Vec<usize>, data: Vec<f64>) -> SplitResult<Tensor> {
        let n: usize = dims.iter().product();
        if n != data.len() {
            return Err(bad("tensor", format!("shape {dims:?} holds {n} elements and {} were given", data.len())));
        }
        Ok(Tensor { name: String::new(), dtype, dims, data })
    }

    /// The tensor in ONNX's serialised form (a `TensorProto` with raw little-endian values), which
    /// [`Tensor::from_bytes`] reads back to the same tensor.
    pub fn to_bytes(&self) -> Vec<u8> {
        fn varint(mut v: u64, out: &mut Vec<u8>) {
            while v >= 0x80 {
                out.push((v as u8 & 0x7f) | 0x80);
                v >>= 7;
            }
            out.push(v as u8);
        }
        let mut out = Vec::new();
        for &d in &self.dims {
            out.push(1 << 3);
            varint(d as u64, &mut out);
        }
        out.push(2 << 3);
        out.push(match self.dtype {
            Dtype::F32 => 1,
            Dtype::F64 => 11,
            Dtype::I64 => 7,
        });
        if !self.name.is_empty() {
            out.push(8 << 3 | 2);
            varint(self.name.len() as u64, &mut out);
            out.extend_from_slice(self.name.as_bytes());
        }
        let mut raw = Vec::with_capacity(self.data.len() * 8);
        for &v in &self.data {
            match self.dtype {
                Dtype::F32 => raw.extend_from_slice(&(v as f32).to_le_bytes()),
                Dtype::F64 => raw.extend_from_slice(&v.to_le_bytes()),
                Dtype::I64 => raw.extend_from_slice(&(v as i64).to_le_bytes()),
            }
        }
        out.push(9 << 3 | 2);
        varint(raw.len() as u64, &mut out);
        out.extend_from_slice(&raw);
        out
    }

    /// Reads a tensor in ONNX's serialised form (a `TensorProto`, as in the `input_0.pb` and `output_0.pb` files of
    /// the ONNX project's test data).
    pub fn from_bytes(bytes: &[u8]) -> SplitResult<Tensor> {
        Tensor::from_bytes_in(bytes, None)
    }

    /// [`Tensor::from_bytes`] for a tensor of a model file in directory `dir`: values the model keeps in a
    /// separate file (ONNX's external data: `location`, `offset`, `length`) are read from that file, which must
    /// be named by a relative path that stays inside `dir`.
    pub fn from_bytes_in(bytes: &[u8], dir: Option<&std::path::Path>) -> SplitResult<Tensor> {
        match read_tensor(bytes, dir, None)? {
            OneTensor::Loaded(t) => Ok(t),
            OneTensor::Left(_) => unreachable!("nothing is left in its file without a limit"),
        }
    }
}

/// A stored tensor of floating-point numbers left in its file.
#[derive(Clone, Debug)]
pub(crate) struct Left {
    pub(crate) name: String,
    pub(crate) dtype: Dtype,
    pub(crate) dims: Vec<usize>,
    pub(crate) numbers: crate::numbers::Numbers,
}

enum OneTensor {
    Loaded(Tensor),
    Left(Left),
}

/// Reads a serialised tensor; floating-point numbers in a separate file are left there if they take
/// `leave_from` bytes or more.
fn read_tensor(bytes: &[u8], dir: Option<&std::path::Path>, leave_from: Option<u64>) -> SplitResult<OneTensor> {
    let mut p = Pb::new(bytes);
    let (mut location, mut offset, mut length) = (None, 0u64, None);
    let loaded: Vec<u8>;
    let (mut dims, mut data_type, mut name) = (Vec::new(), 0u64, String::new());
    let (mut f32s, mut f64s, mut i64s, mut i32s) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut raw: Option<&[u8]> = None;
    let mut external = false;
    while let Some((field, val)) = p.next()? {
        match (field, val) {
            (1, v) => ints(v, &mut dims)?,
            (2, Val::Varint(v)) => data_type = v,
            (4, v) => floats32(v, &mut f32s)?,
            // int32_data: the values of INT32 and BOOL tensors
            (5, v) => ints(v, &mut i32s)?,
            (7, v) => ints(v, &mut i64s)?,
            (8, Val::Bytes(b)) => name = text(b),
            (9, Val::Bytes(b)) => raw = Some(b),
            (10, v) => floats64(v, &mut f64s)?,
            (13, Val::Bytes(entry)) => {
                external = true;
                // a key and a value, both texts
                let (mut key, mut value) = (String::new(), String::new());
                let mut q = Pb::new(entry);
                while let Some((field, val)) = q.next()? {
                    match (field, val) {
                        (1, Val::Bytes(b)) => key = text(b),
                        (2, Val::Bytes(b)) => value = text(b),
                        _ => {}
                    }
                }
                match key.as_str() {
                    "location" => location = Some(value),
                    "offset" => offset = value.parse().map_err(|_| bad("tensor", format!("external data offset {value}")))?,
                    "length" => length = Some(value.parse::<u64>().map_err(|_| bad("tensor", format!("external data length {value}")))?),
                    _ => {}
                }
            }
            (13, _) => external = true,
            (14, Val::Varint(v)) => external |= v == 1,
            _ => {}
        }
    }
    let at = if name.is_empty() { "tensor".to_string() } else { format!("tensor {name}") };
    if external {
        let (Some(dir), Some(location)) = (dir, location) else {
            return Err(bad(&at, "its values are in a separate file, which is not read here"));
        };
        use std::io::{Read, Seek, SeekFrom};
        let relative = std::path::Path::new(&location);
        if relative.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
            return Err(bad(&at, format!("its values are in {location}: only a file below the model's directory is read")));
        }
        let path = dir.join(relative);
        let mut file = std::fs::File::open(&path).map_err(|e| SplitError::io(&path, &e))?;
        let size = file.metadata().map_err(|e| SplitError::io(&path, &e))?.len();
        let length = length.unwrap_or(size.saturating_sub(offset));
        if offset.checked_add(length).map_or(true, |end| end > size) {
            return Err(bad(&at, format!("{length} bytes at offset {offset} of {location}, which has {size} bytes")));
        }
        if let (Some(limit), Some(stored)) = (leave_from, match data_type { 1 => Some(Dtype::F32), 11 => Some(Dtype::F64), _ => None }) {
            if length >= limit {
                let format = format_of(stored);
                let shape = shape_of(&at, &dims)?;
                let count = shape.iter().try_fold(1u64, |n, &d| n.checked_mul(d as u64));
                if count.and_then(|n| n.checked_mul(format.bytes())) != Some(length) {
                    return Err(bad(&at, format!("shape {shape:?} and {length} bytes of external data")));
                }
                let numbers = crate::numbers::Numbers::in_file(&path, offset, format, (length / format.bytes()) as usize)?;
                return Ok(OneTensor::Left(Left { name, dtype: stored, dims: shape, numbers }));
            }
        }
        file.seek(SeekFrom::Start(offset)).map_err(|e| SplitError::io(&path, &e))?;
        let mut buffer = vec![0u8; length as usize];
        file.read_exact(&mut buffer).map_err(|e| SplitError::io(&path, &e))?;
        loaded = buffer;
        raw = Some(&loaded);
    }
    let (dtype, width, label) = match data_type {
        1 => (Dtype::F32, 4, "FLOAT"),
        11 => (Dtype::F64, 8, "DOUBLE"),
        7 => (Dtype::I64, 8, "INT64"),
        // other whole numbers are held as 64-bit whole numbers: every INT32 and every truth value is one exactly
        6 => (Dtype::I64, 4, "INT32"),
        9 => (Dtype::I64, 1, "BOOL"),
        other => return Err(SplitError::unsupported_dtype(onnx_type_name(other), at)),
    };
    let data = match raw {
        Some(b) => {
            if b.len() % width != 0 {
                return Err(bad(&at, format!("{} bytes of raw {label} values", b.len())));
            }
            b.chunks_exact(width)
                .map(|c| match dtype {
                    Dtype::F32 => f64::from(f32::from_le_bytes(c.try_into().unwrap())),
                    Dtype::F64 => f64::from_le_bytes(c.try_into().unwrap()),
                    Dtype::I64 if width == 8 => i64::from_le_bytes(c.try_into().unwrap()) as f64,
                    Dtype::I64 if width == 4 => f64::from(i32::from_le_bytes(c.try_into().unwrap())),
                    Dtype::I64 => f64::from(u8::from(c[0] != 0)),
                })
                .collect()
        }
        None => match dtype {
            Dtype::F32 => f32s,
            Dtype::F64 => f64s,
            Dtype::I64 if width == 8 => i64s.iter().map(|&v| v as f64).collect(),
            // an INT32 is written as a 64-bit varint with its sign; a truth value as 0 or 1
            Dtype::I64 if width == 4 => i32s.iter().map(|&v| f64::from(v as i32)).collect(),
            Dtype::I64 => i32s.iter().map(|&v| f64::from(u8::from(v != 0))).collect(),
        },
    };
    let shape = shape_of(&at, &dims)?;
    let n: usize = shape.iter().product();
    if n != data.len() {
        return Err(bad(&at, format!("shape {shape:?} holds {n} elements and the data hold {}", data.len())));
    }
    Ok(OneTensor::Loaded(Tensor { name, dtype, dims: shape, data }))
}

fn shape_of(at: &str, dims: &[i64]) -> SplitResult<Vec<usize>> {
    dims.iter().map(|&d| usize::try_from(d).map_err(|_| bad(at, format!("a negative dimension {d}")))).collect()
}

impl Tensor {
    /// [`Tensor::from_bytes`] of a file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> SplitResult<Tensor> {
        let path = path.as_ref();
        Tensor::from_bytes(&std::fs::read(path).map_err(|e| SplitError::io(path, &e))?)
    }

    /// The largest relative difference to `other`, element by element: `|a − b| / max(|b|, floor)`. `None` if
    /// the shapes differ. Two elements that are both not-a-number, or the same infinity, count as equal.
    pub fn max_relative_difference(&self, other: &Tensor, floor: f64) -> Option<f64> {
        if self.dims != other.dims {
            return None;
        }
        let mut worst = 0.0f64;
        for (&a, &b) in self.data.iter().zip(&other.data) {
            if a == b || (a.is_nan() && b.is_nan()) {
                continue;
            }
            let d = (a - b).abs() / b.abs().max(floor);
            if d.is_nan() || d > worst {
                worst = if d.is_nan() { f64::INFINITY } else { d };
            }
        }
        Some(worst)
    }
}

pub(crate) fn onnx_type_name(t: u64) -> String {
    const NAMES: [&str; 17] = [
        "UNDEFINED", "FLOAT", "UINT8", "INT8", "UINT16", "INT16", "INT32", "INT64", "STRING", "BOOL", "FLOAT16",
        "DOUBLE", "UINT32", "UINT64", "COMPLEX64", "COMPLEX128", "BFLOAT16",
    ];
    NAMES.get(t as usize).map_or_else(|| format!("type {t}"), |s| s.to_string())
}

#[derive(Clone, Debug)]
pub(crate) enum Attr {
    Float(f64),
    Int(i64),
    Tensor(Tensor),
    Floats(Vec<f64>),
    Ints(Vec<i64>),
    /// A text (ONNX `STRING`), such as `auto_pad` of `Conv`.
    Str(String),
    Other,
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub(crate) name: String,
    pub(crate) op: String,
    pub(crate) inputs: Vec<String>,
    pub(crate) outputs: Vec<String>,
    pub(crate) attrs: BTreeMap<String, Attr>,
    /// The operator's domain as the file writes it (empty or `ai.onnx`: the default one).
    pub(crate) domain: String,
    /// The element type of the node's tensor attribute as the file has it (0: none): a [`Tensor`] holds every kind of whole
    /// number alike.
    pub(crate) tensor_type: u64,
}

impl Node {
    pub(crate) fn at(&self) -> String {
        if self.name.is_empty() {
            format!("node {} (no name)", self.op)
        } else {
            format!("node {} ({})", self.name, self.op)
        }
    }
    pub(crate) fn int(&self, name: &str, default: i64) -> SplitResult<i64> {
        match self.attrs.get(name) {
            None => Ok(default),
            Some(Attr::Int(v)) => Ok(*v),
            Some(_) => Err(bad(&self.at(), format!("attribute {name} is not a whole number"))),
        }
    }
    pub(crate) fn float(&self, name: &str, default: f64) -> SplitResult<f64> {
        match self.attrs.get(name) {
            None => Ok(default),
            Some(Attr::Float(v)) => Ok(*v),
            Some(_) => Err(bad(&self.at(), format!("attribute {name} is not a number"))),
        }
    }
}

fn attribute(bytes: &[u8]) -> SplitResult<(String, Attr)> {
    let mut p = Pb::new(bytes);
    let mut name = String::new();
    let (mut f, mut i, mut t) = (None, None, None);
    let mut st = None;
    let (mut fs, mut is) = (Vec::new(), Vec::new());
    let (mut kind, mut other) = (0u64, false);
    while let Some((field, val)) = p.next()? {
        match (field, val) {
            (1, Val::Bytes(b)) => name = text(b),
            (2, Val::Fixed32(v)) => f = Some(f64::from(f32::from_bits(v))),
            (3, Val::Varint(v)) => i = Some(v as i64),
            (4, Val::Bytes(b)) => st = Some(text(b)),
            (5, Val::Bytes(b)) => t = Some(Tensor::from_bytes(b)?),
            (7, v) => floats32(v, &mut fs)?,
            (8, v) => ints(v, &mut is)?,
            (20, Val::Varint(v)) => kind = v,
            (6 | 9 | 10 | 11, _) => other = true,
            _ => {}
        }
    }
    // AttributeProto.type: 1 FLOAT, 2 INT, 4 TENSOR, 6 FLOATS, 7 INTS; 0 in old files, then by what is present
    let attr = match kind {
        1 => Attr::Float(f.unwrap_or(0.0)),
        2 => Attr::Int(i.unwrap_or(0)),
        3 => Attr::Str(st.unwrap_or_default()),
        4 => t.map_or(Attr::Other, Attr::Tensor),
        6 => Attr::Floats(fs),
        7 => Attr::Ints(is),
        0 if !other && st.is_none() => match (f, i, t) {
            (Some(v), None, None) => Attr::Float(v),
            (None, Some(v), None) => Attr::Int(v),
            (None, None, Some(v)) => Attr::Tensor(v),
            (None, None, None) if !fs.is_empty() => Attr::Floats(fs),
            (None, None, None) if !is.is_empty() => Attr::Ints(is),
            _ => Attr::Other,
        },
        _ => Attr::Other,
    };
    Ok((name, attr))
}

/// The element type of a serialised tensor.
fn element_type(tensor: &[u8]) -> SplitResult<u64> {
    let (mut p, mut found) = (Pb::new(tensor), 0);
    while let Some((field, val)) = p.next()? {
        if let (2, Val::Varint(v)) = (field, val) {
            found = v;
        }
    }
    Ok(found)
}

/// The element type of the tensor of an attribute.
fn tensor_type(attribute: &[u8]) -> SplitResult<u64> {
    let (mut p, mut found) = (Pb::new(attribute), 0);
    while let Some((field, val)) = p.next()? {
        if let (5, Val::Bytes(b)) = (field, val) {
            found = element_type(b)?;
        }
    }
    Ok(found)
}

pub(crate) fn node(bytes: &[u8]) -> SplitResult<Node> {
    let mut p = Pb::new(bytes);
    let mut n = Node { name: String::new(), op: String::new(), inputs: vec![], outputs: vec![], attrs: BTreeMap::new(), domain: String::new(), tensor_type: 0 };
    while let Some((field, val)) = p.next()? {
        match (field, val) {
            (1, Val::Bytes(b)) => n.inputs.push(text(b)),
            (2, Val::Bytes(b)) => n.outputs.push(text(b)),
            (3, Val::Bytes(b)) => n.name = text(b),
            (4, Val::Bytes(b)) => n.op = text(b),
            (7, Val::Bytes(b)) => n.domain = text(b),
            (5, Val::Bytes(b)) => {
                let (name, attr) = attribute(b)?;
                if matches!(attr, Attr::Tensor(_)) {
                    n.tensor_type = tensor_type(b)?;
                }
                n.attrs.insert(name, attr);
            }
            _ => {}
        }
    }
    Ok(n)
}

pub(crate) fn value_name(bytes: &[u8]) -> SplitResult<String> {
    let mut p = Pb::new(bytes);
    let mut name = String::new();
    while let Some((field, val)) = p.next()? {
        if let (1, Val::Bytes(b)) = (field, val) {
            name = text(b);
        }
    }
    Ok(name)
}

/// The `location` of every initializer of the model at `bytes` that keeps its values in a separate file, each
/// once, in the order of the file.
pub(crate) fn external_files(bytes: &[u8]) -> SplitResult<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    let mut p = Pb::new(bytes);
    while let Some((field, val)) = p.next()? {
        let (7, Val::Bytes(graph)) = (field, val) else { continue };
        let mut g = Pb::new(graph);
        while let Some((field, val)) = g.next()? {
            let (5, Val::Bytes(tensor)) = (field, val) else { continue };
            let mut t = Pb::new(tensor);
            while let Some((field, val)) = t.next()? {
                let (13, Val::Bytes(entry)) = (field, val) else { continue };
                let (mut key, mut value) = (String::new(), String::new());
                let mut e = Pb::new(entry);
                while let Some((field, val)) = e.next()? {
                    match (field, val) {
                        (1, Val::Bytes(b)) => key = text(b),
                        (2, Val::Bytes(b)) => value = text(b),
                        _ => {}
                    }
                }
                if key == "location" && !out.contains(&value) {
                    out.push(value);
                }
            }
        }
    }
    Ok(out)
}

/// ONNX's number of the element type INT32.
const INT32: u64 = 6;

/// An ONNX model made of supported operators, ready to run.
#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) nodes: Vec<Node>,
    pub(crate) constants: BTreeMap<String, Tensor>,
    /// Stored tensors left in their files ([`Model::parse_leaving`]).
    pub(crate) left: BTreeMap<String, Left>,
    /// The names of the model's inputs, in the order of the file, without those that have a constant value.
    pub inputs: Vec<String>,
    /// The names of the model's outputs, in the order of the file.
    pub outputs: Vec<String>,
    /// The version of the default operator set the file declares (1 if none).
    pub(crate) opset: i64,
    /// What the file declares about its values (inputs, outputs and `value_info`): element type and shape, by
    /// name.
    pub(crate) declared: BTreeMap<String, onnx_ops::ValueInfo>,
    /// Whether any of its numbers are INT32: held like INT64 here, so arithmetic with a result beyond 32 bits is
    /// left to [`crate::opgraph`], which knows which is which.
    has_int32: bool,
}

impl Model {
    /// Reads a model. `E_UNSUPPORTED_OP` lists every operator outside [`onnx_ops::SUPPORTED_OPS`]; an opset
    /// version, a data type or a dynamic shape that is not supported stops with its own code
    /// ([`onnx_ops::Coverage::require_model_supported`]).
    pub fn from_bytes(bytes: &[u8]) -> SplitResult<Model> {
        onnx_ops::scan_bytes(bytes)?.require_model_supported()?;
        Model::parse(bytes)
    }

    /// Reads a model without asking whether its operators can be run here ([`crate::opgraph`] reads more
    /// operators than [`Model::run`] evaluates, and checks them itself).
    pub(crate) fn parse(bytes: &[u8]) -> SplitResult<Model> {
        Model::parse_in(bytes, None)
    }

    /// [`Model::parse`] of a file in directory `dir`, where the weights kept in separate files are looked for.
    pub(crate) fn parse_in(bytes: &[u8], dir: Option<&std::path::Path>) -> SplitResult<Model> {
        Model::parse_leaving(bytes, dir, None)
    }

    /// [`Model::parse_in`]; with `leave_from`, stored floating-point tensors in separate files that take that many
    /// bytes or more are left there: they are in `Model::left` and not among the constants.
    pub(crate) fn parse_leaving(bytes: &[u8], dir: Option<&std::path::Path>, leave_from: Option<u64>) -> SplitResult<Model> {
        let mut p = Pb::new(bytes);
        let mut graph: Option<&[u8]> = None;
        let mut opset = 1i64;
        while let Some((field, val)) = p.next()? {
            match (field, val) {
                (7, Val::Bytes(b)) => graph = Some(b),
                // an operator set: domain = 1, version = 2
                (8, Val::Bytes(b)) => {
                    let (mut domain, mut version) = (String::new(), 0i64);
                    let mut q = Pb::new(b);
                    while let Some((field, val)) = q.next()? {
                        match (field, val) {
                            (1, Val::Bytes(d)) => domain = text(d),
                            (2, Val::Varint(v)) => version = v as i64,
                            _ => {}
                        }
                    }
                    if domain.is_empty() || domain == "ai.onnx" {
                        opset = version;
                    }
                }
                _ => {}
            }
        }
        let graph = graph.ok_or_else(|| bad("ONNX file", "the file has no graph"))?;
        let mut p = Pb::new(graph);
        let (mut nodes, mut constants, mut left) = (Vec::new(), BTreeMap::new(), BTreeMap::new());
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        let mut declared = BTreeMap::new();
        let mut has_int32 = false;
        while let Some((field, val)) = p.next()? {
            if let (11..=13, Val::Bytes(b)) = (field, &val) {
                let info = onnx_ops::value_info(b)?;
                declared.insert(info.name.clone(), info);
            }
            match (field, val) {
                (1, Val::Bytes(b)) => nodes.push(node(b)?),
                (5, Val::Bytes(b)) => {
                    has_int32 |= element_type(b)? == INT32;
                    match read_tensor(b, dir, leave_from)? {
                        OneTensor::Loaded(t) => drop(constants.insert(t.name.clone(), t)),
                        OneTensor::Left(t) => drop(left.insert(t.name.clone(), t)),
                    }
                }
                (11, Val::Bytes(b)) => inputs.push(value_name(b)?),
                (12, Val::Bytes(b)) => outputs.push(value_name(b)?),
                _ => {}
            }
        }
        inputs.retain(|name| !constants.contains_key(name) && !left.contains_key(name));
        has_int32 |= declared.values().any(|v: &onnx_ops::ValueInfo| v.elem_type == INT32);
        has_int32 |= nodes.iter().any(|n: &Node| n.tensor_type == INT32 || n.op == "Cast" && n.int("to", 0).is_ok_and(|to| to == INT32 as i64));
        Ok(Model { nodes, constants, left, inputs, outputs, opset, declared, has_int32 })
    }

    /// The number type and shape of the stored tensor `name`, in memory or left in its file.
    pub(crate) fn stored(&self, name: &str) -> Option<(Dtype, &[usize])> {
        let held = self.constants.get(name).map(|t| (t.dtype, &t.dims[..]));
        held.or_else(|| self.left.get(name).map(|t| (t.dtype, &t.dims[..])))
    }

    /// [`Model::from_bytes`] of a file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> SplitResult<Model> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
        onnx_ops::scan_bytes(&bytes)?.require_model_supported()?;
        Model::parse_in(&bytes, path.parent())
    }

    /// Evaluates the model. `inputs[k]` is the value of the model's input `self.inputs[k]`; the result holds the
    /// model's outputs in the order of `self.outputs`.
    pub fn run(&self, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        if inputs.len() != self.inputs.len() {
            return Err(bad("inputs", format!("the model has {} inputs and {} were given", self.inputs.len(), inputs.len())));
        }
        let mut values: BTreeMap<&str, Tensor> = BTreeMap::new();
        for (name, t) in &self.constants {
            values.insert(name.as_str(), t.clone());
        }
        for (name, t) in self.inputs.iter().zip(inputs) {
            values.insert(name.as_str(), t.clone());
        }
        for n in &self.nodes {
            let mut args: Vec<Option<&Tensor>> = Vec::with_capacity(n.inputs.len());
            for name in &n.inputs {
                if name.is_empty() {
                    args.push(None); // an optional input left out
                } else {
                    let t = values.get(name.as_str());
                    args.push(Some(t.ok_or_else(|| bad(&n.at(), format!("its input {name} has no value yet")))?));
                }
            }
            // the dense layers and activations are evaluated here; the other operators by their one definition
            // in `crate::oprun`
            // (a MatMul of more than two dimensions is among the latter)
            let stacked = n.op == "MatMul" && args.iter().flatten().any(|t| t.dims.len() > 2);
            let name = n.outputs.first().filter(|s| !s.is_empty());
            let name = name.ok_or_else(|| bad(&n.at(), "the node has no output"))?;
            // (and arithmetic of whole numbers)
            let whole = matches!(n.op.as_str(), "Add" | "Sub" | "Mul" | "Div" | "ReduceSum" | "CumSum") && args.iter().flatten().all(|t| t.dtype == Dtype::I64);
            let stacked = stacked || whole;
            let outs = if DENSE_OPS.contains(&n.op.as_str()) && !stacked { vec![eval(n, &args)?] } else { crate::opgraph::eval_single(n, &args, self.opset)? };
            // a result beyond 32 bits: whether it may be is known to the graph of operators only
            if whole && self.has_int32 && outs.iter().any(|t| t.data.iter().any(|&x| x as i64 as i32 as f64 != x)) {
                return Err(SplitError::unsupported_dtype("INT32", n.at()));
            }
            // one tensor per named output, in the node's order
            let names = core::iter::once(name).chain(n.outputs[1..].iter().filter(|s| !s.is_empty()));
            for (name, mut out) in names.zip(outs) {
                if out.dtype == Dtype::F32 {
                    for v in &mut out.data {
                        *v = f64::from(*v as f32);
                    }
                }
                out.name = name.clone();
                values.insert(name.as_str(), out);
            }
        }
        let mut result = Vec::with_capacity(self.outputs.len());
        for name in &self.outputs {
            let t = values.get(name.as_str());
            result.push(t.cloned().ok_or_else(|| bad("outputs", format!("the output {name} was not computed")))?);
        }
        Ok(result)
    }
}

fn arg<'a>(n: &Node, args: &[Option<&'a Tensor>], k: usize) -> SplitResult<&'a Tensor> {
    args.get(k).copied().flatten().ok_or_else(|| bad(&n.at(), format!("input {k} is missing")))
}

fn float_arg<'a>(n: &Node, args: &[Option<&'a Tensor>], k: usize) -> SplitResult<&'a Tensor> {
    let t = arg(n, args, k)?;
    if t.dtype == Dtype::I64 {
        return Err(SplitError::unsupported_dtype("INT64", n.at()));
    }
    Ok(t)
}

fn same_type(n: &Node, a: &Tensor, b: &Tensor) -> SplitResult<Dtype> {
    if a.dtype != b.dtype {
        return Err(bad(&n.at(), format!("its inputs have different types ({:?} and {:?})", a.dtype, b.dtype)));
    }
    Ok(a.dtype)
}

/// The shape two shapes broadcast to (aligned at the last dimension; a dimension of 1 stretches).
fn broadcast_shape(n: &Node, a: &[usize], b: &[usize]) -> SplitResult<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0; rank];
    for k in 0..rank {
        let da = if k + a.len() >= rank { a[k + a.len() - rank] } else { 1 };
        let db = if k + b.len() >= rank { b[k + b.len() - rank] } else { 1 };
        out[k] = match (da, db) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => return Err(bad(&n.at(), format!("shapes {a:?} and {b:?} do not broadcast"))),
        };
    }
    Ok(out)
}

/// For every element of the broadcast shape `out`, the index of the element of a tensor of shape `dims` it reads.
fn broadcast_index(dims: &[usize], out: &[usize]) -> Vec<usize> {
    let total: usize = out.iter().product();
    let offset = out.len() - dims.len();
    let mut strides = vec![0usize; dims.len()];
    let mut s = 1;
    for k in (0..dims.len()).rev() {
        strides[k] = s;
        s *= dims[k];
    }
    let mut index = Vec::with_capacity(total);
    let mut counter = vec![0usize; out.len()];
    for _ in 0..total {
        let mut i = 0;
        for k in 0..dims.len() {
            if dims[k] != 1 {
                i += counter[k + offset] * strides[k];
            }
        }
        index.push(i);
        for k in (0..out.len()).rev() {
            counter[k] += 1;
            if counter[k] < out[k] {
                break;
            }
            counter[k] = 0;
        }
    }
    index
}

/// The number format of a tensor type (a tensor of whole numbers is never computed with).
fn format_of(dtype: Dtype) -> Format {
    match dtype {
        Dtype::F32 => Format::F32,
        _ => Format::F64,
    }
}

fn binary(n: &Node, args: &[Option<&Tensor>], f: impl Fn(Format, f64, f64) -> f64) -> SplitResult<Tensor> {
    let (a, b) = (float_arg(n, args, 0)?, float_arg(n, args, 1)?);
    let dtype = same_type(n, a, b)?;
    let dims = broadcast_shape(n, &a.dims, &b.dims)?;
    let (ia, ib) = (broadcast_index(&a.dims, &dims), broadcast_index(&b.dims, &dims));
    let fmt = format_of(dtype);
    let data = ia.iter().zip(&ib).map(|(&i, &j)| f(fmt, a.data[i], b.data[j])).collect();
    Tensor::new(dtype, dims, data)
}

fn unary(n: &Node, args: &[Option<&Tensor>], f: impl Fn(Format, f64) -> f64) -> SplitResult<Tensor> {
    let a = float_arg(n, args, 0)?;
    let fmt = format_of(a.dtype);
    Tensor::new(a.dtype, a.dims.clone(), a.data.iter().map(|&x| f(fmt, x)).collect())
}

/// `a` (rows × inner) times `b` (inner × cols), each sum in increasing index order.
fn multiply(fmt: Format, a: &[f64], b: &[f64], rows: usize, inner: usize, cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            let mut sum = 0.0;
            for k in 0..inner {
                sum = fmt.add(sum, fmt.mul(a[i * inner + k], b[k * cols + j]));
            }
            out.push(sum);
        }
    }
    out
}

fn transpose(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(data.len());
    for j in 0..cols {
        for i in 0..rows {
            out.push(data[i * cols + j]);
        }
    }
    out
}

fn matmul(n: &Node, args: &[Option<&Tensor>]) -> SplitResult<Tensor> {
    let (a, b) = (float_arg(n, args, 0)?, float_arg(n, args, 1)?);
    let dtype = same_type(n, a, b)?;
    // a vector on the left is a row, on the right a column; that dimension is dropped from the result
    let (ra, ia) = match a.dims[..] {
        [k] => (1, k),
        [r, k] => (r, k),
        _ => return Err(bad(&n.at(), format!("MatMul of a tensor of shape {:?}: one or two dimensions only", a.dims))),
    };
    let (ib, cb) = match b.dims[..] {
        [k] => (k, 1),
        [k, c] => (k, c),
        _ => return Err(bad(&n.at(), format!("MatMul of a tensor of shape {:?}: one or two dimensions only", b.dims))),
    };
    if ia != ib {
        return Err(bad(&n.at(), format!("shapes {:?} and {:?} cannot be multiplied", a.dims, b.dims)));
    }
    let mut dims = Vec::new();
    if a.dims.len() == 2 {
        dims.push(ra);
    }
    if b.dims.len() == 2 {
        dims.push(cb);
    }
    Tensor::new(dtype, dims, multiply(format_of(dtype), &a.data, &b.data, ra, ia, cb))
}

fn gemm(n: &Node, args: &[Option<&Tensor>]) -> SplitResult<Tensor> {
    let (a, b) = (float_arg(n, args, 0)?, float_arg(n, args, 1)?);
    let dtype = same_type(n, a, b)?;
    let (alpha, beta) = (n.float("alpha", 1.0)?, n.float("beta", 1.0)?);
    let (&[ar, ac], &[br, bc]) = (&a.dims[..], &b.dims[..]) else {
        return Err(bad(&n.at(), format!("Gemm of shapes {:?} and {:?}: two dimensions each", a.dims, b.dims)));
    };
    let (am, rows, inner) = if n.int("transA", 0)? != 0 { (transpose(&a.data, ar, ac), ac, ar) } else { (a.data.clone(), ar, ac) };
    let (bm, inner_b, cols) = if n.int("transB", 0)? != 0 { (transpose(&b.data, br, bc), bc, br) } else { (b.data.clone(), br, bc) };
    if inner != inner_b {
        return Err(bad(&n.at(), format!("shapes {:?} and {:?} cannot be multiplied", a.dims, b.dims)));
    }
    let fmt = format_of(dtype);
    let (alpha, beta) = (fmt.round(alpha), fmt.round(beta));
    let mut data = multiply(fmt, &am, &bm, rows, inner, cols);
    for v in &mut data {
        *v = fmt.mul(*v, alpha);
    }
    let dims = vec![rows, cols];
    if let Some(c) = args.get(2).copied().flatten() {
        if c.dtype != dtype {
            return Err(bad(&n.at(), "its third input has another type"));
        }
        if broadcast_shape(n, &c.dims, &dims)? != dims {
            return Err(bad(&n.at(), format!("its third input of shape {:?} does not broadcast to {dims:?}", c.dims)));
        }
        for (v, &i) in data.iter_mut().zip(&broadcast_index(&c.dims, &dims)) {
            *v = fmt.add(*v, fmt.mul(beta, c.data[i]));
        }
    }
    Tensor::new(dtype, dims, data)
}

fn scalar(n: &Node, t: &Tensor, what: &str) -> SplitResult<f64> {
    if t.data.len() != 1 {
        return Err(bad(&n.at(), format!("{what} must be one number")));
    }
    Ok(t.data[0])
}

fn clip(n: &Node, args: &[Option<&Tensor>]) -> SplitResult<Tensor> {
    let mut lo = n.float("min", f64::NEG_INFINITY)?;
    let mut hi = n.float("max", f64::INFINITY)?;
    if let Some(t) = args.get(1).copied().flatten() {
        lo = scalar(n, t, "the lower limit")?;
    }
    if let Some(t) = args.get(2).copied().flatten() {
        hi = scalar(n, t, "the upper limit")?;
    }
    // as ONNX defines it: min(max(x, lo), hi)
    unary(n, args, |_, x| if x < lo { lo.min(hi) } else if x > hi { hi } else { x })
}

fn reshape(n: &Node, args: &[Option<&Tensor>]) -> SplitResult<Tensor> {
    let (a, shape) = (arg(n, args, 0)?, arg(n, args, 1)?);
    if shape.dtype != Dtype::I64 {
        return Err(bad(&n.at(), "the target shape must be a tensor of whole numbers"));
    }
    let allow_zero = n.int("allowzero", 0)? != 0;
    let total = a.data.len();
    let mut dims = Vec::with_capacity(shape.data.len());
    let (mut known, mut infer) = (1usize, None);
    for (k, &d) in shape.data.iter().enumerate() {
        let d = d as i64;
        let v = match d {
            -1 if infer.is_none() => {
                infer = Some(k);
                1
            }
            0 if !allow_zero => *a.dims.get(k).ok_or_else(|| bad(&n.at(), "a 0 in the target shape has no dimension to copy"))?,
            d if d >= 0 => d as usize,
            _ => return Err(bad(&n.at(), format!("target shape {:?}", shape.data))),
        };
        dims.push(v);
        if infer != Some(k) {
            known *= v;
        }
    }
    if let Some(k) = infer {
        if known == 0 || total % known != 0 {
            return Err(bad(&n.at(), format!("{total} elements do not fit the target shape {:?}", shape.data)));
        }
        dims[k] = total / known;
    }
    Tensor::new(a.dtype, dims, a.data.clone()).map_err(|_| bad(&n.at(), format!("{total} elements do not fit the target shape {:?}", shape.data)))
}

fn flatten(n: &Node, args: &[Option<&Tensor>]) -> SplitResult<Tensor> {
    let a = arg(n, args, 0)?;
    let rank = a.dims.len() as i64;
    let axis = n.int("axis", 1)?;
    let axis = if axis < 0 { axis + rank } else { axis };
    if axis < 0 || axis > rank {
        return Err(bad(&n.at(), format!("axis {axis} for a tensor of {rank} dimensions")));
    }
    let first: usize = a.dims[..axis as usize].iter().product();
    let second: usize = a.dims[axis as usize..].iter().product();
    Tensor::new(a.dtype, vec![first, second], a.data.clone())
}

fn constant(n: &Node) -> SplitResult<Tensor> {
    match (n.attrs.get("value"), n.attrs.get("value_float"), n.attrs.get("value_floats"), n.attrs.get("value_int"), n.attrs.get("value_ints")) {
        (Some(Attr::Tensor(t)), None, None, None, None) => Ok(t.clone()),
        (None, Some(Attr::Float(v)), None, None, None) => Tensor::new(Dtype::F32, vec![], vec![*v]),
        (None, None, Some(Attr::Floats(v)), None, None) => Tensor::new(Dtype::F32, vec![v.len()], v.clone()),
        (None, None, None, Some(Attr::Int(v)), None) => Tensor::new(Dtype::I64, vec![], vec![*v as f64]),
        (None, None, None, None, Some(Attr::Ints(v))) => Tensor::new(Dtype::I64, vec![v.len()], v.iter().map(|&x| x as f64).collect()),
        _ => Err(bad(&n.at(), "a Constant must have exactly one of value, value_float, value_floats, value_int, value_ints")),
    }
}

/// The operators [`eval`] evaluates.
const DENSE_OPS: [&str; 16] = ["Add", "Clip", "Constant", "Div", "Elu", "Flatten", "Gemm", "Identity", "LeakyRelu", "MatMul", "Mul", "Relu", "Reshape", "Sigmoid", "Sub", "Tanh"];

fn eval(n: &Node, args: &[Option<&Tensor>]) -> SplitResult<Tensor> {
    match n.op.as_str() {
        "Add" => binary(n, args, |f, a, b| f.add(a, b)),
        "Sub" => binary(n, args, |f, a, b| f.sub(a, b)),
        "Mul" => binary(n, args, |f, a, b| f.mul(a, b)),
        "Div" => binary(n, args, |f, a, b| f.div(a, b)),
        "MatMul" => matmul(n, args),
        "Gemm" => gemm(n, args),
        "Relu" => unary(n, args, |_, x| if x > 0.0 { x } else if x.is_nan() { x } else { 0.0 }),
        "Tanh" => unary(n, args, |f, x| f.tanh(x)),
        "Sigmoid" => unary(n, args, |f, x| f.sigmoid(x)),
        "Elu" => {
            let alpha = n.float("alpha", 1.0)?;
            unary(n, args, |f, x| if x < 0.0 { f.mul(f.round(alpha), f.sub(f.exp(x), 1.0)) } else { x })
        }
        "LeakyRelu" => {
            let alpha = n.float("alpha", 0.01)?;
            unary(n, args, |f, x| if x < 0.0 { f.mul(f.round(alpha), x) } else { x })
        }
        "Clip" => clip(n, args),
        "Identity" => arg(n, args, 0).cloned(),
        "Constant" => constant(n),
        "Flatten" => flatten(n, args),
        "Reshape" => reshape(n, args),
        // Model::from_bytes has refused every other operator
        other => Err(bad(&n.at(), format!("operator {other} cannot be run"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorCode;

    // a small writer of the wire format, for the tests only
    fn varint(mut v: u64, out: &mut Vec<u8>) {
        while v >= 0x80 {
            out.push((v as u8 & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn bytes_field(number: u64, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint(number << 3 | 2, &mut out);
        varint(body.len() as u64, &mut out);
        out.extend_from_slice(body);
        out
    }
    fn int_field(number: u64, v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        varint(number << 3, &mut out);
        varint(v, &mut out);
        out
    }
    fn tensor_f32(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            t.extend(int_field(1, d));
        }
        t.extend(int_field(2, 1));
        t.extend(bytes_field(8, name.as_bytes()));
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        t.extend(bytes_field(9, &raw));
        t
    }
    fn float_attr(name: &str, v: f32) -> Vec<u8> {
        let mut a = bytes_field(1, name.as_bytes());
        varint(2 << 3 | 5, &mut a);
        a.extend(v.to_le_bytes());
        a.extend(int_field(20, 1));
        a
    }
    fn int_attr(name: &str, v: u64) -> Vec<u8> {
        let mut a = bytes_field(1, name.as_bytes());
        a.extend(int_field(3, v));
        a.extend(int_field(20, 2));
        a
    }
    fn node_bytes(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            n.extend(bytes_field(1, i.as_bytes()));
        }
        n.extend(bytes_field(2, output.as_bytes()));
        n.extend(bytes_field(3, format!("{op}_{output}").as_bytes()));
        n.extend(bytes_field(4, op.as_bytes()));
        for a in attrs {
            n.extend(bytes_field(5, a));
        }
        n
    }
    fn model(nodes: &[Vec<u8>], initializers: &[Vec<u8>], inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
        let mut g = Vec::new();
        for n in nodes {
            g.extend(bytes_field(1, n));
        }
        for t in initializers {
            g.extend(bytes_field(5, t));
        }
        // a value of 32-bit floating point with one fixed dimension (the evaluator takes shapes from the tensors)
        let value = |name: &str| {
            let dim = bytes_field(1, &int_field(1, 1));
            let mut tensor = int_field(1, 1);
            tensor.extend(bytes_field(2, &dim));
            let mut v = bytes_field(1, name.as_bytes());
            v.extend(bytes_field(2, &bytes_field(1, &tensor)));
            v
        };
        for i in inputs {
            g.extend(bytes_field(11, &value(i)));
        }
        for o in outputs {
            g.extend(bytes_field(12, &value(o)));
        }
        let mut m = bytes_field(7, &g);
        m.extend(bytes_field(8, &int_field(2, 17))); // opset 17 of the default domain
        m
    }
    fn f32s(dims: &[usize], values: &[f32]) -> Tensor {
        Tensor::new(Dtype::F32, dims.to_vec(), values.iter().map(|&v| f64::from(v)).collect()).unwrap()
    }

    #[test]
    fn a_tensor_file_is_read() {
        let t = Tensor::from_bytes(&tensor_f32("x", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.5])).unwrap();
        assert_eq!((t.name.as_str(), t.dtype, &t.dims[..]), ("x", Dtype::F32, &[2usize, 3][..]));
        assert_eq!(t.data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.5]);
        // a type that is not read (8: texts)
        let mut bad_type = int_field(1, 1);
        bad_type.extend(int_field(2, 8));
        assert_eq!(Tensor::from_bytes(&bad_type).unwrap_err().code, ErrorCode::UnsupportedDtype);
        // whole numbers of 32 bits and truth values are read as whole numbers, from raw bytes or from the list
        let whole = |data_type: u64, payload: Vec<u8>| {
            let mut t = int_field(1, 3);
            t.extend(int_field(2, data_type));
            t.extend(payload);
            Tensor::from_bytes(&t).unwrap()
        };
        let raw32: Vec<u8> = [7i32, -2, 100_000].iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = whole(6, bytes_field(9, &raw32));
        assert_eq!((t.dtype, t.data.clone()), (Dtype::I64, vec![7.0, -2.0, 100_000.0]));
        let t = whole(9, bytes_field(9, &[1, 0, 1]));
        assert_eq!((t.dtype, t.data.clone()), (Dtype::I64, vec![1.0, 0.0, 1.0]));
        // the list form: one varint per value, a negative INT32 as its 64-bit two's complement
        let mut list = Vec::new();
        for v in [7i64, -2, 100_000] {
            list.extend(int_field(5, v as u64));
        }
        assert_eq!(whole(6, list).data, [7.0, -2.0, 100_000.0]);
        let mut truth = Vec::new();
        for v in [0u64, 1, 1] {
            truth.extend(int_field(5, v));
        }
        assert_eq!(whole(9, truth).data, [0.0, 1.0, 1.0]);
        // and written back they are whole numbers of 64 bits with the same values
        assert_eq!(Tensor::from_bytes(&whole(9, bytes_field(9, &[1, 0, 1])).to_bytes()).unwrap().data, [1.0, 0.0, 1.0]);
        // fewer values than the shape
        assert_eq!(Tensor::from_bytes(&tensor_f32("x", &[4], &[1.0])).unwrap_err().code, ErrorCode::BadInput);
    }

    #[test]
    fn a_dense_layer_with_tanh_is_computed_in_order() {
        // y = tanh(x W^T + b): Gemm with transB, weights 2 x 3
        let w = tensor_f32("w", &[2, 3], &[0.5, -1.0, 2.0, 1.5, 0.25, -0.75]);
        let b = tensor_f32("b", &[2], &[0.1, -0.2]);
        let m = Model::from_bytes(&model(
            &[node_bytes("Gemm", &["x", "w", "b"], "h", &[int_attr("transB", 1)]), node_bytes("Tanh", &["h"], "y", &[])],
            &[w, b],
            &["x", "w", "b"],
            &["y"],
        ))
        .unwrap();
        assert_eq!(m.inputs, ["x"]);
        let x = [1.0f32, 2.0, 3.0];
        let out = m.run(&[f32s(&[1, 3], &x)]).unwrap();
        // the same computation written in f32: the sum in order, alpha and beta of 1, Dyne's tanh rounded to 32 bits
        let row = |w: [f32; 3], b: f32| {
            let mut s = 0.0f32;
            for k in 0..3 {
                s += x[k] * w[k];
            }
            let h = s * 1.0 + 1.0 * b;
            f64::from(crate::num::tanh(f64::from(h)) as f32)
        };
        assert_eq!(out[0].dims, [1, 2]);
        assert_eq!(out[0].data, [row([0.5, -1.0, 2.0], 0.1), row([1.5, 0.25, -0.75], -0.2)]);
    }

    #[test]
    fn the_plain_forms_of_the_operators() {
        let run1 = |op: &str, attrs: &[Vec<u8>], a: Tensor, b: Option<Tensor>| {
            let names: Vec<&str> = if b.is_some() { vec!["a", "b"] } else { vec!["a"] };
            let m = Model::from_bytes(&model(&[node_bytes(op, &names, "y", attrs)], &[], &names, &["y"])).unwrap();
            let mut inputs = vec![a];
            inputs.extend(b);
            m.run(&inputs).unwrap().remove(0)
        };
        // broadcasting: a row added to every row, and a column to every column
        let y = run1("Add", &[], f32s(&[2, 3], &[1., 2., 3., 4., 5., 6.]), Some(f32s(&[3], &[10., 20., 30.])));
        assert_eq!(y.data, [11., 22., 33., 14., 25., 36.]);
        let y = run1("Add", &[], f32s(&[2, 1], &[1., 2.]), Some(f32s(&[1, 3], &[10., 20., 30.])));
        assert_eq!((y.dims.clone(), y.data), (vec![2, 3], vec![11., 21., 31., 12., 22., 32.]));
        assert_eq!(run1("Sub", &[], f32s(&[2], &[5., 1.]), Some(f32s(&[], &[2.]))).data, [3., -1.]);
        assert_eq!(run1("Mul", &[], f32s(&[2], &[5., 1.]), Some(f32s(&[2], &[2., 4.]))).data, [10., 4.]);
        assert_eq!(run1("Div", &[], f32s(&[2], &[5., 1.]), Some(f32s(&[2], &[2., 4.]))).data, [2.5, 0.25]);
        // matrices and vectors
        let y = run1("MatMul", &[], f32s(&[2, 2], &[1., 2., 3., 4.]), Some(f32s(&[2, 2], &[5., 6., 7., 8.])));
        assert_eq!(y.data, [19., 22., 43., 50.]);
        let y = run1("MatMul", &[], f32s(&[2], &[1., 2.]), Some(f32s(&[2, 2], &[5., 6., 7., 8.])));
        assert_eq!((y.dims.clone(), y.data), (vec![2], vec![19., 22.]));
        let y = run1("MatMul", &[], f32s(&[2], &[1., 2.]), Some(f32s(&[2], &[5., 6.])));
        assert_eq!((y.dims.clone(), y.data), (vec![], vec![17.]));
        // Gemm: alpha, transA, no third input
        let y = run1(
            "Gemm",
            &[float_attr("alpha", 0.5), int_attr("transA", 1)],
            f32s(&[2, 1], &[2., 4.]),
            Some(f32s(&[2, 2], &[1., 2., 3., 4.])),
        );
        assert_eq!((y.dims.clone(), y.data), (vec![1, 2], vec![7., 10.]));
        // element by element
        assert_eq!(run1("Relu", &[], f32s(&[3], &[-1., 0., 2.]), None).data, [0., 0., 2.]);
        assert_eq!(run1("Sigmoid", &[], f32s(&[1], &[0.]), None).data, [0.5]);
        assert_eq!(run1("LeakyRelu", &[], f32s(&[2], &[-1., 2.]), None).data, [f64::from(-0.01f64 as f32), 2.]);
        assert_eq!(run1("Elu", &[], f32s(&[2], &[0., 2.]), None).data, [0., 2.]);
        assert_eq!(run1("Clip", &[float_attr("min", -1.0), float_attr("max", 1.0)], f32s(&[3], &[-3., 0.5, 3.]), None).data, [-1., 0.5, 1.]);
        assert_eq!(run1("Flatten", &[], f32s(&[2, 1, 2], &[1., 2., 3., 4.]), None).dims, [2, 2]);
        assert_eq!(run1("Identity", &[], f32s(&[2], &[1., 2.]), None).data, [1., 2.]);
    }

    #[test]
    fn what_cannot_be_run_stops_with_a_code() {
        // an unsupported operator: the same error as the check of operators
        let e = Model::from_bytes(&model(&[node_bytes("Loop", &["x"], "y", &[])], &[], &["x"], &["y"])).unwrap_err();
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        // shapes that do not fit
        let m = Model::from_bytes(&model(&[node_bytes("Add", &["a", "b"], "y", &[])], &[], &["a", "b"], &["y"])).unwrap();
        let e = m.run(&[f32s(&[2], &[1., 2.]), f32s(&[3], &[1., 2., 3.])]).unwrap_err();
        assert_eq!(e.code, ErrorCode::BadInput);
        // the wrong number of inputs
        assert_eq!(m.run(&[f32s(&[2], &[1., 2.])]).unwrap_err().code, ErrorCode::BadInput);
        // a matrix product of stacked matrices is run (as attention needs it); inner sizes that differ are not
        let m = Model::from_bytes(&model(&[node_bytes("MatMul", &["a", "b"], "y", &[])], &[], &["a", "b"], &["y"])).unwrap();
        let t = f32s(&[2, 1, 2], &[1., 2., 3., 4.]);
        let y = m.run(&[t.clone(), f32s(&[2, 2, 1], &[1., 1., 2., 2.])]).unwrap();
        assert_eq!((y[0].dims.clone(), y[0].data.clone()), (vec![2, 1, 1], vec![3., 14.]));
        assert_eq!(m.run(&[t.clone(), t]).unwrap_err().code, ErrorCode::BadInput);
    }

    #[test]
    fn the_relative_difference() {
        let a = f32s(&[2], &[1.0, 100.0]);
        let b = f32s(&[2], &[1.0, 101.0]);
        assert!((a.max_relative_difference(&b, 1e-30).unwrap() - 1.0 / 101.0).abs() < 1e-12);
        assert_eq!(a.max_relative_difference(&f32s(&[1, 2], &[1.0, 100.0]), 1e-30), None);
    }
}
