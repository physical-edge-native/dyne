//! Which operators an ONNX model uses, and whether Dyne supports them (issue #561).
//!
//! [`scan`] reads only the list of nodes of an ONNX file: every node's operator, its domain and its name, in the
//! order of the graph (and inside the sub-graphs that a node carries as attributes, such as the branches of `If`).
//! The weights are not read: the reader walks the file's fields and seeks past everything else, so the memory it
//! uses does not grow with the size of the model. [`check_supported`] stops with `E_UNSUPPORTED_OP` if the model
//! uses any operator outside [`SUPPORTED_OPS`], listing every such operator with its count and the first node that
//! uses it.
//!
//! An ONNX file is a Protocol Buffers message. The reader knows the wire format and the few field numbers it needs
//! (`ModelProto.graph` = 7, `GraphProto.node` = 1, `NodeProto`: `output` = 2, `name` = 3, `op_type` = 4,
//! `attribute` = 5, `domain` = 7; `AttributeProto`: `g` = 6, `graphs` = 11), from `onnx.proto` of the ONNX
//! project. It adds no dependency.
//!
//! [`Coverage::require_model_supported`] also checks what else a model declares: the version of the operator set
//! (`E_UNSUPPORTED_OPSET` outside [`OPSET_MIN`]..=[`OPSET_MAX`]), the data types of its inputs, outputs and
//! constants (`E_UNSUPPORTED_DTYPE`), and the shapes of its inputs (`E_DYNAMIC_SHAPE`).
//!
//! Supported means: a model with the operator can be split and run, for inference and for training, by code of
//! Dyne's own ([`crate::opgraph`]). `scripts/onnx_import.py`, which turns a chain of dense layers into a `.dynm`
//! file, takes fewer operators, and some only in some positions (`Clip` only at the output).
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::BTreeMap;
use std::io::{BufReader, Read, Seek};
use std::string::{String, ToString};
use std::vec::Vec;

use crate::error::{SplitError, SplitResult, UnsupportedOp};

/// The ONNX operators (default domain) that Dyne reads, splits and runs, sorted: the dense layers and
/// activations that [`crate::dense`] and `scripts/onnx_import.py` take, and the operators of [`crate::opgraph`]
/// (convolution, pooling, normalisation, attention, graph networks, the operators that move elements).
pub const SUPPORTED_OPS: &[&str] = &[
    "Add", "And", "AveragePool", "BatchNormalization", "Cast", "Clip", "Concat", "Constant", "ConstantOfShape",
    "Conv", "ConvTranspose", "Cos", "CumSum", "Div", "Einsum", "Elu", "Equal", "Erf", "Exp", "Expand", "Flatten",
    "Gather", "Gelu", "Gemm", "GlobalAveragePool", "Greater", "GreaterOrEqual", "Identity", "IsNaN",
    "LayerNormalization", "LeakyRelu", "LessOrEqual", "MatMul", "Max", "MaxPool", "Min", "Mish", "Mul", "Neg", "Pow",
    "Range", "Reciprocal", "ReduceMean", "ReduceMin", "ReduceSum", "ReduceSumSquare", "Relu", "Reshape", "Resize",
    "ScatterND", "Shape", "Sigmoid", "Sin", "Slice", "Softmax", "Softplus", "Split", "Sqrt", "Squeeze", "Sub", "Tan", "Tanh",
    "Transpose", "Unsqueeze", "Where",
];

/// The oldest supported version of the default operator set. Version 7 is the first in which `Add`, `Sub`, `Mul`,
/// `Div` and `Gemm` broadcast shapes the way they do today; older versions used attributes that are not read.
pub const OPSET_MIN: i64 = 7;
/// The newest supported version: the newest one whose definitions of the supported operators were checked against
/// the ONNX project's test data for single nodes (`scripts/onnx_node_check.py`).
pub const OPSET_MAX: i64 = 29;

/// ONNX's numbers of the supported element types: 32-bit and 64-bit floating point, and 64-bit integers (the
/// target shape of `Reshape`).
const TYPE_F32: u64 = 1;
const TYPE_I64: u64 = 7;
const TYPE_F64: u64 = 11;

/// A value the model declares (an input or an output): its name, its element type (ONNX's number; 0 if the model
/// gives none) and its shape: `None` if the model gives no shape, else one entry per dimension, `None` for a
/// dimension that is not a fixed number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueInfo {
    pub name: String,
    pub elem_type: u64,
    pub shape: Option<Vec<Option<u64>>>,
}

/// The one table of operators: `(name, inference, training)`, sorted by name, default domain. `inference`: a
/// model using the operator can be read, split and run. `training`: its backward computation exists too, so a
/// model using it can be trained. An operator that is not in the table is unsupported. A new operator is added
/// here (and, while it exists, to [`SUPPORTED_OPS`], which lists the names with `inference`).
///
/// A dense network with a `Clip` at its output ([`crate::train`]) is not trained; a model of operators
/// ([`crate::oprun`]) is, with a gradient of 0 outside the limits.
pub const OPERATORS: &[(&str, bool, bool)] = &[
    ("Add", true, true),
    ("And", true, true),
    ("AveragePool", true, true),
    ("BatchNormalization", true, true),
    ("Cast", true, true),
    ("Clip", true, true),
    ("Concat", true, true),
    ("Constant", true, true),
    ("ConstantOfShape", true, true),
    ("Conv", true, true),
    ("ConvTranspose", true, true),
    ("Cos", true, true),
    ("CumSum", true, true),
    ("Div", true, true),
    ("Einsum", true, true),
    ("Elu", true, true),
    ("Equal", true, true),
    ("Erf", true, true),
    ("Exp", true, true),
    ("Expand", true, true),
    ("Flatten", true, true),
    ("Gather", true, true),
    ("Gelu", true, true),
    ("Gemm", true, true),
    ("GlobalAveragePool", true, true),
    ("Greater", true, true),
    ("GreaterOrEqual", true, true),
    ("Identity", true, true),
    ("IsNaN", true, true),
    ("LayerNormalization", true, true),
    ("LeakyRelu", true, true),
    ("LessOrEqual", true, true),
    ("MatMul", true, true),
    ("Max", true, true),
    ("MaxPool", true, true),
    ("Min", true, true),
    ("Mish", true, true),
    ("Mul", true, true),
    ("Neg", true, true),
    ("Pow", true, true),
    ("Range", true, true),
    ("Reciprocal", true, true),
    ("ReduceMean", true, true),
    ("ReduceMin", true, true),
    ("ReduceSum", true, true),
    ("ReduceSumSquare", true, true),
    ("Relu", true, true),
    ("Reshape", true, true),
    ("Resize", true, true),
    ("ScatterND", true, true),
    ("Shape", true, true),
    ("Sigmoid", true, true),
    ("Sin", true, true),
    ("Slice", true, true),
    ("Softmax", true, true),
    ("Softplus", true, true),
    ("Split", true, true),
    ("Sqrt", true, true),
    ("Squeeze", true, true),
    ("Sub", true, true),
    ("Tan", true, true),
    ("Tanh", true, true),
    ("Transpose", true, true),
    ("Unsqueeze", true, true),
    ("Where", true, true),
];

fn entry(domain: &str, op: &str) -> Option<&'static (&'static str, bool, bool)> {
    if !(domain.is_empty() || domain == "ai.onnx") {
        return None;
    }
    OPERATORS.binary_search_by(|e| e.0.cmp(op)).ok().map(|k| &OPERATORS[k])
}

/// Whether a model using `op` of `domain` can be trained: the operator is supported and has a backward
/// computation.
pub fn is_trainable(domain: &str, op: &str) -> bool {
    entry(domain, op).is_some_and(|e| e.1 && e.2)
}

/// Whether `op` of `domain` is supported. The default domain is written `""` or `ai.onnx`.
pub fn is_supported(domain: &str, op: &str) -> bool {
    entry(domain, op).is_some_and(|e| e.1)
}

/// The operators that are taken apart into operators of [`OPERATORS`] when a model is read, sorted. The
/// single-device reference of a model that uses one is the graph after that. They are also in [`OPERATORS`]:
/// a model that uses one runs and trains ([`crate::opgraph`] takes them apart as ONNX defines them).
pub const DECOMPOSED: &[&str] = &["Gelu", "LayerNormalization", "Mish", "ReduceSumSquare"];

/// Operators of the default domain that cannot be handed to ONNX Runtime as a unit of a split: they hold
/// sub-graphs or values that are not tensors.
const NOT_A_TENSOR_OPERATOR: &[&str] = &["If", "Loop", "Scan", "SequenceMap"];

/// How Dyne treats an operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Status {
    /// Dyne's own implementation, forward and backward: split bit-exactly, and trained.
    OwnTraining,
    /// Dyne's own implementation of the forward computation only.
    OwnInference,
    /// Taken apart into operators Dyne implements when the model is read ([`DECOMPOSED`]).
    Decomposed,
    /// No implementation of Dyne's own: run by ONNX Runtime as a unit that is not cut ([`crate::fallback`]),
    /// within a tolerance, not trained.
    Fallback,
    /// Not run at all: an operator of another domain than ONNX's default one, or one that holds sub-graphs or
    /// sequences.
    Impossible,
}

impl Status {
    /// The word `dyne onnx-coverage` prints.
    pub const fn name(self) -> &'static str {
        match self {
            Status::OwnTraining => "own (training)",
            Status::OwnInference => "own (inference)",
            Status::Decomposed => "decomposed",
            Status::Fallback => "fallback",
            Status::Impossible => "impossible",
        }
    }
}

impl Status {
    /// The same as one word without blanks, for a column of a table: `own_training`, `own_inference`,
    /// `decomposed`, `fallback`, `impossible`.
    pub const fn word(self) -> &'static str {
        match self {
            Status::OwnTraining => "own_training",
            Status::OwnInference => "own_inference",
            Status::Decomposed => "decomposed",
            Status::Fallback => "fallback",
            Status::Impossible => "impossible",
        }
    }
}

/// The status of `op` of `domain` (the default domain is written `""` or `ai.onnx`).
pub fn status(domain: &str, op: &str) -> Status {
    let default_domain = domain.is_empty() || domain == "ai.onnx";
    match entry(domain, op) {
        _ if default_domain && DECOMPOSED.contains(&op) => Status::Decomposed,
        Some(e) if e.1 && e.2 => Status::OwnTraining,
        Some(e) if e.1 => Status::OwnInference,
        _ if default_domain && !NOT_A_TENSOR_OPERATOR.contains(&op) && !op.starts_with("Sequence") && !op.starts_with("Optional") => Status::Fallback,
        _ => Status::Impossible,
    }
}

/// One operator of a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpUse {
    /// The operator's name; with its domain in front (`domain::Op`) when that is not the default one.
    pub op: String,
    /// How many nodes use it.
    pub count: u64,
    /// The name of the first node that uses it, in the order of the graph (empty if that node has no name).
    pub first_node: String,
    /// The position of that node: the count of nodes before it, sub-graphs included, in the order they are read.
    pub first_node_index: u64,
    /// Whether Dyne supports it: a model using it can be read, split and run (inference).
    pub supported: bool,
    /// Whether a model using it can also be trained (its backward computation exists).
    pub training: bool,
    /// How Dyne treats it ([`status`]).
    pub status: Status,
}

/// The operators of a model, sorted by name.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Coverage {
    pub ops: Vec<OpUse>,
    /// The number of nodes read.
    pub nodes: u64,
    /// The version of the default operator set the model declares (`None`: it declares none, which ONNX reads as
    /// version 1).
    pub opset: Option<i64>,
    /// The model's inputs that have no constant value, and its outputs, in the order of the file.
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
    /// The constants (initializers, and tensors of `Constant` nodes): name and element type, in the order read.
    pub constants: Vec<(String, u64)>,
}

impl Coverage {
    /// The unsupported operators, sorted by name.
    pub fn unsupported(&self) -> Vec<UnsupportedOp> {
        self.ops
            .iter()
            .filter(|o| !o.supported)
            .map(|o| UnsupportedOp {
                op: o.op.clone(),
                count: o.count,
                first_node: o.first_node.clone(),
                first_node_index: o.first_node_index,
            })
            .collect()
    }

    /// `Ok` if every operator is supported, else `E_UNSUPPORTED_OP` with all the unsupported ones.
    pub fn require_supported(&self) -> SplitResult<()> {
        let bad = self.unsupported();
        if bad.is_empty() {
            Ok(())
        } else {
            Err(SplitError::unsupported_op(bad))
        }
    }

    /// How many kinds of operators are supported, and how many kinds the model uses.
    pub fn supported_kinds(&self) -> (usize, usize) {
        (self.ops.iter().filter(|o| o.supported).count(), self.ops.len())
    }

    /// Everything [`check_model`] checks, in this order: every operator supported (`E_UNSUPPORTED_OP`, all listed);
    /// the default operator set's version within [`OPSET_MIN`]..=[`OPSET_MAX`] (`E_UNSUPPORTED_OPSET`); inputs,
    /// outputs and constants of 32-bit or 64-bit floating point, or of 64-bit integers, which only a shape may be
    /// (an operator that computes refuses them when it is run) (`E_UNSUPPORTED_DTYPE`, the first one found); every input with a shape whose dimensions are fixed numbers,
    /// except that the first dimension of an input of two or more dimensions may be left open: it is the batch,
    /// and the supported operators treat the rows of a batch independently (`E_DYNAMIC_SHAPE`, the first input
    /// found).
    pub fn require_model_supported(&self) -> SplitResult<()> {
        self.require_supported()?;
        let version = self.opset.unwrap_or(1);
        if !(OPSET_MIN..=OPSET_MAX).contains(&version) {
            return Err(SplitError::unsupported_opset(version, OPSET_MIN, OPSET_MAX));
        }
        for (what, values) in [("input", &self.inputs), ("output", &self.outputs)] {
            for v in values.iter() {
                // INT32 and BOOL are held as 64-bit whole numbers, as in stored tensors
                if ![TYPE_F32, TYPE_F64, TYPE_I64, 6, 9].contains(&v.elem_type) {
                    return Err(SplitError::unsupported_dtype(crate::onnx_run::onnx_type_name(v.elem_type), std::format!("{what} {}", v.name)));
                }
            }
        }
        for (name, t) in &self.constants {
            // stored whole numbers of the other kinds (INT32, BOOL) are read as 64-bit whole numbers
            if ![TYPE_F32, TYPE_F64, TYPE_I64, 6, 9].contains(t) {
                return Err(SplitError::unsupported_dtype(crate::onnx_run::onnx_type_name(*t), std::format!("constant {name}")));
            }
        }
        for v in &self.inputs {
            let fixed = match &v.shape {
                None => false,
                Some(dims) => dims.iter().enumerate().all(|(k, d)| d.is_some() || (k == 0 && dims.len() >= 2)),
            };
            if !fixed {
                return Err(SplitError::dynamic_shape(v.name.clone()));
            }
        }
        Ok(())
    }

    /// One line per operator, sorted by name: `<op>\t<count>\tinference:<yes|no>\ttraining:<yes|no>`, then a line
    /// `supported for inference: S of K kinds; for training: T of K kinds`.
    pub fn to_text_by_task(&self) -> String {
        let mut out = String::new();
        let yes_no = |b: bool| if b { "yes" } else { "no" };
        for o in &self.ops {
            out.push_str(&std::format!("{}\t{}\tinference:{}\ttraining:{}\n", o.op, o.count, yes_no(o.supported), yes_no(o.training)));
        }
        let (s, k) = self.supported_kinds();
        let t = self.ops.iter().filter(|o| o.training).count();
        out.push_str(&std::format!("supported for inference: {s} of {k} kinds; for training: {t} of {k} kinds\n"));
        out
    }

    /// The operators that stop a model whatever the fallback setting ([`Status::Impossible`]), sorted by name.
    pub fn impossible(&self) -> Vec<UnsupportedOp> {
        self.ops
            .iter()
            .filter(|o| o.status == Status::Impossible)
            .map(|o| UnsupportedOp { op: o.op.clone(), count: o.count, first_node: o.first_node.clone(), first_node_index: o.first_node_index })
            .collect()
    }

    /// One line per operator, sorted by name: `<op>\t<count>\t<supported|unsupported>\t<status>`, the status
    /// being one of `own (inference)`, `own (training)`, `decomposed`, `fallback`, `impossible`; then the last
    /// line of [`Coverage::to_text_by_task`]. The first three columns are those of [`Coverage::to_text`].
    pub fn to_text_by_status(&self) -> String {
        let mut out = String::new();
        for o in &self.ops {
            out.push_str(&std::format!("{}\t{}\t{}\t{}\n", o.op, o.count, if o.supported { "supported" } else { "unsupported" }, o.status.name()));
        }
        let (s, k) = self.supported_kinds();
        let t = self.ops.iter().filter(|o| o.training).count();
        out.push_str(&std::format!("supported for inference: {s} of {k} kinds; for training: {t} of {k} kinds\n"));
        out
    }

    /// One line per operator: `<op>\t<count>\t<supported|unsupported>`, sorted by name.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for o in &self.ops {
            out.push_str(&o.op);
            out.push('\t');
            out.push_str(&o.count.to_string());
            out.push_str(if o.supported { "\tsupported\n" } else { "\tunsupported\n" });
        }
        out
    }
}

/// The longest name the reader keeps (an operator, a domain, a node); a longer one is not a sensible model.
const NAME_MAX: u64 = 1 << 16;
/// How deep sub-graphs may nest.
const DEPTH_MAX: u32 = 64;

/// A reader of the wire format over a file: it seeks past what is not asked for.
pub(crate) struct Reader<R> {
    r: BufReader<R>,
    pub(crate) pos: u64,
}

fn bad(pos: u64, reason: &str) -> SplitError {
    SplitError::bad_input(std::format!("ONNX file, byte {pos}"), reason)
}

impl<R: Read + Seek> Reader<R> {
    pub(crate) fn new(source: R) -> Reader<R> {
        Reader { r: BufReader::new(source), pos: 0 }
    }

    pub(crate) fn byte(&mut self) -> SplitResult<u8> {
        let mut b = [0u8; 1];
        self.r.read_exact(&mut b).map_err(|_| bad(self.pos, "the file ends inside a field"))?;
        self.pos += 1;
        Ok(b[0])
    }

    pub(crate) fn varint(&mut self) -> SplitResult<u64> {
        let start = self.pos;
        let mut value = 0u64;
        for i in 0..10 {
            let b = self.byte()?;
            value |= u64::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(bad(start, "a number is longer than 10 bytes"))
    }

    pub(crate) fn skip(&mut self, n: u64) -> SplitResult<()> {
        let step = i64::try_from(n).map_err(|_| bad(self.pos, "a field is too long"))?;
        self.r.seek_relative(step).map_err(|_| bad(self.pos, "the file ends inside a field"))?;
        self.pos += n;
        Ok(())
    }

    pub(crate) fn text(&mut self, len: u64) -> SplitResult<String> {
        if len > NAME_MAX {
            return Err(bad(self.pos, "a name is longer than 65536 bytes"));
        }
        let mut buf = std::vec![0u8; len as usize];
        self.r.read_exact(&mut buf).map_err(|_| bad(self.pos, "the file ends inside a field"))?;
        self.pos += len;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    /// A small message read whole (a declared value, an operator set id).
    pub(crate) fn small(&mut self, len: u64) -> SplitResult<Vec<u8>> {
        if len > 1 << 20 {
            return Err(bad(self.pos, "a declaration is longer than 1 MiB"));
        }
        let mut buf = std::vec![0u8; len as usize];
        self.r.read_exact(&mut buf).map_err(|_| bad(self.pos, "the file ends inside a field"))?;
        self.pos += len;
        Ok(buf)
    }

    /// The next `len` bytes. The caller has checked the length against what contains it ([`Reader::len`]).
    pub(crate) fn bytes(&mut self, len: u64) -> SplitResult<Vec<u8>> {
        let mut buf = std::vec![0u8; len as usize];
        self.r.read_exact(&mut buf).map_err(|_| bad(self.pos, "the file ends inside a field"))?;
        self.pos += len;
        Ok(buf)
    }

    /// The next field's number and wire type, or `None` at `end`.
    pub(crate) fn tag(&mut self, end: u64) -> SplitResult<Option<(u64, u8)>> {
        if self.pos >= end {
            return Ok(None);
        }
        let start = self.pos;
        let tag = self.varint()?;
        let (field, wire) = (tag >> 3, (tag & 7) as u8);
        if field == 0 {
            return Err(bad(start, "field number 0: this is not an ONNX file"));
        }
        Ok(Some((field, wire)))
    }

    /// The length of a length-delimited field, checked against `end`.
    pub(crate) fn len(&mut self, end: u64) -> SplitResult<u64> {
        let start = self.pos;
        let n = self.varint()?;
        if n > end.saturating_sub(self.pos) {
            return Err(bad(start, "a field is longer than what contains it"));
        }
        Ok(n)
    }

    /// Skips the value of a field that the reader does not use.
    pub(crate) fn skip_value(&mut self, wire: u8, end: u64) -> SplitResult<()> {
        match wire {
            0 => self.varint().map(|_| ()),
            1 => self.skip(8),
            2 => {
                let n = self.len(end)?;
                self.skip(n)
            }
            5 => self.skip(4),
            _ => Err(bad(self.pos, "an unknown wire type: this is not an ONNX file")),
        }
    }
}

struct Scan {
    // key: (domain, op); BTreeMap so the order never depends on the order of the nodes
    ops: BTreeMap<String, OpUse>,
    nodes: u64,
    /// (name, element type) of the tensors of `Constant` nodes and of initializers
    constants: Vec<(String, u64)>,
    inputs: Vec<ValueInfo>,
    outputs: Vec<ValueInfo>,
}

impl Scan {
    fn new() -> Scan {
        Scan { ops: BTreeMap::new(), nodes: 0, constants: Vec::new(), inputs: Vec::new(), outputs: Vec::new() }
    }
}

fn graph<R: Read + Seek>(r: &mut Reader<R>, end: u64, depth: u32, scan: &mut Scan) -> SplitResult<()> {
    if depth > DEPTH_MAX {
        return Err(bad(r.pos, "sub-graphs nest deeper than 64 levels"));
    }
    while let Some((field, wire)) = r.tag(end)? {
        if field == 1 && wire == 2 {
            let n = r.len(end)?;
            let node_end = r.pos + n;
            node(r, node_end, depth, scan)?;
        } else if depth == 0 && field == 5 && wire == 2 {
            let n = r.len(end)?;
            let tensor_end = r.pos + n;
            let t = tensor_type(r, tensor_end)?;
            scan.constants.push(t);
        } else if depth == 0 && (field == 11 || field == 12) && wire == 2 {
            let n = r.len(end)?;
            let v = value_info(&r.small(n)?)?;
            if field == 11 {
                scan.inputs.push(v);
            } else {
                scan.outputs.push(v);
            }
        } else {
            r.skip_value(wire, end)?;
        }
    }
    Ok(())
}

/// The name and element type of a tensor, without reading its values.
fn tensor_type<R: Read + Seek>(r: &mut Reader<R>, end: u64) -> SplitResult<(String, u64)> {
    let (mut name, mut data_type) = (String::new(), 0u64);
    while let Some((field, wire)) = r.tag(end)? {
        match (field, wire) {
            (2, 0) => data_type = r.varint()?,
            (8, 2) => {
                let n = r.len(end)?;
                name = r.text(n)?;
            }
            _ => r.skip_value(wire, end)?,
        }
    }
    Ok((name, data_type))
}

/// A declared value: `ValueInfoProto` (name = 1, type = 2), `TypeProto.tensor_type` = 1, its `elem_type` = 1 and
/// `shape` = 2, a shape's `dim` = 1, a dimension's `dim_value` = 1 (anything else is not a fixed number).
pub(crate) fn value_info(bytes: &[u8]) -> SplitResult<ValueInfo> {
    use crate::onnx_run::{text, Pb, Val};
    let mut v = ValueInfo { name: String::new(), elem_type: 0, shape: None };
    let mut p = Pb::new(bytes);
    while let Some((field, val)) = p.next()? {
        match (field, val) {
            (1, Val::Bytes(b)) => v.name = text(b),
            (2, Val::Bytes(type_proto)) => {
                let mut p = Pb::new(type_proto);
                while let Some((field, val)) = p.next()? {
                    let (1, Val::Bytes(tensor)) = (field, val) else { continue };
                    let mut p = Pb::new(tensor);
                    while let Some((field, val)) = p.next()? {
                        match (field, val) {
                            (1, Val::Varint(t)) => v.elem_type = t,
                            (2, Val::Bytes(shape)) => {
                                let mut dims = Vec::new();
                                let mut p = Pb::new(shape);
                                while let Some((field, val)) = p.next()? {
                                    let (1, Val::Bytes(dim)) = (field, val) else { continue };
                                    let mut fixed = None;
                                    let mut p = Pb::new(dim);
                                    while let Some((field, val)) = p.next()? {
                                        if let (1, Val::Varint(n)) = (field, val) {
                                            fixed = Some(n);
                                        }
                                    }
                                    // a negative number is not a size
                                    dims.push(fixed.filter(|&n| n <= i64::MAX as u64));
                                }
                                v.shape = Some(dims);
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(v)
}

/// An operator set a model imports: (domain, version) (`OperatorSetIdProto`: domain = 1, version = 2).
fn opset_id(bytes: &[u8]) -> SplitResult<(String, i64)> {
    use crate::onnx_run::{text, Pb, Val};
    let (mut domain, mut version) = (String::new(), 0i64);
    let mut p = Pb::new(bytes);
    while let Some((field, val)) = p.next()? {
        match (field, val) {
            (1, Val::Bytes(b)) => domain = text(b),
            (2, Val::Varint(n)) => version = n as i64,
            _ => {}
        }
    }
    Ok((domain, version))
}

fn node<R: Read + Seek>(r: &mut Reader<R>, end: u64, depth: u32, scan: &mut Scan) -> SplitResult<()> {
    let index = scan.nodes;
    scan.nodes += 1;
    let (mut name, mut op, mut domain) = (String::new(), String::new(), String::new());
    // sub-graphs are read after the node itself is counted, so a node comes before the nodes inside it
    let mut inner = Scan::new();
    let mut inner_runs: Vec<Scan> = Vec::new();
    while let Some((field, wire)) = r.tag(end)? {
        match (field, wire) {
            (3, 2) => {
                let n = r.len(end)?;
                name = r.text(n)?;
            }
            (4, 2) => {
                let n = r.len(end)?;
                op = r.text(n)?;
            }
            (7, 2) => {
                let n = r.len(end)?;
                domain = r.text(n)?;
            }
            (5, 2) => {
                let n = r.len(end)?;
                let attr_end = r.pos + n;
                attribute(r, attr_end, depth, &mut inner)?;
            }
            _ => r.skip_value(wire, end)?,
        }
    }
    for (tensor_name, t) in core::mem::take(&mut inner.constants) {
        let shown = if !tensor_name.is_empty() { tensor_name } else if !name.is_empty() { std::format!("of node {name}") } else { std::format!("of node {index}") };
        scan.constants.push((shown, t));
    }
    if inner.nodes > 0 {
        inner_runs.push(inner);
    }
    if op.is_empty() {
        return Err(bad(end, "a node has no operator"));
    }
    let supported = is_supported(&domain, &op);
    let training = is_trainable(&domain, &op);
    let how = status(&domain, &op);
    let shown = if domain.is_empty() || domain == "ai.onnx" { op } else { std::format!("{domain}::{op}") };
    record(scan, shown, 1, name, index, supported, training, how);
    for run in inner_runs {
        for (_, o) in run.ops {
            record(scan, o.op, o.count, o.first_node, scan.nodes + o.first_node_index, o.supported, o.training, o.status);
        }
        scan.nodes += run.nodes;
    }
    Ok(())
}

fn record(scan: &mut Scan, op: String, count: u64, first_node: String, first_node_index: u64, supported: bool, training: bool, status: Status) {
    match scan.ops.get_mut(&op) {
        Some(o) => {
            o.count += count;
            if first_node_index < o.first_node_index {
                o.first_node = first_node;
                o.first_node_index = first_node_index;
            }
        }
        None => {
            scan.ops.insert(op.clone(), OpUse { op, count, first_node, first_node_index, supported, training, status });
        }
    }
}

fn attribute<R: Read + Seek>(r: &mut Reader<R>, end: u64, depth: u32, scan: &mut Scan) -> SplitResult<()> {
    while let Some((field, wire)) = r.tag(end)? {
        if (field == 6 || field == 11) && wire == 2 {
            let n = r.len(end)?;
            let graph_end = r.pos + n;
            graph(r, graph_end, depth + 1, scan)?;
        } else if field == 5 && wire == 2 {
            let n = r.len(end)?;
            let tensor_end = r.pos + n;
            let t = tensor_type(r, tensor_end)?;
            scan.constants.push(t);
        } else {
            r.skip_value(wire, end)?;
        }
    }
    Ok(())
}

/// Reads the operators of an ONNX model of `len` bytes from `source` (see the module documentation).
/// `E_BAD_INPUT` if it is not an ONNX file or has no graph.
pub fn scan<R: Read + Seek>(source: R, len: u64) -> SplitResult<Coverage> {
    let mut r = Reader { r: BufReader::new(source), pos: 0 };
    let mut scan = Scan::new();
    let mut graphs = 0;
    let mut opset = None;
    while let Some((field, wire)) = r.tag(len)? {
        if field == 7 && wire == 2 {
            let n = r.len(len)?;
            let end = r.pos + n;
            graph(&mut r, end, 0, &mut scan)?;
            graphs += 1;
        } else if field == 8 && wire == 2 {
            let n = r.len(len)?;
            let (domain, version) = opset_id(&r.small(n)?)?;
            if domain.is_empty() || domain == "ai.onnx" {
                opset = Some(version);
            }
        } else {
            r.skip_value(wire, len)?;
        }
    }
    if graphs == 0 {
        return Err(bad(len, "the file has no graph: this is not an ONNX model"));
    }
    // an input that has a constant value is a constant, not something the caller gives
    let constant_names: Vec<&str> = scan.constants.iter().map(|(n, _)| n.as_str()).collect();
    let inputs = scan.inputs.iter().filter(|v| !constant_names.contains(&v.name.as_str())).cloned().collect();
    Ok(Coverage { ops: scan.ops.into_values().collect(), nodes: scan.nodes, opset, inputs, outputs: scan.outputs, constants: scan.constants })
}

/// [`scan`] of bytes in memory.
pub fn scan_bytes(bytes: &[u8]) -> SplitResult<Coverage> {
    scan(std::io::Cursor::new(bytes), bytes.len() as u64)
}

/// [`scan`] of a file.
pub fn scan_file(path: impl AsRef<std::path::Path>) -> SplitResult<Coverage> {
    let path = path.as_ref();
    let file = std::fs::File::open(path).map_err(|e| SplitError::io(path, &e))?;
    let len = file.metadata().map_err(|e| SplitError::io(path, &e))?.len();
    scan(file, len)
}

/// Reads the model at `path` and stops with the code of the first thing Dyne does not support in it: operators
/// (all listed), the operator set's version, a data type, a dynamic shape
/// ([`Coverage::require_model_supported`]).
pub fn check_model(path: impl AsRef<std::path::Path>) -> SplitResult<Coverage> {
    let coverage = scan_file(path)?;
    coverage.require_model_supported()?;
    Ok(coverage)
}

/// Reads the model at `path` and stops with `E_UNSUPPORTED_OP` if it uses an operator that Dyne does not support;
/// the error lists every such operator, its count and its first node.
pub fn check_supported(path: impl AsRef<std::path::Path>) -> SplitResult<Coverage> {
    let coverage = scan_file(path)?;
    coverage.require_supported()?;
    Ok(coverage)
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
    fn field(number: u64, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint(number << 3 | 2, &mut out);
        varint(body.len() as u64, &mut out);
        out.extend_from_slice(body);
        out
    }
    fn node_in(domain: &str, op: &str, name: &str, attributes: &[Vec<u8>]) -> Vec<u8> {
        let mut n = Vec::new();
        n.extend(field(1, b"x"));
        n.extend(field(2, b"y"));
        if !name.is_empty() {
            n.extend(field(3, name.as_bytes()));
        }
        n.extend(field(4, op.as_bytes()));
        for a in attributes {
            n.extend(field(5, a));
        }
        if !domain.is_empty() {
            n.extend(field(7, domain.as_bytes()));
        }
        n
    }
    fn node(op: &str, name: &str) -> Vec<u8> {
        node_in("", op, name, &[])
    }
    fn graph_of(nodes: &[Vec<u8>]) -> Vec<u8> {
        let mut g = Vec::new();
        for n in nodes {
            g.extend(field(1, n));
        }
        g.extend(field(2, b"g"));
        // an initializer with raw data, which the reader must pass over
        g.extend(field(5, &field(9, &[0xffu8; 300])));
        g
    }
    fn model_of(graph: &[u8]) -> Vec<u8> {
        let mut m = Vec::new();
        varint(1 << 3, &mut m); // ir_version, a varint field
        varint(9, &mut m);
        m.extend(field(2, b"test"));
        m.extend(field(7, graph));
        m.extend(field(8, &[0x10, 0x11])); // an opset import
        m
    }

    #[test]
    fn the_supported_list_is_sorted() {
        assert!(SUPPORTED_OPS.windows(2).all(|w| w[0] < w[1]));
        assert!(is_supported("", "Gemm") && is_supported("ai.onnx", "Tanh"));
        assert!(!is_supported("", "Loop") && !is_supported("com.example", "Gemm"));
    }

    #[test]
    fn a_supported_model_passes() {
        let m = model_of(&graph_of(&[node("Gemm", "l0"), node("Tanh", "a0"), node("Gemm", "l1")]));
        let c = scan_bytes(&m).unwrap();
        assert_eq!(c.nodes, 3);
        assert_eq!(c.to_text(), "Gemm\t2\tsupported\nTanh\t1\tsupported\n");
        assert!(c.require_supported().is_ok());
    }

    #[test]
    fn every_unsupported_operator_is_listed_with_its_count_and_first_node() {
        let nodes = [
            node("Gemm", "l0"),
            node("NonZero", "sm_a"),
            node("Loop", "conv_a"),
            node("NonZero", "sm_b"),
            node("Loop", ""),
            node_in("com.example", "Gemm", "custom", &[]),
            node("NonZero", "sm_c"),
        ];
        let e = scan_bytes(&model_of(&graph_of(&nodes))).unwrap().require_supported().unwrap_err();
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        assert_eq!(
            e.to_json(),
            "{\"code\":\"E_UNSUPPORTED_OP\",\"message\":\"the model uses 3 unsupported ONNX operators: Loop, \
             NonZero, com.example::Gemm\",\"details\":{\"ops\":[\
             {\"count\":2,\"first_node\":\"conv_a\",\"first_node_index\":2,\"op\":\"Loop\"},\
             {\"count\":3,\"first_node\":\"sm_a\",\"first_node_index\":1,\"op\":\"NonZero\"},\
             {\"count\":1,\"first_node\":\"custom\",\"first_node_index\":5,\"op\":\"com.example::Gemm\"}]}}"
        );
        // the same nodes in another order give the same operators and counts
        let mut reversed = nodes.to_vec();
        reversed.reverse();
        let r = scan_bytes(&model_of(&graph_of(&reversed))).unwrap();
        let names = |c: &Coverage| c.ops.iter().map(|o| (o.op.clone(), o.count, o.supported)).collect::<Vec<_>>();
        assert_eq!(names(&r), names(&scan_bytes(&model_of(&graph_of(&nodes))).unwrap()));
    }

    #[test]
    fn coverage_is_given_for_inference_and_for_training() {
        let m = model_of(&graph_of(&[node("Gemm", "l0"), node("Clip", "c0"), node("Loop", "v0"), node("Gemm", "l1")]));
        let c = scan_bytes(&m).unwrap();
        assert_eq!(
            c.to_text_by_task(),
            "Clip\t1\tinference:yes\ttraining:yes\nGemm\t2\tinference:yes\ttraining:yes\nLoop\t1\tinference:no\ttraining:no\n\
             supported for inference: 2 of 3 kinds; for training: 2 of 3 kinds\n"
        );
        assert!(is_trainable("", "Gemm") && is_trainable("", "Clip") && !is_trainable("", "Loop") && !is_trainable("com.example", "Gemm"));
        // the table is sorted, and the list of supported names is its inference column
        assert!(OPERATORS.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(OPERATORS.iter().filter(|e| e.1).map(|e| e.0).collect::<Vec<_>>(), SUPPORTED_OPS);
        assert!(OPERATORS.iter().all(|e| e.1 || !e.2), "training without inference");
        // the operators of the graph form are the same table
        let graph_form: Vec<(&str, bool, bool)> = crate::opgraph::OPERATORS.iter().map(|o| (o.op, o.infer, o.train)).collect();
        assert_eq!(graph_form, OPERATORS);
    }

    #[test]
    fn nodes_inside_sub_graphs_are_read() {
        let branch = graph_of(&[node("Relu", "inner_relu"), node("Det", "inner_einsum")]);
        let mut attr = field(1, b"then_branch");
        attr.extend(field(6, &branch));
        let m = model_of(&graph_of(&[node_in("", "If", "if0", &[attr]), node("Det", "outer_einsum")]));
        let c = scan_bytes(&m).unwrap();
        assert_eq!(c.nodes, 4);
        let bad = c.unsupported();
        assert_eq!(bad.len(), 2);
        assert_eq!((bad[0].op.as_str(), bad[0].count, bad[0].first_node.as_str()), ("Det", 2, "inner_einsum"));
        assert_eq!((bad[1].op.as_str(), bad[1].count, bad[1].first_node.as_str()), ("If", 1, "if0"));
    }

    /// A model of one Gemm node with the given opset field, input declaration and initializer type.
    fn declared(opset: Option<u64>, input: Vec<u8>, constant_type: u64) -> Vec<u8> {
        let mut g = field(1, &node("Gemm", "l0"));
        let mut t = Vec::new();
        varint(2 << 3, &mut t);
        varint(constant_type, &mut t);
        t.extend(field(8, b"w"));
        g.extend(field(5, &t));
        g.extend(field(11, &input));
        g.extend(field(11, &field(1, b"w"))); // a constant listed among the inputs, as older exporters do
        let mut m = field(7, &g);
        if let Some(v) = opset {
            let mut id = Vec::new();
            varint(2 << 3, &mut id);
            varint(v, &mut id);
            m.extend(field(8, &id));
        }
        m
    }
    /// An input `x` of the given element type; `dims`: `Some(n)` a fixed size, `None` a named one; no shape at all
    /// if `dims` is `None`.
    fn input_of(elem_type: u64, dims: Option<&[Option<u64>]>) -> Vec<u8> {
        let mut tensor = Vec::new();
        varint(1 << 3, &mut tensor);
        varint(elem_type, &mut tensor);
        if let Some(dims) = dims {
            let mut shape = Vec::new();
            for d in dims {
                let mut dim = Vec::new();
                match d {
                    Some(n) => {
                        varint(1 << 3, &mut dim);
                        varint(*n, &mut dim);
                    }
                    None => dim.extend(field(2, b"N")),
                }
                shape.extend(field(1, &dim));
            }
            tensor.extend(field(2, &shape));
        }
        let mut v = field(1, b"x");
        v.extend(field(2, &field(1, &tensor)));
        v
    }

    #[test]
    fn the_declarations_of_a_model_are_checked() {
        let fixed = input_of(1, Some(&[Some(1), Some(4)]));
        let c = scan_bytes(&declared(Some(17), fixed.clone(), 1)).unwrap();
        assert_eq!(c.opset, Some(17));
        assert_eq!(c.inputs, [ValueInfo { name: "x".into(), elem_type: 1, shape: Some(std::vec![Some(1), Some(4)]) }]);
        assert_eq!(c.constants, [("w".to_string(), 1)]);
        assert!(c.require_model_supported().is_ok());
        let code = |m: Vec<u8>| scan_bytes(&m).unwrap().require_model_supported().map_err(|e| (e.code, e.details.to_json()));

        // the operator set's version: both ends of the range pass, one beyond each end does not; none declared is 1
        assert!(code(declared(Some(OPSET_MIN as u64), fixed.clone(), 1)).is_ok());
        assert!(code(declared(Some(OPSET_MAX as u64), fixed.clone(), 1)).is_ok());
        for (declared_version, version) in [(Some(OPSET_MIN as u64 - 1), OPSET_MIN - 1), (Some(OPSET_MAX as u64 + 1), OPSET_MAX + 1), (None, 1)] {
            let want = std::format!("{{\"supported\":{{\"max\":{OPSET_MAX},\"min\":{OPSET_MIN}}},\"version\":{version}}}");
            assert_eq!(code(declared(declared_version, fixed.clone(), 1)), Err((ErrorCode::UnsupportedOpset, want)));
        }

        // data types: half precision (10) as a constant and as an input; 64-bit floating point passes
        assert_eq!(code(declared(Some(17), fixed.clone(), 10)), Err((ErrorCode::UnsupportedDtype, "{\"dtype\":\"FLOAT16\",\"location\":\"constant w\"}".to_string())));
        assert_eq!(
            code(declared(Some(17), input_of(10, Some(&[Some(1), Some(4)])), 1)),
            Err((ErrorCode::UnsupportedDtype, "{\"dtype\":\"FLOAT16\",\"location\":\"input x\"}".to_string()))
        );
        assert!(code(declared(Some(17), input_of(11, Some(&[Some(1), Some(4)])), 11)).is_ok());
        // whole numbers of 64 and 32 bits (6) and conditions (9) may be declared; 8-bit ones (2) may not
        assert!(code(declared(Some(17), fixed.clone(), 7)).is_ok());
        assert!(code(declared(Some(17), input_of(7, Some(&[Some(4)])), 1)).is_ok());
        for given in [6, 9] {
            assert!(code(declared(Some(17), input_of(given, Some(&[Some(4)])), 1)).is_ok());
        }
        assert_eq!(code(declared(Some(17), input_of(2, Some(&[Some(4)])), 1)).unwrap_err().0, ErrorCode::UnsupportedDtype);

        // shapes: an open batch dimension passes; any other open dimension, or no shape, does not
        assert!(code(declared(Some(17), input_of(1, Some(&[None, Some(4)])), 1)).is_ok());
        let dynamic = Err((ErrorCode::DynamicShape, "{\"input\":\"x\"}".to_string()));
        assert_eq!(code(declared(Some(17), input_of(1, Some(&[Some(1), None])), 1)), dynamic);
        assert_eq!(code(declared(Some(17), input_of(1, Some(&[None])), 1)), dynamic);
        assert_eq!(code(declared(Some(17), input_of(1, None), 1)), dynamic);

        // an unsupported operator is reported before the declarations
        let mut g = field(1, &node("Loop", "c0"));
        g.extend(field(11, &input_of(10, None)));
        assert_eq!(code(field(7, &g)).unwrap_err().0, ErrorCode::UnsupportedOp);
    }

    #[test]
    fn what_is_not_an_onnx_file_is_bad_input() {
        for bytes in [&b""[..], &b"hello, this is not a model"[..], &[0x3a, 0x7f, 0x01][..]] {
            assert_eq!(scan_bytes(bytes).unwrap_err().code, ErrorCode::BadInput);
        }
        // a model cut short
        let m = model_of(&graph_of(&[node("Gemm", "l0")]));
        assert_eq!(scan_bytes(&m[..m.len() / 2]).unwrap_err().code, ErrorCode::BadInput);
    }
}
