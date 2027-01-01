//! Writing ONNX files: the few messages of the format that a piece needs.

use dyne_split::num::Format;

/// The version of the operator set the files use, and that of the file format that goes with it.
pub const OPSET: u64 = 18;
const IR_VERSION: u64 = 8;
pub const BOOL: u64 = 9;
pub const INT32: u64 = 6;
pub const INT64: u64 = 7;

pub fn type_of(format: Format) -> u64 {
    match format {
        Format::F32 => 1,
        Format::F64 => 11,
    }
}

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn bytes(field: u64, body: &[u8], out: &mut Vec<u8>) {
    varint(field << 3 | 2, out);
    varint(body.len() as u64, out);
    out.extend_from_slice(body);
}

pub fn int(field: u64, v: u64, out: &mut Vec<u8>) {
    varint(field << 3, out);
    varint(v, out);
}

/// A stored tensor whose little-endian numbers are `raw`.
pub fn tensor(name: &str, elem_type: u64, dims: &[usize], raw: &[u8]) -> Vec<u8> {
    let mut t = Vec::with_capacity(raw.len() + 64);
    for &d in dims {
        int(1, d as u64, &mut t);
    }
    int(2, elem_type, &mut t);
    bytes(8, name.as_bytes(), &mut t);
    bytes(9, raw, &mut t);
    t
}

/// An attribute of a node.
pub enum Attr<'a> {
    Int(&'a str, i64),
    Ints(&'a str, &'a [usize]),
    Float(&'a str, f64),
}

pub fn node(op: &str, inputs: &[&str], output: &str, attrs: &[Attr<'_>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        bytes(1, i.as_bytes(), &mut n);
    }
    bytes(2, output.as_bytes(), &mut n);
    bytes(3, format!("{op}_{output}").as_bytes(), &mut n);
    bytes(4, op.as_bytes(), &mut n);
    for attr in attrs {
        let mut a = Vec::new();
        match attr {
            Attr::Int(name, v) => {
                bytes(1, name.as_bytes(), &mut a);
                int(3, *v as u64, &mut a);
                int(20, 2, &mut a);
            }
            Attr::Ints(name, v) => {
                bytes(1, name.as_bytes(), &mut a);
                v.iter().for_each(|&x| int(8, x as u64, &mut a));
                int(20, 7, &mut a);
            }
            Attr::Float(name, v) => {
                bytes(1, name.as_bytes(), &mut a);
                varint(2 << 3 | 5, &mut a);
                a.extend((*v as f32).to_le_bytes());
                int(20, 1, &mut a);
            }
        }
        bytes(5, &a, &mut n);
    }
    n
}

/// A given or computed value of the whole file: its name, element type and shape.
pub struct Port<'a> {
    pub name: &'a str,
    pub elem_type: u64,
    pub dims: &'a [usize],
}

fn value_info(p: &Port<'_>) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in p.dims {
        let mut dim = Vec::new();
        int(1, d as u64, &mut dim);
        bytes(1, &dim, &mut shape);
    }
    let (mut of_tensor, mut of_type, mut out) = (Vec::new(), Vec::new(), Vec::new());
    int(1, p.elem_type, &mut of_tensor);
    bytes(2, &shape, &mut of_tensor);
    bytes(1, &of_tensor, &mut of_type);
    bytes(1, p.name.as_bytes(), &mut out);
    bytes(2, &of_type, &mut out);
    out
}

pub fn model(nodes: &[Vec<u8>], stored: &[Vec<u8>], inputs: &[Port<'_>], outputs: &[Port<'_>]) -> Vec<u8> {
    let mut g = Vec::with_capacity(stored.iter().chain(nodes).map(|b| b.len() + 16).sum());
    nodes.iter().for_each(|n| bytes(1, n, &mut g));
    bytes(2, b"part", &mut g);
    stored.iter().for_each(|t| bytes(5, t, &mut g));
    inputs.iter().for_each(|p| bytes(11, &value_info(p), &mut g));
    outputs.iter().for_each(|p| bytes(12, &value_info(p), &mut g));
    let (mut opset, mut m) = (Vec::new(), Vec::new());
    bytes(1, b"", &mut opset);
    int(2, OPSET, &mut opset);
    int(1, IR_VERSION, &mut m);
    bytes(2, b"dyne-gpu", &mut m);
    bytes(7, &g, &mut m);
    bytes(8, &opset, &mut m);
    m
}
