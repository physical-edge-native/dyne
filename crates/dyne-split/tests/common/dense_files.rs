//! A writer of dense ONNX models with their weights inside the file or in a separate file, for the tests of the
//! streamed import (issue #561). The weights are generated number by number and written in pieces, so a model of
//! any size is written without holding it; no model file and no weights are stored in the repository.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.
#![allow(dead_code)]

use std::io::Write;
use std::path::{Path, PathBuf};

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

/// How a layer is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// `Gemm` with `transB = 1`: the matrix stored `[outputs][inputs]`.
    GemmRows,
    /// `Gemm` with `transB = 0`: the matrix stored `[inputs][outputs]`.
    GemmCols,
    /// `MatMul` (matrix stored `[inputs][outputs]`), then `Add` of the bias if there is one.
    MatMul,
}

#[derive(Clone, Copy, Debug)]
pub struct Layer {
    pub n_in: usize,
    pub n_out: usize,
    pub form: Form,
    pub bias: bool,
    /// `Relu`, `Tanh`, `Sigmoid`, or none.
    pub act: Option<&'static str>,
}

/// A deterministic number in (-1, 1) for position `k` of stream `seed`.
pub fn number(seed: u64, k: u64) -> f64 {
    let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_add(0x94D0_49BB_1331_11EB);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// The weight from input `j` to row `i` of layer `l` of the model with seed `seed`, as stored (`wide`: 64-bit,
/// otherwise rounded to 32 bits). Scaled so that activations stay of order one.
pub fn weight(seed: u64, layer: &Layer, l: usize, i: usize, j: usize, wide: bool) -> f64 {
    let v = number(seed + 2 * l as u64, (i * layer.n_in + j) as u64) * 2.0 / (layer.n_in as f64).sqrt();
    if wide {
        v
    } else {
        f64::from(v as f32)
    }
}

pub fn bias(seed: u64, l: usize, i: usize, wide: bool) -> f64 {
    let v = number(seed + 2 * l as u64 + 1, i as u64) * 0.5;
    if wide {
        v
    } else {
        f64::from(v as f32)
    }
}

fn value_info(name: &str, width: usize, wide: bool) -> Vec<u8> {
    let mut shape = bytes_field(1, &int_field(1, 1));
    shape.extend(bytes_field(1, &int_field(1, width as u64)));
    let mut t = int_field(1, if wide { 11 } else { 1 });
    t.extend(bytes_field(2, &shape));
    let mut v = bytes_field(1, name.as_bytes());
    v.extend(bytes_field(2, &bytes_field(1, &t)));
    v
}

fn node(op: &str, inputs: &[String], output: &str, trans_b: Option<u64>) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        n.extend(bytes_field(1, i.as_bytes()));
    }
    n.extend(bytes_field(2, output.as_bytes()));
    n.extend(bytes_field(3, format!("{op}_{output}").as_bytes()));
    n.extend(bytes_field(4, op.as_bytes()));
    if let Some(t) = trans_b {
        let mut a = bytes_field(1, b"transB");
        a.extend(int_field(3, t));
        a.extend(int_field(20, 2));
        n.extend(bytes_field(5, &a));
    }
    n
}

/// Where the weights of a written model go.
#[derive(Clone, Copy, Debug)]
pub enum Place<'a> {
    /// Raw bytes inside the model file.
    Inside,
    /// A separate file of this name (relative to the model's directory), all tensors one after another behind
    /// `pad` bytes of other content.
    External { file: &'a str, pad: usize },
}

/// Writes `dir/name` (and the separate weight file, if any) and returns the model's path.
pub fn write_model(dir: &Path, name: &str, layers: &[Layer], wide: bool, seed: u64, place: Place) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let width = if wide { 8 } else { 4 };
    let put = |out: &mut Vec<u8>, v: f64| {
        if wide {
            out.extend_from_slice(&v.to_le_bytes())
        } else {
            out.extend_from_slice(&(v as f32).to_le_bytes())
        }
    };
    let mut external = match place {
        Place::External { file, pad } => {
            let path = dir.join(file);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(path).unwrap());
            f.write_all(&vec![0xA5u8; pad]).unwrap();
            Some((f, pad as u64))
        }
        Place::Inside => None,
    };
    let mut g = Vec::new();
    let mut tensors: Vec<Vec<u8>> = Vec::new();
    let mut cur = "x".to_string();
    for (l, ly) in layers.iter().enumerate() {
        // a tensor's head: dims, type, name
        let head = |tname: &str, dims: &[usize]| {
            let mut t = Vec::new();
            for &d in dims {
                t.extend(int_field(1, d as u64));
            }
            t.extend(int_field(2, if wide { 11 } else { 1 }));
            t.extend(bytes_field(8, tname.as_bytes()));
            t
        };
        let by_rows = ly.form == Form::GemmRows;
        let (rows, cols) = if by_rows { (ly.n_out, ly.n_in) } else { (ly.n_in, ly.n_out) };
        // the stored element (a, b) of the matrix
        let stored = |a: usize, b: usize| if by_rows { weight(seed, ly, l, a, b, wide) } else { weight(seed, ly, l, b, a, wide) };
        let mut emit = |tname: &str, dims: &[usize], count: usize, value: &dyn Fn(usize) -> f64| {
            let mut t = head(tname, dims);
            match external.as_mut() {
                Some((f, at)) => {
                    let mut piece = Vec::with_capacity(1 << 20);
                    for k in 0..count {
                        put(&mut piece, value(k));
                        if piece.len() >= 1 << 20 {
                            f.write_all(&piece).unwrap();
                            piece.clear();
                        }
                    }
                    f.write_all(&piece).unwrap();
                    let Place::External { file, .. } = place else { unreachable!() };
                    for (key, v) in [("location", file.to_string()), ("offset", at.to_string()), ("length", (count * width).to_string())] {
                        let mut e = bytes_field(1, key.as_bytes());
                        e.extend(bytes_field(2, v.as_bytes()));
                        t.extend(bytes_field(13, &e));
                    }
                    t.extend(int_field(14, 1));
                    *at += (count * width) as u64;
                }
                None => {
                    let mut raw = Vec::with_capacity(count * width);
                    for k in 0..count {
                        put(&mut raw, value(k));
                    }
                    t.extend(bytes_field(9, &raw));
                }
            }
            tensors.push(t);
        };
        let (w, b, h) = (format!("w{l}"), format!("b{l}"), format!("h{l}"));
        emit(&w, &[rows, cols], rows * cols, &|k| stored(k / cols, k % cols));
        if ly.bias {
            emit(&b, &[ly.n_out], ly.n_out, &|k| bias(seed, l, k, wide));
        }
        match ly.form {
            Form::GemmRows | Form::GemmCols => {
                let mut inputs = vec![cur.clone(), w];
                if ly.bias {
                    inputs.push(b);
                }
                g.extend(bytes_field(1, &node("Gemm", &inputs, &h, Some(u64::from(by_rows)))));
            }
            Form::MatMul => {
                if ly.bias {
                    let m = format!("m{l}");
                    g.extend(bytes_field(1, &node("MatMul", &[cur.clone(), w], &m, None)));
                    g.extend(bytes_field(1, &node("Add", &[m, b], &h, None)));
                } else {
                    g.extend(bytes_field(1, &node("MatMul", &[cur.clone(), w], &h, None)));
                }
            }
        }
        cur = h;
        if let Some(act) = ly.act {
            let a = format!("a{l}");
            g.extend(bytes_field(1, &node(act, &[cur.clone()], &a, None)));
            cur = a;
        }
    }
    g.extend(bytes_field(1, &node("Identity", &[cur], "y", None)));
    for t in &tensors {
        g.extend(bytes_field(5, t));
    }
    g.extend(bytes_field(11, &value_info("x", layers[0].n_in, wide)));
    g.extend(bytes_field(12, &value_info("y", layers[layers.len() - 1].n_out, wide)));
    let mut m = bytes_field(7, &g);
    m.extend(bytes_field(8, &int_field(2, 17)));
    if let Some((mut f, _)) = external {
        f.flush().unwrap();
    }
    let path = dir.join(name);
    std::fs::write(&path, m).unwrap();
    path
}

/// A fresh directory for one test.
pub fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-dense-stream-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A device map of `n` devices on one wired network, each with `memory_bytes`.
pub fn devices_yaml(n: usize, memory_bytes: u64) -> String {
    let ids: Vec<String> = (0..n).map(|d| format!("d{d}")).collect();
    let mut yaml = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in &ids {
        yaml.push_str(&format!("  - id: {id}\n    class: cpu\n    memory_bytes: {memory_bytes}\n"));
    }
    yaml
}

/// A model of one node `op` from `x` to `y` (4 values each), without weights.
pub fn single_node_model(op: &str) -> Vec<u8> {
    let mut g = bytes_field(1, &node(op, &["x".to_string()], "y", None));
    g.extend(bytes_field(11, &value_info("x", 4, false)));
    g.extend(bytes_field(12, &value_info("y", 4, false)));
    let mut m = bytes_field(7, &g);
    m.extend(bytes_field(8, &int_field(2, 17)));
    m
}
