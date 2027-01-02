//! Small models with drawn weights, for the check command and the tests: nothing trained, nothing read from a file.

use dyne_split::num::Format;

use crate::onnx::{self, Attr, INT64};

/// A model made here, with the shape of its only input.
pub struct Made {
    pub name: String,
    pub onnx: Vec<u8>,
    pub input: Vec<usize>,
}

/// Numbers between -1 and 1 from a seed, the same on every computer.
pub fn drawn(seed: u64, count: usize, format: Format) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            format.round((s >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
        })
        .collect()
}

struct Maker {
    format: Format,
    nodes: Vec<Vec<u8>>,
    stored: Vec<Vec<u8>>,
    seed: u64,
}

impl Maker {
    fn new(format: Format) -> Maker {
        Maker { format, nodes: Vec::new(), stored: Vec::new(), seed: 0 }
    }

    /// Weights drawn so that the sums over `fan_in` of them stay near the size of the input.
    fn weight(&mut self, dims: &[usize], fan_in: usize) -> String {
        self.seed += 1;
        let scale = (3.0 / fan_in as f64).sqrt();
        let data = drawn(self.seed, dims.iter().product(), self.format).into_iter().map(|x| x * scale).collect::<Vec<_>>();
        self.floats(dims, &data)
    }

    fn floats(&mut self, dims: &[usize], data: &[f64]) -> String {
        let name = format!("w{}", self.stored.len());
        let raw: Vec<u8> = match self.format {
            Format::F32 => data.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
            Format::F64 => data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        self.stored.push(onnx::tensor(&name, onnx::type_of(self.format), dims, &raw));
        name
    }

    fn op(&mut self, op: &str, inputs: &[&str], attrs: &[Attr<'_>]) -> String {
        let name = format!("v{}", self.nodes.len());
        self.nodes.push(onnx::node(op, inputs, &name, attrs));
        name
    }

    fn reshape(&mut self, x: &str, dims: &[usize]) -> String {
        let name = format!("w{}", self.stored.len());
        let raw: Vec<u8> = dims.iter().flat_map(|&d| (d as i64).to_le_bytes()).collect();
        self.stored.push(onnx::tensor(&name, INT64, &[dims.len()], &raw));
        self.op("Reshape", &[x, &name], &[])
    }

    fn done(mut self, name: String, y: &str, input: &[usize], output: &[usize]) -> Made {
        self.nodes.push(onnx::node("Identity", &[y], "y", &[]));
        let port = |name, dims| onnx::Port { name, elem_type: onnx::type_of(self.format), dims };
        Made { name, onnx: onnx::model(&self.nodes, &self.stored, &[port("x", input)], &[port("y", output)]), input: input.to_vec() }
    }
}

/// Dense layers of equal width with `Tanh` between them.
pub fn dense(format: Format, batch: usize, width: usize, layers: usize) -> Made {
    let mut m = Maker::new(format);
    let mut y = "x".to_string();
    for _ in 0..layers {
        let (w, b) = (m.weight(&[width, width], width), m.weight(&[width], width));
        y = m.op("MatMul", &[&y, &w], &[]);
        y = m.op("Add", &[&y, &b], &[]);
        y = m.op("Tanh", &[&y], &[]);
    }
    m.done(format!("dense, {layers} layers of {width}, batch {batch}"), &y, &[batch, width], &[batch, width])
}

/// One layer of a transformer: self-attention of `heads` heads over `tokens` tokens of `width` numbers, then two dense
/// layers, each with its sum and a normalisation.
pub fn attention(format: Format, tokens: usize, width: usize, heads: usize) -> Made {
    let mut m = Maker::new(format);
    let each = width / heads;
    let mut turned = [[0, 2, 1, 3], [0, 2, 3, 1], [0, 2, 1, 3]].into_iter().map(|perm| {
        let w = m.weight(&[width, width], width);
        let p = m.op("MatMul", &["x", &w], &[]);
        let p = m.reshape(&p, &[1, tokens, heads, each]);
        m.op("Transpose", &[&p], &[Attr::Ints("perm", &perm)])
    }).collect::<Vec<_>>().into_iter();
    let (q, k, v) = (turned.next().expect("three"), turned.next().expect("three"), turned.next().expect("three"));
    let scale = m.floats(&[], &[1.0 / (each as f64).sqrt()]);
    let a = m.op("MatMul", &[&q, &k], &[]);
    let a = m.op("Mul", &[&a, &scale], &[]);
    let a = m.op("Softmax", &[&a], &[Attr::Int("axis", -1)]);
    let y = m.op("MatMul", &[&a, &v], &[]);
    let y = m.op("Transpose", &[&y], &[Attr::Ints("perm", &[0, 2, 1, 3])]);
    let y = m.reshape(&y, &[1, tokens, width]);
    let w = m.weight(&[width, width], width);
    let y = m.op("MatMul", &[&y, &w], &[]);
    let y = m.op("Add", &["x", &y], &[]);
    let (one, zero) = (m.floats(&[width], &vec![1.0; width]), m.floats(&[width], &vec![0.0; width]));
    let y = m.op("LayerNormalization", &[&y, &one, &zero], &[Attr::Int("axis", -1), Attr::Float("epsilon", 1e-5)]);
    let (up, down) = (m.weight(&[width, 2 * width], width), m.weight(&[2 * width, width], 2 * width));
    let z = m.op("MatMul", &[&y, &up], &[]);
    let z = m.op("Relu", &[&z], &[]);
    let z = m.op("MatMul", &[&z, &down], &[]);
    let y = m.op("Add", &[&y, &z], &[]);
    let dims = [1, tokens, width];
    m.done(format!("attention, {tokens} tokens of {width}, {heads} heads"), &y, &dims, &dims)
}

/// Two convolutions of 3 x 3 with `Relu`, a maximum over 2 x 2 and a dense layer of ten outputs.
pub fn convolution(format: Format, size: usize, channels: usize) -> Made {
    let mut m = Maker::new(format);
    let conv = [Attr::Ints("kernel_shape", &[3, 3]), Attr::Ints("pads", &[1, 1, 1, 1])];
    let w = m.weight(&[channels, 3, 3, 3], 27);
    let y = m.op("Conv", &["x", &w], &conv);
    let y = m.op("Relu", &[&y], &[]);
    let (w, b) = (m.weight(&[channels, channels, 3, 3], 9 * channels), m.weight(&[channels], channels));
    let y = m.op("Conv", &[&y, &w, &b], &conv);
    let y = m.op("Relu", &[&y], &[]);
    let y = m.op("MaxPool", &[&y], &[Attr::Ints("kernel_shape", &[2, 2]), Attr::Ints("strides", &[2, 2])]);
    let flat = channels * (size / 2) * (size / 2);
    let y = m.reshape(&y, &[1, flat]);
    let w = m.weight(&[flat, 10], flat);
    let y = m.op("MatMul", &[&y, &w], &[]);
    m.done(format!("convolution, {size} x {size}, {channels} channels"), &y, &[1, 3, size, size], &[1, 10])
}
