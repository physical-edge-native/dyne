//! A dense network without size limits: read from ONNX, run on one device and split over several (issue #561).
//!
//! [`Network`] holds a dense network's layers in memory. It comes from an ONNX file ([`Network::from_onnx`]) or
//! from a loaded `mlp-core` model ([`Network::from_mlp`]). `mlp-core` keeps its limits (they are a
//! microcontroller's); this module has none, so a layer too large for one device can be read, split and run on a
//! computer.
//!
//! [`infer`] runs the network on one device and [`infer_split`] runs it with the units spread over devices: each
//! device computes only its own rows, from its own weights and from the values other devices send it. The outputs
//! have the same bits, whatever the assignment, also when one layer is divided between devices, because a row's
//! sum is never divided: `z = 0; z += w[i][j] * a[j]` for `j` increasing, then `z += bias[i]`, then the
//! activation, the order of `mlp-core`'s inference.
//!
//! **The numbers** ([`Arithmetic`]). A network read from ONNX is computed in its own format on every device and on
//! one: a model of 32-bit weights in 32-bit arithmetic, a 64-bit one in 64 bits, each operation a single IEEE
//! operation, with Dyne's own `exp`, `tanh` and `sigmoid` ([`crate::num`]). A network loaded from an `mlp-core`
//! model keeps `mlp-core`'s rule (64-bit sums, its functions), so that it has the bits of `mlp-core`'s inference.
//!
//! **Units.** As in [`crate::build::mlp`] and [`crate::entries::dense_network`]: the inputs first, then the rows of
//! layer 1, of layer 2 and so on.
//!
//! **What `from_onnx` reads.** One input, one output, and between them a chain of dense layers: `Gemm` (`transA`
//! 0, `transB` 0 or 1, `alpha` and `beta` 1, constant weights, an optional constant bias of one value per output)
//! or `MatMul` by a constant matrix followed or not by `Add` of a constant; after a layer at most one of `Tanh`,
//! `Relu`, `Sigmoid`, `Elu` (alpha 1), `LeakyRelu` (alpha 0.01); `Identity` anywhere. The weights are taken as
//! stored, without arithmetic. Any other form stops with `E_BAD_INPUT` saying which; an operator Dyne does not
//! support, another opset, type or a dynamic shape stop with their own codes ([`crate::onnx_ops`]). The forms that
//! need arithmetic on the weights (a normalisation of the inputs, `alpha` or `beta` other than 1) and an output
//! `Clip` are converted by `scripts/onnx_import.py` only.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::BTreeMap;
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use mlp_core::{activate, clip_value, Mlp, ACT_ELU, ACT_LEAKY_RELU, ACT_MAX, ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_TANH, LEAKY_RELU_ALPHA};

use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::onnx_run::{Dtype, Model, Tensor};

/// One dense layer: `outputs = activation(w * inputs + bias)`.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseLayer {
    pub n_in: usize,
    pub n_out: usize,
    /// The activation, as `mlp-core` numbers it (`mlp_core::ACT_*`).
    pub act: u32,
    /// `w[i * n_in + j]`: the weight from input `j` to output `i`.
    pub w: Vec<f64>,
    pub bias: Vec<f64>,
}

/// Which implementation of the mathematical functions a network is computed with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Functions {
    /// Dyne's own `exp`, `tanh` and `sigmoid` ([`crate::num`]): the rule for a model that is split exactly.
    Dyne,
    /// The functions `mlp-core` uses (the `libm` crate's), with `mlp-core`'s formulas: for a network loaded from
    /// a `.dynm` model, so that it keeps the bits of `mlp-core`'s inference.
    MlpCore,
}

/// How a network's numbers are computed: the number format, the same on every device and on one device, and the
/// implementation of the functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arithmetic {
    pub format: Format,
    pub functions: Functions,
}

impl Arithmetic {
    /// The arithmetic of `mlp-core`: sums in 64 bits (weights stored in 32 bits are widened), its functions.
    pub const MLP_CORE: Arithmetic = Arithmetic { format: Format::F64, functions: Functions::MlpCore };

    /// The rule of an exactly split model: everything in `format`, Dyne's own functions.
    pub const fn of(format: Format) -> Arithmetic {
        Arithmetic { format, functions: Functions::Dyne }
    }

    /// The activation `act` (`mlp_core::ACT_*`) of the sum `z`.
    pub fn activate(&self, act: u32, z: f64) -> f64 {
        let n = self.format;
        match self.functions {
            Functions::MlpCore => activate(act, z),
            Functions::Dyne => match act {
                ACT_TANH => n.tanh(z),
                ACT_RELU => {
                    if z > 0.0 {
                        z
                    } else {
                        0.0
                    }
                }
                ACT_SIGMOID => n.sigmoid(z),
                ACT_ELU => {
                    if z > 0.0 {
                        z
                    } else {
                        n.sub(n.exp(z), 1.0)
                    }
                }
                ACT_LEAKY_RELU => {
                    if z > 0.0 {
                        z
                    } else {
                        n.mul(n.round(LEAKY_RELU_ALPHA), z)
                    }
                }
                _ => z,
            },
        }
    }

    /// The derivative of activation `act` where the sum before it is `z` and the value after it is `a`,
    /// computed in the format. At exactly 0, `Relu` and `LeakyRelu` take the negative side's slope.
    pub fn derivative(&self, act: u32, z: f64, a: f64) -> f64 {
        let n = self.format;
        match act {
            ACT_TANH => n.sub(1.0, n.mul(a, a)),
            ACT_RELU => {
                if z > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            ACT_SIGMOID => n.mul(a, n.sub(1.0, a)),
            // for z <= 0 the value is exp(z) - 1, whose derivative exp(z) is the value plus 1
            ACT_ELU => {
                if z > 0.0 {
                    1.0
                } else {
                    n.add(a, 1.0)
                }
            }
            ACT_LEAKY_RELU => {
                if z > 0.0 {
                    1.0
                } else {
                    n.round(LEAKY_RELU_ALPHA)
                }
            }
            _ => 1.0,
        }
    }
}

/// A dense network, or values of the same shape (the gradient of every parameter).
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub layers: Vec<DenseLayer>,
    /// Whether the weights are stored as 32-bit values: from an ONNX file, its weights' type; from an `mlp-core`
    /// model, the file's flag. They are held as `f64` either way; this only says how many bytes a device needs to
    /// keep one ([`Network::bytes_per_weight`]). What is computed in is [`Network::numeric`].
    pub weights_f32: bool,
    /// The limits `(low, high)` the outputs are clipped to, if any.
    pub clip: Option<(f64, f64)>,
    /// How the network is computed. From an ONNX file: the model's own format (a model of 32-bit weights in 32
    /// bits, on every device and on one) with Dyne's functions. From an `mlp-core` model: `mlp-core`'s rule.
    pub arithmetic: Arithmetic,
}

impl Network {
    /// The network of a loaded `mlp-core` model (a `.dynm` file).
    pub fn from_mlp(m: &Mlp) -> SplitResult<Network> {
        if !m.is_ready() {
            return Err(SplitError::bad_input("network", "the model is not loaded"));
        }
        let mut layers = Vec::with_capacity(m.n_layers());
        for l in 0..m.n_layers() {
            let ly = m.layer(l);
            let b_off = ly.w_off + ly.n_in * ly.n_out;
            layers.push(DenseLayer {
                n_in: ly.n_in,
                n_out: ly.n_out,
                act: ly.act,
                w: (0..ly.n_in * ly.n_out).map(|k| m.param(ly.w_off + k)).collect(),
                bias: (0..ly.n_out).map(|k| m.param(b_off + k)).collect(),
            });
        }
        let net = Network { layers, weights_f32: m.param_bytes() == 4, clip: m.clip(), arithmetic: Arithmetic::MLP_CORE };
        net.check()?;
        Ok(net)
    }

    /// The layer widths, inputs first: the argument of [`crate::build::mlp`].
    pub fn widths(&self) -> Vec<usize> {
        let mut w = vec![self.layers.first().map_or(0, |l| l.n_in)];
        w.extend(self.layers.iter().map(|l| l.n_out));
        w
    }

    /// The number of units: the inputs and every row.
    pub fn units(&self) -> usize {
        self.widths().iter().sum()
    }

    /// Every weight and bias, layer by layer.
    pub fn numbers(&self) -> impl Iterator<Item = &f64> {
        self.layers.iter().flat_map(|l| l.w.iter().chain(&l.bias))
    }

    /// Whether every weight and bias has the same bits as in `other`.
    pub fn same_bits(&self, other: &Network) -> bool {
        self.layers.len() == other.layers.len()
            && self.layers.iter().zip(&other.layers).all(|(a, b)| {
                let same = |x: &[f64], y: &[f64]| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
                a.n_in == b.n_in && a.n_out == b.n_out && a.act == b.act && same(&a.w, &b.w) && same(&a.bias, &b.bias)
            })
    }

    /// The number format the network is computed in, for `parts[].target` of a plan: 64 bits for an `mlp-core`
    /// model, also for one whose weights are stored in 32 bits.
    pub fn numeric(&self) -> crate::device_map::Numeric {
        match self.arithmetic.format {
            Format::F32 => crate::device_map::Numeric::F32,
            Format::F64 => crate::device_map::Numeric::F64,
        }
    }

    /// 4 for 32-bit weights, 8 otherwise.
    pub fn bytes_per_weight(&self) -> u64 {
        if self.weights_f32 {
            4
        } else {
            8
        }
    }

    /// The weight from unit `j` of layer `layer` to unit `i` of layer `layer + 1` (layer 0 = the inputs): the
    /// argument [`crate::entries::dense_network`] takes.
    pub fn weight(&self, layer: usize, i: usize, j: usize) -> f64 {
        let ly = &self.layers[layer];
        ly.w[i * ly.n_in + j]
    }

    pub(crate) fn check(&self) -> SplitResult<()> {
        if self.layers.is_empty() {
            return Err(SplitError::bad_input("network", "the network has no layer"));
        }
        for (l, ly) in self.layers.iter().enumerate() {
            let at = format!("network.layers[{l}]");
            if ly.n_in == 0 || ly.n_out == 0 || ly.w.len() != ly.n_in * ly.n_out || ly.bias.len() != ly.n_out {
                return Err(SplitError::bad_input(at, format!("{} inputs and {} outputs do not fit {} weights and {} biases", ly.n_in, ly.n_out, ly.w.len(), ly.bias.len())));
            }
            if ly.act > ACT_MAX {
                return Err(SplitError::bad_input(at, format!("activation {} is not known", ly.act)));
            }
            if l > 0 && self.layers[l - 1].n_out != ly.n_in {
                return Err(SplitError::bad_input(at, format!("{} inputs after a layer of {} outputs", ly.n_in, self.layers[l - 1].n_out)));
            }
        }
        Ok(())
    }

    pub(crate) fn zeros_like(&self) -> Network {
        Network {
            weights_f32: false,
            clip: None,
            arithmetic: self.arithmetic,
            layers: self
                .layers
                .iter()
                .map(|l| DenseLayer { n_in: l.n_in, n_out: l.n_out, act: l.act, w: vec![0.0; l.w.len()], bias: vec![0.0; l.bias.len()] })
                .collect(),
        }
    }
}

fn bad(at: &str, reason: impl Into<String>) -> SplitError {
    SplitError::bad_input(at, reason)
}

impl Network {
    /// Reads a dense network from the bytes of an ONNX file. See the module documentation for the forms read.
    pub fn from_onnx(bytes: &[u8]) -> SplitResult<Network> {
        let model = Model::from_bytes(bytes)?;
        if model.inputs.len() != 1 || model.outputs.len() != 1 {
            return Err(bad("ONNX model", format!("{} inputs and {} outputs: a dense network has one of each", model.inputs.len(), model.outputs.len())));
        }
        // who reads each value (constants are not followed)
        let mut readers: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (k, n) in model.nodes.iter().enumerate() {
            for name in &n.inputs {
                if !name.is_empty() && !model.constants.contains_key(name) {
                    readers.entry(name.as_str()).or_default().push(k);
                }
            }
        }
        let constant = |at: &str, name: &str| -> SplitResult<&Tensor> {
            let t = model.constants.get(name).ok_or_else(|| bad(at, format!("{name} is not a constant")))?;
            if t.dtype == Dtype::I64 {
                return Err(SplitError::unsupported_dtype("INT64", format!("constant {name}")));
            }
            Ok(t)
        };
        let mut layers: Vec<DenseLayer> = Vec::new();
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
                    let &[r, c] = &b.dims[..] else {
                        return Err(bad(&at, format!("the weights have shape {:?}: two dimensions are needed", b.dims)));
                    };
                    all_f32 &= b.dtype == Dtype::F32;
                    // stored [outputs][inputs] with transB = 1, [inputs][outputs] otherwise
                    let (n_out, n_in, w) = if n.int("transB", 0)? != 0 {
                        (r, c, b.data.clone())
                    } else {
                        let mut w = Vec::with_capacity(r * c);
                        for i in 0..c {
                            for j in 0..r {
                                w.push(b.data[j * c + i]);
                            }
                        }
                        (c, r, w)
                    };
                    let bias = match n.inputs.get(2).filter(|s| !s.is_empty()) {
                        None => vec![0.0; n_out],
                        Some(name) => {
                            let t = constant(&at, name)?;
                            all_f32 &= t.dtype == Dtype::F32;
                            bias_of(&at, t, n_out)?
                        }
                    };
                    layers.push(DenseLayer { n_in, n_out, act: ACT_NONE, w, bias });
                }
                "MatMul" => {
                    if n.inputs.len() != 2 || n.inputs[0] != cur {
                        return Err(bad(&at, "MatMul must be (the value of the layer below) times (a constant matrix)"));
                    }
                    let b = constant(&at, &n.inputs[1])?;
                    let &[r, c] = &b.dims[..] else {
                        return Err(bad(&at, format!("the weights have shape {:?}: two dimensions are needed", b.dims)));
                    };
                    all_f32 &= b.dtype == Dtype::F32;
                    let mut w = Vec::with_capacity(r * c);
                    for i in 0..c {
                        for j in 0..r {
                            w.push(b.data[j * c + i]);
                        }
                    }
                    layers.push(DenseLayer { n_in: r, n_out: c, act: ACT_NONE, w, bias: vec![0.0; c] });
                }
                "Add" => {
                    // the bias of a MatMul layer: only directly after it, with a constant
                    let other: Vec<&String> = n.inputs.iter().filter(|s| s.as_str() != cur).collect();
                    let last = layers.last_mut().filter(|l| l.act == ACT_NONE && l.bias.iter().all(|&v| v == 0.0));
                    let (Some(last), [name]) = (last, &other[..]) else {
                        return Err(bad(&at, "Add is read only as the bias of the dense layer before it (scripts/onnx_import.py converts a normalisation of the inputs)"));
                    };
                    let t = constant(&at, name)?;
                    all_f32 &= t.dtype == Dtype::F32;
                    last.bias = bias_of(&at, t, last.n_out)?;
                }
                "Tanh" | "Relu" | "Sigmoid" | "Elu" | "LeakyRelu" => {
                    let act = match n.op.as_str() {
                        "Tanh" => ACT_TANH,
                        "Relu" => ACT_RELU,
                        "Sigmoid" => ACT_SIGMOID,
                        "Elu" => ACT_ELU,
                        _ => ACT_LEAKY_RELU,
                    };
                    // the attribute is a 32-bit number in the file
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
        let net = Network { layers, weights_f32: all_f32, clip: None, arithmetic: Arithmetic::of(if all_f32 { Format::F32 } else { Format::F64 }) };
        net.check()?;
        Ok(net)
    }

    /// [`Network::from_onnx`] of a file.
    pub fn from_onnx_file(path: impl AsRef<std::path::Path>) -> SplitResult<Network> {
        let path = path.as_ref();
        Network::from_onnx(&std::fs::read(path).map_err(|e| SplitError::io(path, &e))?)
    }
}

/// A bias of one value per output: a tensor of `n_out` elements in one dimension, or in two with a first of 1.
fn bias_of(at: &str, t: &Tensor, n_out: usize) -> SplitResult<Vec<f64>> {
    let flat = matches!(&t.dims[..], [n] if *n == n_out) || matches!(&t.dims[..], [1, n] if *n == n_out);
    if !flat {
        return Err(bad(at, format!("the bias has shape {:?}: one value per output ({n_out}) is needed", t.dims)));
    }
    Ok(t.data.clone())
}

fn check_inputs(net: &Network, inputs: &[Vec<f64>]) -> SplitResult<()> {
    net.check()?;
    let n_in = net.layers[0].n_in;
    for (s, x) in inputs.iter().enumerate() {
        if x.len() != n_in {
            return Err(bad(&format!("inputs[{s}]"), format!("{} values for a network of {n_in} inputs", x.len())));
        }
    }
    Ok(())
}

/// Runs the network on one device: one output vector per input vector.
pub fn infer(net: &Network, inputs: &[Vec<f64>]) -> SplitResult<Vec<Vec<f64>>> {
    check_inputs(net, inputs)?;
    let mut out = Vec::with_capacity(inputs.len());
    let n = net.arithmetic.format;
    for x in inputs {
        let mut a: Vec<f64> = x.iter().map(|&v| n.round(v)).collect();
        for ly in &net.layers {
            let mut next = Vec::with_capacity(ly.n_out);
            for i in 0..ly.n_out {
                let mut acc = 0.0f64;
                for (w, v) in ly.w[i * ly.n_in..(i + 1) * ly.n_in].iter().zip(&a) {
                    acc = n.add(acc, n.mul(*w, *v));
                }
                acc = n.add(acc, ly.bias[i]);
                next.push(net.arithmetic.activate(ly.act, acc));
            }
            a = next;
        }
        if let Some((lo, hi)) = net.clip {
            for y in a.iter_mut() {
                *y = clip_value(*y, lo, hi);
            }
        }
        out.push(a);
    }
    Ok(out)
}

/// The result of [`infer_split`].
#[derive(Clone, Debug, PartialEq)]
pub struct SplitRun {
    /// One output vector per input vector.
    pub outputs: Vec<Vec<f64>>,
    /// The number of devices: one more than the largest device number of the assignment.
    pub devices: usize,
    /// `bytes[a * devices + b]`: bytes of unit values device `a` sent to device `b` over the whole batch (one
    /// value of the format each, 4 or 8 bytes; a value goes once per input vector to each device that has a row reading it).
    pub bytes: Vec<u64>,
    /// `memory_bytes[d]`: what device `d` keeps: its rows' weights and biases at [`Network::bytes_per_weight`]
    /// each, and one value of the format (4 or 8 bytes) for each input unit it holds and for each value it
    /// receives.
    pub memory_bytes: Vec<u64>,
}

/// Runs the network with the units spread over devices: `device_of_unit[u]` is the device of unit `u` (inputs
/// first, then the rows layer by layer). Each device computes its own rows from its own weights and the values it
/// holds or was sent. The outputs have the bits of [`infer`] for every assignment.
pub fn infer_split(net: &Network, device_of_unit: &[usize], inputs: &[Vec<f64>]) -> SplitResult<SplitRun> {
    check_inputs(net, inputs)?;
    let widths = net.widths();
    let off = crate::build::mlp_offsets(&widths);
    if device_of_unit.len() != net.units() {
        return Err(bad("device_of_unit", format!("{} entries for a network of {} units", device_of_unit.len(), net.units())));
    }
    let nd = device_of_unit.iter().max().map_or(1, |&d| d + 1);
    let nl = net.layers.len();
    // the devices with a row in each layer, and what each device keeps
    let mut readers: Vec<Vec<usize>> = Vec::with_capacity(nl);
    let mut memory_bytes = vec![0u64; nd];
    let n = net.arithmetic.format;
    for &d in &device_of_unit[..widths[0]] {
        memory_bytes[d] += n.bytes();
    }
    for (l, ly) in net.layers.iter().enumerate() {
        let mut r: Vec<usize> = device_of_unit[off[l + 1]..off[l + 2]].to_vec();
        for &d in &r {
            memory_bytes[d] += net.bytes_per_weight() * (ly.n_in as u64 + 1);
        }
        r.sort_unstable();
        r.dedup();
        for j in 0..ly.n_in {
            for &d in &r {
                if d != device_of_unit[off[l] + j] {
                    memory_bytes[d] += n.bytes();
                }
            }
        }
        readers.push(r);
    }
    let mut bytes = vec![0u64; nd * nd];
    let mut outputs = Vec::with_capacity(inputs.len());
    for x in inputs {
        // held[d][j]: the value of unit j of the current layer as device d holds it (None: it does not hold it)
        let mut held: Vec<Vec<Option<f64>>> = vec![vec![None; widths[0]]; nd];
        for (j, &v) in x.iter().enumerate() {
            held[device_of_unit[j]][j] = Some(n.round(v));
        }
        for (l, ly) in net.layers.iter().enumerate() {
            // every unit of the layer below goes once to each other device with a row of this layer
            for j in 0..ly.n_in {
                let owner = device_of_unit[off[l] + j];
                let v = held[owner][j];
                for &r in &readers[l] {
                    if r != owner {
                        held[r][j] = v;
                        bytes[owner * nd + r] += n.bytes();
                    }
                }
            }
            let mut next: Vec<Vec<Option<f64>>> = vec![vec![None; ly.n_out]; nd];
            for i in 0..ly.n_out {
                let d = device_of_unit[off[l + 1] + i];
                let mut acc = 0.0f64;
                for (j, w) in ly.w[i * ly.n_in..(i + 1) * ly.n_in].iter().enumerate() {
                    // a device reads only what it holds
                    let v = held[d][j].ok_or_else(|| bad("run", format!("device {d} does not hold unit {} that its row needs", off[l] + j)))?;
                    acc = n.add(acc, n.mul(*w, v));
                }
                acc = n.add(acc, ly.bias[i]);
                next[d][i] = Some(net.arithmetic.activate(ly.act, acc));
            }
            held = next;
        }
        // each output is read from its own device
        let mut y = Vec::with_capacity(widths[nl]);
        for o in 0..widths[nl] {
            let v = held[device_of_unit[off[nl] + o]][o].expect("computed above");
            y.push(match net.clip {
                Some((lo, hi)) => clip_value(v, lo, hi),
                None => v,
            });
        }
        outputs.push(y);
    }
    Ok(SplitRun { outputs, devices: nd, bytes, memory_bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorCode;

    // a small writer of the ONNX wire format, for the tests only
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
    /// A constant of 64-bit (`wide`) or 32-bit floating point.
    fn tensor(name: &str, dims: &[u64], values: &[f64], wide: bool) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            t.extend(int_field(1, d));
        }
        t.extend(int_field(2, if wide { 11 } else { 1 }));
        t.extend(bytes_field(8, name.as_bytes()));
        let raw: Vec<u8> = if wide { values.iter().flat_map(|v| v.to_le_bytes()).collect() } else { values.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect() };
        t.extend(bytes_field(9, &raw));
        t
    }
    fn int_attr(name: &str, v: u64) -> Vec<u8> {
        let mut a = bytes_field(1, name.as_bytes());
        a.extend(int_field(3, v));
        a.extend(int_field(20, 2));
        a
    }
    fn float_attr(name: &str, v: f32) -> Vec<u8> {
        let mut a = bytes_field(1, name.as_bytes());
        varint(2 << 3 | 5, &mut a);
        a.extend(v.to_le_bytes());
        a.extend(int_field(20, 1));
        a
    }
    fn node(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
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
    /// A model with input `x` (a batch of rows of `n_in` values) and output `y`.
    fn model(nodes: &[Vec<u8>], constants: &[Vec<u8>], n_in: u64, wide: bool) -> Vec<u8> {
        let mut g = Vec::new();
        for n in nodes {
            g.extend(bytes_field(1, n));
        }
        for t in constants {
            g.extend(bytes_field(5, t));
        }
        let value = |name: &str, width: u64| {
            let mut shape = bytes_field(1, &bytes_field(2, b"N"));
            shape.extend(bytes_field(1, &int_field(1, width)));
            let mut t = int_field(1, if wide { 11 } else { 1 });
            t.extend(bytes_field(2, &shape));
            let mut v = bytes_field(1, name.as_bytes());
            v.extend(bytes_field(2, &bytes_field(1, &t)));
            v
        };
        g.extend(bytes_field(11, &value("x", n_in)));
        g.extend(bytes_field(12, &value("y", 1)));
        let mut m = bytes_field(7, &g);
        m.extend(bytes_field(8, &int_field(2, 17)));
        m
    }
    /// Deterministic numbers in (-1, 1); with `narrow` each is a 32-bit value.
    fn numbers(seed: u64, n: usize, narrow: bool) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
                if narrow {
                    f64::from(v as f32)
                } else {
                    v
                }
            })
            .collect()
    }
    fn same_bits(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
    }

    /// 3 -> 4 (Gemm, weights stored [out][in], Relu) -> 2 (MatMul by [in][out], Add), 64-bit.
    fn two_layer_model() -> (Vec<u8>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let (w0, b0) = (numbers(1, 12, false), numbers(2, 4, false));
        let (w1, b1) = (numbers(3, 8, false), numbers(4, 2, false)); // stored [4][2]
        let m = model(
            &[
                node("Gemm", &["x", "w0", "b0"], "h", &[int_attr("transB", 1)]),
                node("Relu", &["h"], "r", &[]),
                node("MatMul", &["r", "w1"], "m", &[]),
                node("Add", &["m", "b1"], "a", &[]),
                node("Identity", &["a"], "y", &[]),
            ],
            &[tensor("w0", &[4, 3], &w0, true), tensor("b0", &[4], &b0, true), tensor("w1", &[4, 2], &w1, true), tensor("b1", &[2], &b1, true)],
            3,
            true,
        );
        (m, w0, b0, w1, b1)
    }

    #[test]
    fn a_chain_of_dense_layers_is_read_as_stored() {
        let (m, w0, b0, w1, b1) = two_layer_model();
        let net = Network::from_onnx(&m).unwrap();
        assert_eq!(net.widths(), [3, 4, 2]);
        assert!(!net.weights_f32 && net.clip.is_none());
        assert_eq!((net.layers[0].act, net.layers[1].act), (ACT_RELU, ACT_NONE));
        assert_eq!((&net.layers[0].w, &net.layers[0].bias, &net.layers[1].bias), (&w0, &b0, &b1));
        // the second layer's matrix is stored [inputs][outputs]: weight(1, i, j) is its element [j][i]
        for i in 0..2 {
            for j in 0..4 {
                assert_eq!(net.weight(1, i, j).to_bits(), w1[j * 2 + i].to_bits());
            }
        }
        // one device: the bits of the general evaluator on the same file (64-bit model)
        let x: Vec<Vec<f64>> = (0..5).map(|s| numbers(10 + s, 3, false)).collect();
        let y = infer(&net, &x).unwrap();
        let general = Model::from_bytes(&m).unwrap();
        for (xs, ys) in x.iter().zip(&y) {
            let got = general.run(&[Tensor::new(Dtype::F64, vec![1, 3], xs.clone()).unwrap()]).unwrap();
            assert!(same_bits(&[got[0].data.clone()], &[ys.clone()]));
        }
    }

    #[test]
    fn forms_that_are_not_a_plain_chain_stop_with_a_code() {
        let w = tensor("w", &[2, 3], &numbers(1, 6, true), false);
        let k = tensor("k", &[3], &[1.0, 2.0, 3.0], false);
        let code = |nodes: &[Vec<u8>], constants: &[Vec<u8>]| Network::from_onnx(&model(nodes, constants, 3, false)).unwrap_err().code;
        let gemm = |attrs: &[Vec<u8>]| node("Gemm", &["x", "w"], "y", attrs);
        // a plain one is read, and says its weights are 32-bit
        let net = Network::from_onnx(&model(&[gemm(&[int_attr("transB", 1)])], &[w.clone()], 3, false)).unwrap();
        assert!(net.weights_f32);
        assert_eq!((net.bytes_per_weight(), &net.layers[0].bias), (4, &vec![0.0, 0.0]));
        // a scale on the weights, a normalisation of the inputs, two activations, a branch
        assert_eq!(code(&[gemm(&[int_attr("transB", 1), float_attr("alpha", 0.5)])], &[w.clone()]), ErrorCode::BadInput);
        assert_eq!(code(&[node("Sub", &["x", "k"], "s", &[]), node("Gemm", &["s", "w"], "y", &[int_attr("transB", 1)])], &[w.clone(), k.clone()]), ErrorCode::BadInput);
        assert_eq!(
            code(&[node("Gemm", &["x", "w"], "h", &[int_attr("transB", 1)]), node("Relu", &["h"], "r", &[]), node("Tanh", &["r"], "y", &[])], &[w.clone()]),
            ErrorCode::BadInput
        );
        assert_eq!(
            code(&[node("Gemm", &["x", "w"], "h", &[int_attr("transB", 1)]), node("Relu", &["h"], "y", &[]), node("Tanh", &["h"], "z", &[])], &[w.clone()]),
            ErrorCode::BadInput
        );
        // an operator Dyne does not support at all keeps its own code
        assert_eq!(code(&[node("Loop", &["x", "w"], "y", &[])], &[w.clone()]), ErrorCode::UnsupportedOp);
    }

    #[test]
    fn a_model_of_32_bit_weights_is_computed_in_32_bits() {
        // 3 -> 2 with tanh, stored in 32 bits
        let (w, b) = (numbers(11, 6, true), numbers(12, 2, true));
        let m = model(
            &[node("Gemm", &["x", "w", "b"], "h", &[int_attr("transB", 1)]), node("Tanh", &["h"], "y", &[])],
            &[tensor("w", &[2, 3], &w, false), tensor("b", &[2], &b, false)],
            3,
            false,
        );
        let net = Network::from_onnx(&m).unwrap();
        assert_eq!(net.arithmetic, Arithmetic::of(Format::F32));
        let x = numbers(13, 3, true);
        let got = infer(&net, &[x.clone()]).unwrap();
        // the same loop written in f32, with Dyne's tanh of the 32-bit sum rounded to 32 bits
        for i in 0..2 {
            let mut acc = 0.0f32;
            for j in 0..3 {
                acc += w[i * 3 + j] as f32 * x[j] as f32;
            }
            acc += b[i] as f32;
            assert_eq!(got[0][i].to_bits(), f64::from(crate::num::tanh(f64::from(acc)) as f32).to_bits());
        }
        // split over two devices: the same bits, 4 bytes a value
        let split = infer_split(&net, &[0, 1, 0, 1, 0], &[x.clone()]).unwrap();
        assert!(same_bits(&split.outputs, &got));
        assert_eq!(split.bytes.iter().sum::<u64>() % 4, 0);
        // computed in 64 bits the result is another number
        let mut wide = net.clone();
        wide.arithmetic = Arithmetic::of(Format::F64);
        assert!(!same_bits(&infer(&wide, &[x]).unwrap(), &got));
    }

    #[test]
    fn a_split_run_has_the_bits_of_one_device() {
        let (m, ..) = two_layer_model();
        let net = Network::from_onnx(&m).unwrap();
        let x: Vec<Vec<f64>> = (0..7).map(|s| numbers(20 + s, 3, false)).collect();
        let single = infer(&net, &x).unwrap();
        // units: 0..3 inputs, 3..7 the rows of layer 1, 7..9 the outputs
        for assign in [vec![0; 9], vec![0, 0, 0, 0, 0, 1, 1, 0, 1], vec![2, 1, 0, 0, 1, 2, 0, 1, 2], (0..9).collect::<Vec<_>>()] {
            let split = infer_split(&net, &assign, &x).unwrap();
            assert!(same_bits(&split.outputs, &single), "assignment {assign:?}");
        }
        // what is sent and kept, by hand, for the layer cut in the middle: inputs and rows 3, 4 and output 7 on device 0
        let s = infer_split(&net, &[0, 0, 0, 0, 0, 1, 1, 0, 1], &x).unwrap();
        // per input vector: 3 inputs to device 1; rows 3, 4 to device 1 and rows 5, 6 to device 0 (both hold an output)
        assert_eq!((s.bytes[1], s.bytes[2]), (7 * (3 + 2) * 8, 7 * 2 * 8));
        // device 0: 3 inputs (24) + rows 3, 4 (2 * 4 * 8) + output 7 (5 * 8) + received rows 5, 6 (16)
        // device 1: rows 5, 6 (64) + output 8 (40) + received 3 inputs (24) + received rows 3, 4 (16)
        assert_eq!(s.memory_bytes, [24 + 64 + 40 + 16, 64 + 40 + 24 + 16]);
        assert_eq!(infer_split(&net, &[0; 8], &x).unwrap_err().code, ErrorCode::BadInput);
    }

    #[test]
    fn a_layer_too_large_for_one_device_runs_split_inside_the_layer() {
        // one layer of 1024 x 1024 weights in 32 bits: 4 MiB; two devices of 3 MiB may use 90 % each
        let n = 1024usize;
        let w = numbers(5, n * n, true);
        let b = numbers(6, n, true);
        let m = model(&[node("Gemm", &["x", "w", "b"], "y", &[int_attr("transB", 1)])], &[tensor("w", &[n as u64, n as u64], &w, false), tensor("b", &[n as u64], &b, false)], n as u64, false);
        let net = Network::from_onnx(&m).unwrap();
        assert!(net.weights_f32);
        let x = vec![numbers(7, n, true)];
        let single = infer(&net, &x).unwrap();
        // the inputs and the first 512 rows on device 0, the other 512 rows on device 1
        let assign: Vec<usize> = (0..2 * n).map(|u| usize::from(u >= n + n / 2)).collect();
        let split = infer_split(&net, &assign, &x).unwrap();
        assert!(same_bits(&split.outputs, &single));
        let limit = 3 * 1024 * 1024 * 9 / 10;
        assert!(split.memory_bytes.iter().all(|&bytes| bytes <= limit), "{:?} against {limit}", split.memory_bytes);
        // on one device the layer alone is over the limit
        assert!(infer_split(&net, &vec![0; 2 * n], &x).unwrap().memory_bytes[0] > limit);
    }

    #[test]
    fn a_stored_model_runs_with_the_bits_of_mlp_core() {
        // a .dynm file of 2 -> 2 (tanh) -> 1, 64-bit weights, with an output clip
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend(b"DYNM");
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(2u16.to_le_bytes()); // flag bit 1: clip
        for v in [2u32, 2, 9, 0] {
            bytes.extend(v.to_le_bytes());
        }
        for v in [1u32, 2, 2, ACT_TANH, 1, 2, 1, ACT_NONE] {
            bytes.extend(v.to_le_bytes());
        }
        for v in [-0.3f64, 0.3] {
            bytes.extend(v.to_le_bytes());
        }
        for v in numbers(8, 9, false) {
            bytes.extend(v.to_le_bytes());
        }
        let mut m = std::boxed::Box::new(mlp_core::new_mlp());
        m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
        assert_eq!(m.model_load(bytes.len()), mlp_core::LOAD_OK);
        let net = Network::from_mlp(&m).unwrap();
        assert_eq!(net.clip, Some((-0.3, 0.3)));
        let x: Vec<Vec<f64>> = (0..20).map(|s| numbers(30 + s, 2, false)).collect();
        let got = infer(&net, &x).unwrap();
        let split = infer_split(&net, &[0, 1, 1, 0, 1], &x).unwrap();
        let mut clipped = 0;
        for (xs, ys) in x.iter().zip(&got) {
            let mut y = [0.0];
            m.eval_point(xs, &mut y);
            assert_eq!(y[0].to_bits(), ys[0].to_bits());
            clipped += usize::from(y[0] == 0.3 || y[0] == -0.3);
        }
        assert!(same_bits(&split.outputs, &got));
        // the clip was reached by some inputs and not by all
        assert!(clipped > 0 && clipped < 20, "{clipped}");
    }
}
