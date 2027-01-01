//! Running the pieces of a divided model, each on the backend chosen for its device.
//!
//! The pieces are computed one after another in one process, in the order of their stages: several devices of a plan can
//! take turns on one GPU. The values that one piece gives another are handed on through the computer's memory.

use std::time::{Duration, Instant};

use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::{Kind, OpGraph};

use crate::parts::Pieces;
use crate::{Agreement, Backend, PieceId};

pub struct Session<'a> {
    g: &'a OpGraph,
    pieces: &'a Pieces,
    backends: Vec<Box<dyn Backend + 'a>>,
    /// Per piece: its backend and the number it has there.
    loaded: Vec<(usize, PieceId)>,
}

/// The result of one inference.
#[derive(Clone, Debug)]
pub struct Inference {
    pub outputs: Vec<Tensor>,
    /// Per device: the time its pieces took, with the way of the values to the backend and back.
    pub time: Vec<Duration>,
}

fn dtype(int: bool, format: Format) -> Dtype {
    match (int, format) {
        (true, _) => Dtype::I64,
        (_, Format::F32) => Dtype::F32,
        (_, Format::F64) => Dtype::F64,
    }
}

impl<'a> Session<'a> {
    /// Loads every piece into `backends[backend_of_device[its device]]`.
    pub fn new(g: &'a OpGraph, pieces: &'a Pieces, mut backends: Vec<Box<dyn Backend + 'a>>, backend_of_device: &[usize]) -> SplitResult<Session<'a>> {
        if backend_of_device.len() != pieces.devices || backend_of_device.iter().any(|&b| b >= backends.len()) {
            return Err(SplitError::bad_input("backend_of_device", format!("{} devices need one of {} backends each", pieces.devices, backends.len())));
        }
        let mut loaded = Vec::with_capacity(pieces.pieces.len());
        for p in &pieces.pieces {
            let b = backend_of_device[p.device];
            loaded.push((b, backends[b].load(p)?));
        }
        Ok(Session { g, pieces, backends, loaded })
    }

    /// How the results agree with Dyne's own arithmetic on one CPU: in bits only if that arithmetic computes every piece.
    pub fn agreement(&self) -> Agreement {
        self.loaded.iter().fold(Agreement::BitExact, |a, &(b, _)| a.and(self.backends[b].agreement(self.pieces.format)))
    }

    /// One inference: `inputs[k]` is the model's input `g.inputs[k]`.
    pub fn run(&mut self, inputs: &[Tensor]) -> SplitResult<Inference> {
        let g = self.g;
        if inputs.len() != g.inputs.len() || inputs.iter().zip(&g.inputs).any(|(t, &v)| t.dims != g.values[v].dims) {
            return Err(SplitError::bad_input("inputs", "their number or their shapes are not those of the model's inputs"));
        }
        let mut values: Vec<Vec<f64>> = vec![Vec::new(); g.values.len()];
        for (t, &v) in inputs.iter().zip(&g.inputs) {
            values[v] = t.data.clone();
        }
        let mut time = vec![Duration::ZERO; self.pieces.devices];
        for (p, &(b, id)) in self.pieces.pieces.iter().zip(&self.loaded) {
            let given = p
                .inputs
                .iter()
                .map(|port| Tensor::new(dtype(port.int, g.format), vec![port.elements.len()], port.elements.iter().map(|&e| values[port.value][e as usize]).collect()))
                .collect::<SplitResult<Vec<_>>>()?;
            let start = Instant::now();
            let got = self.backends[b].run(id, &given)?;
            time[p.device] += start.elapsed();
            if got.len() != p.outputs.len() {
                return Err(SplitError::bad_input("backend", format!("{} tensors came back for the {} outputs of {}", got.len(), p.outputs.len(), p.file_name())));
            }
            for (port, t) in p.outputs.iter().zip(got) {
                if t.data.len() != port.elements.len() {
                    return Err(SplitError::bad_input("backend", format!("{} numbers came back for the {} of {}", t.data.len(), port.elements.len(), port.name)));
                }
                let all = &mut values[port.value];
                all.resize(g.values[port.value].len(), f64::NAN);
                port.elements.iter().zip(t.data).for_each(|(&e, x)| all[e as usize] = x);
            }
        }
        let mut outputs = Vec::with_capacity(g.outputs.len());
        for &v in &g.outputs {
            let mut stored = std::collections::BTreeMap::new();
            let mut data = Vec::with_capacity(g.values[v].len());
            for e in 0..g.values[v].len() {
                let (r, e) = g.root(v, e);
                if matches!(g.values[r].kind, Kind::Const { .. }) {
                    data.push(stored.entry(r).or_insert_with(|| g.stored(r).unwrap_or_default()).get(e).copied().unwrap_or(f64::NAN));
                } else {
                    data.push(values[r][e]);
                }
            }
            let mut t = Tensor::new(dtype(g.values[v].int, g.format), g.values[v].dims.clone(), data)?;
            t.name = g.values[v].name.clone();
            outputs.push(t);
        }
        Ok(Inference { outputs, time })
    }
}
