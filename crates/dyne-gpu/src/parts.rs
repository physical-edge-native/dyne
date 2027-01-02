//! What each device of a divided model computes, as ONNX files.
//!
//! A device computes, waits for values of other devices, and computes on. What it computes between two such waits is a
//! [`Piece`]: one ONNX file. A node of the model that several devices share is in the files of all of them, each time with
//! the elements that device has; a file holds the weights those elements read and no others.
//!
//! The device of every point is the one a plan gives ([`dyne_split::opcoupling::OpCoupling::device_of_point`]); an
//! element-by-element result is computed where its operand is, as in [`dyne_split::oprun`]. So the values that go from
//! one device to another are the ones [`dyne_split::oprun::infer_split`] counts.
//!
//! The values of a file's inputs and outputs are tensors of one dimension: the elements listed in [`Port::elements`].

use std::collections::BTreeMap;

use dyne_split::engine::Stretch;
use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::opgraph::{Kind, Op, OpGraph, ValueId};

use crate::lower::{self, Emit, Needs};

/// Elements that a piece is given or gives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Port {
    /// The name of the tensor in the file.
    pub name: String,
    /// The value of the model ([`OpGraph::values`]) and which of its elements, in increasing order.
    pub value: ValueId,
    pub elements: Vec<u32>,
    /// Whether they are whole numbers (INT64 in the file).
    pub int: bool,
}

/// What one device computes between two waits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub device: usize,
    /// 0 for a piece that needs the model's inputs only; otherwise one more than that of the latest piece of another
    /// device that it waits for. Pieces of one stage do not wait for each other.
    pub stage: usize,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    /// The ONNX file.
    pub onnx: Vec<u8>,
}

impl Piece {
    /// A file name for it: `part-<device>-stage-<stage>.onnx`.
    pub fn file_name(&self) -> String {
        format!("part-{}-stage-{}.onnx", self.device, self.stage)
    }
}

/// A divided model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pieces {
    pub devices: usize,
    pub format: Format,
    /// In an order in which each comes after the pieces it waits for.
    pub pieces: Vec<Piece>,
    /// `sent[a * devices + b]`: bytes of values device `a` sends to device `b` in one inference, each element once.
    pub sent: Vec<u64>,
}

/// The device of elements that are stored in the model.
const FREE: u32 = u32::MAX;

fn owner(g: &OpGraph, owners: &[Vec<u32>], v: ValueId, e: usize) -> u32 {
    let (r, e) = g.root(v, e);
    owners[r].get(e).copied().unwrap_or(FREE)
}

/// The device of element `i` of an element-by-element node: that of its first operand that is not stored.
fn follows(g: &OpGraph, owners: &[Vec<u32>], op: &Op, i: usize) -> u32 {
    let of = |v: ValueId, e: usize| owner(g, owners, v, e);
    let first = |list: &[u32]| list.iter().copied().find(|&d| d != FREE).unwrap_or(0);
    match op {
        Op::Unary { x, .. } | Op::BatchNorm { x, .. } => first(&[of(*x, i)]),
        Op::Binary { a, b, ia, ib, .. } => first(&[of(*a, ia.at(i)), of(*b, ib.at(i))]),
        Op::Where { c, a, b, ic, ia, ib } => first(&[of(*a, ia.at(i)), of(*b, ib.at(i)), of(*c, ic.at(i))]),
        Op::Lookup { indices, post, .. } => first(&[of(*indices, i / post % g.values[*indices].len())]),
        _ => unreachable!("the other operators have points"),
    }
}

/// Per value of the model, the device that has each of its elements (empty for a stored value and a view).
pub fn owners(g: &OpGraph, device_of_point: &[usize]) -> SplitResult<Vec<Vec<u32>>> {
    if device_of_point.len() != g.points() {
        return Err(SplitError::bad_input("device_of_point", format!("the model has {} points and {} devices were given", g.points(), device_of_point.len())));
    }
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); g.values.len()];
    for r in g.point_ranges() {
        out[r.value] = device_of_point[r.first..r.first + r.len].iter().map(|&d| d as u32).collect();
    }
    for n in g.nodes.iter().filter(|n| n.op.is_elementwise()) {
        out[n.out] = (0..g.values[n.out].len()).map(|i| follows(g, &out, &n.op, i)).collect();
    }
    Ok(out)
}

/// Writes the pieces of the model `g` whose point `p` ([`OpGraph::point_ranges`]) is on device `device_of_point[p]`.
/// An operator that cannot be written is `E_UNSUPPORTED_OP` naming it.
pub fn write(g: &OpGraph, device_of_point: &[usize]) -> SplitResult<Pieces> {
    let devices = device_of_point.iter().max().map_or(1, |d| d + 1);

    let owners = owners(g, device_of_point)?;

    // the nodes of every piece, with the elements the piece computes; and what each node reads
    struct Task {
        own: Vec<u32>,
        needs: Needs,
    }
    let mut stage_of: BTreeMap<(ValueId, u32), usize> = BTreeMap::new();
    let mut pieces: BTreeMap<(usize, u32), Vec<(usize, Task)>> = BTreeMap::new();
    for (k, n) in g.nodes.iter().enumerate() {
        let mut own_of: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (i, &d) in owners[n.out].iter().enumerate() {
            own_of.entry(d).or_default().push(i as u32);
        }
        for (d, own) in own_of {
            let mut note = Emit::noting(g);
            lower::node(&mut note, k, &own)?;
            let needs = note.needs();
            let mut stage = 0;
            for (&v, elements) in &needs {
                let mut from: Vec<u32> = elements.iter().map(|&e| owners[v][e as usize]).collect();
                from.sort_unstable();
                from.dedup();
                // (the model's inputs are there from the start, wherever they are needed)
                stage = from.iter().filter_map(|&o| stage_of.get(&(v, o)).map(|s| s + usize::from(o != d))).fold(stage, usize::max);
            }
            stage_of.insert((n.out, d), stage);
            pieces.entry((stage, d)).or_default().push((k, Task { own, needs }));
        }
    }

    // what every piece is given: all it reads and does not compute itself
    let mut given: BTreeMap<(usize, u32), Needs> = BTreeMap::new();
    // the elements of every node that are read outside the piece that computes them, or are outputs of the model
    let mut wanted = Needs::new();
    let mut sent = vec![0u64; devices * devices];
    let mut received: BTreeMap<(u32, ValueId), Vec<bool>> = BTreeMap::new();
    for (&(stage, d), tasks) in &pieces {
        let mut reads = Needs::new();
        for (_, task) in tasks {
            for (&v, elements) in &task.needs {
                let here = |e: &u32| owners[v][*e as usize] == d && stage_of.get(&(v, d)) == Some(&stage);
                reads.entry(v).or_default().extend(elements.iter().filter(|e| !here(e)));
            }
        }
        reads.retain(|_, list| !list.is_empty());
        for (&v, list) in &mut reads {
            list.sort_unstable();
            list.dedup();
            let has = received.entry((d, v)).or_insert_with(|| vec![false; owners[v].len()]);
            let size = if g.values[v].int { 8 } else { g.format.bytes() };
            for &e in list.iter() {
                let from = owners[v][e as usize];
                if from != d && !std::mem::replace(&mut has[e as usize], true) {
                    sent[from as usize * devices + d as usize] += size;
                }
            }
            if matches!(g.values[v].kind, Kind::Node(_)) {
                wanted.entry(v).or_default().extend(list.iter());
            }
        }
        given.insert((stage, d), reads);
    }
    for &v in &g.outputs {
        for e in 0..g.values[v].len() {
            let (r, e) = g.root(v, e);
            if matches!(g.values[r].kind, Kind::Node(_)) {
                wanted.entry(r).or_default().push(e as u32);
            }
        }
    }
    for list in wanted.values_mut() {
        list.sort_unstable();
        list.dedup();
    }

    let mut out = Vec::with_capacity(pieces.len());
    for ((stage, d), tasks) in pieces {
        let inputs = given.remove(&(stage, d)).unwrap_or_default();
        let mut outputs = Needs::new();
        for (k, _) in &tasks {
            let v = g.nodes[*k].out;
            let list: Vec<u32> = wanted.get(&v).into_iter().flatten().copied().filter(|&e| owners[v][e as usize] == d).collect();
            if !list.is_empty() {
                outputs.insert(v, list);
            }
        }
        // a piece whose results nobody reads is not computed
        if !outputs.is_empty() {
            out.push(piece(g, d as usize, stage, tasks.into_iter().map(|(k, task)| (k, task.own)), inputs, outputs)?);
        }
    }
    Ok(Pieces { devices, format: g.format, pieces: out, sent })
}

/// The file of the elements `own` of some nodes, in order, from `inputs`, with `outputs` as its results.
fn piece(g: &OpGraph, device: usize, stage: usize, own: impl Iterator<Item = (usize, Vec<u32>)>, inputs: Needs, outputs: Needs) -> SplitResult<Piece> {
    let ports = |what: &str, of: Needs| -> Vec<Port> { of.into_iter().map(|(v, elements)| Port { name: format!("{what}{v}"), value: v, elements, int: g.values[v].int }).collect() };
    let (inputs, outputs) = (ports("in", inputs), ports("out", outputs));
    let mut s = Emit::writing(g);
    for p in &inputs {
        s.hold(p.value, p.name.clone(), p.elements.clone());
    }
    for (k, own) in own {
        let name = lower::node(&mut s, k, &own)?;
        s.hold(g.nodes[k].out, name, own);
    }
    let onnx = s.finish(&inputs.iter().map(|p| (p.name.clone(), p.value, p.elements.len())).collect::<Vec<_>>(), &outputs.iter().map(|p| (p.name.clone(), p.value, &p.elements[..])).collect::<Vec<_>>())?;
    Ok(Piece { device, stage, inputs, outputs, onnx })
}

/// The file of a stretch of a runner ([`dyne_split::engine`]). Its inputs are what the nodes read and do not compute.
pub fn write_stretch(g: &OpGraph, stretch: &Stretch) -> SplitResult<Piece> {
    let wrong = |why: &str| SplitError::bad_input("stretch", format!("nodes {:?}: {why}", stretch.nodes));
    if stretch.nodes.1 > g.nodes.len() || stretch.nodes.0 + stretch.computes.len() != stretch.nodes.1 {
        return Err(wrong("they are not the model's, or not as many as the lists of elements"));
    }
    let listed = |runs: &[(usize, usize)]| -> Vec<u32> { runs.iter().flat_map(|r| r.0 as u32..r.1 as u32).collect() };
    let mut computed = Needs::new();
    let mut inputs = Needs::new();
    for (k, runs) in (stretch.nodes.0..).zip(&stretch.computes).filter(|x| !x.1.is_empty()) {
        let own = listed(runs);
        let mut note = Emit::noting(g);
        lower::node(&mut note, k, &own)?;
        for (v, elements) in note.needs() {
            let here = computed.get(&v).map_or(&[][..], |c| &c[..]);
            inputs.entry(v).or_default().extend(elements.into_iter().filter(|e| here.binary_search(e).is_err()));
        }
        computed.insert(g.nodes[k].out, own);
    }
    inputs.retain(|_, list| !list.is_empty());
    for list in inputs.values_mut() {
        list.sort_unstable();
        list.dedup();
    }
    if stretch.gives.iter().any(|s| s.is_empty()) || stretch.gives.windows(2).any(|w| w[0].value >= w[1].value) {
        return Err(wrong("what it gives is not in increasing order, each value once and with elements"));
    }
    let mut outputs = Needs::new();
    for share in &stretch.gives {
        let list = listed(&share.elements);
        if !computed.get(&share.value).is_some_and(|c| list.iter().all(|e| c.binary_search(e).is_ok())) {
            return Err(wrong(&format!("it does not compute what it is to give of {}", g.values[share.value].name)));
        }
        outputs.insert(share.value, list);
    }
    let own = (stretch.nodes.0..).zip(&stretch.computes).filter(|x| !x.1.is_empty()).map(|(k, runs)| (k, listed(runs)));
    piece(g, 0, stretch.nodes.0, own, inputs, outputs)
}
