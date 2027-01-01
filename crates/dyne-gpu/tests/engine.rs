//! Stretches of a model computed through the interface a runner uses (`dyne_split::engine`), for several devices and in
//! several turns (issue #600). The runner here is the smallest that obeys the interface: it goes round the devices and
//! computes the next stretch whose values are there. Through ONNX Runtime only with the Cargo feature `onnxruntime`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

#[path = "../../dyne-split/tests/common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet};

use dyne_gpu::cpu::DyneCpu;
use dyne_gpu::engine::PieceEngine;
use dyne_gpu::models::{self, drawn};
use dyne_gpu::{parts, Agreement};
use dyne_split::engine::{cut, Engine, Share, Stretch};
use dyne_split::error::ErrorCode;
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::{Kind, OpGraph};
use dyne_split::oprun::{infer, reads};

/// The elements as runs.
fn runs(elements: impl IntoIterator<Item = usize>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for e in elements {
        match out.last_mut() {
            Some(r) if r.1 == e => r.1 += 1,
            _ => out.push((e, e + 1)),
        }
    }
    out
}

fn inputs(g: &OpGraph) -> Vec<Tensor> {
    let dtype = if g.format == Format::F32 { Dtype::F32 } else { Dtype::F64 };
    g.inputs.iter().map(|&v| Tensor::new(dtype, g.values[v].dims.clone(), drawn(4, g.values[v].len(), g.format)).unwrap()).collect()
}

/// Runs the model with the nodes cut into `turns` turns, each device with an engine of its own, and returns the outputs.
fn in_turns(g: &OpGraph, devices: &[usize], turns: usize, new: &mut dyn FnMut() -> Box<dyn Engine>) -> Vec<Vec<f64>> {
    let owners = parts::owners(g, devices).unwrap();
    let nd = devices.iter().max().unwrap() + 1;
    // per device and value: the elements it reads; per value: the last node that reads each element
    let mut read: Vec<BTreeMap<usize, BTreeSet<usize>>> = vec![BTreeMap::new(); nd];
    let mut last: Vec<Vec<usize>> = g.values.iter().map(|v| vec![0; v.len()]).collect();
    for (k, n) in g.nodes.iter().enumerate() {
        for i in 0..g.values[n.out].len() {
            for (v, e) in reads(g, k, i).into_iter().filter(|x| !matches!(g.values[x.0].kind, Kind::Const { .. })) {
                read[owners[n.out][i] as usize].entry(v).or_default().insert(e);
                last[v][e] = k;
            }
        }
    }
    for &v in &g.outputs {
        (0..g.values[v].len()).map(|e| g.root(v, e)).for_each(|(r, e)| last[r][e] = usize::MAX);
    }
    // what each device has: its own elements and the ones it was sent
    let mut has: Vec<BTreeMap<(usize, usize), f64>> = vec![BTreeMap::new(); nd];
    for (t, &v) in inputs(g).iter().zip(&g.inputs) {
        for (e, &x) in t.data.iter().enumerate() {
            (0..nd).filter(|&d| owners[v][e] as usize == d || read[d].get(&v).is_some_and(|r| r.contains(&e))).for_each(|d| {
                has[d].insert((v, e), x);
            });
        }
    }
    let n = g.nodes.len();
    let work: Vec<Vec<Stretch>> = (0..nd)
        .map(|d| {
            let receives = |k: usize| read[d].get(&g.nodes[k].out).is_some_and(|r| r.iter().any(|&e| owners[g.nodes[k].out][e] as usize != d));
            (0..turns)
                .flat_map(|t| cut((t * n / turns, (t + 1) * n / turns), receives))
                .map(|nodes| {
                    let of = &owners;
                    let own = |k: usize| (0..g.values[g.nodes[k].out].len()).filter(move |&e| of[g.nodes[k].out][e] as usize == d);
                    let mut gives: Vec<Share> = (nodes.0..nodes.1).map(|k| Share { value: g.nodes[k].out, elements: runs(own(k).filter(|&e| {
                        let v = g.nodes[k].out;
                        last[v][e] >= nodes.1 || (0..nd).any(|o| o != d && read[o].get(&v).is_some_and(|r| r.contains(&e)))
                    })) }).filter(|s| !s.is_empty()).collect();
                    gives.sort_by_key(|s| s.value);
                    Stretch { nodes, computes: (nodes.0..nodes.1).map(|k| runs(own(k))).collect(), gives }
                })
                .collect()
        })
        .collect();
    let mut engines: Vec<Box<dyn Engine>> = (0..nd).map(|_| new()).collect();
    let mut at = vec![0; nd];
    while (0..nd).any(|d| at[d] < work[d].len()) {
        let before = at.clone();
        for d in 0..nd {
            let Some(s) = work[d].get(at[d]) else { continue };
            let id = engines[d].load(g, s).unwrap_or_else(|e| panic!("{}", e.to_json()));
            let wanted: Vec<Vec<(usize, usize)>> = engines[d].reads(id).iter().map(|r| r.elements.iter().flat_map(|x| x.0..x.1).map(|e| (r.value, e)).collect()).collect();
            if wanted.iter().flatten().all(|x| has[d].contains_key(x)) {
                let given: Vec<Tensor> = wanted.iter().map(|w| Tensor::new(if g.format == Format::F32 { Dtype::F32 } else { Dtype::F64 }, vec![w.len()], w.iter().map(|x| has[d][x]).collect()).unwrap()).collect();
                let got = engines[d].compute(id, &given).unwrap_or_else(|e| panic!("{}", e.to_json()));
                assert_eq!(got.len(), s.gives.len());
                for (share, t) in s.gives.iter().zip(got) {
                    assert_eq!(share.len(), t.data.len());
                    for (e, x) in share.elements.iter().flat_map(|r| r.0..r.1).zip(t.data) {
                        (0..nd).filter(|&to| to == d || read[to].get(&share.value).is_some_and(|r| r.contains(&e))).for_each(|to| {
                            has[to].insert((share.value, e), x);
                        });
                    }
                }
                at[d] += 1;
            }
            engines[d].unload(id).unwrap();
            // a number is used once
            assert!(engines[d].reads(id).is_empty());
        }
        assert_ne!(at, before, "the devices wait for each other");
    }
    g.outputs.iter().map(|&v| (0..g.values[v].len()).map(|e| g.root(v, e)).map(|x| *has.iter().find_map(|h| h.get(&x)).expect("an output")).collect()).collect()
}

fn check(onnx: &[u8], agreement: Agreement, new: &mut dyn FnMut() -> Box<dyn Engine>) {
    let g = OpGraph::from_onnx(onnx, &[]).unwrap();
    let cpu = infer(&g, &inputs(&g)).unwrap();
    let n = g.points();
    let scattered: Vec<usize> = drawn(5, n, Format::F64).iter().map(|x| ((x + 1.0) * 1.5) as usize).collect();
    for devices in [vec![0; n], g.point_ranges().iter().flat_map(|r| (0..r.len).map(move |e| e * 2 / r.len)).collect(), scattered] {
        for turns in [1, 3] {
            let got = in_turns(&g, &devices, turns, new);
            for (a, b) in got.iter().zip(&cpu) {
                assert!(agreement.holds(a, &b.data), "{turns} turns: {}", dyne_gpu::backend::difference(a, &b.data));
            }
        }
    }
}

#[test]
fn stretches_give_the_bits_with_dynes_own_arithmetic() {
    for format in [Format::F32, Format::F64] {
        for m in [models::dense(format, 2, 6, 3), models::attention(format, 3, 4, 2), models::convolution(format, 4, 2)] {
            check(&m.onnx, Agreement::BitExact, &mut || Box::new(PieceEngine::new(DyneCpu::new())));
        }
    }
    check(&common::encoder(3, true, true), Agreement::BitExact, &mut || Box::new(PieceEngine::new(DyneCpu::new())));
}

#[cfg(feature = "onnxruntime")]
#[test]
fn stretches_agree_within_the_tolerance_through_onnx_runtime() {
    use dyne_gpu::ort::{Choice, OrtBackend, Provider};
    let format = Format::F32;
    for m in [models::dense(format, 2, 6, 3), models::attention(format, 3, 4, 2)] {
        check(&m.onnx, Agreement::of_another_runtime(format), &mut || {
            let engine = PieceEngine::new(OrtBackend::start(Choice::Only(Provider::Cpu), format).unwrap());
            assert_eq!(engine.plan_name().as_deref(), Some("onnxruntime-cpu"));
            Box::new(engine)
        });
    }
}

#[test]
fn a_file_has_the_weights_of_its_stretch_only_and_wrong_stretches_are_refused() {
    let m = models::dense(Format::F32, 1, 64, 3);
    let g = OpGraph::from_onnx(&m.onnx, &[]).unwrap();
    let of = |k: usize| vec![(0, g.values[g.nodes[k].out].len())];
    let layer = g.nodes.len() / 3;
    let give = |k: usize| vec![Share { value: g.nodes[k].out, elements: of(k) }];
    let s = Stretch { nodes: (layer, 2 * layer), computes: (layer..2 * layer).map(of).collect(), gives: give(2 * layer - 1) };
    let piece = parts::write_stretch(&g, &s).unwrap();
    assert!((64 * 64 * 4..64 * 65 * 4 + 2048).contains(&piece.onnx.len()), "{}", piece.onnx.len());
    let mut engine = PieceEngine::new(DyneCpu::new());
    for wrong in [
        // gives what it does not compute; twice the same; not as many lists as nodes
        Stretch { gives: give(0), ..s.clone() },
        Stretch { gives: [give(2 * layer - 1), give(2 * layer - 1)].concat(), ..s.clone() },
        Stretch { nodes: (layer, 2 * layer + 1), ..s.clone() },
    ] {
        assert_eq!(engine.load(&g, &wrong).unwrap_err().code, ErrorCode::BadInput);
    }
    let id = engine.load(&g, &s).unwrap();
    engine.unload(id).unwrap();
    assert_eq!(engine.unload(id + 1).unwrap_err().code, ErrorCode::BadInput);
}
