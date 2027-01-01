//! The coupling graphs of a few models of operators, pinned (issue #561): the builder may be made faster, and it
//! must then give the same units, couplings, work and memory, bit for bit, at every grain.
//!
//! The models are built in the tests. A pin is the SHA-256 of the graph's canonical text together with the
//! builder's other results (the unit of every point, the shared tensors, the counts for training). The list of
//! shared weights the graph carries is taken out of the text, since the shared tensors are in the pin by themselves,
//! and so is the list of what units send, which tests/operators_sends.rs checks against runs. The values held for a time
//! (tests/operators_held.rs) are put back into the units' memory; the error terms a training step holds besides them came
//! later and are taken out: one for every number of the model's format a unit computes.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::coupling::{CouplingGraph, Rational};
use dyne_split::opcoupling::{coupling_graph, coupling_graph_with_blocks, Grain, OpCoupling, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::sha256::sha256_hex;

/// The graph as it was pinned: with the bytes a unit holds for a time counted in its memory. So the rows of `held` are
/// checked as well: together they are exactly the bytes that were there. `number`: in training, the bytes of a number of the
/// format.
fn all_in_memory(c: &OpCoupling, number: Option<u64>) -> CouplingGraph {
    let g = &c.graph;
    let mut units = g.units().to_vec();
    g.held().iter().for_each(|h| units[h.unit as usize].memory += h.bytes);
    if let Some(number) = number {
        // computed: all of a unit's numbers but those given to the model (its points, if it is a unit of an input)
        let mut computed = c.unit_values.clone();
        for &u in c.unit_of_point.iter().filter(|&&u| g.fields()[g.units()[u as usize].field as usize].label.starts_with("input ")) {
            computed[u as usize] -= 1;
        }
        units.iter_mut().zip(computed).for_each(|(u, n)| u.memory -= number * n);
    }
    CouplingGraph::with_blocks(g.fields().to_vec(), units, g.couplings().iter().collect::<Vec<_>>(), g.blocks().to_vec()).unwrap()
}

fn digest(c: &OpCoupling, number: Option<u64>) -> String {
    let shared: Vec<String> = c.shared.iter().map(|s| format!("{}:{}:{:?}:{}", s.name, s.bytes, s.units, s.trainable)).collect();
    let text = format!("{}|{:?}|{:?}|{:?}|{:?}|{:?}", dyne_split::dcg::canonical(&all_in_memory(c, number)), c.unit_of_point, shared, c.unit_values, c.unit_params, c.block_kernels);
    sha256_hex(text.as_bytes())
}

/// A small network in the shape of a residual one: a strided convolution with padding, normalisation, a pool, a
/// block of two convolutions with a shortcut through a 1 x 1 convolution, a convolution in groups, the mean over
/// the positions and a dense layer. 2 samples of 3 channels of 9 x 10.
fn residual() -> OpGraph {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let positive = |name: &str, n: usize, seed: u64| tensor(name, &[n], &numbers_in(seed, n, 0.5, 1.5), false);
    let pads = |p: i64| ints_attr("pads", &[p, p, p, p]);
    let strides = |s: i64| ints_attr("strides", &[s, s]);
    let norm = |x: &str, out: &str, tag: &str| node("BatchNormalization", &[x, &format!("{tag}s"), &format!("{tag}b"), &format!("{tag}m"), &format!("{tag}v")], out, &[]);
    let nodes = [
        node("Conv", &["x", "w1", "b1"], "c1", &[pads(1), strides(2)]),
        norm("c1", "n1", "n1"),
        node("Relu", &["n1"], "r1", &[]),
        node("MaxPool", &["r1"], "p1", &[ints_attr("kernel_shape", &[3, 3]), pads(1), strides(1)]),
        node("Conv", &["p1", "w2"], "c2", &[pads(1)]),
        node("Relu", &["c2"], "r2", &[]),
        node("Conv", &["r2", "w3"], "c3", &[pads(1), strides(2)]),
        node("Conv", &["p1", "wd"], "cd", &[strides(2)]),
        node("Add", &["c3", "cd"], "sum", &[]),
        node("Relu", &["sum"], "r3", &[]),
        node("Conv", &["r3", "w4"], "c4", &[int_attr("group", 2), ints_attr("dilations", &[1, 2]), ints_attr("pads", &[0, 2, 0, 2])]),
        node("GlobalAveragePool", &["c4"], "gap", &[]),
        node("Flatten", &["gap"], "flat", &[]),
        node("Gemm", &["flat", "wf", "bf"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [
        w("w1", &[4, 3, 3, 3], 1),
        w("b1", &[4], 2),
        positive("n1s", 4, 3),
        w("n1b", &[4], 4),
        w("n1m", &[4], 5),
        positive("n1v", 4, 6),
        w("w2", &[6, 4, 3, 3], 7),
        w("w3", &[6, 6, 3, 3], 8),
        w("wd", &[6, 4, 1, 1], 9),
        w("w4", &[4, 3, 2, 2], 10),
        w("wf", &[5, 4], 11),
        w("bf", &[5], 12),
    ];
    OpGraph::from_onnx(&model(&nodes, &constants, &[2, 3, 9, 10], false), &[]).unwrap()
}

fn options(grain: Grain, train: bool) -> Options {
    Options { rate_hz: Rational::new(10, 1).unwrap(), grain, train, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }
}

fn pins() -> Vec<(String, String)> {
    let mut out = Vec::new();
    let models: Vec<(&str, OpGraph)> = vec![
        ("residual", residual()),
        ("encoder", OpGraph::from_onnx(&encoder(5, false, true), &[]).unwrap()),
        ("encoder-wide", OpGraph::from_onnx(&encoder(4, true, false), &[]).unwrap()),
        ("graph-network", OpGraph::from_onnx(&graph_network(false), &[]).unwrap()),
    ];
    for (name, g) in &models {
        for (label, grain) in [("element", Grain::Element), ("along-0", Grain::Along { axis: 0 }), ("along-1", Grain::Along { axis: 1 }), ("along-2", Grain::Along { axis: 2 }), ("along-3", Grain::Along { axis: 3 })] {
            for train in [false, true] {
                let c = coupling_graph(g, &options(grain, train)).unwrap();
                out.push((format!("{name} {label} train={train}"), digest(&c, train.then(|| g.format.bytes()))));
            }
        }
        let c = coupling_graph_with_blocks(g, &options(Grain::Element, false)).unwrap();
        out.push((format!("{name} blocks"), digest(&c, None)));
    }
    out
}

const PINNED: &[(&str, &str)] = &[
    ("residual element train=false", "b84b2bf077fa508e1a1aa80cdab86bf8e08e43e0d0731be0ed4cb0dc7925b5ec"),
    ("residual element train=true", "7bda0d3f94b45a1fcf3f6687e4e8136bc9a0197c0a852248a2e26be31fb51e50"),
    ("residual along-0 train=false", "0a442a5b649c94d934a94293294996a6486c4379fc0f1a0101f85d6a8c9c8f31"),
    ("residual along-0 train=true", "72dfa2de31cdd88874de1c07cb61a193dbe4ea6067857d199489527f26c504d0"),
    ("residual along-1 train=false", "4d1c3f62d915e08b650c9519da0ed83b61368f3e44e73216791ccf30340348fa"),
    ("residual along-1 train=true", "412c50e1c686d6102d1a6a13d939159b88dfe0930ee7e4c38e4d1f24771e60d6"),
    ("residual along-2 train=false", "c55324c0925d8a1bceae8bb715a43506c3acc1296417a48ab87471ec6b390618"),
    ("residual along-2 train=true", "257e4630c89a2393cfa2f5003a9325063934633fa505fbec29547a8c8081a622"),
    ("residual along-3 train=false", "ad2f0502c368afd15dcf5076e0dfdc354aeb5a8f687260e4c9809cfefacfbcf7"),
    ("residual along-3 train=true", "09888f1e83f494bfe2e0298cdc42d8df88abaa74fde9f3c11dc51986dbd53289"),
    ("residual blocks", "fbf9c1ddc9a591278e1b7803efd8145bc02025f54c1e5d132278b2d46a399d34"),
    ("encoder element train=false", "25832493f9c7e0a1de183d658c66ccd138fcb8730f2e3e5f3924aa8c8466368f"),
    ("encoder element train=true", "9e0ffbf1d321d89332ee6f06100a299fe1269280994bbc817e528ce3b8e9ec1a"),
    ("encoder along-0 train=false", "117207a5c829fd3ed1a5f940b24b70460ebf73ce3b2bca6d6c9afc290740e19a"),
    ("encoder along-0 train=true", "fdd5da6bea30fa934973ef958daed40caa43e08bedc940de98ab4f486d01cd91"),
    ("encoder along-1 train=false", "99556bd61b40f9d5a26eadeff38017e582cba8c5f52635c32b3676834648a6db"),
    ("encoder along-1 train=true", "270bd8fbf4329aad8c152245bd2e9238e2c85cfd43240b01deee028857253191"),
    ("encoder along-2 train=false", "e5e0267858fa95fe64dc6df86b35f51ad795d1030079235fedc2653c396e16ef"),
    ("encoder along-2 train=true", "c8debf104e1266bc00593c5b6690fd5fa1fe1b9a48cf0e838b8f719235d4f563"),
    ("encoder along-3 train=false", "117207a5c829fd3ed1a5f940b24b70460ebf73ce3b2bca6d6c9afc290740e19a"),
    ("encoder along-3 train=true", "fdd5da6bea30fa934973ef958daed40caa43e08bedc940de98ab4f486d01cd91"),
    ("encoder blocks", "25832493f9c7e0a1de183d658c66ccd138fcb8730f2e3e5f3924aa8c8466368f"),
    ("encoder-wide element train=false", "8546a3fcd6e9578cb356c372555926b15698ceb9ffde6cc43d9967f89560d49a"),
    ("encoder-wide element train=true", "a1a3f8942ac4a85aec4694ecee1f91f31ad981cff941f717d3407a4aa300bd91"),
    ("encoder-wide along-0 train=false", "9e3f1d82b4433de03bd151dcd8141e9e29489fd7e36895a0af41ad0a6adce0fa"),
    ("encoder-wide along-0 train=true", "c053d139ad658f31ff8388c84d8aae31f225477c1a5a5e6ee166d092164adb2f"),
    ("encoder-wide along-1 train=false", "bdef82c05013e879f55da9cd917b3edf6daad98191f56bf81c93fcb8a4005e19"),
    ("encoder-wide along-1 train=true", "d409af600957332c47f8ccce828c129c9a64e2ecf171e05c11e844a73bed82ed"),
    ("encoder-wide along-2 train=false", "1dd2f6b98dab79724cbc29ba94bb27cd7262e9305be7799dd783b9137254326b"),
    ("encoder-wide along-2 train=true", "a5503822ea596bf54c496ad8fa3afbd8f5f40fd257b12160452509eda3d790f3"),
    ("encoder-wide along-3 train=false", "9e3f1d82b4433de03bd151dcd8141e9e29489fd7e36895a0af41ad0a6adce0fa"),
    ("encoder-wide along-3 train=true", "c053d139ad658f31ff8388c84d8aae31f225477c1a5a5e6ee166d092164adb2f"),
    ("encoder-wide blocks", "8546a3fcd6e9578cb356c372555926b15698ceb9ffde6cc43d9967f89560d49a"),
    ("graph-network element train=false", "5196b03decb950f7d888d4356e50e806bf49a66fe4267905a86daa6f39c3df11"),
    ("graph-network element train=true", "35dc5d344b87f0dfadeefc7650eeaee85e313dfcc46256d7a4c664206903fd4c"),
    ("graph-network along-0 train=false", "9a19da5fa3db08036ac17bd57b518c6c5e4514802c72aa965a80a3251db90095"),
    ("graph-network along-0 train=true", "cbc3e8e576e24af4e12f45111255d6dc7b5bcbe4e5d517aa17b051b52331eacd"),
    ("graph-network along-1 train=false", "b95480b86009c20974b69c67acf2a21a5408f04352eb43a1afebfd44b5ade03e"),
    ("graph-network along-1 train=true", "71a3084108059bd0a977852fd219ec26656a19dad7c0d3e92022efda22ad12be"),
    ("graph-network along-2 train=false", "c72343fc67e1ad3b4b596ef3153d6d343c2ef1b2f613769356e4771c7d15fa0e"),
    ("graph-network along-2 train=true", "2928398dc002eee3c71e8976f086982c79e190b72b3796a66bd34553f3c7200f"),
    ("graph-network along-3 train=false", "c72343fc67e1ad3b4b596ef3153d6d343c2ef1b2f613769356e4771c7d15fa0e"),
    ("graph-network along-3 train=true", "2928398dc002eee3c71e8976f086982c79e190b72b3796a66bd34553f3c7200f"),
    ("graph-network blocks", "5196b03decb950f7d888d4356e50e806bf49a66fe4267905a86daa6f39c3df11"),
];

#[test]
fn the_coupling_graphs_are_the_pinned_ones() {
    let got = pins();
    assert_eq!(got.len(), PINNED.len());
    for ((name, hash), (pinned_name, pinned)) in got.iter().zip(PINNED) {
        assert_eq!((name.as_str(), hash.as_str()), (*pinned_name, *pinned), "{name}");
    }
}
