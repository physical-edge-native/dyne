//! What a training step sends is in the training graph (issue #561): for any assignment of units to parts, the
//! bytes the graph gives between two parts are the bytes the split step sends.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opcoupling::{coupling_graph, Grain, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{sgd_step_split, sgd_step_split_in};
use dyne_split::optrain::{training_coupling, training_coupling_with_blocks};
use dyne_split::plan::PartitionPlan;
use dyne_split::rational::Rational;
use dyne_split::train::{Optimizer, TrainGuarantee};
use dyne_split::train_traffic::bytes_between;

fn graph(bytes: Vec<u8>) -> OpGraph {
    OpGraph::from_onnx(&bytes, &[]).unwrap()
}

/// A convolution with a bias, a rectifier, a pooling and a dense layer, on a batch of two.
fn image(pool: &str) -> Vec<u8> {
    let constants = [tensor("w", &[3, 2, 3, 3], &numbers(1, 54), false), tensor("b", &[3], &numbers(2, 3), false), tensor("d", &[2, 12], &numbers(3, 24), false), tensor("e", &[2], &numbers(4, 2), false)];
    let nodes = [
        node("Conv", &["x", "w", "b"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("Relu", &["c"], "r", &[]),
        node(pool, &["r"], "p", &[ints_attr("kernel_shape", &[2, 2]), ints_attr("strides", &[2, 2])]),
        node("Flatten", &["p"], "f", &[]),
        node("Gemm", &["f", "d", "e"], "y", &[int_attr("transB", 1)]),
    ];
    model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(2), Some(2), Some(4), Some(4)] }], &["y"], false, 20)
}

/// One attention head: three projections of the same tokens, a product, a softmax, a product, a sum with the
/// input and a square of the result (an element read twice by one product).
fn attention() -> Vec<u8> {
    let w = |name: &str, seed| tensor(name, &[4, 4], &numbers(seed, 16), false);
    let nodes = [
        node("MatMul", &["x", "wq"], "q", &[]),
        node("MatMul", &["x", "wk"], "k", &[]),
        node("MatMul", &["x", "wv"], "v", &[]),
        node("Transpose", &["k"], "kt", &[ints_attr("perm", &[0, 2, 1])]),
        node("MatMul", &["q", "kt"], "s", &[]),
        node("Softmax", &["s"], "a", &[int_attr("axis", -1)]),
        node("MatMul", &["a", "v"], "h", &[]),
        node("Add", &["h", "x"], "z", &[]),
        node("Mul", &["z", "z"], "y", &[]),
    ];
    model_with(&nodes, &[w("wq", 1), w("wk", 2), w("wv", 3)], &[Input { name: "x", int: false, dims: &[Some(1), Some(3), Some(4)] }], &["y"], false, 20)
}

fn values(g: &OpGraph, of: &[usize], seed: u64) -> Vec<Tensor> {
    of.iter()
        .enumerate()
        .map(|(k, &v)| Tensor { name: String::new(), dtype: Dtype::F32, dims: g.values[v].dims.clone(), data: numbers(seed + k as u64, g.values[v].len()).iter().map(|&x| x as f32 as f64).collect() })
        .collect()
}

/// Assignments of `n` units to `parts` parts: runs, and scattered ones.
fn assignments(n: usize, parts: usize) -> Vec<Vec<usize>> {
    let mut out = vec![(0..n).map(|u| u * parts / n).collect::<Vec<_>>(), (0..n).map(|u| u % parts).collect()];
    for seed in 1..4usize {
        out.push((0..n).map(|u| (u * 7919 + seed * 104_729).wrapping_mul(2_654_435_761) / 65_536 % parts).collect());
    }
    out
}

fn check(g: &OpGraph, grain: Grain, exact: bool) {
    let mut options = Options::new(Rational::ONE);
    options.grain = grain;
    let c = training_coupling(g, &options, Optimizer::Sgd).unwrap();
    let (x, t) = (values(g, &g.inputs, 7), values(g, &g.outputs, 8));
    for parts in [2, 3, 5] {
        for part in assignments(c.graph.len(), parts) {
            let step = sgd_step_split(g, &c.device_of_point(&part).unwrap(), &x, &t, 0.01).unwrap();
            let counted = bytes_between(&c.graph, &part, parts);
            for a in 0..step.devices {
                for b in 0..step.devices {
                    let k = a * step.devices + b;
                    let sent = step.forward_bytes[k] + step.backward_bytes[k] + step.update_bytes[k];
                    let said = counted[a * parts + b];
                    assert!(if exact { said == sent } else { said >= sent }, "{grain:?}, {parts} parts, {a} to {b}: the graph says {said}, the step sent {sent}");
                }
            }
            // forward and backward apart, both ways together
            let both = |m: &[u64], a: usize, b: usize| if b < step.devices { m[a * step.devices + b] + m[b * step.devices + a] } else { 0 };
            for (a, b, forward, backward) in dyne_split::train_traffic::both_directions(&c, &part, parts) {
                assert_eq!(forward, both(&step.forward_bytes, a, b) + both(&step.update_bytes, a, b), "{grain:?}, parts {a} and {b}");
                let sent = both(&step.backward_bytes, a, b);
                assert!(if exact { backward == sent } else { backward >= sent }, "{grain:?}, parts {a} and {b}: {backward}, {sent}");
            }
        }
    }
    // one sum per part and number instead of every term: what every two parts exchange
    let c = training_coupling(g, &Options { guarantee: TrainGuarantee::Deterministic, ..options }, Optimizer::Sgd).unwrap();
    for parts in [2, 3, 5] {
        for part in assignments(c.graph.len(), parts) {
            let run = |guarantee| sgd_step_split_in(g, &c.device_of_point(&part).unwrap(), &x, &t, 0.01, 0, guarantee).unwrap();
            let (step, terms) = (run(TrainGuarantee::Deterministic), run(TrainGuarantee::BitExact));
            assert!(step.backward_bytes.iter().sum::<u64>() <= terms.backward_bytes.iter().sum());
            let counted = bytes_between(&c.graph, &part, parts);
            let both = |m: &[u64], a: usize, b: usize, n: usize| if b < n { m[a * n + b] + m[b * n + a] } else { 0 };
            for a in 0..step.devices {
                for b in 0..step.devices {
                    let (k, said) = (a * step.devices + b, counted[a * parts + b]);
                    let sent = step.forward_bytes[k] + step.backward_bytes[k] + step.update_bytes[k];
                    assert!(if exact { said == sent } else { said >= sent }, "{grain:?}, {parts} parts, {a} to {b}, sums: the graph says {said}, the step sent {sent}");
                }
            }
            for (a, b, forward, backward) in dyne_split::train_traffic::both_directions(&c, &part, parts) {
                assert_eq!(forward + backward, both(&counted, a, b, parts), "{grain:?}, parts {a} and {b}, sums");
                assert_eq!(forward, both(&step.forward_bytes, a, b, step.devices) + both(&step.update_bytes, a, b, step.devices), "{grain:?}, parts {a} and {b}, sums");
                let sent = both(&step.backward_bytes, a, b, step.devices);
                assert!(if exact { backward == sent } else { backward >= sent }, "{grain:?}, parts {a} and {b}, sums: {backward}, {sent}");
            }
        }
    }
}

#[test]
fn the_graph_counts_what_the_split_step_sends() {
    let average = graph(image("AveragePool"));
    let head = graph(attention());
    check(&average, Grain::Element, true);
    check(&average, Grain::Along { axis: 2 }, true);
    check(&head, Grain::Element, true);
    check(&head, Grain::Along { axis: 1 }, true);
    // the largest of a window gets the whole gradient: which one is known only in the run, so every part with a
    // candidate is counted
    let largest = graph(image("MaxPool"));
    check(&largest, Grain::Element, false);
}

#[test]
fn the_forward_couplings_stay_and_shared_weights_join_units() {
    let g = graph(image("AveragePool"));
    let options = Options::new(Rational::ONE);
    let (inference, training) = (coupling_graph(&g, &options).unwrap(), training_coupling(&g, &options, Optimizer::Adam).unwrap());
    for c in inference.graph.couplings() {
        let same = training.graph.coupling(c.src, c.dst).expect("a forward coupling");
        assert_eq!((same.strength(), same.kind), (c.strength(), c.kind));
        assert!(same.bytes >= c.bytes);
        // the way back is there, unless the value is one of the model's inputs
        let from_input = (c.src as usize) < g.values[g.inputs[0]].len();
        assert_eq!(training.graph.coupling(c.dst, c.src).is_some(), !from_input);
    }
    // the convolution's points are not joined in inference; in training they are, through the kernel
    let first = g.values[g.inputs[0]].len() as u64;
    assert!(inference.graph.coupling(first, first + 1).is_none());
    let joined = training.graph.coupling(first, first + 1).expect("the kernel's home and another reader");
    assert!(joined.strength().is_zero() && joined.bytes > 0);
    // the graph survives its file, and with blocks the forward couplings stay blocks
    assert_eq!(dyne_split::dcg::from_text(&dyne_split::dcg::to_text(&training.graph)).unwrap(), training.graph);
    assert!(!training_coupling_with_blocks(&g, &options, Optimizer::Adam).unwrap().graph.blocks().is_empty());
}

/// Holds a plan for training against itself: the interfaces' bytes are the plan's traffic, per network and in total, and the networks'
/// load, with the power and the time that follow from them. Returns the bytes of a step.
fn adds_up(json: &str) -> u64 {
    let plan = PartitionPlan::from_json(json).unwrap();
    let bytes = |on: &dyn Fn(&str) -> bool| plan.interfaces.iter().filter(|i| i.networks.iter().any(|n| on(n))).map(|i| i.bytes).sum::<u64>();
    // (a step per second)
    assert_eq!(plan.traffic.total.interface, Rational::from_int(bytes(&|_| true)));
    for ((id, row), net) in plan.traffic.networks.iter().zip(&plan.networks) {
        assert_eq!((id, row.interface), (&net.id, Rational::from_int(bytes(&|n| n == id))));
        assert_eq!(net.load_bps, 8 * bytes(&|n| n == id));
        for i in plan.interfaces.iter().filter(|i| i.networks == [id.clone()]) {
            assert_eq!(i.transfer_s, Rational::new(8 * i.bytes as u128, net.capacity_bps as u128).unwrap());
        }
    }
    for i in &plan.interfaces {
        let (forward, backward) = i.training.unwrap();
        assert_eq!(i.bytes, forward + backward);
    }
    bytes(&|_| true)
}

/// Tokens that share a layer's weights and nothing else: the sum of the gradient terms goes to the weights' home against
/// the direction of every value between the two parts. The plan states it in its interface, its traffic and its load.
#[test]
fn a_plan_for_training_adds_up_where_only_a_sum_goes_back() {
    let dir = std::env::temp_dir().join(format!("dyne-train-traffic-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let dyne = |args: &[&str]| dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap();
    let nodes = [node("MatMul", &["x", "w"], "m", &[]), node("Tanh", &["m"], "y", &[])];
    let tokens = model(&nodes, &[tensor("w", &[4, 3], &numbers(1, 12), false)], &[4, 4], false);
    std::fs::write(path("tokens.onnx"), tokens).unwrap();
    std::fs::write(path("pool.onnx"), image("MaxPool")).unwrap();
    let mut sent = Vec::new();
    for (model, grain) in [("tokens", "axis:0"), ("pool", "element"), ("pool", "axis:2")] {
        for guarantee in ["bit_exact", "deterministic"] {
            let (made, trained) = (path(&format!("{model}-{}-{guarantee}-plan", &grain[..4])), path(&format!("{model}-{}-{guarantee}-run", &grain[..4])));
            let with = [&path(&format!("{model}.onnx")), "--devices", "2", "--grain", grain, "--train-guarantee", guarantee, "-o"];
            dyne(&[&["partition", "--task", "train"], &with[..], &[&made]].concat());
            dyne(&[&["train", "--steps", "1"], &with[..], &[&trained]].concat());
            let bytes = [&made, &trained].map(|out| {
                dyne(&["verify", out]);
                adds_up(&std::fs::read_to_string(std::path::Path::new(out).join("plan.json")).unwrap())
            });
            // the largest of a window gets the whole gradient: the run sends less than can be said before it
            assert!(if model == "tokens" { bytes[0] == bytes[1] } else { bytes[0] >= bytes[1] }, "{model}, {grain}, {guarantee}: {bytes:?}");
            sent.push(bytes[0]);
        }
    }
    // two rows on each device give 2 terms for each of 12 weights, or one sum; the weights go out once more
    assert_eq!(sent[..2], [4 * 12 * (2 + 1), 4 * 12 * (1 + 1)]);
    std::fs::remove_dir_all(&dir).unwrap();
}
