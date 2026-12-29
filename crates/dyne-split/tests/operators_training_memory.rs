//! What a model of operators keeps while it is trained (issue #561): the units' memory of a training step.
//!
//! The models are built in the tests; the expected bytes are counted by hand.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

mod common;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::matching::{Demand, PASSING_PIECE};
use dyne_split::opcoupling::{coupling_graph, Grain, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{cost, sgd_step, sgd_step_split, sgd_step_split_in};
use dyne_split::optrain::{schedule, training_coupling, training_memory};
use dyne_split::train::{Optimizer, TrainGuarantee};

fn hz() -> Rational {
    Rational::new(10, 1).unwrap()
}

fn small_network() -> OpGraph {
    network(8, 8)
}

fn network(height: usize, width: usize) -> OpGraph {
    // 1 x height x width input, two convolutions 3 x 3 with padding 1 and 4 channels, Relu, Flatten, a dense layer of 3 rows;
    // 32-bit numbers
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let pad = ints_attr("pads", &[1, 1, 1, 1]);
    let nodes = [
        node("Conv", &["x", "w1", "b1"], "c1", &[pad.clone()]),
        node("Relu", &["c1"], "r1", &[]),
        node("Conv", &["r1", "w2", "b2"], "c2", &[pad.clone()]),
        node("Relu", &["c2"], "r2", &[]),
        node("Flatten", &["r2"], "f", &[]),
        node("Gemm", &["f", "w3", "b3"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [w("w1", &[4, 1, 3, 3], 1), w("b1", &[4], 2), w("w2", &[4, 4, 3, 3], 3), w("b2", &[4], 4), w("w3", &[3, 4 * height * width], 5), w("b3", &[3], 6)];
    OpGraph::from_onnx(&model(&nodes, &constants, &[1, 1, height, width], false), &[]).unwrap()
}

#[test]
fn a_units_training_memory_is_values_error_terms_gradients_and_optimizer_state() {
    let g = small_network();
    let inference = coupling_graph(&g, &Options::new(hz())).unwrap();
    // (in inference the values are held for a time, and are not in `memory`)
    let memory = |c: &dyne_split::opcoupling::OpCoupling, u: usize| c.graph.units()[u].memory + c.graph.held().iter().filter(|h| h.unit == u as u64).map(|h| h.bytes).sum::<u64>();
    // inference: an input keeps its value (4 bytes); a convolution's output keeps its sum and its Relu (8); a
    // dense row keeps its value and its own 256 weights and bias (4 + 4 * 257)
    assert_eq!([memory(&inference, 0), memory(&inference, 64), memory(&inference, 320), memory(&inference, 576)], [4, 8, 8, 1032]);
    for (optimizer, state) in [(Optimizer::Sgd, 0u64), (Optimizer::Momentum, 1), (Optimizer::Adam, 2)] {
        let t = training_coupling(&g, &Options::new(hz()), optimizer).unwrap();
        // training: one error term per computed value; a row's weights with their gradients and the optimizer's state
        assert_eq!([memory(&t, 0), memory(&t, 64), memory(&t, 320)], [4, 8 + 8, 8 + 8], "{optimizer:?}");
        assert_eq!(memory(&t, 576), 4 + 4 + 4 * 257 * (2 + state), "{optimizer:?}");
        // the kernels and the convolutions' biases are shared blocks: kept once per part, with gradient and state
        let shared: Vec<(&str, u64)> = t.shared.iter().map(|s| (s.name.as_str(), s.bytes)).collect();
        let k = 2 + state;
        assert_eq!(shared, [("w1", 4 * 36 * k), ("b1", 4 * 4 * k), ("w2", 4 * 144 * k), ("b2", 4 * 4 * k)], "{optimizer:?}");
        // the work is the training step's, and nothing else of the graph changed
        let mut train = Options::new(hz());
        train.train = true;
        let work = coupling_graph(&g, &train).unwrap();
        // the couplings of the forward values stay as they are; the ones for what training sends besides are new
        // (tests/train_traffic.rs)
        for c in work.graph.couplings() {
            let same = t.graph.coupling(c.src, c.dst).expect("a forward coupling");
            assert_eq!((same.strength(), same.kind, same.timescale_s), (c.strength(), c.kind, c.timescale_s));
        }
        assert!(t.graph.couplings().len() > work.graph.couplings().len());
        assert!(t.graph.units().iter().zip(work.graph.units()).all(|(a, b)| a.compute == b.compute));
        assert!((0..work.graph.units().len()).all(|u| memory(&t, u) >= memory(&work, u)));
        // the whole model, by kind: 959 weights; 64 inputs, 4 x 256 results of the convolutions and their Relu, 3 outputs
        let m = training_memory(&g, optimizer);
        assert_eq!((m.weights, m.gradients, m.optimizer_state), (4 * 959, 4 * 959, 4 * 959 * state));
        // the fullest moment is the backward computation of the dense layer: every value is still to be read, and there are
        // the error terms of the 3 outputs and of the last Relu's 256 results
        assert_eq!((m.activations, m.backward_pass), (4 * 1091, 4 * 259));
        // on one part, the units and every shared block once are exactly that
        let one_part = vec![0usize; t.graph.units().len()];
        assert_eq!(t.part_memory(&one_part, 1), [m.total()]);
        // on two parts that both read a kernel, each keeps the kernel, its gradient and its state (and, all the units of
        // one layer being spread evenly, half of the error terms at the same time)
        let halves: Vec<usize> = (0..t.graph.units().len()).map(|u| u % 2).collect();
        let two = t.part_memory(&halves, 2);
        assert_eq!(two[0] + two[1], m.total() + 4 * (36 + 4 + 144 + 4) * k);
    }
}

#[test]
fn a_shared_kernel_is_kept_with_gradient_and_state_by_every_part_that_reads_it() {
    // a convolution in 64-bit numbers: 4 inputs, 3 outputs, a kernel of 2 shared by the outputs
    let bytes = model(&[node("Conv", &["x", "w"], "y", &[])], &[tensor("w", &[1, 1, 1, 2], &[0.5, -0.25], true)], &[1, 1, 1, 4], true);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let t = training_coupling(&g, &Options::new(hz()), Optimizer::Adam).unwrap();
    // (8 bytes of value each: the inputs from position 0, the outputs from 1, all to the backward computation at 2, where an
    // output has its error term)
    assert!(t.graph.units().iter().all(|u| u.memory == 0));
    let rows = |u: u64| t.graph.held().iter().filter(|h| h.unit == u).map(|h| (h.bytes, h.first, h.last)).collect::<Vec<_>>();
    assert_eq!((rows(0), rows(4)), (vec![(8, 0, 2)], vec![(8, 1, 2), (8, 2, 2)]));
    assert_eq!((t.shared[0].bytes, t.shared[0].trainable), (16 * 4, true));
    assert_eq!(training_memory(&g, Optimizer::Adam).total(), 16 * 4 + 7 * 8 + 3 * 8);
    assert_eq!(t.part_memory(&[0, 0, 1, 1, 0, 1, 1], 2), [2 * 8 + 16 + 64, 2 * 8 + 2 * 16 + 64]);
}

#[test]
fn the_graph_carries_the_shared_kernels_for_inference_and_for_training() {
    let g = small_network();
    let c = coupling_graph(&g, &Options::new(hz())).unwrap();
    // the first kernel (36 numbers of 4 bytes) and its bias are read by units 64..=319, the second by 320..=575
    let of = |c: &dyne_split::opcoupling::OpCoupling| {
        let mut v: Vec<(u64, Vec<(u64, u64)>)> = c.graph.shared().iter().map(|w| (w.bytes, w.units.clone())).collect();
        v.sort();
        v
    };
    assert_eq!(of(&c), [(16, vec![(64, 319)]), (16, vec![(320, 575)]), (144, vec![(64, 319)]), (576, vec![(320, 575)])]);
    // in training each with its gradient and Adam's two values
    let t = training_coupling(&g, &Options::new(hz()), Optimizer::Adam).unwrap();
    assert_eq!(of(&t), [(64, vec![(64, 319)]), (64, vec![(320, 575)]), (576, vec![(64, 319)]), (2304, vec![(320, 575)])]);
    // the graph with one unit per point carries them too, and they are part of its text and hash
    let p = dyne_split::opcoupling::point_graph(&g, hz()).unwrap();
    assert_eq!(p, c.graph);
    assert_eq!(dyne_split::dcg::from_text(&dyne_split::dcg::to_text(&p)).unwrap(), p);
    assert_ne!(dyne_split::dcg::sha256_hex(&p), dyne_split::dcg::sha256_hex(&p.clone().with_shared(Vec::new()).unwrap()));
}

#[test]
fn a_split_step_holds_no_more_than_the_graph_says() {
    let mut fewer = 0;
    for (name, bytes) in [("encoder", encoder(4, false, true)), ("graph network", graph_network(true))] {
        let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
        let double = g.format.bytes() == 8;
        let some = |v: usize, seed: u64| input(&g.values[v].dims, seed, double);
        let inputs: Vec<_> = g.inputs.iter().enumerate().map(|(k, &v)| some(v, 90 + k as u64)).collect();
        let targets: Vec<_> = g.outputs.iter().enumerate().map(|(k, &v)| some(v, 70 + k as u64)).collect();
        let whole = sgd_step(&g, &inputs, &targets, 0.1).unwrap();
        let memory = training_memory(&g, Optimizer::Sgd);
        let one = sgd_step_split(&g, &vec![0; g.points()], &inputs, &targets, 0.1).unwrap();
        // values and error terms at the fullest moment
        assert_eq!(one.most_held_bytes, [memory.activations + memory.backward_pass], "{name}");
        let every: u64 = g.nodes.iter().filter(|n| !g.values[n.out].int).map(|n| g.values[n.out].len() as u64 * g.format.bytes()).sum();
        assert!(memory.backward_pass < every, "{name}: {} of {every}", memory.backward_pass);
        // and values are given back in time
        assert!(memory.activations < one.memory_bytes[0] - one.stored_bytes[0], "{name}");
        for grain in [Grain::Element, Grain::Along { axis: 0 }, Grain::Along { axis: 1 }] {
            let t = training_coupling(&g, &Options { grain, ..Options::new(hz()) }, Optimizer::Sgd).unwrap();
            let (n, demand) = (t.graph.units().len(), Demand::from_graph(&t.graph));
            for parts in [1usize, 2, 3, 5] {
                let of_unit: Vec<usize> = (0..n).map(|u| if parts == 5 { u * 7 % 5 } else { u * parts / n }).collect();
                let run = sgd_step_split(&g, &t.device_of_point(&of_unit).unwrap(), &inputs, &targets, 0.1).unwrap();
                assert!(run.step.same_bits(&whole), "{name}, {grain:?}, {parts} parts");
                // the plan's figure of a part, with what other parts send it
                let planned = demand.part_memory(&of_unit, parts);
                if parts == 1 {
                    // exactly: the values, the error terms, the weights and the constants the units read, the gradients
                    assert_eq!(run.stored_bytes[0] + run.most_held_bytes[0] + memory.gradients, planned[0], "{name}, {grain:?}");
                }
                for d in 0..run.devices {
                    // (the gradients of the weights a device reads come on top)
                    assert!(run.most_held_bytes[d] <= run.memory_bytes[d] - run.stored_bytes[d] + run.most_error_bytes[d]);
                    let held = run.stored_bytes[d] + run.most_held_bytes[d];
                    assert!(held <= planned[d], "{name}, {grain:?}, part {d} of {parts}: {held} held, {} said", planned[d]);
                    fewer += u32::from(held < planned[d]);
                }
                // with sums of terms the devices hold those too, and the graph counts them
                let sums = Options { grain, guarantee: TrainGuarantee::Deterministic, ..Options::new(hz()) };
                let t = training_coupling(&g, &sums, Optimizer::Sgd).unwrap();
                let run = sgd_step_split_in(&g, &t.device_of_point(&of_unit).unwrap(), &inputs, &targets, 0.1, 0, TrainGuarantee::Deterministic).unwrap();
                let planned = Demand::from_graph(&t.graph).part_memory(&of_unit, parts);
                for d in 0..run.devices {
                    let held = run.stored_bytes[d] + run.most_held_bytes[d];
                    assert!(held <= planned[d], "{name}, {grain:?}, part {d} of {parts}, sums: {held} held, {} said", planned[d]);
                }
            }
        }
    }
    assert!(fewer > 0);
}

/// Values computed again instead of kept: the bits, the messages and the update of the step that keeps them, less memory, and
/// more work; the step holds what the graph says, or less.
#[test]
fn values_computed_again_give_the_same_step_in_less_memory() {
    use dyne_split::oprun::{sgd_advance_in, Devices};
    use dyne_split::optrain::{schedule, training_memory_in, Task};
    // a deep network of convolutions with residual paths, an encoder, a graph network
    let deep = {
        let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.4).collect::<Vec<_>>(), false);
        let pads = ints_attr("pads", &[1, 1, 1, 1]);
        let (mut nodes, mut constants, mut last) = (Vec::new(), Vec::new(), "x".to_string());
        for k in 0..8u64 {
            let (c, r, s, kernel) = (format!("c{k}"), format!("r{k}"), format!("s{k}"), format!("w{k}"));
            nodes.extend([node("Conv", &[&last, &kernel], &c, &[pads.clone()]), node("Tanh", &[&c], &r, &[]), node("Add", &[&r, &last], &s, &[])]);
            constants.push(w(&kernel, &[2, 2, 3, 3], k + 1));
            last = s;
        }
        nodes.push(node("GlobalAveragePool", &[&last], "y", &[]));
        model(&nodes, &constants, &[1, 2, 6, 5], false)
    };
    for (name, bytes) in [("deep", deep), ("encoder", encoder(4, false, true)), ("graph network", graph_network(true))] {
        let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
        let double = g.format.bytes() == 8;
        let some = |v: usize, seed: u64| input(&g.values[v].dims, seed, double);
        let inputs: Vec<_> = g.inputs.iter().enumerate().map(|(k, &v)| some(v, 90 + k as u64)).collect();
        let targets: Vec<_> = g.outputs.iter().enumerate().map(|(k, &v)| some(v, 70 + k as u64)).collect();
        let whole = sgd_advance_in(&g, None, &inputs, &targets, 0.1, 0).unwrap().0;
        let kept = training_memory(&g, Optimizer::Sgd);
        assert_eq!(training_memory_in(&g, Optimizer::Sgd, 1), kept);
        for segments in [2usize, 3, 6] {
            let what = format!("{name}, {segments} segments");
            let step = schedule(&g, segments);
            let again = step.tasks.iter().filter(|t| matches!(t, Task::Again(_))).count();
            assert_eq!((again, step.tasks.len()), (step.again.iter().filter(|&&a| a).count(), 2 * g.nodes.len() + again));
            assert!(again > 0, "{what}");
            let memory = training_memory_in(&g, Optimizer::Sgd, segments);
            assert!(memory.total() < kept.total(), "{what}: {} of {}", memory.total(), kept.total());
            assert!(sgd_advance_in(&g, None, &inputs, &targets, 0.1, segments).unwrap().0.same_bits(&whole), "{what}");
            for grain in [Grain::Element, Grain::Along { axis: 1 }] {
                let options = Options { grain, ..Options::new(hz()) };
                let (plain, t) = (training_coupling(&g, &options, Optimizer::Sgd).unwrap(), training_coupling(&g, &Options { recompute: segments, ..options }, Optimizer::Sgd).unwrap());
                let work = |c: &dyne_split::opcoupling::OpCoupling| c.graph.units().iter().map(|u| u.compute).sum::<u64>();
                assert!(work(&t) > work(&plain) && t.graph.sends() == plain.graph.sends());
                let (n, demand) = (t.graph.units().len(), Demand::from_graph(&t.graph));
                for parts in [1usize, 2, 3, 5] {
                    let of_unit: Vec<usize> = (0..n).map(|u| if parts == 5 { u * 7 % 5 } else { u * parts / n }).collect();
                    let devices = t.device_of_point(&of_unit).unwrap();
                    let (step, run) = sgd_advance_in(&g, Some(Devices::from(&devices)), &inputs, &targets, 0.1, segments).unwrap();
                    let (_, plain_run) = sgd_advance_in(&g, Some(Devices::from(&devices)), &inputs, &targets, 0.1, 0).unwrap();
                    let (run, plain_run) = (run.unwrap(), plain_run.unwrap());
                    assert!(step.same_bits(&whole), "{what}, {grain:?}, {parts} parts");
                    assert_eq!((&run.forward_bytes, &run.backward_bytes, &run.update_bytes), (&plain_run.forward_bytes, &plain_run.backward_bytes, &plain_run.update_bytes));
                    // the other guarantee: with and without values computed again the same bits and messages too
                    let sums = |segments| sgd_step_split_in(&g, &devices, &inputs, &targets, 0.1, segments, TrainGuarantee::Deterministic).unwrap();
                    let (with, without) = (sums(segments), sums(0));
                    assert!(with.step.same_bits(&without.step) && with.backward_bytes == without.backward_bytes, "{what}, {grain:?}, {parts} parts, sums");
                    let planned = demand.part_memory(&of_unit, parts);
                    if parts == 1 {
                        assert_eq!(run.stored_bytes[0] + run.most_held_bytes[0] + memory.gradients, planned[0], "{what}, {grain:?}");
                    }
                    for d in 0..run.devices {
                        assert!(run.stored_bytes[d] + run.most_held_bytes[d] <= planned[d], "{what}, {grain:?}, part {d} of {parts}");
                    }
                }
            }
        }
    }
}

/// The work of a training step is that of its operators, forward as often as they are computed, whichever way the graph is
/// made: the units of a sum and of a scatter with addition are counted without walking their elements.
#[test]
fn the_work_of_operators_computed_twice_is_counted_twice() {
    use dyne_split::opgraph::Op;
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    // twice over: a product, a scatter with addition and a sum
    let mut nodes = Vec::new();
    for (from, to, k) in [("x", "m", 0), ("m", "n", 1), ("n", "o", 2)] {
        let (h, u, s) = (format!("h{k}"), format!("u{k}"), format!("s{k}"));
        nodes.push(node("MatMul", &[from, "w"], &h, &[]));
        nodes.push(node("ScatterND", &["zeros", "to", &h], &u, &[str_attr("reduction", "add")]));
        nodes.push(node("ReduceSum", &[&u, "axis"], &s, &[int_attr("keepdims", 1)]));
        nodes.push(node("Mul", &[&u, &s], to, &[]));
    }
    let constants = [w("w", &[3, 3], 1), tensor("zeros", &[4, 3], &[0.0; 12], false), int_tensor("to", &[4, 1], &[1, 0, 1, 3]), int_tensor("axis", &[1], &[1])];
    let g = OpGraph::from_onnx(&model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(4), Some(3)] }], &["o"], false, 17), &[]).unwrap();
    assert!(g.nodes.iter().any(|n| matches!(n.op, Op::Reduce { .. })) && g.nodes.iter().any(|n| matches!(n.op, Op::ScatterAdd { .. })));
    for recompute in [0, 3] {
        let again = schedule(&g, recompute).again;
        let work: u64 = (0..g.nodes.len()).flat_map(|k| (0..g.values[g.nodes[k].out].len()).map(move |i| (k, i))).map(|(k, i)| {
            let (forward, backward) = cost(&g, k, i);
            forward * if again[k] { 2 } else { 1 } + backward
        }).sum();
        if recompute > 0 {
            let twice = |of: fn(&Op) -> bool| g.nodes.iter().zip(&again).any(|(n, &a)| a && of(&n.op));
            assert!(twice(|op| matches!(op, Op::Reduce { .. })) && twice(|op| matches!(op, Op::ScatterAdd { .. })), "{again:?}");
        }
        for grain in [Grain::Element, Grain::Along { axis: 0 }, Grain::Along { axis: 1 }] {
            let t = training_coupling(&g, &Options { grain, recompute, ..Options::new(hz()) }, Optimizer::Sgd).unwrap();
            assert_eq!(t.graph.units().iter().map(|u| u.compute).sum::<u64>(), work, "{grain:?}, {recompute} segments");
        }
    }
}

/// The gradient terms one row of a wide convolution gives for the shared kernel are more than one piece
/// ([`PASSING_PIECE`]). The step adds them up as they come: a part never holds more than its plan's figure, which has
/// room for one piece and not for the message.
#[test]
fn a_step_with_long_messages_of_gradient_terms_stays_within_the_plan() {
    let g = network(12, 128);
    let some = |v: usize, seed: u64| input(&g.values[v].dims, seed, false);
    let inputs: Vec<_> = g.inputs.iter().enumerate().map(|(k, &v)| some(v, 90 + k as u64)).collect();
    let targets: Vec<_> = g.outputs.iter().enumerate().map(|(k, &v)| some(v, 70 + k as u64)).collect();
    let t = training_coupling(&g, &Options { grain: Grain::Along { axis: 2 }, ..Options::new(hz()) }, Optimizer::Sgd).unwrap();
    let (n, demand) = (t.graph.units().len(), Demand::from_graph(&t.graph));
    let mut whole = demand.clone();
    // the same messages, kept as a whole by a receiver
    whole.sends.iter_mut().for_each(|x| x.passing = 0);
    let mut long = 0;
    for parts in [2usize, 3, 4] {
        let of_unit: Vec<usize> = (0..n).map(|u| u * parts / n).collect();
        let run = sgd_step_split(&g, &t.device_of_point(&of_unit).unwrap(), &inputs, &targets, 0.1).unwrap();
        let (planned, kept) = (demand.part_memory(&of_unit, parts), whole.part_memory(&of_unit, parts));
        for d in 0..parts {
            // the gradients of the shared weights a part reads are held as well: half of what a shared block counts
            let gradients: u64 = t.graph.shared().iter().filter(|w| w.units.iter().any(|&(a, b)| (a..=b).any(|u| of_unit[u as usize] == d))).map(|w| w.bytes / 2).sum();
            let held = run.stored_bytes[d] + run.most_held_bytes[d] + gradients;
            assert!(held <= planned[d], "part {d} of {parts}: {held} held, {} planned", planned[d]);
            let message = (0..n).filter(|&u| of_unit[u] != d).map(|u| demand.sends.iter().filter(|x| x.src == u && x.readers.iter().any(|&(a, b)| (a..=b).any(|v| of_unit[v] == d))).map(|x| x.passing).sum::<u64>()).max().unwrap();
            if message > PASSING_PIECE {
                long += 1;
                assert!(planned[d] + message - PASSING_PIECE <= kept[d]);
            }
        }
    }
    assert!(long > 0, "no message is longer than a piece");
}
