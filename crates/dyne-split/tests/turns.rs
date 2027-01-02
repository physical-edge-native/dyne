//! Parts computed in turns (issue #570): whatever the cuts, the devices and the options, the outputs have the bits of
//! the run on one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use common::*;
use dyne_split::onnx_run::Tensor;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::turns::{run_apart, run, run_with, size, trace, Hooks, Turn, Turns};
use dyne_split::oprun::{infer, infer_split, Devices};
use dyne_split::schedule::{spread, Along};

/// A small image network: a convolution with a stride, a depthwise one, a 1 x 1 one, a pooling, a dense layer.
fn image_network(wide: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), wide);
    let nodes = [
        node("Conv", &["x", "k1", "b1"], "c1", &[ints_attr("pads", &[1, 1, 1, 1]), ints_attr("strides", &[2, 2])]),
        node("Relu", &["c1"], "r1", &[]),
        node("Conv", &["r1", "k2"], "c2", &[ints_attr("pads", &[1, 1, 1, 1]), int_attr("group", 6)]),
        node("Conv", &["c2", "k3", "b3"], "c3", &[]),
        node("Add", &["c3", "r1"], "a", &[]),
        node("MaxPool", &["a"], "p", &[ints_attr("kernel_shape", &[2, 2]), ints_attr("strides", &[2, 2])]),
        node("Flatten", &["p"], "f", &[]),
        node("Gemm", &["f", "d", "e"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [w("k1", &[6, 3, 3, 3], 1), w("b1", &[6], 2), w("k2", &[6, 1, 3, 3], 3), w("k3", &[6, 6, 1, 1], 4), w("b3", &[6], 5), w("d", &[5, 24], 6), w("e", &[5], 7)];
    model(&nodes, &constants, &[2, 3, 8, 8], wide)
}

/// Every model of this file with inputs: dense and attention, convolutions, messages along edges.
fn models() -> Vec<(String, OpGraph, Vec<Tensor>, Vec<Tensor>)> {
    let mut out = Vec::new();
    for wide in [false, true] {
        for (name, bytes, dims) in [("encoder", encoder(6, wide, true), vec![1, 6, 8]), ("image network", image_network(wide), vec![2, 3, 8, 8]), ("graph network", graph_network(wide), vec![5, 4])] {
            let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
            out.push((format!("{name}, 64 bits: {wide}"), g, vec![input(&dims, 7, wide)], vec![input(&dims, 8, wide)]));
        }
    }
    out
}

/// `count` turns of about as many nodes each.
fn turns(g: &OpGraph, count: usize, ahead: bool) -> Turns {
    let n = g.nodes.len();
    Turns { turns: (0..count).map(|t| Turn { nodes: (t * n / count, (t + 1) * n / count), streamed: Vec::new() }).collect(), ahead, piece: 64, kept: 1 }
}

#[test]
fn a_queue_on_one_device_has_the_bits_of_one_run() {
    for (name, g, x, z) in models() {
        let (one, other) = (infer(&g, &x).unwrap(), infer(&g, &z).unwrap());
        for count in [1, 2, 3, g.nodes.len()] {
            for ahead in [false, true] {
                let r = run(&g, None, &turns(&g, count, ahead), &[x.clone(), z.clone()]).unwrap();
                assert!(same_bits(&one, &r.outputs[0]) && same_bits(&other, &r.outputs[1]), "{name}, {count} turns, ahead: {ahead}");
                assert_eq!((r.spent.len(), r.bytes), (count, vec![0]));
            }
        }
    }
}

#[test]
fn several_devices_in_turns_have_the_bits_of_one_run_and_send_what_a_parallel_run_sends() {
    for (name, g, x, z) in models() {
        let (one, other) = (infer(&g, &x).unwrap(), infer(&g, &z).unwrap());
        for (a, assignment) in assignments(g.points()).iter().enumerate() {
            let t = trace(&g, Devices::from(assignment)).unwrap();
            let split = infer_split(&g, assignment, &x).unwrap();
            assert_eq!(t.bytes(&g), split.bytes, "{name}, assignment {a}");
            for count in [1, 3] {
                let r = run(&g, Some(&t), &turns(&g, count, a % 2 == 1), &[x.clone(), z.clone()]).unwrap();
                assert!(same_bits(&one, &r.outputs[0]) && same_bits(&other, &r.outputs[1]), "{name}, assignment {a}, {count} turns");
                assert_eq!(r.bytes, split.bytes.iter().map(|b| 2 * b).collect::<Vec<_>>());
            }
        }
    }
}

/// Weights that stay in the model's file: loaded for their turn, in part on a device that reads a part, or read in
/// pieces.
#[test]
fn weights_are_loaded_from_their_file_for_the_turn_that_reads_them() {
    let (width, layers) = (16usize, 6usize);
    for wide in [false, true] {
        let path = std::env::temp_dir().join(format!("dyne-turns-{}-{wide}.onnx", std::process::id()));
        let (mut nodes, mut constants, mut cur) = (Vec::new(), Vec::new(), "x".to_string());
        for l in 0..layers {
            let (mut w, m, a) = (format!("w{l}"), format!("m{l}"), format!("a{l}"));
            constants.push(tensor(&w, &[width, width], &numbers(l as u64, width * width), wide));
            if l % 2 == 1 {
                nodes.push(node("Transpose", &[&w], &format!("t{l}"), &[]));
                w = format!("t{l}");
            }
            nodes.extend([node("MatMul", &[&cur, &w], &m, &[]), node("Add", &[&cur, &m], &a, &[])]);
            cur = a;
        }
        std::fs::write(&path, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(2), Some(width)] }], &[&cur], wide, 17)).unwrap();
        let g = OpGraph::from_onnx_file_leaving(&path, &[], Some(1)).unwrap();
        let x = vec![input(&[2, width], 3, wide)];
        let one = infer(&g, &x).unwrap();
        let bytes = (width * width * layers * if wide { 8 } else { 4 }) as u64;
        let mut all = turns(&g, 3, false);
        let r = run(&g, None, &all, std::slice::from_ref(&x)).unwrap();
        assert!(same_bits(&one, &r.outputs[0]));
        assert_eq!(r.spent.iter().map(|t| t[0].loaded_bytes).collect::<Vec<_>>(), vec![bytes / 3; 3], "a third of the weights in every turn");
        // the matrix of one node is read in pieces and not loaded
        all.turns[1].streamed = vec![all.turns[1].nodes.0];
        all.ahead = true;
        let r = run(&g, None, &all, std::slice::from_ref(&x)).unwrap();
        assert!(same_bits(&one, &r.outputs[0]));
        assert_eq!(r.spent.iter().map(|t| t[0].loaded_bytes).sum::<u64>(), bytes / 6 * 5);
        for assignment in assignments(g.points()) {
            let t = trace(&g, Devices::from(&assignment)).unwrap();
            let r = run(&g, Some(&t), &turns(&g, 3, false), std::slice::from_ref(&x)).unwrap();
            assert!(same_bits(&one, &r.outputs[0]), "{assignment:?}");
        }
        // devices that share every operator, by rows of the batch or by columns of the matrices
        for along in [Along::First, Along::Last, Along::Rows] {
            for speeds in [&[1.0, 1.0][..], &[1.0, 3.0, 2.0]] {
                let t = trace(&g, Devices::from(&spread(&g, along, speeds))).unwrap();
                let split = infer_split(&g, &spread(&g, along, speeds), &x).unwrap();
                assert_eq!(t.bytes(&g), split.bytes);
                let r = run(&g, Some(&t), &turns(&g, 3, true), std::slice::from_ref(&x)).unwrap();
                assert!(same_bits(&one, &r.outputs[0]), "{along:?}, {speeds:?}");
                if along == Along::Last {
                    let read: usize = t.read.iter().map(|of| of.iter().map(|d| size(d)).sum::<usize>()).sum();
                    assert_eq!(read, width * width * layers, "every column is read by one device");
                }
            }
        }
        // a file that is cut short is an error and not a wrong number
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() / 2]).unwrap();
        assert!(run(&g, None, &turns(&g, 3, true), std::slice::from_ref(&x)).is_err());
        let halves: Vec<usize> = (0..g.points()).map(|p| p % 2).collect();
        let t = trace(&g, Devices::from(&halves)).unwrap();
        let e = run(&g, Some(&t), &turns(&g, 3, true), &[x]).unwrap_err();
        assert!(!e.message.contains("another device"), "{}", e.message);
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn turns_that_leave_out_a_node_are_refused() {
    let g = OpGraph::from_onnx(&graph_network(true), &[]).unwrap();
    let mut t = turns(&g, 2, false);
    t.turns[1].nodes.0 += 1;
    assert!(run(&g, None, &t, &[vec![input(&[5, 4], 1, true)]]).is_err());
}

/// Every part by itself: a number that a part reads and was not sent is missing there and changes the result. Each message
/// of each model is left out once; where the run without it still has the right bits, the numbers of that message were 0 or
/// could not be seen in the output, which must be the exception (issue #636).
#[test]
fn a_part_that_reads_a_value_it_was_not_sent_is_noticed() {
    for (name, g, x, _) in models() {
        let one = infer(&g, &x).unwrap();
        let halves: Vec<usize> = (0..g.points()).map(|p| p * 2 / g.points().max(1)).collect();
        let (mut left_out, mut noticed) = (0, 0);
        for assignment in assignments(g.points()).iter().chain([&halves]).take(4) {
            assert!(same_bits(&one, &run_apart(&g, assignment, &x).unwrap().0), "{name}");
            let messages: Vec<(usize, usize)> = trace(&g, Devices::from(assignment)).unwrap().sent.iter().enumerate().flat_map(|(v, of)| (0..of.len()).map(move |i| (v, i))).collect();
            for &(v, i) in messages.iter().step_by(messages.len().div_ceil(12).max(1)) {
                let mut t = trace(&g, Devices::from(assignment)).unwrap();
                t.sent[v].remove(i);
                left_out += 1;
                // (a value of which nothing is there stops the run)
                let run = std::panic::catch_unwind(|| run(&g, Some(&t), &turns(&g, 1, false), std::slice::from_ref(&x)));
                noticed += usize::from(!matches!(run, Ok(Ok(r)) if same_bits(&one, &r.outputs[0])));
            }
        }
        assert!(left_out > 0 && noticed * 10 >= left_out * 8, "{name}: {noticed} of {left_out} missing messages are noticed");
    }
}

/// A device that reads only some columns of a convolution's stored kernels keeps them as a tensor with zeros: the
/// convolution looks at all numbers of its kernels. (Found with a public model, issue #636.)
#[test]
fn a_device_that_reads_some_columns_of_kernels() {
    let path = std::env::temp_dir().join(format!("dyne-turns-kernels-{}.onnx", std::process::id()));
    // kernels of 1 x 4 that step by 4: every output position reads the same columns of the kernels, and with a padding of two
    // the first one reads the last two columns alone
    let constants = [tensor("w", &[6, 1, 1, 4], &numbers(3, 24), false)];
    let nodes = [node("Conv", &["x", "w"], "y", &[ints_attr("kernel_shape", &[1, 4]), ints_attr("strides", &[1, 4]), ints_attr("pads", &[0, 2, 0, 2])])];
    std::fs::write(&path, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(1), Some(1), Some(1), Some(8)] }], &["y"], false, 17)).unwrap();
    let g = OpGraph::from_onnx_file_leaving(&path, &[], Some(1)).unwrap();
    let x = vec![input(&[1, 1, 1, 8], 5, false)];
    let positions = g.points() / 6;
    let by_position: Vec<usize> = (0..g.points()).map(|p| (p % positions).min(1)).collect();
    assert!(same_bits(&infer(&g, &x).unwrap(), &run_apart(&g, &by_position, &x).unwrap().0));
    std::fs::remove_file(&path).unwrap();
}

/// Every device has a state of its own, with the elements it computes and those it was sent (issue #636). Here all other elements
/// are NaN: the bits are still those of one device, so none of them is read. And when one element of a message is left out,
/// that shows, for every message of every model: the comparison with one device can fail.
#[test]
fn a_device_reads_nothing_that_it_was_not_sent() {
    let (mut left_out, mut harmless) = (0, 0);
    for (name, g, x, _) in models() {
        let one = infer(&g, &x).unwrap();
        for (a, assignment) in assignments(g.points()).iter().enumerate() {
            let t = trace(&g, Devices::from(assignment)).unwrap();
            let run = |t: &_, mark_missing| run_with(&g, Some(t), &turns(&g, 1 + a % 3, a % 2 == 0), std::slice::from_ref(&x), &mut Hooks { mark_missing, ..Hooks::default() });
            assert!(same_bits(&one, &run(&t, true).unwrap().outputs[0]), "{name}, assignment {a}");
            // (one assignment of each model in full: a run per message)
            if a != 1 {
                continue;
            }
            for v in 0..t.sent.len() {
                for m in 0..t.sent[v].len() {
                    let mut less = t.clone();
                    let (_, _, elements) = &mut less.sent[v][m];
                    let last = elements.last_mut().unwrap();
                    last.1 -= 1;
                    if last.0 == last.1 {
                        elements.pop();
                    }
                    let same = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&less, true))).is_ok_and(|r| r.is_ok_and(|r| same_bits(&one, &r.outputs[0])));
                    left_out += 1;
                    if same {
                        harmless += 1;
                        println!("{name}: value {v}, message {m} without its last element changes nothing");
                    }
                }
            }
        }
    }
    println!("{left_out} messages, {harmless} without effect");
    assert!(left_out > 20 && harmless == 0, "{harmless} of {left_out}");
}

/// Between computers the messages go over TCP: simulated losses are for devices that are all here (issue #672).
#[test]
fn simulated_losses_are_refused_between_computers() {
    let (_, g, x, _) = models().into_iter().next().unwrap();
    let t = trace(&g, Devices::from(&assignments(g.points())[0])).unwrap();
    let send = |_: usize, _: usize, _: &[f64]| panic!("nothing may be sent");
    let mut nothing = Default::default();
    let away = dyne_split::computers::Away { here: (0..t.devices).collect(), send: &send, receive: &mut nothing };
    let deliver = |_: usize, _: usize, _: u64| Ok(true);
    let mut hooks = Hooks { away: Some(away), deliver: Some(&deliver), ..Hooks::default() };
    let e = run_with(&g, Some(&t), &turns(&g, 1, false), std::slice::from_ref(&x), &mut hooks).err().expect("must be refused");
    assert!(e.message.contains("all on this computer"), "{}", e.message);
}
