//! A fully connected control policy as PyTorch writes it to ONNX: several inputs side by side, their mean and deviation
//! taken out, dense layers with a normalisation and Mish, and an output scaled to joint angles (issue #561). Small, with
//! random weights.
//!
//! Written by an AI assistant (Claude Code), 2026-12-30.

mod common;

use common::*;
use dyne_split::num;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::infer;

/// `mish`: one operator, or written out as before opset 18.
fn policy(mish: bool, wide: bool) -> Vec<u8> {
    let (width, inputs) = (6usize, [("policy", 5usize), ("command", 4), ("feedback", 3)]);
    let n_in: usize = inputs.iter().map(|x| x.1).sum();
    let mut constants = vec![
        tensor("mean", &[1, n_in], &numbers(1, n_in), wide),
        tensor("deviation", &[1, n_in], &numbers_in(2, n_in, 0.5, 2.0), wide),
        tensor("low", &[], &[-5.0], wide),
        tensor("high", &[], &[5.0], wide),
        tensor("range", &[4], &numbers_in(3, 4, 0.2, 0.6), wide),
        tensor("rest", &[4], &numbers(4, 4), wide),
    ];
    let mut nodes = vec![
        node("Concat", &["policy", "command", "feedback"], "all", &[int_attr("axis", -1)]),
        node("Sub", &["all", "mean"], "centred", &[]),
        node("Div", &["centred", "deviation"], "scaled", &[]),
        node("Clip", &["scaled", "low", "high"], "h0", &[]),
    ];
    let mut from = n_in;
    for l in 0..3usize {
        let n = |s: &str| format!("{s}{l}");
        let seed = 10 * (l as u64 + 1);
        constants.push(tensor(&n("w"), &[width, from], &numbers(seed, width * from), wide));
        constants.push(tensor(&n("b"), &[width], &numbers(seed + 1, width), wide));
        constants.push(tensor(&n("s"), &[width], &numbers_in(seed + 2, width, 0.5, 1.5), wide));
        constants.push(tensor(&n("o"), &[width], &numbers(seed + 3, width), wide));
        nodes.push(node("Gemm", &[&format!("h{l}"), &n("w"), &n("b")], &n("g"), &[int_attr("transB", 1)]));
        nodes.push(node("LayerNormalization", &[&n("g"), &n("s"), &n("o")], &n("n"), &[int_attr("axis", -1), float_attr("epsilon", 1e-5)]));
        let next = format!("h{}", l + 1);
        if mish {
            nodes.push(node("Mish", &[&n("n")], &next, &[]));
        } else {
            nodes.push(node("Softplus", &[&n("n")], &n("p"), &[]));
            nodes.push(node("Tanh", &[&n("p")], &n("t"), &[]));
            nodes.push(node("Mul", &[&n("n"), &n("t")], &next, &[]));
        }
        from = width;
    }
    constants.push(tensor("w3", &[4, width], &numbers(40, 4 * width), wide));
    constants.push(tensor("b3", &[4], &numbers(41, 4), wide));
    nodes.push(node("Gemm", &["h3", "w3", "b3"], "raw", &[int_attr("transB", 1)]));
    nodes.push(node("Mul", &["raw", "range"], "turned", &[]));
    nodes.push(node("Add", &["turned", "rest"], "action", &[]));
    let dims: Vec<[Option<usize>; 2]> = inputs.iter().map(|x| [Some(2), Some(x.1)]).collect();
    let declared: Vec<Input> = inputs.iter().zip(&dims).map(|(x, d)| Input { name: x.0, int: false, dims: d }).collect();
    model_with(&nodes, &constants, &declared, &["action"], wide, if mish { 18 } else { 17 })
}

#[test]
fn a_policy_is_split_forward_and_backward() {
    for mish in [true, false] {
        let g = OpGraph::from_onnx(&policy(mish, true), &[]).unwrap();
        let inputs = [input(&[2, 5], 1, true), input(&[2, 4], 2, true), input(&[2, 3], 3, true)];
        let target = [input(&[2, 4], 4, true)];
        check_split(&g, &inputs, &target);
        check_gradients(&g, &inputs, &target, 1e-6, 1e-6);
    }
    // both forms are the same computation
    let run = |mish: bool| {
        let g = OpGraph::from_onnx(&policy(mish, false), &[]).unwrap();
        infer(&g, &[input(&[2, 5], 1, false), input(&[2, 4], 2, false), input(&[2, 3], 3, false)]).unwrap()
    };
    assert!(same_bits(&run(true), &run(false)));
}

#[test]
fn softplus_and_mish_hold_far_from_zero() {
    let at = [-800.0, -40.0, -1.0, 0.0, 1e-9, 1.0, 40.0, 800.0];
    let x = dyne_split::onnx_run::Tensor { data: at.to_vec(), ..input(&[8], 1, true) };
    let of = |op: &str| infer(&OpGraph::from_onnx(&model(&[node(op, &["x"], "y", &[])], &[], &[8], true), &[]).unwrap(), &[x.clone()]).unwrap()[0].data.clone();
    let (soft, mish) = (of("Softplus"), of("Mish"));
    // ln(1 + e^x): e^x itself far below zero, x far above
    let expected = [0.0, 4.248354255291589e-18, 0.31326168751822286, std::f64::consts::LN_2, 0.6931471810599453, 1.3132616875182228, 40.0, 800.0];
    for ((got, want), x) in soft.iter().zip(expected).zip(at) {
        assert!((got - want).abs() <= 4e-16 * want, "softplus({x}) = {got}, not {want}");
    }
    for ((got, soft), x) in mish.iter().zip(&soft).zip(at) {
        assert_eq!(got.to_bits(), (x * num::tanh(*soft)).to_bits(), "mish({x})");
    }
}

/// `dyne partition`, `dyne run` and `dyne train` without another runtime, on three devices.
#[test]
fn the_commands_take_a_policy_without_a_fallback() {
    let dir = std::env::temp_dir().join(format!("dyne-policy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let dyne = |args: &[&str]| dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap();
    for (name, mish) in [("mish", true), ("written-out", false)] {
        std::fs::write(path(name), policy(mish, false)).unwrap();
        let model = path(&format!("{name}.onnx"));
        std::fs::rename(path(name), &model).unwrap();
        let (split, trained) = (path(&format!("{name}-split")), path(&format!("{name}-trained")));
        dyne(&["partition", &model, "--devices", "3", "--fallback", "forbid", "-o", &split]);
        assert!(dyne(&["run", &split, "--verify-single"]).contains("bit for bit: yes"));
        let text = dyne(&["train", &model, "--devices", "3", "--steps", "2", "--verify-single", "-o", &trained]);
        assert!(text.contains("every step): yes"), "{text}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
