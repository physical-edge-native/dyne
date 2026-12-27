//! Training on a split made by the matcher: memory for the backward pass, and the plan's record of what a step
//! sends (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::dense_network;
use dyne_split::error::ErrorCode;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_graph, PlanOptions, Provenance};
use dyne_split::rational::Rational;
use dyne_split::dense::Arithmetic;
use dyne_split::train::{sgd_step, sgd_step_on_plan, training_graph, training_unit_memory, DenseLayer, Network};

/// Deterministic numbers in (-1, 1).
fn numbers(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn network(widths: &[usize]) -> Network {
    let layers = (1..widths.len())
        .map(|l| DenseLayer {
            n_in: widths[l - 1],
            n_out: widths[l],
            // Relu between the layers, none at the output (mlp-core's codes 2 and 0)
            act: if l + 1 < widths.len() { 2 } else { 0 },
            w: numbers(l as u64, widths[l - 1] * widths[l]),
            bias: numbers(100 + l as u64, widths[l]),
        })
        .collect();
    Network { layers, weights_f32: false, clip: None, arithmetic: Arithmetic::MLP_CORE }
}

fn two_devices(memory_bytes: u64) -> DeviceMapInput {
    let yaml = format!(
        "version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [a, b]\ndevices:\n  - id: a\n    class: cpu\n    memory_bytes: {memory_bytes}\n  - id: b\n    class: cpu\n    memory_bytes: {memory_bytes}\n"
    );
    DeviceMapInput::from_yaml(&yaml).unwrap()
}

#[test]
fn the_memory_of_a_training_step_is_weights_plus_what_the_backward_pass_keeps() {
    let net = network(&[3, 5, 2]);
    let m = training_unit_memory(&net);
    // inputs: their value; hidden rows: 2 * 8 * (3 + 1) + 24 + 8 * 2; output rows: 2 * 8 * (5 + 1) + 24
    assert_eq!(m, [8, 8, 8, 104, 104, 104, 104, 104, 120, 120]);
    let rate = Rational::new(10, 1).unwrap();
    let g = training_graph(&net, rate).unwrap();
    let inference = dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), rate).unwrap();
    assert_eq!(g.units().iter().map(|u| u.memory).collect::<Vec<_>>(), m);
    // only the memory differs from the graph for inference, and it is larger for every row
    assert_eq!(g.couplings(), inference.couplings());
    assert!(g.units().iter().zip(inference.units()).all(|(t, i)| t.compute == i.compute && t.memory >= i.memory));
    assert!(g.units()[3].memory > inference.units()[3].memory);
}

#[test]
fn a_split_that_holds_inference_can_be_too_small_for_training() {
    let net = network(&[8, 16, 16, 4]);
    let rate = Rational::new(10, 1).unwrap();
    let settings = Settings { explain: false, ..Settings::default() };
    let inference = dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), rate).unwrap();
    let training = training_graph(&net, rate).unwrap();
    let weights: u64 = inference.units().iter().map(|u| u.memory).sum();
    let with_training: u64 = training.units().iter().map(|u| u.memory).sum();
    assert!(with_training > 2 * weights - 8 * 8, "{with_training} against {weights}");
    // two devices that hold the weights with room to spare, but not the training step
    let small = two_devices(weights);
    let plan = |graph, devices: &DeviceMapInput| partition_graph(graph, devices, &settings, &Provenance::default(), &PlanOptions::default());
    assert!(plan(&inference, &small).is_ok());
    let e = plan(&training, &small).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleMemory);

    // with enough memory: every part's memory includes what its units keep for the backward pass
    let roomy = two_devices(2 * with_training);
    let mut p = plan(&training, &roomy).unwrap();
    let per_unit = training_unit_memory(&net);
    for part in &p.matching.parts {
        let kept: u64 = part.units.iter().flat_map(|&(a, b)| a..=b).map(|u| per_unit[u]).sum();
        assert!(part.memory_bytes >= kept, "part {}: {} bytes recorded, {kept} kept by its units", part.id, part.memory_bytes);
        assert!(part.memory_bytes <= 2 * with_training * 9 / 10);
    }
    for (k, part) in p.plan.parts.iter().enumerate() {
        assert_eq!(part.memory_bytes, p.matching.parts[k].memory_bytes);
    }

    // the step on the plan's split: the bits of one device, and the plan records what was sent
    let inputs: Vec<Vec<f64>> = (0..16).map(|s| numbers(200 + s, 8)).collect();
    let targets: Vec<Vec<f64>> = (0..16).map(|s| numbers(300 + s, 4)).collect();
    let single = sgd_step(&net, &inputs, &targets, 0.01).unwrap();
    assert!(p.plan.interfaces.iter().all(|i| i.training.is_none()));
    let split = sgd_step_on_plan(&net, &mut p, &inputs, &targets, 0.01).unwrap();
    assert!(split.step.gradients.same_bits(&single.gradients));
    assert!(split.step.updated.same_bits(&single.updated));
    assert_eq!(p.plan.interfaces.len(), 1);
    let i = &p.plan.interfaces[0];
    let sent = split.interfaces();
    assert_eq!(i.training, Some((sent[0].forward_bytes, sent[0].backward_bytes)));
    assert!(sent[0].forward_bytes > 0 && sent[0].backward_bytes > 0);
    assert_eq!(i.bytes, sent[0].forward_bytes + sent[0].backward_bytes);
    let json = p.plan.to_json();
    assert!(json.contains(&format!("\"forward_bytes\":{}", sent[0].forward_bytes)) && json.contains(&format!("\"backward_bytes\":{}", sent[0].backward_bytes)), "{json}");
}
