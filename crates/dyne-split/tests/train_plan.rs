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
use dyne_split::train::{partition_for_training, partition_for_training_under, step_traffic, training_memory, difference, sgd_step, sgd_step_on_plan, sgd_step_on_plan_with, training_graph, training_unit_compute, training_unit_memory, DenseLayer, Network, Optimizer, TrainGuarantee};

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
fn the_memory_of_training_is_weights_gradients_optimizer_state_and_kept_values() {
    let net = network(&[3, 5, 2]);
    // batch 4, stochastic gradient descent, 8-byte values.
    // inputs: 8 * 4; hidden rows: 2 * 8 * (3 + 1) + 2 * 8 * 4 + 2 * 8; output rows: 2 * 8 * (5 + 1) + 2 * 8 * 4 + 2 * 8
    let m = training_unit_memory(&net, 4, Optimizer::Sgd);
    assert_eq!(m, [32, 32, 32, 144, 144, 144, 144, 144, 176, 176]);
    // the optimizer's state: one more copy of the weights for momentum, two for Adam
    assert_eq!(training_unit_memory(&net, 4, Optimizer::Momentum)[3], 144 + 32);
    assert_eq!(training_unit_memory(&net, 4, Optimizer::Adam)[8], 176 + 2 * 48);
    // a larger batch keeps more values
    assert_eq!(training_unit_memory(&net, 64, Optimizer::Sgd)[3], 144 + 2 * 8 * 60);
    // work: forward 2 * n_in, backward 4 * n_in + 2
    assert_eq!(training_unit_compute(&net), [0, 0, 0, 20, 20, 20, 20, 20, 32, 32]);

    let rate = Rational::new(10, 1).unwrap();
    let g = training_graph(&net, rate, 4, Optimizer::Sgd).unwrap();
    let inference = dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), rate).unwrap();
    assert_eq!(g.units().iter().map(|u| u.memory).collect::<Vec<_>>(), m);
    assert_eq!(g.units().iter().map(|u| u.compute).collect::<Vec<_>>(), training_unit_compute(&net));
    // every coupling, for the four samples of a step, and its reverse where the gradient goes back: along the same
    // edges, but not to the inputs, which a step sends nothing (3 inputs, 5 rows that read them)
    assert_eq!(g.couplings().len(), 2 * inference.couplings().len() - 15);
    for c in inference.couplings() {
        assert_eq!(g.coupling(c.src, c.dst).expect("the coupling itself").bytes, 4 * 8);
        match g.coupling(c.dst, c.src) {
            Some(back) => assert_eq!((back.strength(), back.bytes, c.src >= 3), (c.strength(), 4 * 8, true)),
            None => assert!(c.src < 3, "no way back from {} to {}", c.dst, c.src),
        }
    }
    assert!(training_graph(&net, rate, 0, Optimizer::Sgd).is_err());
}

#[test]
fn a_split_that_holds_inference_can_be_too_small_for_training() {
    let net = network(&[8, 16, 16, 4]);
    let rate = Rational::new(10, 1).unwrap();
    let settings = Settings { explain: false, ..Settings::default() };
    let inference = dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), rate).unwrap();
    let training = training_graph(&net, rate, 16, Optimizer::Sgd).unwrap();
    let weights: u64 = inference.units().iter().map(|u| u.memory).sum();
    let with_training: u64 = training.units().iter().map(|u| u.memory).sum();
    assert!(with_training > 2 * weights - 8 * 8, "{with_training} against {weights}");
    // two devices that hold the weights with room to spare, but not the training step
    let small = two_devices(weights);
    let plan = |graph, devices: &DeviceMapInput| partition_graph(graph, devices, &settings, &Provenance::default(), &PlanOptions::default());
    assert!(plan(&inference, &small).is_ok());
    let e = plan(&training, &small).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleMemory);

    // the same through the one call for the task: the error says how the amount is made up
    let e = partition_for_training(&net, &small, &settings, rate, 16, Optimizer::Adam).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleMemory);
    let m = training_memory(&net, 16, Optimizer::Adam);
    assert_eq!(m.total(), training_unit_memory(&net, 16, Optimizer::Adam).iter().sum::<u64>());
    assert_eq!((m.gradients, m.optimizer_state), (m.weights, 2 * m.weights));
    let d = e.details.to_json();
    for (key, value) in [("weights_bytes", m.weights), ("gradients_bytes", m.gradients), ("optimizer_state_bytes", m.optimizer_state), ("activations_bytes", m.activations), ("batch", 16)] {
        assert!(d.contains(&format!("\"{key}\":{value}")), "{key} in {d}");
    }
    assert!(d.contains("\"required_bytes\":") && d.contains("\"available_bytes\":"), "{d}");
    // a larger batch needs more: the amount of kept values grows with it
    assert!(training_memory(&net, 64, Optimizer::Sgd).activations == 4 * training_memory(&net, 16, Optimizer::Sgd).activations);
    let trained = partition_for_training(&net, &two_devices(2 * with_training), &settings, rate, 16, Optimizer::Sgd).unwrap().plan;
    assert_eq!((trained.task.as_str(), trained.guarantees.training.as_deref()), ("train", Some("bit_exact")));

    // with enough memory: every part's memory includes what its units keep for the backward pass
    let roomy = two_devices(2 * with_training);
    let mut p = plan(&training, &roomy).unwrap();
    let per_unit = training_unit_memory(&net, 16, Optimizer::Sgd);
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
    // the deterministic guarantee: fewer bytes back, the same bits every time, close to one device's result
    let mut p2 = plan(&training, &roomy).unwrap();
    let fast = sgd_step_on_plan_with(&net, &mut p2, &inputs, &targets, 0.01, TrainGuarantee::Deterministic).unwrap();
    let again = sgd_step_on_plan_with(&net, &mut plan(&training, &roomy).unwrap(), &inputs, &targets, 0.01, TrainGuarantee::Deterministic).unwrap();
    assert!(fast.step.updated.same_bits(&again.step.updated) && fast.step.gradients.same_bits(&again.step.gradients));
    let fast_sent = fast.interfaces();
    assert_eq!(fast_sent[0].forward_bytes, sent[0].forward_bytes);
    assert!(fast_sent[0].backward_bytes < sent[0].backward_bytes, "{} against {}", fast_sent[0].backward_bytes, sent[0].backward_bytes);
    let d = difference(&single, &fast.step);
    assert!(d.parameters_relative_l2 < 1e-12 && d.loss_relative == 0.0, "{d:?}");
    assert_eq!(difference(&single, &split.step).parameters_relative_l2, 0.0);
    assert_eq!((TrainGuarantee::Deterministic.name(), TrainGuarantee::from_name("bit_exact")), ("deterministic", Some(TrainGuarantee::BitExact)));
    let json = p.plan.to_json();
    assert!(json.contains(&format!("\"forward_bytes\":{}", sent[0].forward_bytes)) && json.contains(&format!("\"backward_bytes\":{}", sent[0].backward_bytes)), "{json}");
}

#[test]
fn momentum_and_adam_run_on_a_plan_with_the_bits_of_one_device() {
    use dyne_split::train::{train_step, train_step_on_plan, Hyper, OptimizerState};
    let net0 = network(&[8, 16, 16, 4]);
    let rate = Rational::new(10, 1).unwrap();
    let settings = Settings { explain: false, ..Settings::default() };
    let inputs: Vec<Vec<f64>> = (0..16).map(|s| numbers(200 + s, 8)).collect();
    let targets: Vec<Vec<f64>> = (0..16).map(|s| numbers(300 + s, 4)).collect();
    let hyper = Hyper::default();
    for optimizer in [Optimizer::Momentum, Optimizer::Adam] {
        // two devices that each hold half of the training step, the optimizer's state included
        let need = training_memory(&net0, 16, optimizer).total();
        let mut p = partition_for_training(&net0, &two_devices(need * 3 / 4), &settings, rate, 16, optimizer).unwrap();
        assert_eq!(p.plan.parts.len(), 2);
        let (mut single, mut single_state) = (net0.clone(), OptimizerState::new(optimizer, &net0));
        let (mut split, mut split_state) = (net0.clone(), OptimizerState::new(optimizer, &net0));
        for _ in 0..4 {
            let (s, next) = train_step(&single, &inputs, &targets, 0.01, &hyper, &single_state).unwrap();
            (single, single_state) = (s.updated, next);
            let (t, next) = train_step_on_plan(&split, &mut p, &inputs, &targets, 0.01, &hyper, &split_state, TrainGuarantee::BitExact).unwrap();
            assert!(t.step.updated.same_bits(&single), "{optimizer:?}");
            (split, split_state) = (t.step.updated.clone(), next);
            assert_eq!(split_state, single_state);
            // the plan carries what the step sent
            let sent = t.interfaces();
            assert_eq!(p.plan.interfaces[0].training, Some((sent[0].forward_bytes, sent[0].backward_bytes)));
        }
        assert_eq!(split_state.steps, 4);
        // a plan for another network stops
        let other = network(&[8, 4]);
        let e = train_step_on_plan(&other, &mut p, &inputs, &targets, 0.01, &hyper, &OptimizerState::new(optimizer, &other), TrainGuarantee::BitExact).unwrap_err();
        assert_eq!(e.code, ErrorCode::PlanInvalid);
    }
}

/// The bytes a plan counts for training are the bytes the step sends, forward and backward together, for a whole
/// batch: in total and on every interface, on two and on three devices.
#[test]
fn the_plan_counts_the_bytes_a_training_step_sends() {
    let net = network(&[8, 16, 12, 4]);
    let rate = Rational::new(10, 1).unwrap();
    let settings = Settings { explain: false, ..Settings::default() };
    for batch in [1u64, 3] {
        for n in [2usize, 3] {
            let names: Vec<String> = (0..n).map(|i| format!("d{i}")).collect();
            let yaml = format!(
                "version: 1\nnetworks:\n  - {{id: lan, kind: wired, devices: [{}]}}\ndevices:\n{}",
                names.join(", "),
                names.iter().map(|d| format!("  - {{id: {d}, class: cpu}}\n")).collect::<String>()
            );
            let devices = DeviceMapInput::from_yaml(&yaml).unwrap();
            let mut p = partition_for_training(&net, &devices, &settings, rate, batch, Optimizer::Sgd).unwrap();
            assert_eq!(p.plan.parts.len(), n);
            let counted: Vec<(usize, usize, u64)> = p.plan.interfaces.iter().map(|i| (i.a, i.b, i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a)).collect();
            let inputs: Vec<Vec<f64>> = (0..batch).map(|s| numbers(200 + s, 8)).collect();
            let targets: Vec<Vec<f64>> = (0..batch).map(|s| numbers(300 + s, 4)).collect();
            let step = sgd_step_on_plan(&net, &mut p, &inputs, &targets, 0.01).unwrap();
            let part = |d: usize| p.matching.parts.iter().find(|x| x.device == d).unwrap().id;
            let mut sent: Vec<(usize, usize, u64)> =
                step.interfaces().iter().map(|i| (part(i.a).min(part(i.b)), part(i.a).max(part(i.b)), i.forward_bytes + i.backward_bytes)).collect();
            sent.sort_unstable();
            assert_eq!(counted, sent, "batch {batch}, {n} devices");
            assert!(step.interfaces().iter().any(|i| i.backward_bytes > i.forward_bytes));
            // the memory of a part: what its units keep, and one value per sender and sample of the batch
            let kept = training_unit_memory(&net, batch, Optimizer::Sgd);
            for x in &p.matching.parts {
                let units: u64 = x.units.iter().flat_map(|&(a, b)| a..=b).map(|u| kept[u]).sum();
                assert!(x.memory_bytes >= units && x.memory_bytes <= units + 40 * 8 * batch, "{} against {units}", x.memory_bytes);
            }
        }
    }
}

#[test]
fn a_training_plan_states_the_bytes_of_the_step_before_it_runs() {
    let settings = Settings { explain: false, ..Settings::default() };
    let rate = Rational::new(10, 1).unwrap();
    for widths in [vec![8, 16, 16, 4], vec![6, 12, 5], vec![5, 9, 7, 8, 3]] {
        let net = network(&widths);
        // a step on one sample
        let (x, t) = (vec![numbers(200, widths[0])], vec![numbers(300, *widths.last().unwrap())]);
        let need = training_memory(&net, 1, Optimizer::Sgd).total();
        let mut p = partition_for_training(&net, &two_devices(need * 3 / 4), &settings, rate, 1, Optimizer::Sgd).unwrap();
        assert_eq!((p.plan.task.as_str(), p.plan.interfaces.len()), ("train", 1));
        let (exchange, on) = (p.plan.interfaces[0].exchange.clone(), p.matching.device.clone());
        let step = sgd_step_on_plan(&net, &mut p, &x, &t, 0.01).unwrap();
        let sent = step.interfaces();
        // per direction; part 0 is on the device of a unit of part 0
        let device = |part: usize| on[p.matching.part.iter().position(|&q| q == part).unwrap()];
        let one_way = |a: usize, b: usize| step.forward_bytes[device(a) * step.devices + device(b)] + step.backward_bytes[device(a) * step.devices + device(b)];
        assert_eq!((exchange.bytes_a_to_b, exchange.bytes_b_to_a), (one_way(0, 1), one_way(1, 0)), "{widths:?}");
        assert_eq!(exchange.bytes_a_to_b + exchange.bytes_b_to_a, sent[0].forward_bytes + sent[0].backward_bytes);
        assert!(sent[0].backward_bytes > sent[0].forward_bytes, "one term per weight, not one per value");
    }
}

#[test]
fn a_32_bit_network_is_planned_with_the_bytes_its_step_sends_in_both_directions() {
    use dyne_split::num::Format;
    let settings = Settings { explain: false, ..Settings::default() };
    let rate = Rational::new(10, 1).unwrap();
    let mut per_value = Vec::new();
    for format in [Format::F32, Format::F64] {
        for batch in [1usize, 4] {
            let mut net = network(&[8, 16, 16, 4]);
            net.arithmetic = Arithmetic::of(format);
            let x: Vec<Vec<f64>> = (0..batch as u64).map(|s| numbers(200 + s, 8)).collect();
            let t: Vec<Vec<f64>> = (0..batch as u64).map(|s| numbers(300 + s, 4)).collect();
            let need = training_memory(&net, batch as u64, Optimizer::Sgd).total();
            let mut p = partition_for_training(&net, &two_devices(need), &settings, rate, batch as u64, Optimizer::Sgd).unwrap();
            assert_eq!(p.plan.interfaces.len(), 1);
            let planned = p.plan.interfaces[0].exchange.clone();
            let device = |part: usize| p.matching.device[p.matching.part.iter().position(|&q| q == part).unwrap()];
            let (a, b) = (device(0), device(1));
            let step = sgd_step_on_plan(&net, &mut p, &x, &t, 0.01).unwrap();
            let one_way = |from: usize, to: usize| step.forward_bytes[from * step.devices + to] + step.backward_bytes[from * step.devices + to];
            assert_eq!((planned.bytes_a_to_b, planned.bytes_b_to_a), (one_way(a, b), one_way(b, a)), "{format:?}, batch {batch}");
            per_value.push(planned.bytes_a_to_b + planned.bytes_b_to_a);
        }
    }
    // four bytes a value against eight: half the traffic, and four samples send four times one sample's
    assert_eq!((2 * per_value[0], 2 * per_value[1], 4 * per_value[0]), (per_value[2], per_value[3], per_value[1]));
}

/// Under the guarantee `deterministic` the graph lists the sums the step sends, for any division, and the plan counts them
/// everywhere: in each direction, in the traffic and in what the bandwidth has to carry.
#[test]
fn a_plan_under_the_deterministic_guarantee_counts_the_sums_its_step_sends() {
    let settings = Settings { explain: false, ..Settings::default() };
    let rate = Rational::new(10, 1).unwrap();
    let net = network(&[8, 16, 12, 4]);
    let (x, t): (Vec<_>, Vec<_>) = (0..3).map(|s| (numbers(200 + s, 8), numbers(300 + s, 4))).unzip();
    let devices = two_devices(training_memory(&net, 3, Optimizer::Sgd).total());
    let mut loads = Vec::new();
    for guarantee in [TrainGuarantee::BitExact, TrainGuarantee::Deterministic] {
        let graph = dyne_split::train::training_graph_under(&net, rate, 3, Optimizer::Sgd, guarantee).unwrap();
        for parts in [2, 3] {
            let part: Vec<usize> = (0..net.units()).map(|u| (u * 7919 + 13) / 5 % parts).collect();
            let counted = dyne_split::train_traffic::bytes_between(&graph, &part, parts);
            let sent = step_traffic(&net, &part, 3, guarantee);
            let both: Vec<(usize, usize, u64)> = (0..parts).flat_map(|a| (a + 1..parts).map(move |b| (a, b))).map(|(a, b)| (a, b, counted[a * parts + b] + counted[b * parts + a])).collect();
            assert_eq!(both, sent.iter().map(|&(a, b, f, g)| (a, b, f + g)).collect::<Vec<_>>());
        }
        let mut p = partition_for_training_under(&net, &devices, &settings, rate, 3, Optimizer::Sgd, guarantee).unwrap();
        assert_eq!(p.plan.interfaces.len(), 1);
        let (planned, plan) = (p.plan.interfaces[0].exchange.clone(), p.plan.clone());
        let device = |part: usize| p.matching.device[p.matching.part.iter().position(|&q| q == part).unwrap()];
        let (a, b) = (device(0), device(1));
        let step = sgd_step_on_plan_with(&net, &mut p, &x, &t, 0.01, guarantee).unwrap();
        let one_way = |from: usize, to: usize| step.forward_bytes[from * step.devices + to] + step.backward_bytes[from * step.devices + to];
        assert_eq!((planned.bytes_a_to_b, planned.bytes_b_to_a), (one_way(a, b), one_way(b, a)), "{guarantee:?}");
        assert_eq!(plan.traffic.total.interface, Rational::new(10 * (one_way(a, b) + one_way(b, a)) as u128, 1).unwrap());
        // the step changes nothing in what the plan counted
        assert_eq!((&p.plan.traffic, &p.plan.networks), (&plan.traffic, &plan.networks));
        assert_eq!((p.plan.interfaces[0].power_w, p.plan.interfaces[0].transfer_s), (plan.interfaces[0].power_w, plan.interfaces[0].transfer_s));
        loads.push(plan.networks[0].load_bps);
    }
    assert!(2 * loads[1] < loads[0], "{loads:?}");
}
