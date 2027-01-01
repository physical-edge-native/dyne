//! One training step of a dense network against a forward and a backward pass written here (issue #615).
//!
//! The library compares its split step with its own step on one device; an error in both would not show. Here the
//! gradient is worked out a second and a third time without the library: by the chain rule, in the order of sums
//! the library documents, where the bits have to agree, and as the slope of a loss computed here, for every weight and
//! bias. The layers are wide enough for every sum of the backward pass to have six terms or more: with two, the order
//! could not be seen. Each way to be wrong that the comparison is meant to find is tried, and has to disagree.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::dense::Arithmetic;
use dyne_split::train::{sgd_step, sgd_step_split, sgd_step_split_with, DenseLayer, Network, TrainGuarantee};

/// `mlp-core`'s numbers for the activations.
const NONE: u32 = mlp_core::ACT_NONE;
const TANH: u32 = mlp_core::ACT_TANH;
const RELU: u32 = mlp_core::ACT_RELU;
const LEAKY: u32 = mlp_core::ACT_LEAKY_RELU;

const SAMPLES: usize = 3;
const RATE: f64 = 0.07;

/// Numbers in (-1, 1) without a pattern.
fn numbers(seed: u64, n: usize) -> Vec<f64> {
    let mut x = seed * 7919 + 1;
    (0..n)
        .map(|_| {
            x = (x * 1_103_515_245 + 12_345) % (1 << 31);
            x as f64 / (1u64 << 30) as f64 - 1.0
        })
        .collect()
}

fn network(widths: &[usize], acts: &[u32]) -> Network {
    let layers = (0..acts.len())
        .map(|l| DenseLayer { n_in: widths[l], n_out: widths[l + 1], act: acts[l], w: numbers(1 + l as u64, widths[l] * widths[l + 1]), bias: numbers(51 + l as u64, widths[l + 1]) })
        .collect();
    Network { layers, weights_f32: false, clip: None, arithmetic: Arithmetic::MLP_CORE }
}

fn activation(act: u32, z: f64) -> f64 {
    match act {
        TANH => z.tanh(),
        RELU => z.max(0.0),
        LEAKY => if z > 0.0 { z } else { 0.01 * z },
        _ => z,
    }
}

fn slope(act: u32, z: f64) -> f64 {
    match act {
        TANH => 1.0 - z.tanh() * z.tanh(),
        RELU => if z > 0.0 { 1.0 } else { 0.0 },
        LEAKY => if z > 0.0 { 1.0 } else { 0.01 },
        _ => 1.0,
    }
}

/// The sums `z` of every layer and the values `a`, the inputs first.
fn forward(net: &Network, x: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (mut sums, mut values) = (Vec::new(), vec![x.to_vec()]);
    for l in &net.layers {
        let below = values.last().unwrap();
        let z: Vec<f64> = (0..l.n_out).map(|i| (0..l.n_in).fold(0.0, |s, j| s + l.w[i * l.n_in + j] * below[j]) + l.bias[i]).collect();
        values.push(z.iter().map(|&z| activation(l.act, z)).collect());
        sums.push(z);
    }
    (sums, values)
}

/// The mean of the squared errors.
fn loss(net: &Network, inputs: &[Vec<f64>], targets: &[Vec<f64>]) -> f64 {
    let errors = inputs.iter().zip(targets).flat_map(|(x, t)| forward(net, x).1.pop().unwrap().into_iter().zip(t.clone()).map(|(y, t)| (y - t) * (y - t)).collect::<Vec<_>>());
    errors.sum::<f64>() / (inputs.len() * targets[0].len()) as f64
}

/// What is done as it should be, or wrong in one way.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Way {
    Right,
    /// The terms of a backward sum are added from the last row to the first.
    OtherOrder,
    /// The activation's slope is taken to be 1.
    NoSlope,
    /// Only the first two terms of a backward sum are added.
    TwoTerms,
}

/// The gradient by the chain rule, per layer `(weights, biases)`.
fn gradient(net: &Network, inputs: &[Vec<f64>], targets: &[Vec<f64>], way: Way) -> Vec<(Vec<f64>, Vec<f64>)> {
    let mut g: Vec<(Vec<f64>, Vec<f64>)> = net.layers.iter().map(|l| (vec![0.0; l.w.len()], vec![0.0; l.n_out])).collect();
    let count = (inputs.len() * targets[0].len()) as f64;
    for (x, t) in inputs.iter().zip(targets) {
        let (sums, values) = forward(net, x);
        let mut error: Vec<f64> = values.last().unwrap().iter().zip(t).map(|(y, t)| 2.0 * (y - t) / count).collect();
        for (k, l) in net.layers.iter().enumerate().rev() {
            let delta: Vec<f64> = error.iter().zip(&sums[k]).map(|(e, &z)| if way == Way::NoSlope { *e } else { e * slope(l.act, z) }).collect();
            for i in 0..l.n_out {
                for j in 0..l.n_in {
                    g[k].0[i * l.n_in + j] += delta[i] * values[k][j];
                }
                g[k].1[i] += delta[i];
            }
            let mut rows: Vec<usize> = (0..l.n_out).collect();
            match way {
                Way::OtherOrder => rows.reverse(),
                Way::TwoTerms => rows.truncate(2),
                _ => (),
            }
            error = (0..l.n_in).map(|j| rows.iter().fold(0.0, |s, &i| s + l.w[i * l.n_in + j] * delta[i])).collect();
        }
    }
    g
}

fn flat(g: &[(Vec<f64>, Vec<f64>)]) -> Vec<f64> {
    g.iter().flat_map(|(w, b)| w.iter().chain(b).copied()).collect()
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn batch(net: &Network) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (n_in, n_out) = (net.layers[0].n_in, net.layers.last().unwrap().n_out);
    ((0..SAMPLES as u64).map(|s| numbers(100 + s, n_in)).collect(), (0..SAMPLES as u64).map(|s| numbers(200 + s, n_out)).collect())
}

/// Every layer spread over three devices, its neighbours never all on one.
fn scattered(net: &Network) -> Vec<usize> {
    (0..net.units()).map(|u| (u * u + u / 2) % 3).collect()
}

#[test]
fn the_gradient_is_the_chain_rules_bit_for_bit_on_one_device_and_on_three() {
    for (widths, acts) in [(&[5, 9, 7, 6][..], &[RELU, LEAKY, NONE][..]), (&[4, 11, 8], &[LEAKY, NONE]), (&[6, 8, 9, 7, 6], &[RELU, RELU, LEAKY, RELU])] {
        let net = network(widths, acts);
        let (x, t) = batch(&net);
        let by_hand = flat(&gradient(&net, &x, &t, Way::Right));
        let device = scattered(&net);
        let one = sgd_step(&net, &x, &t, RATE).unwrap();
        let split = sgd_step_split(&net, &device, &x, &t, RATE).unwrap();
        for (what, step) in [("one device", &one), ("three devices", &split.step)] {
            let got: Vec<f64> = step.gradients.numbers().copied().collect();
            assert!(same_bits(&got, &by_hand), "{widths:?}, {what}");
            let updated: Vec<f64> = net.numbers().zip(&by_hand).map(|(w, g)| w - RATE * g).collect();
            assert!(same_bits(&step.updated.numbers().copied().collect::<Vec<_>>(), &updated), "{widths:?}, {what}: the update");
            let mean = loss(&net, &x, &t);
            assert!((step.loss - mean).abs() <= 1e-14 * mean);
        }

        // wrong in one way: other bits for another order, other numbers for the rest
        for way in [Way::OtherOrder, Way::NoSlope, Way::TwoTerms] {
            let wrong = flat(&gradient(&net, &x, &t, way));
            let apart = wrong.iter().zip(&by_hand).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(!same_bits(&wrong, &by_hand), "{widths:?}: {way:?} does not show");
            assert_eq!(apart > 1e-3, way != Way::OtherOrder, "{widths:?}: {way:?} is {apart:e} apart");
        }
        // the guarantee that adds device by device is the other one, and close
        let sums = sgd_step_split_with(&net, &device, &x, &t, RATE, TrainGuarantee::Deterministic).unwrap();
        let got: Vec<f64> = sums.step.gradients.numbers().copied().collect();
        assert!(!same_bits(&got, &by_hand));
        assert!(got.iter().zip(&by_hand).all(|(a, b)| (a - b).abs() < 1e-13));

        // what was sent, in 8-byte values per sample: forward every value once to every other device that reads it,
        // backward one product for every weight whose row and input are on different devices
        let mut first = 0;
        let (mut there, mut back) = (0, 0);
        for l in &net.layers {
            let rows = &device[first + l.n_in..first + l.n_in + l.n_out];
            for &d in &device[first..first + l.n_in] {
                there += (0..3).filter(|e| *e != d && rows.contains(e)).count();
                back += if first == 0 { 0 } else { rows.iter().filter(|&&r| r != d).count() };
            }
            first += l.n_in;
        }
        let sent = split.interfaces();
        assert_eq!(sent.iter().map(|i| i.forward_bytes).sum::<u64>() as usize, 8 * SAMPLES * there, "{widths:?}, forward");
        assert_eq!(sent.iter().map(|i| i.backward_bytes).sum::<u64>() as usize, 8 * SAMPLES * back, "{widths:?}, backward");
    }
}

#[test]
fn the_gradient_is_the_slope_of_a_loss_computed_here() {
    for (widths, acts) in [(&[5, 7, 6, 4][..], &[TANH, TANH, NONE][..]), (&[3, 8, 7], &[TANH, TANH]), (&[5, 9, 6], &[LEAKY, NONE])] {
        let net = network(widths, acts);
        let (x, t) = batch(&net);
        let split = sgd_step_split(&net, &scattered(&net), &x, &t, RATE).unwrap();
        let got: Vec<f64> = split.step.gradients.numbers().copied().collect();
        let largest = got.iter().fold(0.0f64, |m, g| m.max(g.abs()));
        let wrong = flat(&gradient(&net, &x, &t, Way::NoSlope));
        let (mut k, mut shows) = (0, false);
        for l in 0..net.layers.len() {
            for at in 0..net.layers[l].w.len() + net.layers[l].n_out {
                let shifted = |by: f64| {
                    let mut other = net.clone();
                    let weights = other.layers[l].w.len();
                    if at < weights { other.layers[l].w[at] += by } else { other.layers[l].bias[at - weights] += by }
                    loss(&other, &x, &t)
                };
                let h = 1e-5;
                let by_difference = (shifted(h) - shifted(-h)) / (2.0 * h);
                assert!((got[k] - by_difference).abs() <= 1e-7 * largest, "{widths:?}, layer {l}, number {at}: {} and the slope {by_difference}", got[k]);
                shows |= (wrong[k] - by_difference).abs() > 1e-3 * largest;
                k += 1;
            }
        }
        assert_eq!(k, got.len());
        assert!(shows, "{widths:?}: a missing slope of the activation does not show");
    }
}
