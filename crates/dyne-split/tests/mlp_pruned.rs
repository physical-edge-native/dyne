//! A dense network whose weights between two blocks are exactly zero: by default the zero weights keep couplings
//! of strength 0 (the model reads those values); with `prune_zero_weights` they have none, the pruned model does
//! not read them, and the two blocks run on two devices without any exchange (issue #561, REQ-AN-4).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::coupling::Rational;
use dyne_split::entries::{mlp, mlp_with};
use dyne_split::exec::{run, run_single};
use dyne_split::mlp_model::MlpVertices;
use dyne_split::Split;
use mlp_core::{new_mlp, Mlp, ACT_NONE, ACT_TANH, LOAD_OK};

/// 6 inputs, 6 hidden, 2 outputs, in two halves that do not see each other.
const WIDTHS: [usize; 3] = [6, 6, 2];

fn half(l: usize, i: usize) -> usize {
    if i < WIDTHS[l] / 2 {
        0
    } else {
        1
    }
}

/// A .dynm file (format version 1) with 32-bit weights: nonzero inside a half, exactly zero across.
fn dynm() -> Vec<u8> {
    let n_params: usize = (1..3).map(|l| WIDTHS[l - 1] * WIDTHS[l] + WIDTHS[l]).sum();
    let mut b = Vec::new();
    b.extend_from_slice(b"DYNM");
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // 32-bit weights
    for v in [WIDTHS[0] as u32, 2, n_params as u32, 0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for (l, act) in [(1, ACT_TANH), (2, ACT_NONE)] {
        for v in [1u32, WIDTHS[l - 1] as u32, WIDTHS[l] as u32, act] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut k = 0u32;
    for l in 1..3 {
        for i in 0..WIDTHS[l] {
            for j in 0..WIDTHS[l - 1] {
                k += 1;
                let w = if half(l, i) == half(l - 1, j) { 0.05 * k as f32 - 0.9 } else { 0.0 };
                b.extend_from_slice(&w.to_le_bytes());
            }
        }
        for i in 0..WIDTHS[l] {
            b.extend_from_slice(&(0.01 * i as f32).to_le_bytes());
        }
    }
    b
}

fn load() -> Box<Mlp> {
    let bytes = dynm();
    let mut m = Box::new(new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
    assert_eq!(m.model_load(bytes.len()), LOAD_OK);
    m
}

#[test]
fn zero_weights_keep_their_couplings_unless_pruned() {
    let m = load();
    let x: Vec<f64> = (0..6).map(|i| 0.3 * i as f64 - 0.7).collect();
    let mut reference = vec![0.0; 2];
    assert_eq!(load().eval_point(&x, &mut reference), 2);

    // the default graph: every weight a coupling, the cross ones of strength 0; memory in 32-bit weights
    let full = mlp(&*m, Rational::ONE).unwrap();
    assert_eq!(full.couplings().len(), 6 * 6 + 6 * 2);
    assert_eq!(full.couplings().iter().filter(|c| c.strength().is_zero()).count(), 18 + 6);
    assert_eq!(full.unit(6).memory, 4 * 7);
    let net = MlpVertices::new(&m, x.clone());
    let one = run_single(&full.to_problem(), &net, 2).unwrap();
    assert_eq!(one.values[12..].iter().map(|y| y.to_bits()).collect::<Vec<_>>(), reference.iter().map(|y| y.to_bits()).collect::<Vec<_>>());

    // pruned: the halves are not coupled at all
    let pruned = mlp_with(&*m, Rational::ONE, true).unwrap();
    assert_eq!(pruned.couplings().len(), 18 + 6);
    let part_of = |u: usize| if u < 6 { half(0, u) } else if u < 12 { half(1, u - 6) } else { half(2, u - 12) };
    assert!(pruned.couplings().iter().all(|c| part_of(c.src as usize) == part_of(c.dst as usize)));
    let problem = pruned.to_problem();
    let pruned_net = MlpVertices::new(&m, x.clone()).pruned();
    let single = run_single(&problem, &pruned_net, 2).unwrap();
    let split = run(&problem, &Split { device: (0..14).map(part_of).collect() }, &pruned_net, 2).unwrap();
    assert!(single.values.iter().zip(&split.values).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(split.bytes_per_step.iter().all(|&b| b == 0), "the two halves exchange nothing");
    // for finite inputs the pruned network gives the unpruned network's output here
    assert_eq!(single.values[12..], one.values[12..]);
    // the unpruned model cannot run on the pruned graph: it would read what the graph says it does not need
    assert!(run_single(&problem, &net, 2).is_err());
}
