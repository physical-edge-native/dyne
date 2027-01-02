//! Heat with a network in place of one part's solver, against a loop over the faces written here.
//!
//! The library compares its divided run with its own run on one device; a flux both take wrongly would not show. Here
//! every face's flux is computed by the rule the library documents: by the lower-numbered of the two parts it joins,
//! from the value on its far side and the value on its near side, and added to one unit and taken from the other. The
//! network is not one a physicist would choose: it does not treat its two inputs alike, so that a swapped input, the
//! other part's solver or a flux left out each give other numbers.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::dense::Arithmetic;
use dyne_split::rational::Rational;
use dyne_split::sn::replace::{run_mixed, run_mixed_single};
use dyne_split::template::{Boundary, ProblemInstance};
use dyne_split::train::{DenseLayer, Network};

const NX: usize = 8;
const NY: usize = 5;
const STEPS: usize = 6;
/// alpha dt / dx² = (1/5) (1/20) / (1/4)²
const K: f64 = 0.16;

/// What is done as it should be, or wrong in one way.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Way {
    Right,
    NetworkIsSilent,
    InputsSwapped,
    OtherPartComputes,
}

/// 0.3 tanh(0.5 far - 0.2 near) + 0.1 tanh(0.1 far + 0.4 near)
fn network() -> Network {
    let first = DenseLayer { n_in: 2, n_out: 2, act: mlp_core::ACT_TANH, w: vec![0.5, -0.2, 0.1, 0.4], bias: vec![0.0; 2] };
    let last = DenseLayer { n_in: 2, n_out: 1, act: mlp_core::ACT_NONE, w: vec![0.3, 0.1], bias: vec![0.0] };
    Network { layers: vec![first, last], weights_f32: false, clip: None, arithmetic: Arithmetic::MLP_CORE }
}

fn flux(network: bool, far: f64, near: f64, way: Way) -> f64 {
    let (far, near) = if way == Way::InputsSwapped && network { (near, far) } else { (far, near) };
    match network {
        false => K * (far - near),
        true if way == Way::NetworkIsSilent => 0.0,
        true => 0.3 * (0.5 * far - 0.2 * near).tanh() + 0.1 * (0.1 * far + 0.4 * near).tanh(),
    }
}

/// The state after the steps, with the faces of `part` by the network.
fn by_hand(start: &[f64], part: &[usize], replaced: usize, fixed: bool, way: Way) -> Vec<f64> {
    let mut u = start.to_vec();
    for _ in 0..STEPS {
        let mut next = u.clone();
        for v in 0..NX * NY {
            for (last, step) in [(v % NX + 1 == NX, 1), (v / NX + 1 == NY, NX)] {
                if !last {
                    let w = v + step;
                    let owner = if way == Way::OtherPartComputes { part[v].max(part[w]) } else { part[v].min(part[w]) };
                    let f = flux(owner == replaced, u[w], u[v], way);
                    next[v] += f;
                    next[w] -= f;
                } else if fixed {
                    // outside the grid the value is 0, and the unit's own part computes
                    next[v] += flux(part[v] == replaced, 0.0, u[v], way);
                }
            }
            for first in [v % NX == 0, v / NX == 0] {
                if first && fixed {
                    next[v] -= flux(part[v] == replaced, u[v], 0.0, way);
                }
            }
        }
        u = next;
    }
    u
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

#[test]
fn every_face_of_a_replaced_part_has_the_networks_flux() {
    let r = |n: u128, d: u128| Rational::new(n, d).unwrap();
    let start: Vec<f64> = (0..NX * NY).map(|v| ((v * v * 7 + 3 * v) % 23) as f64 / 11.0 - 1.0).collect();
    // three parts that meet each other: two halves of the upper rows, and the lower rows
    let part: Vec<usize> = (0..NX * NY).map(|v| if v / NX >= 3 { 2 } else { usize::from(v % NX >= 4) }).collect();
    for fixed in [false, true] {
        let mut inst = ProblemInstance::new(&[NX as u32, NY as u32], r(1, 4), r(1, 20)).with("alpha", r(1, 5));
        inst.boundary = if fixed { Boundary::Fixed } else { Boundary::Insulated };
        for replaced in 0..3 {
            let solvers: Vec<Option<Network>> = (0..3).map(|p| (p == replaced).then(network)).collect();
            let right = by_hand(&start, &part, replaced, fixed, Way::Right);
            let what = format!("part {replaced} replaced, fixed edge: {fixed}");
            let one = run_mixed_single(&inst, &start, &part, &solvers, STEPS as u64).unwrap_or_else(|e| panic!("{}", e.to_json()));
            let three = run_mixed(&inst, &start, &part, &solvers, STEPS as u64).unwrap_or_else(|e| panic!("{}", e.to_json()));
            for (on, states) in [("one device", &one), ("three parts", &three.states)] {
                let d = apart(states.last().unwrap(), &right);
                assert!(d < 1e-14, "{what}, on {on}: {d:e} apart");
            }
            for way in [Way::NetworkIsSilent, Way::InputsSwapped, Way::OtherPartComputes] {
                let d = apart(&by_hand(&start, &part, replaced, fixed, way), &right);
                assert!(d > 1e-3, "{what}: {way:?} does not show ({d:e})");
            }
            if !fixed {
                let total = |u: &[f64]| u.iter().sum::<f64>();
                assert!((total(&right) - total(&start)).abs() < 1e-13, "{what}: what leaves one unit enters another");
            }
        }
    }
}
