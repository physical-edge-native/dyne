//! Is the learned step linear? (issue #522, a follow-up of #520's gap between the predicted and measured stability
//! limits). Drives one `heat1d-pinn-actor` region directly: the left learned block of #520's chain L31 | F3 | L31
//! (31 points, x = 0 .. 30/64, h = 1/64), a fixed zero end on the left and an interface on the right, r = 0.55.
//! It compares one step with the checker's idealised learned step (`theory/guarantee/checker.py`): the interface
//! end point takes the explicit target `u + r·(ghost − 2u + u_inner)`, and the interior solves backward Euler
//! exactly, with the fixed end at 0. Hypotheses, written on #522 before coding:
//! - LIN-H1: the step is homogeneous, L(a·u) = a·L(u) to a relative 1e-6 for a = 1, 0.1, 0.01, 0.001;
//! - LIN-H2 (reported, direction expected): an interface value ε on a zero field moves the interface end point by
//!   g·ε with g below the idealised step's g;
//! - LIN-H3 (reported): the same state after two different histories gives two different next steps.
//!
//!     cargo run --release -p dyne-core --example learned_linearity -- <heat1d_pinn_actor.wasm>
//!
//! Written by an AI assistant (Claude Code), 2026-12-25.

use dyne_core::actor::{Actor, BC_DIRICHLET, BC_INTERFACE, FACE_RIGHT};

const N: u32 = 31;
const H: f64 = 1.0 / 64.0;
const R: f64 = 0.55;

fn fresh(engine: &wasmi::Engine, module: &wasmi::Module) -> Actor {
    let mut a = Actor::load_with(engine, module, &[]);
    let dt = R * H * H;
    assert_eq!(a.init.call(&mut a.store, (N, 0.0, (N - 1) as f64 * H, 1.0, dt, BC_DIRICHLET, BC_INTERFACE)).unwrap(), 0);
    a
}

/// One step of the actor from field `u` with interface ghost value `ghost`; returns the new field.
fn step(a: &mut Actor, u: &[f64], ghost: f64) -> Vec<f64> {
    for (i, &v) in u.iter().enumerate() {
        a.set.call(&mut a.store, (i as u32, v)).unwrap();
    }
    a.set_neighbor.call(&mut a.store, (FACE_RIGHT, ghost, 0.0)).unwrap();
    a.step.call(&mut a.store, ()).unwrap();
    (0..N).map(|i| a.get.call(&mut a.store, i).unwrap()).collect()
}

/// The checker's idealised step: explicit target at the interface end, backward Euler inside, the fixed end at 0.
fn ideal(u: &[f64], ghost: f64) -> Vec<f64> {
    let n = u.len();
    let mut v = vec![0.0; n];
    v[n - 1] = u[n - 1] + R * (ghost - 2.0 * u[n - 1] + u[n - 2]);
    // interior 1..n-2: (1+2r) v_i - r (v_{i-1} + v_{i+1}) = u_i, v_0 = 0, v_{n-1} known (Thomas algorithm)
    let m = n - 2;
    let (a, b) = (-R, 1.0 + 2.0 * R);
    let mut c = vec![0.0; m];
    let mut d = vec![0.0; m];
    for k in 0..m {
        let i = k + 1;
        let mut rhs = u[i];
        if i == n - 2 {
            rhs += R * v[n - 1];
        }
        let denom = if k == 0 { b } else { b - a * c[k - 1] };
        c[k] = if k + 1 < m { a / denom } else { 0.0 };
        d[k] = if k == 0 { rhs / denom } else { (rhs - a * d[k - 1]) / denom };
    }
    for k in (0..m).rev() {
        v[k + 1] = if k + 1 < m { d[k] - c[k] * v[k + 2] } else { d[k] };
    }
    v
}

/// FNV-1a over the bits of `v` (for the `--diag` output only).
fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn bits_hash(v: &[f64]) -> u64 {
    fnv(v.iter().flat_map(|x| x.to_bits().to_le_bytes()))
}

fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: learned_linearity <heat1d_pinn_actor.wasm> [--diag]");
    let diag = std::env::args().any(|a| a == "--diag");
    let engine = wasmi::Engine::default();
    let wasm = std::fs::read(&path).expect("read wasm");
    let module = wasmi::Module::new(&engine, &wasm[..]).expect("compile");
    if diag {
        // issue #522: where two platforms part (the wasm file, then each step of the warm history)
        println!("diag: wasm {} bytes, fnv {:016x}", wasm.len(), fnv(wasm.iter().copied()));
    }
    // the sin profile of the whole chain on this block's points, and the next point as the ghost
    // libm, not std: the host's sin differs between operating systems (issue #524)
    let s = |i: u32| libm::sin(std::f64::consts::PI * i as f64 * H);
    let u: Vec<f64> = (0..N).map(s).collect();
    let g = s(N);
    println!("learned step against the checker's idealised step (#522): 31 points, h = 1/64, r = {R}, fixed end left, interface right");

    // LIN-H1: homogeneity
    let base = step(&mut fresh(&engine, &module), &u, g);
    if diag {
        println!("diag: first step from u: fnv {:016x}", bits_hash(&base));
    }
    let mut h1 = true;
    for a in [1.0f64, 0.1, 0.01, 0.001] {
        let ua: Vec<f64> = u.iter().map(|x| a * x).collect();
        let out = step(&mut fresh(&engine, &module), &ua, a * g);
        let diff: Vec<f64> = out.iter().zip(&base).map(|(o, b)| o / a - b).collect();
        let rel = norm(&diff) / norm(&base);
        h1 &= rel <= 1e-6;
        let id = ideal(&ua, a * g);
        let dev: Vec<f64> = out.iter().zip(&id).map(|(o, i)| o - i).collect();
        println!("  a = {a}: |L(a u)/a - L(u)| / |L(u)| = {rel:.3e}; |L(a u) - ideal(a u)| / a = {:.3e}", norm(&dev) / a);
    }
    println!("LIN-H1 the step is homogeneous to 1e-6: {}", if h1 { "held" } else { "refuted" });

    // LIN-H2: the interface response on a zero field
    let zero = vec![0.0; N as usize];
    let gi = ideal(&zero, 1.0)[N as usize - 1];
    let mut below = true;
    for eps in [1e-2f64, 1e-4, 1e-6] {
        let out = step(&mut fresh(&engine, &module), &zero, eps);
        let gl = out[N as usize - 1] / eps;
        let next = out[N as usize - 2] / eps;
        below &= gl < gi;
        println!(
            "  eps = {eps:e}: end point g = {gl:.4} (ideal {gi:.4}); next point {next:.4} (ideal {:.4})",
            ideal(&zero, 1.0)[N as usize - 2]
        );
    }
    println!("LIN-H2 the learned end point responds less than the idealised step (g < {gi:.2}): {}", if below { "yes" } else { "no" });

    // LIN-H3: history
    let first = step(&mut fresh(&engine, &module), &u, g);
    let mut warm = fresh(&engine, &module);
    let mut v = u.clone();
    for k in 0..20 {
        v = step(&mut warm, &v, 0.0);
        if diag {
            println!("diag: warm step {k}: fnv {:016x}", bits_hash(&v));
        }
    }
    let second = step(&mut warm, &u, g);
    let d: Vec<f64> = first.iter().zip(&second).map(|(a, b)| a - b).collect();
    println!(
        "LIN-H3 the same state after two histories (fresh, and 20 steps warm) gives different next steps: {} (largest difference {:.3e})",
        if norm(&d) > 0.0 { "yes" } else { "no" },
        norm(&d)
    );
}
