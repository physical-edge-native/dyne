//! The learned step's linearisation, measured (issue #555, G4). Drives `heat1d-pinn-actor` the way dyne-sim does for
//! the learned blocks of #520's chains L a | F k | L b (65 points, h = 1/64, Dirichlet ends, alpha 1, dt = r·h²): a
//! fresh actor per evaluation, one step, around the zero field. For each block and each r in 0.50, 0.51, …, 0.58 it
//! finite-differences (central, ε = 1e-3) the new field against every point of the block, the interface value and the
//! interface gradient (dyne-sim's interface carries the neighbour's edge value and its one-sided gradient). Prints one
//! line per (block, r): `jac <side> <start> <n> <r> <n × (n + 2) numbers, row by row>`, columns: the n points, then the
//! ghost value, then the ghost gradient. `theory/guarantee/measured_jacobian.py` assembles the chains' one-step maps
//! from these.
//!
//!     cargo run --release -p dyne-core --example learned_jacobian -- <heat1d_pinn_actor.wasm> [--only SIDE START N R]
//!
//! The whole table takes about 12 minutes (one fresh actor per evaluation, 54 blocks × r), so it is pinned in
//! `theory/guarantee/learned_jacobian.txt`; `--only left 0 31 0.55` prints one line, which CI compares with the pin.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_core::actor::{Actor, BC_DIRICHLET, BC_INTERFACE, FACE_LEFT, FACE_RIGHT};

const POINTS: usize = 65;
const EPS: f64 = 1e-3;
/// (a, k, b) of #520's four chains.
const CASES: [(usize, usize, usize); 4] = [(31, 3, 31), (30, 4, 31), (30, 5, 30), (28, 8, 29)];

/// One learned block: the interface on the right (`left` block, points 0..n) or on the left (`right` block).
#[derive(Clone, Copy, PartialEq)]
struct Block {
    left: bool,
    start: usize,
    n: usize,
}

fn h() -> f64 {
    1.0 / (POINTS - 1) as f64
}

/// One step from field `u` with interface ghost value `g` and gradient `d`, on a fresh actor.
fn step(
    engine: &wasmi::Engine,
    module: &wasmi::Module,
    b: Block,
    r: f64,
    u: &[f64],
    g: f64,
    d: f64,
) -> Vec<f64> {
    let mut a = Actor::load_with(engine, module, &[]);
    let h = h();
    let (x0, x1) = (b.start as f64 * h, (b.start + b.n - 1) as f64 * h);
    let (bcl, bcr, face) = if b.left {
        (BC_DIRICHLET, BC_INTERFACE, FACE_RIGHT)
    } else {
        (BC_INTERFACE, BC_DIRICHLET, FACE_LEFT)
    };
    assert_eq!(
        a.init
            .call(&mut a.store, (b.n as u32, x0, x1, 1.0, r * h * h, bcl, bcr))
            .unwrap(),
        0
    );
    for (i, &v) in u.iter().enumerate() {
        a.set.call(&mut a.store, (i as u32, v)).unwrap();
    }
    a.set_neighbor.call(&mut a.store, (face, g, d)).unwrap();
    a.step.call(&mut a.store, ()).unwrap();
    (0..b.n)
        .map(|i| a.get.call(&mut a.store, i as u32).unwrap())
        .collect()
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: learned_jacobian <heat1d_pinn_actor.wasm>");
    let engine = wasmi::Engine::default();
    let wasm = std::fs::read(&path).expect("read wasm");
    let module = wasmi::Module::new(&engine, &wasm[..]).expect("compile");
    let args: Vec<String> = std::env::args().collect();
    let only: Option<(bool, usize, usize, String)> =
        args.iter().position(|a| a == "--only").map(|i| {
            let side = &args[i + 1];
            (
                side == "left",
                args[i + 2].parse().unwrap(),
                args[i + 3].parse().unwrap(),
                args[i + 4].clone(),
            )
        });
    let mut blocks: Vec<Block> = Vec::new();
    for (a, k, b) in CASES {
        for blk in [
            Block {
                left: true,
                start: 0,
                n: a,
            },
            Block {
                left: false,
                start: a + k,
                n: b,
            },
        ] {
            if !blocks.contains(&blk) {
                blocks.push(blk);
            }
        }
    }
    if only.is_none() {
        println!(
        "# the learned step's linearisation (#555): fresh actor, one step around the zero field, central differences eps = {EPS}; columns: points, ghost value, ghost gradient"
    );
    }
    for blk in &blocks {
        for i in 0..=8 {
            let r = 0.50 + 0.01 * i as f64;
            if let Some((left, start, n, ref rs)) = only {
                if blk.left != left || blk.start != start || blk.n != n || format!("{r:.2}") != *rs
                {
                    continue;
                }
            }
            let n = blk.n;
            let mut jac = vec![0.0; n * (n + 2)];
            for col in 0..n + 2 {
                let mut up = vec![0.0; n];
                let mut dn = vec![0.0; n];
                let (mut gu, mut gd, mut du, mut dd) = (0.0, 0.0, 0.0, 0.0);
                match col {
                    c if c < n => {
                        up[c] = EPS;
                        dn[c] = -EPS;
                    }
                    c if c == n => {
                        gu = EPS;
                        gd = -EPS;
                    }
                    _ => {
                        du = EPS;
                        dd = -EPS;
                    }
                }
                let p = step(&engine, &module, *blk, r, &up, gu, du);
                let m = step(&engine, &module, *blk, r, &dn, gd, dd);
                for row in 0..n {
                    jac[row * (n + 2) + col] = (p[row] - m[row]) / (2.0 * EPS);
                }
            }
            let nums: Vec<String> = jac.iter().map(|x| format!("{x:.6e}")).collect();
            println!(
                "jac {} {} {} {:.2} {}",
                if blk.left { "left" } else { "right" },
                blk.start,
                n,
                r,
                nums.join(" ")
            );
        }
    }
}
