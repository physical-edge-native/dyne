//! The warm learned actor's linearisation along the chain's trajectory (issue #559, G4).
//!
//! Runs #520's chains L a | F k | L b in-process, the way dyne-sim does: 65 points (h = 1/64), Dirichlet zero ends,
//! alpha 1, dt = r·h², `heat1d-pinn-actor` on nodes 0 and 2 and `heat1d-actor` on node 1. Every step, each node
//! reads its edge value and one-sided gradient, hands them to its neighbour (`dyne_set_neighbor`), and then every
//! node steps once. After W steps it snapshots the three actors' linear memory (each actor's whole state, field and
//! network) and finite-differences one whole chain step (central, ε = 1e-3) against each of the 65 points,
//! restoring the snapshots before every evaluation. The result is the chain's one-step map with the learned
//! actors' history frozen at step W: a 65 × 65 matrix, column j = the response to point j.
//!
//!     cargo run --release -p dyne-core --example learned_warm_jacobian -- <heat1d_actor.wasm> <heat1d_pinn_actor.wasm> [MODE]
//!
//! Modes:
//! - none: every chain at r = 0.50, 0.51, …, 0.58 with W = 2000; one line per (chain, r):
//!   `wjac <a> <k> <b> <r> <W> <max|u|> <max|u(W+1) − u(W)|> <65 × 65 numbers, row by row>` (about an hour);
//! - `--only A K B R W`: that one line;
//! - `--field A K B R W`: the field at step W as 65 IEEE-754 bit patterns, to compare with dyne-sim (WJ-H0b);
//!
//! Before any mode it checks WJ-H0a: an actor restored from a snapshot into a fresh instance steps to the same bits
//! as the original. `theory/guarantee/warm_jacobian.py` turns the lines into spectral radii and limits.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_core::actor::{Actor, BC_DIRICHLET, BC_INTERFACE, FACE_LEFT, FACE_RIGHT};

const POINTS: usize = 65;
const EPS: f64 = 1e-3;
const WARM: usize = 2000;
/// (a, k, b) of #520's four chains.
const CASES: [(usize, usize, usize); 4] = [(31, 3, 31), (30, 4, 31), (30, 5, 30), (28, 8, 29)];

struct Mods {
    engine: wasmi::Engine,
    fd: wasmi::Module,
    learned: wasmi::Module,
}

fn h() -> f64 {
    1.0 / (POINTS - 1) as f64
}

/// The three nodes of chain (a, k, b) at r, initialised as dyne-sim does (the actors set sin(πx) themselves).
fn build(m: &Mods, (a, k, b): (usize, usize, usize), r: f64) -> [Actor; 3] {
    let h = h();
    let dt = r * h * h;
    let spec = [
        (0, a, BC_DIRICHLET, BC_INTERFACE, &m.learned),
        (a, k, BC_INTERFACE, BC_INTERFACE, &m.fd),
        (a + k, b, BC_INTERFACE, BC_DIRICHLET, &m.learned),
    ];
    spec.map(|(s, cnt, bcl, bcr, module)| {
        let mut act = Actor::load_with(&m.engine, module, &[]);
        let x0 = s as f64 * h;
        let x1 = (s + cnt - 1) as f64 * h;
        let rc = act
            .init
            .call(&mut act.store, (cnt as u32, x0, x1, 1.0, dt, bcl, bcr))
            .unwrap();
        assert_eq!(rc, 0, "dyne_init");
        act
    })
}

/// One synchronous chain step: exchange edge values and gradients, then step every node.
fn chain_step(n: &mut [Actor; 3]) {
    let edge = |x: &mut Actor, f: u32| {
        (
            x.bval.call(&mut x.store, f).unwrap(),
            x.bgrad.call(&mut x.store, f).unwrap(),
        )
    };
    let e01 = edge(&mut n[0], FACE_RIGHT);
    let e10 = edge(&mut n[1], FACE_LEFT);
    let e12 = edge(&mut n[1], FACE_RIGHT);
    let e21 = edge(&mut n[2], FACE_LEFT);
    let put = |x: &mut Actor, f: u32, (v, g): (f64, f64)| {
        x.set_neighbor.call(&mut x.store, (f, v, g)).unwrap();
    };
    put(&mut n[0], FACE_RIGHT, e10);
    put(&mut n[1], FACE_LEFT, e01);
    put(&mut n[1], FACE_RIGHT, e21);
    put(&mut n[2], FACE_LEFT, e12);
    for x in n.iter_mut() {
        x.step.call(&mut x.store, ()).unwrap();
    }
}

/// The whole field, node 0's points first.
fn field(n: &mut [Actor; 3]) -> Vec<f64> {
    let mut u = Vec::with_capacity(POINTS);
    for x in n.iter_mut() {
        let len = x.len.call(&mut x.store, ()).unwrap();
        for i in 0..len {
            u.push(x.get.call(&mut x.store, i).unwrap());
        }
    }
    u
}

/// (node, local index) of global point p.
fn owner(n: &mut [Actor; 3], p: usize) -> (usize, u32) {
    let mut s = 0;
    for (i, x) in n.iter_mut().enumerate() {
        let len = x.len.call(&mut x.store, ()).unwrap() as usize;
        if p < s + len {
            return (i, (p - s) as u32);
        }
        s += len;
    }
    panic!("point {p} outside the chain");
}

/// WJ-H0a: a snapshot restored into a fresh instance steps to the same bits as the original.
fn check_restore(m: &Mods) {
    let mut a = build(m, (31, 3, 31), 0.55);
    for _ in 0..10 {
        chain_step(&mut a);
    }
    let snaps: Vec<Vec<u8>> = a.iter().map(|x| x.memory_snapshot()).collect();
    let mut b = build(m, (31, 3, 31), 0.55);
    for (x, s) in b.iter_mut().zip(&snaps) {
        x.memory_restore(s);
    }
    for _ in 0..5 {
        chain_step(&mut a);
        chain_step(&mut b);
    }
    let (ua, ub) = (field(&mut a), field(&mut b));
    assert!(
        ua.iter().zip(&ub).all(|(p, q)| p.to_bits() == q.to_bits()),
        "WJ-H0a refuted: a restored snapshot does not continue bit-identically"
    );
    eprintln!("WJ-H0a holds: a restored snapshot continues bit-identically (5 steps, L31 | F3 | L31, r = 0.55)");
}

/// The line for chain `c` at r after `warm` steps.
fn line(m: &Mods, c: (usize, usize, usize), r: f64, warm: usize) -> String {
    let mut n = build(m, c, r);
    for _ in 0..warm {
        chain_step(&mut n);
    }
    let snaps: Vec<Vec<u8>> = n.iter().map(|x| x.memory_snapshot()).collect();
    let base = field(&mut n);
    let max_u = base.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    chain_step(&mut n);
    let next = field(&mut n);
    let change = base
        .iter()
        .zip(&next)
        .fold(0.0f64, |acc, (p, q)| acc.max((q - p).abs()));
    let mut jac = vec![0.0; POINTS * POINTS];
    for col in 0..POINTS {
        let mut out = [Vec::new(), Vec::new()];
        for (k, sign) in [1.0, -1.0].into_iter().enumerate() {
            for (x, s) in n.iter_mut().zip(&snaps) {
                x.memory_restore(s);
            }
            let (node, i) = owner(&mut n, col);
            let x = &mut n[node];
            let v = x.get.call(&mut x.store, i).unwrap();
            x.set.call(&mut x.store, (i, v + sign * EPS)).unwrap();
            chain_step(&mut n);
            out[k] = field(&mut n);
        }
        for row in 0..POINTS {
            jac[row * POINTS + col] = (out[0][row] - out[1][row]) / (2.0 * EPS);
        }
    }
    let nums: Vec<String> = jac.iter().map(|x| format!("{x:.6e}")).collect();
    format!(
        "wjac {} {} {} {:.2} {} {:.6e} {:.6e} {}",
        c.0,
        c.1,
        c.2,
        r,
        warm,
        max_u,
        change,
        nums.join(" ")
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() >= 3,
        "usage: learned_warm_jacobian <heat1d_actor.wasm> <heat1d_pinn_actor.wasm> [--only|--field A K B R W]"
    );
    let engine = wasmi::Engine::default();
    let load = |p: &str| {
        let bytes = std::fs::read(p).expect("read wasm");
        wasmi::Module::new(&engine, &bytes[..]).expect("compile")
    };
    let m = Mods {
        fd: load(&args[1]),
        learned: load(&args[2]),
        engine: engine.clone(),
    };
    check_restore(&m);
    if args.len() >= 9 {
        let c = (
            args[4].parse().unwrap(),
            args[5].parse().unwrap(),
            args[6].parse().unwrap(),
        );
        let r: f64 = args[7].parse().unwrap();
        let warm: usize = args[8].parse().unwrap();
        match args[3].as_str() {
            "--only" => println!("{}", line(&m, c, r, warm)),
            "--field" => {
                let mut n = build(&m, c, r);
                for _ in 0..warm {
                    chain_step(&mut n);
                }
                for v in field(&mut n) {
                    println!("{:016x}", v.to_bits());
                }
            }
            other => panic!("unknown mode {other}"),
        }
        return;
    }
    println!(
        "# the warm learned actor's linearisation (#559): W = {WARM} chain steps, then central differences eps = {EPS} of one chain step, history frozen at step W"
    );
    for c in CASES {
        for i in 0..=8 {
            // the same decimal r as `--only` parses
            let r: f64 = format!("{:.2}", 0.50 + 0.01 * i as f64).parse().unwrap();
            println!("{}", line(&m, c, r, WARM));
        }
    }
}
