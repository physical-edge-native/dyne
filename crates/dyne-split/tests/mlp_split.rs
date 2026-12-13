//! A small neural network through the same executor as heat and waves (issue #332, step 4): every split of a
//! multilayer perceptron gives the same bits as mlp-core's own inference (the library mlp-actor runs on the
//! devices; CI step 21 checks mlp-actor's WebAssembly against it).

use dyne_split::build::{mlp, mlp_offsets, mlp_rows};
use dyne_split::exec::{run, run_single, VertexModel};
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::{evaluate, Device, Devices, Link, Problem, Split};
use mlp_core::{activate, clip_value, new_mlp, Mlp, ACT_ELU, ACT_NONE, ACT_RELU, ACT_TANH, LOAD_OK};

/// erg's policy shape (67 inputs, two hidden layers of 48, 8 outputs)
const WIDTHS: [usize; 4] = [67, 48, 48, 8];

/// Deterministic values in (−scale, scale) (a linear congruential generator; only the bits matter).
fn values(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// A .dynm file (format version 1, see mlp-core) with the given activations, f32 or f64 weights and an output clip.
fn dynm(acts: &[u32], f32w: bool, clip: Option<(f64, f64)>) -> Vec<u8> {
    let n_params: usize = (1..WIDTHS.len()).map(|l| WIDTHS[l - 1] * WIDTHS[l] + WIDTHS[l]).sum();
    let mut b = Vec::new();
    b.extend_from_slice(b"DYNM");
    b.extend_from_slice(&1u16.to_le_bytes());
    let flags = u16::from(f32w) | if clip.is_some() { 2 } else { 0 };
    b.extend_from_slice(&flags.to_le_bytes());
    for v in [WIDTHS[0] as u32, (WIDTHS.len() - 1) as u32, n_params as u32, 0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for l in 1..WIDTHS.len() {
        for v in [1u32, WIDTHS[l - 1] as u32, WIDTHS[l] as u32, acts[l - 1]] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some((lo, hi)) = clip {
        b.extend_from_slice(&lo.to_le_bytes());
        b.extend_from_slice(&hi.to_le_bytes());
    }
    for w in values(n_params, 7, 0.3) {
        if f32w {
            b.extend_from_slice(&(w as f32).to_le_bytes());
        } else {
            b.extend_from_slice(&w.to_le_bytes());
        }
    }
    b
}

fn load(bytes: &[u8]) -> Box<Mlp> {
    let mut m = Box::new(new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(bytes);
    assert_eq!(m.model_load(bytes.len()), LOAD_OK);
    m
}

/// mlp-core's network, vertex by vertex: row j of layer l computes
/// act((Σ_{i ascending} W[j][i]·x_i) + b_j), the same operations in the same order as `Mlp::eval_point`.
struct Net<'a> {
    m: &'a Mlp,
    x: Vec<f64>,
    off: Vec<usize>,
}

impl Net<'_> {
    /// (layer, row) of vertex v (layer 0 = the inputs)
    fn at(&self, v: usize) -> (usize, usize) {
        let l = self.off.iter().rposition(|&o| o <= v).unwrap();
        (l, v - self.off[l])
    }
}

impl VertexModel for Net<'_> {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let (l, j) = self.at(v);
        if l == 0 {
            self.x[j]
        } else {
            0.0
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, _step: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let (l, j) = self.at(v);
        if l == 0 {
            return *own;
        }
        let ly = self.m.layer(l - 1);
        let w_row = ly.w_off + j * ly.n_in;
        let mut acc = 0.0f64;
        for i in 0..ly.n_in {
            acc += self.m.param(w_row + i) * input(self.off[l - 1] + i);
        }
        acc += self.m.param(ly.w_off + ly.n_in * ly.n_out + j);
        let y = activate(ly.act, acc);
        match self.m.clip() {
            Some((lo, hi)) if l == WIDTHS.len() - 1 => clip_value(y, lo, hi),
            _ => y,
        }
    }
}

fn devices(n: usize) -> Devices {
    let mut d = Devices::default();
    for _ in 0..n {
        d.devices.push(Device { ops_per_s: 1e6, memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
    }
    for a in 0..n {
        for b in a + 1..n {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

fn splits(p: &Problem) -> Vec<(&'static str, Split, Devices)> {
    let d4 = devices(4);
    vec![
        ("rows in 2 blocks", mlp_rows(&WIDTHS, 2, 0), devices(2)),
        ("rows in 4 blocks", mlp_rows(&WIDTHS, 4, 0), devices(4)),
        ("greedy over 4", greedy(p, &d4, GreedyOptions::default()), d4),
        ("scattered over 3", Split { device: (0..p.len()).map(|v| (31 * v) % 3).collect() }, devices(3)),
    ]
}

fn check(acts: &[u32], f32w: bool, clip: Option<(f64, f64)>) {
    let m = load(&dynm(acts, f32w, clip));
    let p = mlp(&WIDTHS);
    let off = mlp_offsets(&WIDTHS);
    let layers = (WIDTHS.len() - 1) as u64;
    for seed in [1u64, 2, 3] {
        let x = values(WIDTHS[0], 100 + seed, 2.0);
        let mut reference = vec![0.0; WIDTHS[3]];
        let mut m2 = load(&dynm(acts, f32w, clip));
        assert_eq!(m2.eval_point(&x, &mut reference), WIDTHS[3] as i32);
        let net = Net { m: &m, x: x.clone(), off: off.clone() };
        let out = |values: &[f64]| values[off[3]..off[4]].iter().map(|y| y.to_bits()).collect::<Vec<_>>();
        let want: Vec<u64> = reference.iter().map(|y| y.to_bits()).collect();
        let single = run_single(&p, &net, layers).unwrap();
        assert_eq!(out(&single.values), want, "one device = mlp-core, seed {seed}");
        for (name, s, d) in splits(&p) {
            let r = run(&p, &s, &net, layers).unwrap();
            assert_eq!(out(&r.values), want, "{name}, seed {seed}");
            assert!(r.bytes_per_step.iter().all(|&b| b == evaluate(&p, &d, &s).bytes), "{name}");
        }
    }
}

#[test]
fn f64_tanh_relu_equals_mlp_core_on_every_split() {
    check(&[ACT_TANH, ACT_RELU, ACT_NONE], false, None);
}

#[test]
fn f32_weights_elu_and_clip_equal_mlp_core_on_every_split() {
    check(&[ACT_ELU, ACT_TANH, ACT_NONE], true, Some((-0.5, 0.5)));
}

#[test]
fn traffic_of_row_splits() {
    let p = mlp(&WIDTHS);
    for (name, s, d) in splits(&p) {
        println!("{:?} on {name}: {} bytes per step", WIDTHS, evaluate(&p, &d, &s).bytes);
    }
    // rows in 4 blocks: every layer's inputs go to the 3 devices that do not hold them
    let r = evaluate(&p, &devices(4), &mlp_rows(&WIDTHS, 4, 0));
    assert_eq!(r.bytes, 8 * (3 * 67 + 3 * 48 + 3 * 48));
}

#[test]
fn threads_give_mlp_cores_bits_too() {
    use dyne_split::threads::run_threads;
    let m = load(&dynm(&[ACT_ELU, ACT_TANH, ACT_NONE], true, Some((-0.5, 0.5))));
    let p = mlp(&WIDTHS);
    let off = mlp_offsets(&WIDTHS);
    let x = values(WIDTHS[0], 7, 2.0);
    let mut want = vec![0.0; WIDTHS[3]];
    let mut m2 = load(&dynm(&[ACT_ELU, ACT_TANH, ACT_NONE], true, Some((-0.5, 0.5))));
    m2.eval_point(&x, &mut want);
    let net = Net { m: &m, x, off: off.clone() };
    for (name, s, _) in splits(&p) {
        for _ in 0..3 {
            let r = run_threads(&p, &s, &net, 3).unwrap();
            let got: Vec<u64> = r.values[off[3]..off[4]].iter().map(|y| y.to_bits()).collect();
            assert_eq!(got, want.iter().map(|y| y.to_bits()).collect::<Vec<_>>(), "{name}");
        }
    }
}
