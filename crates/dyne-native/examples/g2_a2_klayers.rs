//! G2's extra case (#553; design record `docs/design/2026-12-25-g2-local-learned-models.md`): K layers per exchange.
//! Every K steps each region receives a K-wide halo once (relayed: along x, then along y), then computes K steps
//! locally on an area that shrinks by one point per step. This trades extra work at the borders for fewer exchanges,
//! as communication-avoiding stencils do, and changes how often the regions talk, not the arithmetic.
//!
//! Checked for K = 1, 2 and 3 with stokes's trained A2 heat model on stokes's test field (the handoff files in
//! `crates/dyne-native/tests/data/a2-heat/`, 128 × 128, the handoff's faces), for 2×2, 4×4 and 8×8 regions: the split
//! field equals the one-machine field bit for bit after 1, 20 and 21 steps (21 is not a multiple of 2 or 3). Reported:
//! exchanges, values and messages per 21 steps, the most neighbours, and the extra points computed against the
//! points owned (the price of the fewer exchanges).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_native::a2::{run_single, run_split_k, DynmNet, Edge, Face};
use dyne_native::split_train::{regions, Rect};

const G: usize = 128;
const STEPS: [usize; 3] = [1, 20, 21];

fn read(dir: &std::path::Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// A 128 × 128 grid in a 130 × 130 array with a ring of zeros.
fn padded(v: &[f64]) -> Vec<f64> {
    let n = G + 2;
    let mut out = vec![0.0; n * n];
    for j in 0..G {
        for i in 0..G {
            out[(i + 1) + n * (j + 1)] = v[i + G * j];
        }
    }
    out
}

/// Points computed by all regions over `k` steps, beyond each region's own points (the overlap recomputed).
fn extra_points(rs: &[Rect], n: [usize; 2], k: usize) -> (usize, usize) {
    let (mut extra, mut own) = (0, 0);
    for r in rs {
        let (w, h) = (r.x1 - r.x0, r.y1 - r.y0);
        for t in 1..=k {
            let d = k - t;
            let x = (r.x0.saturating_sub(d).max(1), (r.x1 + d).min(n[0] - 1));
            let y = (r.y0.saturating_sub(d).max(1), (r.y1 + d).min(n[1] - 1));
            extra += (x.1 - x.0) * (y.1 - y.0) - w * h;
            own += w * h;
        }
    }
    (extra, own)
}

fn main() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/a2-heat");
    let scales = String::from_utf8(read(&dir, "a2-heat.dynm.json")).unwrap();
    let num = |key: &str| -> Vec<f64> {
        let s = &scales[scales.find(key).expect(key) + key.len()..];
        let s = s.trim_start_matches([':', ' ', '"']);
        let end = if s.starts_with('[') {
            s.find(']').unwrap() + 1
        } else {
            s.find([',', '}']).unwrap()
        };
        s[..end]
            .trim_matches(['[', ']'])
            .split(',')
            .map(|x| x.trim().parse().unwrap())
            .collect()
    };
    let scale_in: [f64; 10] = num("\"scale_in\"").try_into().expect("ten input scales");
    let net = DynmNet {
        bytes: read(&dir, "a2-heat.dynm"),
        scale_in,
        scale_out: num("\"scale_out\"")[0],
    };
    let u0 = padded(&f64s(&read(&dir, "input.f64")));
    let src = padded(&f64s(&read(&dir, "source.f64")));
    let n = [G + 2, G + 2];
    let edge = Edge::Faces([
        Face::Dirichlet(0.0),
        Face::ZeroGrad,
        Face::ZeroGrad,
        Face::ZeroGrad,
    ]);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    println!(
        "G2 extra case (#553): K layers per exchange; stokes's trained A2 heat model ({} parameters) on stokes's test field, 128 x 128, the handoff's faces",
        net.parameters()
    );
    let singles: Vec<Vec<u64>> = STEPS
        .iter()
        .map(|&s| bits(&run_single(&net, n, &u0, &src, edge, s)))
        .collect();
    println!("regions | K | exchanges per 21 steps | values per 21 steps | messages per 21 steps | most neighbours | extra points computed | equal to one machine after 1, 20, 21 steps");
    let mut all = true;
    for parts in [[2usize, 2], [4, 4], [8, 8]] {
        let rs = regions(n, parts);
        for k in [1usize, 2, 3] {
            let mut same = Vec::new();
            let mut stats = None;
            for (i, &s) in STEPS.iter().enumerate() {
                let (f, st) = run_split_k(&net, n, &u0, &src, &rs, edge, s, k);
                same.push(bits(&f) == singles[i]);
                stats = Some(st);
            }
            let st = stats.unwrap();
            let ok = same.iter().all(|&x| x);
            all &= ok;
            let exchanges = 21usize.div_ceil(k);
            let (extra, own) = extra_points(&rs, n, k);
            println!(
                "{}x{} | {k} | {exchanges} | {} | {} | {} | {:.1} % | {}",
                parts[0],
                parts[1],
                exchanges * st.values,
                exchanges * st.messages,
                st.most_neighbours,
                100.0 * extra as f64 / own as f64,
                same.iter()
                    .map(|&x| if x { "yes" } else { "NO" })
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
    println!(
        "every case bit-exact against one machine: {}",
        if all { "yes" } else { "no" }
    );
    if !all {
        std::process::exit(1);
    }
}
