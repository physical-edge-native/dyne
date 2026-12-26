//! G2 (#528): stokes's trained A2 heat model on stokes's test field, in dyne. The files are stokes's handoff, copied
//! unchanged into `crates/dyne-native/tests/data/a2-heat/` (stokes merge commit 80b5c0f3d8a2bf3b45d2f16933b0b022658b3353,
//! stokes#89; written at stokes commit 854fa91168b2d4a3827742947da2dfd9d3525f56, see `manifest.json`). These carry the
//! run's fitted scales; the first handoff (stokes 52dd1e4, stokes#76) carried unit scales (stokes#82; dyne #545).
//! Checks:
//! - the files' SHA-256 equal the manifest's;
//! - **against stokes**: dyne's one-machine step from `input.f64` and `source.f64` equals stokes's NumPy `output.f64`
//!   within 1e-12 (stokes's BLAS blocking may change the last bits; reported, as the design record says);
//! - **within dyne**: the split run equals the one-machine run bit for bit, for 2×2, 4×4 and 8×8 regions, with the
//!   direct and the relayed halo schedules, after 1 and 20 steps (L-H1, L-H2), and the relayed one keeps every region
//!   within 4 neighbours.
//!
//! Faces from the manifest: west Dirichlet 0, east, south and north zero-gradient; the four corner points of the halo
//! stay 0. The grid is 128 × 128, row-major `[j][i]`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use dyne_native::a2::{run_single, run_split, DynmNet, Edge, Face, Schedule};
use dyne_native::split_train::regions;
use sha2::{Digest, Sha256};

const STOKES_COMMIT: &str = "80b5c0f3d8a2bf3b45d2f16933b0b022658b3353";
const G: usize = 128;

fn read(dir: &std::path::Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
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

fn main() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/a2-heat");
    let manifest = String::from_utf8(read(&dir, "manifest.json")).unwrap();
    let mut hashes_ok = true;
    for name in ["a2-heat.dynm", "a2-heat.dynm.json", "input.f64", "output.f64", "source.f64"] {
        let h = Sha256::digest(read(&dir, name));
        let hex: String = h.iter().map(|b| format!("{b:02x}")).collect();
        hashes_ok &= manifest.contains(&format!("\"{name}\": \"{hex}\""));
    }
    // the scales from a2-heat.dynm.json (all ten scale_in and scale_out)
    let scales = String::from_utf8(read(&dir, "a2-heat.dynm.json")).unwrap();
    let num = |key: &str| -> Vec<f64> {
        let s = &scales[scales.find(key).expect(key) + key.len()..];
        let s = s.trim_start_matches([':', ' ', '"']);
        let end = if s.starts_with('[') { s.find(']').unwrap() + 1 } else { s.find([',', '}']).unwrap() };
        s[..end].trim_matches(['[', ']']).split(',').map(|x| x.trim().parse().unwrap()).collect()
    };
    let scale_in: [f64; 10] = num("\"scale_in\"").try_into().expect("ten input scales");
    let scale_out = num("\"scale_out\"")[0];
    let net = DynmNet { bytes: read(&dir, "a2-heat.dynm"), scale_in, scale_out };
    let u0 = padded(&f64s(&read(&dir, "input.f64")));
    let src = padded(&f64s(&read(&dir, "source.f64")));
    let want = f64s(&read(&dir, "output.f64"));
    let n = [G + 2, G + 2];
    let edge = Edge::Faces([Face::Dirichlet(0.0), Face::ZeroGrad, Face::ZeroGrad, Face::ZeroGrad]);
    println!("G2 (#528): stokes's trained A2 heat model ({} parameters) on stokes's test field, 128 x 128; stokes {STOKES_COMMIT}", net.parameters());
    println!("handoff files' SHA-256 equal the manifest's: {}", if hashes_ok { "yes" } else { "NO" });

    let one = run_single(&net, n, &u0, &src, edge, 1);
    let (mut worst, mut same) = (0.0f64, 0usize);
    for j in 0..G {
        for i in 0..G {
            let (a, b) = (one[(i + 1) + n[0] * (j + 1)], want[i + G * j]);
            worst = worst.max((a - b).abs());
            same += usize::from(a.to_bits() == b.to_bits());
        }
    }
    let close = worst <= 1e-12;
    // the size of the step itself, to see the fitted scales at work (#545: with unit scales it was about 0.97)
    let mut change = 0.0f64;
    for j in 0..G {
        for i in 0..G {
            let k = (i + 1) + n[0] * (j + 1);
            change = change.max((one[k] - u0[k]).abs());
        }
    }
    println!("largest change of the field in one step: {change:.3e}");
    println!(
        "one step against stokes's output.f64: largest difference {worst:.3e} (within 1e-12: {}); {same} of {} points bit-identical",
        if close { "yes" } else { "NO" },
        G * G
    );

    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (mut h1, mut h2) = (true, true);
    for steps in [1usize, 20] {
        let single = run_single(&net, n, &u0, &src, edge, steps);
        for parts in [[2usize, 2], [4, 4], [8, 8]] {
            let rs = regions(n, parts);
            let (d, sd) = run_split(&net, n, &u0, &src, &rs, edge, steps, Schedule::Direct);
            let (r, sr) = run_split(&net, n, &u0, &src, &rs, edge, steps, Schedule::Relayed);
            let (ed, er) = (bits(&d) == bits(&single), bits(&r) == bits(&single));
            h1 &= ed && er;
            h2 &= sr.most_neighbours <= 4 && bits(&r) == bits(&d);
            println!(
                "  {steps} step(s), {}x{} regions: direct {} values, {} messages, {} neighbours at most; relayed {} values, {} messages, {} at most; equal to one machine: direct {}, relayed {}",
                parts[0],
                parts[1],
                sd.values,
                sd.messages,
                sd.most_neighbours,
                sr.values,
                sr.messages,
                sr.most_neighbours,
                if ed { "yes" } else { "NO" },
                if er { "yes" } else { "NO" }
            );
        }
    }
    println!("L-H1 split equals one machine bit for bit, both schedules, 1 and 20 steps: {}", if h1 { "held" } else { "refuted" });
    println!("L-H2 the relayed schedule needs at most 4 neighbours and equals the direct one: {}", if h2 { "held" } else { "refuted" });
    if !(hashes_ok && close && h1 && h2) {
        std::process::exit(1);
    }
}
