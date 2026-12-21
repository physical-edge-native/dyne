//! G7 (issue #502): the small split training. A learned stencil (5 → 8 tanh → 1) trained on Dyne's 2D heat
//! stencil over 1, 2, 4 and 8 devices (threads), the gradient folded along the chain of devices in region order.
//! Prints, per device count, the SHA-256 of the trained parameters (T-H1: the same for every count), the bytes per
//! update against `P · 8 · 2 · (D − 1)` (T-H2), the memory per device (T-H3), and the trained stencil's one-step
//! error against the classical stencil (reported, not a condition). Time is not printed: this output is pinned.

use dyne_native::split_train::{one_step_rms, regions, train_split, HeatData, Stencil};
use sha2::{Digest, Sha256};

fn main() {
    let data = HeatData::generate([34, 34], 0.2, 20);
    let rs = regions(data.n, [2, 4]);
    let m0 = Stencil::new(8, 2026);
    let p = m0.params.len();
    let (updates, rate) = (300, 0.5);
    println!("G7 split training (#502): learned stencil 5 -> 8 (tanh) -> 1, {p} parameters");
    println!(
        "data: 2D heat stencil r = 0.2 on 34x34 cells, 20 steps, {} interior samples; {} regions (2x4); {updates} full-batch updates, rate {rate}",
        32 * 32 * 20,
        rs.len()
    );
    println!("one-step error before training: {:.6e}", one_step_rms(&m0, &data));
    let mut digests = Vec::new();
    let (mut h2, mut mem) = (true, Vec::new());
    for d in [1usize, 2, 4, 8] {
        let (m, r) = train_split(&m0, &data, &rs, d, updates, rate);
        let mut h = Sha256::new();
        for v in &m.params {
            h.update(v.to_le_bytes());
        }
        let dg: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        let formula = (p * 8 * 2 * (d - 1)) as u64;
        println!(
            "{d} device(s): parameters sha256 {}; bytes per update {} (formula {formula}); neighbour values once {} B; memory per device max {} B, min {} B; one-step error {:.6e}; finite {}",
            &dg[..16],
            r.bytes_per_update,
            r.setup_bytes,
            r.memory.iter().max().unwrap(),
            r.memory.iter().min().unwrap(),
            one_step_rms(&m, &data),
            if m.params.iter().all(|v| v.is_finite()) { "yes" } else { "NO" }
        );
        h2 &= r.bytes_per_update == formula;
        mem.push(*r.memory.iter().max().unwrap());
        digests.push(dg);
    }
    let same = digests.iter().all(|d| d == &digests[0]);
    println!("T-H1 the parameters are bit-identical for 1, 2, 4 and 8 devices: {}", if same { "held" } else { "refuted" });
    println!("T-H2 the bytes per update counted from the messages equal P * 8 * 2 * (D - 1): {}", if h2 { "held" } else { "refuted" });
    let ratio: Vec<String> = mem.iter().map(|m| format!("{:.3}", *m as f64 / mem[0] as f64)).collect();
    println!(
        "T-H3 memory per device falls roughly as 1/D (largest device against one device, for 1, 2, 4, 8): {} (reported)",
        ratio.join(", ")
    );
    if !same {
        std::process::exit(1);
    }
}
