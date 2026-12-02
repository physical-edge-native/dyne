//! Malformed-input checks for the `.dynm` loader and the evaluation calls (issue #230, step 2).
//!
//! A `.dynm` file and the row count of a batch come from outside the solver, so for any input
//! `model_load` must return a code and never panic. When it accepts a file, evaluation must
//! stay inside the solver's buffers.
//!
//! The inputs come from a fixed-seed generator (no extra dependencies, the same inputs on every
//! platform): random bytes, valid files with bytes changed, and the size fields at their limits.

use mlp_core::*;

/// xorshift64*: a small deterministic generator, enough to spread inputs.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A `.dynm` file: `layers` = (inputs, outputs, activation); all parameters 0.25.
fn build(n_in: u32, layers: &[(u32, u32, u32)], f32w: bool) -> Vec<u8> {
    let n_params: u32 = layers.iter().map(|&(i, o, _)| i * o + o).sum();
    let mut v = Vec::new();
    v.extend_from_slice(&MAGIC);
    v.extend_from_slice(&VERSION.to_le_bytes());
    v.extend_from_slice(&(if f32w { FLAG_F32 } else { 0 }).to_le_bytes());
    for x in [n_in, layers.len() as u32, n_params, 0] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    for &(i, o, a) in layers {
        for x in [OP_DENSE, i, o, a] {
            v.extend_from_slice(&x.to_le_bytes());
        }
    }
    for _ in 0..n_params {
        if f32w {
            v.extend_from_slice(&0.25f32.to_le_bytes());
        } else {
            v.extend_from_slice(&0.25f64.to_le_bytes());
        }
    }
    v
}

/// Load `bytes` (cut to the load area), and if accepted, evaluate with every entry point.
fn load_and_run(m: &mut Mlp, bytes: &[u8], declared_len: usize) -> i32 {
    let n = bytes.len().min(LOAD_CAP);
    m.load_buf_mut()[..n].copy_from_slice(&bytes[..n]);
    let r = m.model_load(declared_len);
    if r == LOAD_OK {
        assert!(m.is_ready());
        let n_in = m.n_in();
        let n_out = m.n_out();
        assert!(n_in >= 1 && n_in <= WIDTH_MAX && n_out >= 1 && n_out <= IO_CAP);
        let x = vec![0.5; n_in];
        let mut y = vec![0.0; n_out];
        assert_eq!(m.eval_point(&x, &mut y), n_out as i32);
        // Wrong lengths are refused, not read past.
        assert_eq!(m.eval_point(&x[..n_in - 1], &mut y), EVAL_BAD_INPUT);
        // Batches: the largest that fits, one too many, and row counts whose products overflow.
        let fit = (IO_CAP / n_in).min(IO_CAP / n_out);
        assert_eq!(m.eval_batch(fit), n_out as i32);
        assert_eq!(m.eval_batch(fit + 1), EVAL_TOO_MANY);
        for rows in [usize::MAX, usize::MAX / 2 + 1, (usize::MAX / n_in).saturating_add(1), 1 << 31] {
            assert_eq!(m.eval_batch(rows), EVAL_TOO_MANY, "rows = {rows}");
        }
    } else {
        assert!(!m.is_ready());
        assert_eq!(m.eval_batch(1), EVAL_NO_MODEL);
    }
    r
}

fn valid_files() -> Vec<Vec<u8>> {
    vec![
        build(2, &[(2, 3, ACT_TANH), (3, 1, ACT_NONE)], false),
        build(3, &[(3, 4, ACT_RELU), (4, 4, ACT_SIGMOID), (4, 2, ACT_NONE)], true),
        build(1, &[(1, 1, ACT_NONE)], false),
    ]
}

#[test]
fn valid_files_load_and_run() {
    let mut m = Box::new(new_mlp());
    for f in valid_files() {
        assert_eq!(load_and_run(&mut m, &f, f.len()), LOAD_OK);
    }
}

#[test]
fn every_truncation_is_rejected() {
    let mut m = Box::new(new_mlp());
    for f in valid_files() {
        for cut in 0..f.len() {
            assert_ne!(load_and_run(&mut m, &f[..cut], cut), LOAD_OK);
        }
    }
}

#[test]
fn declared_length_beyond_the_load_area() {
    let mut m = Box::new(new_mlp());
    let f = &valid_files()[0];
    for len in [LOAD_CAP + 1, usize::MAX, usize::MAX / 2 + 1] {
        assert_eq!(load_and_run(&mut m, f, len), LOAD_BAD_LEN);
    }
}

#[test]
fn size_fields_at_their_limits() {
    let mut m = Box::new(new_mlp());
    let big = [u32::MAX, 1 << 31, 1 << 16, 257, 256, 0];
    for &n_in in &big {
        for &width in &big {
            for &n_layers in &[1u32, 2, 16, 17, u32::MAX] {
                let mut f = build(1, &[(1, 1, ACT_NONE)], false);
                f[8..12].copy_from_slice(&n_in.to_le_bytes());
                f[12..16].copy_from_slice(&n_layers.to_le_bytes());
                f[24 + 4..24 + 8].copy_from_slice(&n_in.to_le_bytes());
                f[24 + 8..24 + 12].copy_from_slice(&width.to_le_bytes());
                for &n_params in &[0u32, 2, width.wrapping_mul(n_in).wrapping_add(width), u32::MAX] {
                    f[16..20].copy_from_slice(&n_params.to_le_bytes());
                    let len = f.len();
                    let _ = load_and_run(&mut m, &f, len);
                }
            }
        }
    }
}

#[test]
fn random_and_mutated_files() {
    let files = valid_files();
    let mut m = Box::new(new_mlp());
    let mut rng = Rng(0xD7A3_0230);
    for _ in 0..20_000 {
        let mut f = files[rng.below(files.len())].clone();
        if rng.below(8) == 0 {
            // Random bytes behind a valid magic and version.
            let n = rng.below(400);
            f.truncate(8.min(f.len()));
            f.extend((0..n).map(|_| rng.next() as u8));
        } else {
            for _ in 0..1 + rng.below(4) {
                let i = rng.below(f.len());
                f[i] = rng.next() as u8;
            }
        }
        let len = if rng.below(8) == 0 { rng.below(f.len() + 64) } else { f.len() };
        let _ = load_and_run(&mut m, &f, len);
    }
}
