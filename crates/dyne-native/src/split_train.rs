//! G7 (issue #502): a small split training. One shared region-local model, a learned stencil that predicts a
//! cell's next temperature from the cell and its four neighbours, trained over several CPUs (threads), with the
//! parameters bit-identical to training on one machine.
//!
//! # The model
//!
//! A dense network `5 → H (tanh) → 1`. Each neuron computes `(0.0 + x0·w0 + x1·w1 + …) + b` in input order, the
//! order of `mlp-core`'s forward pass, and `tanh` is `libm::tanh` (pure Rust, the same bits on every OS). The
//! inputs are the cell's value and its neighbours' (west, east, south, north); the target is the cell's value one
//! step later from Dyne's explicit 2D heat stencil.
//!
//! # The split and the sum (the condition for identical bits)
//!
//! The grid's cells are grouped into `R` regions (rectangles, fixed for a run). Each region's partial gradient is a
//! sum over its own samples in a fixed order (time, then row, then column). The full gradient is the **left fold of
//! the region partials in region order**: `((g0 + g1) + g2) + …`. With `D` devices, each holding a contiguous run
//! of regions, the fold is computed as a **chain**: device 0 folds its regions and sends the running sum to device
//! 1, which folds its own regions onto it, and so on; the last device holds the full gradient, takes the update
//! step and sends the new parameters back to every device. Every addition happens in the same order whatever `D`
//! is, so the parameters are bit-identical for every device count that divides the regions into contiguous runs
//! (`docs/research/2026-12-18-split-training.md`, section 6, condition 1). The one-machine reference is `D = 1`
//! with the same regions. A plain sum over all cells in grid order would group the additions differently and is not
//! the reference.
//!
//! Traffic per update: the running sum `(D − 1)` times and the parameters `(D − 1)` times, each `P` f64 values:
//! `P · 8 · 2 · (D − 1)` bytes (G7's T-H2). The neighbour values each device's samples need are exchanged once,
//! when the data are handed out, because the data do not change between updates.

use std::sync::mpsc;

/// The learned stencil: `5 → hidden (tanh) → 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct Stencil {
    /// Hidden neurons.
    pub hidden: usize,
    /// Parameters: hidden weights `[hidden][5]`, hidden biases `[hidden]`, output weights `[hidden]`, output bias.
    pub params: Vec<f64>,
}

impl Stencil {
    /// Number of parameters for `hidden` neurons.
    pub fn len_for(hidden: usize) -> usize {
        hidden * 5 + hidden + hidden + 1
    }

    /// A deterministic start: small weights from a fixed sequence (splitmix64 of `seed`).
    pub fn new(hidden: usize, seed: u64) -> Self {
        let mut s = seed;
        let params = (0..Self::len_for(hidden))
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                // uniform in [-0.5, 0.5), exactly representable steps of 2^-53
                ((z >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.6
            })
            .collect();
        Stencil { hidden, params }
    }

    /// The prediction for inputs `x` (cell, west, east, south, north), in `mlp-core`'s operation order.
    pub fn predict(&self, x: &[f64; 5]) -> f64 {
        let h = self.hidden;
        let (w1, rest) = self.params.split_at(h * 5);
        let (b1, rest) = rest.split_at(h);
        let (w2, b2) = rest.split_at(h);
        let mut y = 0.0;
        for j in 0..h {
            let mut a = 0.0;
            for i in 0..5 {
                a += x[i] * w1[j * 5 + i];
            }
            y += libm::tanh(a + b1[j]) * w2[j];
        }
        y + b2[0]
    }

    /// Add the gradient of `(prediction − target)²` for one sample to `g`, in a fixed order.
    fn accumulate(&self, x: &[f64; 5], target: f64, g: &mut [f64]) {
        let h = self.hidden;
        let (w1, rest) = self.params.split_at(h * 5);
        let (b1, rest) = rest.split_at(h);
        let (w2, b2) = rest.split_at(h);
        let mut z = vec![0.0; h];
        let mut y = 0.0;
        for j in 0..h {
            let mut a = 0.0;
            for i in 0..5 {
                a += x[i] * w1[j * 5 + i];
            }
            z[j] = libm::tanh(a + b1[j]);
            y += z[j] * w2[j];
        }
        let y = y + b2[0];
        let d = 2.0 * (y - target);
        for j in 0..h {
            let dz = d * w2[j] * (1.0 - z[j] * z[j]);
            for i in 0..5 {
                g[j * 5 + i] += dz * x[i];
            }
            g[h * 5 + j] += dz;
            g[h * 6 + j] += d * z[j];
        }
        g[h * 7] += d;
    }
}

/// Training data: snapshots of a 2D heat field on an `nx × ny` grid (row-major), consecutive in time.
#[derive(Clone, Debug)]
pub struct HeatData {
    /// Cells along x and y.
    pub n: [usize; 2],
    /// `snapshots[t]` is the field at step `t`.
    pub snapshots: Vec<Vec<f64>>,
}

impl HeatData {
    /// `steps + 1` snapshots of Dyne's explicit heat stencil `u' = u + r·(W + E + S + N − 4u)` with fixed zero
    /// borders, from a deterministic field of a few warm squares.
    pub fn generate(n: [usize; 2], r: f64, steps: usize) -> Self {
        let [nx, ny] = n;
        let mut u = vec![0.0; nx * ny];
        for (k, (cx, cy)) in [(0.3, 0.3), (0.7, 0.4), (0.45, 0.75)].iter().enumerate() {
            let (x0, y0) = ((cx * nx as f64) as usize, (cy * ny as f64) as usize);
            for y in y0.saturating_sub(2)..(y0 + 3).min(ny - 1) {
                for x in x0.saturating_sub(2)..(x0 + 3).min(nx - 1) {
                    u[x + nx * y] = 1.0 - 0.25 * k as f64;
                }
            }
        }
        let mut snapshots = vec![u.clone()];
        for _ in 0..steps {
            let mut v = vec![0.0; nx * ny];
            for y in 1..ny - 1 {
                for x in 1..nx - 1 {
                    let c = x + nx * y;
                    let lap = (((u[c - 1] + u[c + 1]) + u[c - nx]) + u[c + nx]) - 4.0 * u[c];
                    v[c] = u[c] + r * lap;
                }
            }
            u = v;
            snapshots.push(u.clone());
        }
        HeatData { n, snapshots }
    }

    /// The sample of interior cell `(x, y)` at step `t`: inputs at `t`, target at `t + 1`.
    fn sample(&self, t: usize, x: usize, y: usize) -> ([f64; 5], f64) {
        let nx = self.n[0];
        let u = &self.snapshots[t];
        let c = x + nx * y;
        ([u[c], u[c - 1], u[c + 1], u[c - nx], u[c + nx]], self.snapshots[t + 1][c])
    }
}

/// A rectangle of interior cells: `x0..x1`, `y0..y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// First column.
    pub x0: usize,
    /// One past the last column.
    pub x1: usize,
    /// First row.
    pub y0: usize,
    /// One past the last row.
    pub y1: usize,
}

/// The interior cells (all but the border) split into `parts[0] × parts[1]` rectangles, x fastest.
pub fn regions(n: [usize; 2], parts: [usize; 2]) -> Vec<Rect> {
    let xs = crate::decomp::split(n[0] - 2, parts[0]);
    let ys = crate::decomp::split(n[1] - 2, parts[1]);
    let mut out = Vec::new();
    for &(y, ly) in &ys {
        for &(x, lx) in &xs {
            out.push(Rect { x0: x + 1, x1: x + 1 + lx, y0: y + 1, y1: y + 1 + ly });
        }
    }
    out
}

/// One region's partial gradient: the sum over its samples, time first, then rows, then columns.
fn region_gradient(model: &Stencil, data: &HeatData, r: &Rect) -> Vec<f64> {
    let mut g = vec![0.0; model.params.len()];
    for t in 0..data.snapshots.len() - 1 {
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let (inp, target) = data.sample(t, x, y);
                model.accumulate(&inp, target, &mut g);
            }
        }
    }
    g
}

/// What a split training sent and held.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainReport {
    /// Devices.
    pub devices: usize,
    /// Bytes sent per update (running sums and parameters), counted from the messages sent.
    pub bytes_per_update: u64,
    /// Bytes of neighbour values exchanged once when the data are handed out.
    pub setup_bytes: u64,
    /// Bytes each device holds: its samples (5 inputs and a target, f64) and the parameters twice (model and
    /// gradient).
    pub memory: Vec<u64>,
}

/// Train `model` for `updates` full-batch gradient steps (`params −= rate · gradient / samples`) on `data`, with the
/// regions `rs` spread over `devices` threads in contiguous runs, the gradient folded along the chain of devices.
/// Returns the trained model and what was sent and held.
pub fn train_split(model: &Stencil, data: &HeatData, rs: &[Rect], devices: usize, updates: usize, rate: f64) -> (Stencil, TrainReport) {
    assert!(devices >= 1 && devices <= rs.len(), "1 to {} devices", rs.len());
    let runs = crate::decomp::split(rs.len(), devices);
    let p = model.params.len();
    let samples: usize = rs.iter().map(|r| (r.x1 - r.x0) * (r.y1 - r.y0)).sum::<usize>() * (data.snapshots.len() - 1);
    let scale = rate / samples as f64;
    let mut current = model.clone();
    let mut sent_total = 0u64;
    // channels: running sums along the chain, and the parameters back from the last device
    std::thread::scope(|scope| {
        let (sum_tx, sum_rx): (Vec<_>, Vec<_>) = (0..devices).map(|_| mpsc::channel::<Vec<f64>>()).unzip();
        let (par_tx, par_rx): (Vec<_>, Vec<_>) = (0..devices).map(|_| mpsc::channel::<Vec<f64>>()).unzip();
        let mut sum_rx = sum_rx.into_iter().map(Some).collect::<Vec<_>>();
        let mut par_rx = par_rx.into_iter().map(Some).collect::<Vec<_>>();
        let mut handles = Vec::new();
        for d in 0..devices {
            let (first, count) = runs[d];
            let my = &rs[first..first + count];
            let next = sum_tx.get(d + 1).cloned();
            let from_prev = sum_rx[d].take().expect("receiver");
            let params_in = par_rx[d].take().expect("receiver");
            let params_out: Vec<_> = par_tx.clone();
            let mut m = model.clone();
            handles.push(scope.spawn(move || {
                let mut sent = 0u64;
                for _ in 0..updates {
                    let mut acc: Option<Vec<f64>> = if d == 0 { None } else { Some(from_prev.recv().expect("running sum")) };
                    for r in my {
                        let g = region_gradient(&m, data, r);
                        acc = Some(match acc {
                            None => g,
                            Some(mut a) => {
                                for k in 0..g.len() {
                                    a[k] += g[k];
                                }
                                a
                            }
                        });
                    }
                    let acc = acc.expect("at least one region");
                    match &next {
                        Some(tx) => {
                            sent += (acc.len() * 8) as u64;
                            tx.send(acc).expect("next device");
                            m.params = params_in.recv().expect("parameters");
                        }
                        None => {
                            for (pk, ak) in m.params.iter_mut().zip(&acc) {
                                *pk -= scale * ak;
                            }
                            for tx in params_out.iter().take(devices - 1) {
                                sent += (m.params.len() * 8) as u64;
                                tx.send(m.params.clone()).expect("device");
                            }
                        }
                    }
                }
                (m, sent)
            }));
        }
        drop(sum_tx);
        drop(par_tx);
        let trained: Vec<(Stencil, u64)> = handles.into_iter().map(|h| h.join().expect("device thread")).collect();
        current = trained[devices - 1].0.clone();
        debug_assert!(trained.iter().all(|(m, _)| m.params == current.params));
        sent_total = trained.iter().map(|(_, b)| b).sum();
    });
    let nx = data.n[0];
    let t = data.snapshots.len() as u64;
    let memory: Vec<u64> = runs
        .iter()
        .map(|&(first, count)| {
            let cells: usize = rs[first..first + count].iter().map(|r| (r.x1 - r.x0) * (r.y1 - r.y0)).sum();
            (cells as u64 * (t - 1) * 6 + 2 * p as u64) * 8
        })
        .collect();
    // neighbour values each device needs once: the cells around its regions that belong to another device's regions
    let mut setup_bytes = 0u64;
    for &(first, count) in &runs {
        let mine = &rs[first..first + count];
        let inside = |x: usize, y: usize| mine.iter().any(|r| x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1);
        let mut need = std::collections::BTreeSet::new();
        for r in mine {
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    for (a, b) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                        let interior = a >= 1 && b >= 1 && a < nx - 1 && b < data.n[1] - 1;
                        if interior && !inside(a, b) {
                            need.insert((a, b));
                        }
                    }
                }
            }
        }
        setup_bytes += need.len() as u64 * t * 8;
    }
    // counted from the messages actually sent, not from the formula
    let report = TrainReport { devices, bytes_per_update: sent_total / updates.max(1) as u64, setup_bytes, memory };
    (current, report)
}

/// The trained stencil's one-step error against the classical stencil, as a root mean square over all interior
/// cells and steps of `data`.
pub fn one_step_rms(model: &Stencil, data: &HeatData) -> f64 {
    let [nx, ny] = data.n;
    let (mut sum, mut count) = (0.0, 0usize);
    for t in 0..data.snapshots.len() - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let (inp, target) = data.sample(t, x, y);
                let e = model.predict(&inp) - target;
                sum += e * e;
                count += 1;
            }
        }
    }
    (sum / count as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(m: &Stencil) -> Vec<u64> {
        m.params.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let m = Stencil::new(4, 3);
        let x = [0.4, 0.1, -0.2, 0.3, 0.05];
        let t = 0.25;
        let mut g = vec![0.0; m.params.len()];
        m.accumulate(&x, t, &mut g);
        for (k, gk) in g.iter().enumerate() {
            let mut a = m.clone();
            let mut b = m.clone();
            a.params[k] += 1e-6;
            b.params[k] -= 1e-6;
            let fd = ((a.predict(&x) - t).powi(2) - (b.predict(&x) - t).powi(2)) / 2e-6;
            assert!((fd - gk).abs() < 1e-6, "parameter {k}: {fd} vs {gk}");
        }
    }

    #[test]
    fn split_training_is_bit_identical_for_1_2_4_8_devices() {
        let data = HeatData::generate([18, 18], 0.2, 6);
        let rs = regions(data.n, [2, 4]);
        let m0 = Stencil::new(6, 11);
        let (one, r1) = train_split(&m0, &data, &rs, 1, 12, 0.5);
        assert_eq!(r1.bytes_per_update, 0);
        for d in [2, 4, 8] {
            let (m, r) = train_split(&m0, &data, &rs, d, 12, 0.5);
            assert_eq!(bits(&m), bits(&one), "{d} devices");
            assert_eq!(r.bytes_per_update, (m0.params.len() * 8 * 2 * (d - 1)) as u64);
        }
        // training lowers the one-step error
        assert!(one_step_rms(&one, &data) < one_step_rms(&m0, &data));
    }
}
