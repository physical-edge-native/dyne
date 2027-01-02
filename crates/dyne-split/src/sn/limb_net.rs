//! The network of a body divided into parts, and its training against the original's outputs (issue #561).
//!
//! Every part of the body has a small model with weights of its own. In one use of the model
//!
//! ```text
//! h_p   = relu(E_p x_p + e_p)                         from the part's own inputs alone
//! s_p   = S_p h_p                                     the summary, all the global model sees
//! g     = relu(A [s_1 .. s_P] + a),  g_p = B_p g + b_p     the global model, one correction per part
//! R times:  m_q = relu(M_q h_q + n_q)                 what part q sends to the parts it is joined to
//!           h_p <- h_p + relu(U_p [h_p, sum of m_q over p's neighbours, g_p] + u_p)
//! y_p   = O_p h_p + o_p                               the part's own outputs
//! ```
//!
//! with `M`, `U` of every round their own. The state `h` stays on the part's device between the rounds. The inputs are
//! first brought to mean 0 and deviation 1, the outputs back from it; both are measured on the data of the first training and kept.
//! Without a neighbour or a correction its term is zero, so the same weights go on working.
//!
//! **Bits.** Everything is computed in 32 bits, every sum in one fixed order. A part's numbers depend on its own inputs and on what it
//! received, so a divided run has the bits of a run on one device; and a training has the same bits on any number of threads: the samples of
//! a step are cut into pieces of [`PIECE`] whose gradients are added in their order.
//!
//! Written by an AI assistant (Claude Code), 2026-12-31.

use std::prelude::v1::*;
use std::vec;

use crate::sn::data::Rng;

/// Samples whose gradients are computed together.
pub const PIECE: usize = 32;
const LANES: usize = 16;

/// The sizes of the network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Inputs and outputs of every part.
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// The parts every part is joined to, in rising order.
    pub joined: Vec<Vec<usize>>,
    pub width: usize,
    pub summary: usize,
    /// Numbers a part sends to each part it is joined to, per round.
    pub message: usize,
    pub rounds: usize,
    pub has_global: bool,
}

/// A dense layer in the list of all numbers: `n_in * n_out` weights (all of input 0, then of input 1, ...), then `n_out` biases.
#[derive(Clone, Copy, Debug)]
pub(super) struct Layer {
    pub(super) at: usize,
    pub(super) n_in: usize,
    pub(super) n_out: usize,
}

impl Layer {
    pub(super) fn len(&self) -> usize {
        (self.n_in + 1) * self.n_out
    }
}

/// Where every layer is. A part's layers follow one another, then the global model's.
pub(super) struct Layers {
    /// Per part: encoder, summary, per round (message, update), output.
    pub(super) parts: Vec<PartLayers>,
    /// The global model: the layer over the summaries, and the one that gives the corrections of all parts.
    pub(super) global: Option<(Layer, Layer)>,
    /// The numbers from here to there belong to part `p`, and after them to the global model.
    ends: Vec<usize>,
    pub(super) len: usize,
}

pub(super) struct PartLayers {
    pub(super) encoder: Layer,
    pub(super) summary: Layer,
    pub(super) rounds: Vec<(Layer, Layer)>,
    pub(super) output: Layer,
}

impl Shape {
    pub fn parts(&self) -> usize {
        self.inputs.len()
    }

    pub(super) fn layers(&self) -> Layers {
        let mut at = 0;
        let mut next = |n_in: usize, n_out: usize| {
            let l = Layer { at, n_in, n_out };
            at += l.len();
            l
        };
        let mut ends = Vec::new();
        let parts = (0..self.parts())
            .map(|p| {
                let l = PartLayers {
                    encoder: next(self.inputs[p], self.width),
                    summary: next(self.width, self.summary),
                    rounds: (0..self.rounds).map(|_| (next(self.width, self.message), next(self.width + self.message + self.summary, self.width))).collect(),
                    output: next(self.width, self.outputs[p]),
                };
                ends.push(l.output.at + l.output.len());
                l
            })
            .collect();
        let all = self.parts() * self.summary;
        let global = self.has_global.then(|| (next(all, self.width), next(self.width, all)));
        Layers { parts, global, ends, len: at }
    }

    /// All trained numbers, those of part `p`, and those of the global model.
    pub fn numbers(&self) -> usize {
        self.layers().len
    }

    /// Where the numbers of part `p` are; `p` = the number of parts: the global model's.
    pub fn numbers_of(&self, p: usize) -> core::ops::Range<usize> {
        let l = self.layers();
        let from = if p == 0 { 0 } else { l.ends[p - 1] };
        from..l.ends.get(p).copied().unwrap_or(l.len)
    }

    /// Multiplications of one use of the model in part `p`, or in the global model.
    pub fn work(&self, p: usize) -> u64 {
        let l = self.layers();
        let of = |l: &Layer| (l.n_in * l.n_out) as u64;
        match l.parts.get(p) {
            Some(q) => of(&q.encoder) + of(&q.summary) + of(&q.output) + q.rounds.iter().map(|(m, u)| of(m) + of(u)).sum::<u64>(),
            None => l.global.iter().map(|(a, b)| of(a) + of(b)).sum(),
        }
    }

    /// The first weights: uniform by the size of each layer, from the seed; the layers that give the corrections and the outputs start at
    /// a tenth of that, so that at first a part goes by its own inputs.
    pub fn initial(&self, seed: u64) -> Vec<f32> {
        let l = self.layers();
        let mut v = vec![0.0f32; l.len];
        let mut rng = Rng(seed ^ 0x6C69_6D62);
        let mut fill = |l: &Layer, by: f64| {
            let limit = by * libm::sqrt(6.0 / (l.n_in + l.n_out) as f64);
            v[l.at..l.at + l.n_in * l.n_out].iter_mut().for_each(|w| *w = (rng.symmetric() * limit) as f32);
        };
        for p in &l.parts {
            fill(&p.encoder, 1.0);
            fill(&p.summary, 1.0);
            p.rounds.iter().for_each(|(m, u)| {
                fill(m, 1.0);
                fill(u, 1.0);
            });
            fill(&p.output, 0.1);
        }
        l.global.iter().for_each(|(a, b)| {
            fill(a, 1.0);
            fill(b, 0.1);
        });
        v
    }
}

/// The trained numbers with the scales of the inputs and outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    pub shape: Shape,
    pub v: Vec<f32>,
    /// Per input, all of part 0, then of part 1, ...: the mean and what the difference from it is multiplied by (0: the input never changes).
    pub input: Vec<(f32, f32)>,
    /// Per output: the mean and the deviation.
    pub output: Vec<(f32, f32)>,
}

/// `y += W x + b` for one sample.
#[inline(always)]
fn forward(v: &[f32], l: Layer, x: &[f32], y: &mut [f32]) {
    let (w, b) = v[l.at..l.at + l.len()].split_at(l.n_in * l.n_out);
    for (y, b) in y.iter_mut().zip(b) {
        *y += *b;
    }
    for (x, w) in x.iter().zip(w.chunks_exact(l.n_out)) {
        if *x != 0.0 {
            for (y, w) in y.iter_mut().zip(w) {
                *y += *x * *w;
            }
        }
    }
}

/// The way back: `dy` is what the loss changes with each output. Adds to the gradient `g` and to `dx`.
#[inline(always)]
fn backward(v: &[f32], g: &mut [f32], l: Layer, x: &[f32], dy: &[f32], dx: Option<&mut [f32]>) {
    let w = &v[l.at..l.at + l.n_in * l.n_out];
    let (gw, gb) = g[l.at..l.at + l.len()].split_at_mut(l.n_in * l.n_out);
    for (g, d) in gb.iter_mut().zip(dy) {
        *g += *d;
    }
    for (x, g) in x.iter().zip(gw.chunks_exact_mut(l.n_out)) {
        if *x != 0.0 {
            for (g, d) in g.iter_mut().zip(dy) {
                *g += *x * *d;
            }
        }
    }
    if let Some(dx) = dx {
        for (dx, w) in dx.iter_mut().zip(w.chunks_exact(l.n_out)) {
            // (some sums side by side, so that they can be taken in wide registers; always in the same order)
            let mut sums = [0.0f32; LANES];
            let (a, b) = (w.chunks_exact(LANES), dy.chunks_exact(LANES));
            let rest: f32 = a.remainder().iter().zip(b.remainder()).fold(0.0, |s, (w, d)| s + w * d);
            for (w, d) in a.zip(b) {
                for k in 0..LANES {
                    sums[k] += w[k] * d[k];
                }
            }
            *dx += sums.iter().fold(rest, |s, v| s + v);
        }
    }
}

#[inline(always)]
fn relu(y: &mut [f32]) {
    y.iter_mut().for_each(|v| *v = if *v > 0.0 { *v } else { 0.0 });
}

/// The part of the way back that passes a `relu` whose result was `y`.
#[inline(always)]
fn through(dy: &mut [f32], y: &[f32]) {
    dy.iter_mut().zip(y).for_each(|(d, y)| *d = if *y > 0.0 { *d } else { 0.0 });
}

/// What one device computes for part `p`, step by step.
impl Net {
    pub(super) fn offsets(list: &[usize], p: usize) -> core::ops::Range<usize> {
        let from: usize = list[..p].iter().sum();
        from..from + list[p]
    }

    /// The part's own inputs brought to scale: `x` are its values as they come.
    pub(super) fn scaled(&self, p: usize, x: &[f32]) -> Vec<f32> {
        x.iter().zip(&self.input[Self::offsets(&self.shape.inputs, p)]).map(|(x, (mean, by))| (x - mean) * by).collect()
    }

    /// The state of part `p` from its own inputs.
    pub fn encode(&self, p: usize, x: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0; self.shape.width];
        forward(&self.v, self.shape.layers().parts[p].encoder, &self.scaled(p, x), &mut h);
        relu(&mut h);
        h
    }

    /// The summary of part `p`.
    pub fn summary(&self, p: usize, h: &[f32]) -> Vec<f32> {
        let mut s = vec![0.0; self.shape.summary];
        forward(&self.v, self.shape.layers().parts[p].summary, h, &mut s);
        s
    }

    /// The corrections of all parts, one after the other, from all summaries.
    pub fn corrections(&self, summaries: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; summaries.len()];
        if let Some((a, b)) = self.shape.layers().global {
            let mut g = vec![0.0; self.shape.width];
            forward(&self.v, a, summaries, &mut g);
            relu(&mut g);
            forward(&self.v, b, &g, &mut out);
        }
        out
    }

    /// What part `p` sends to the parts it is joined to in `round`.
    pub fn message(&self, p: usize, round: usize, h: &[f32]) -> Vec<f32> {
        let mut m = vec![0.0; self.shape.message];
        forward(&self.v, self.shape.layers().parts[p].rounds[round].0, h, &mut m);
        relu(&mut m);
        m
    }

    /// The state after `round`: `sum` is what the neighbours sent, added up in the order of their numbers.
    pub fn update(&self, p: usize, round: usize, h: &mut [f32], sum: &[f32], correction: &[f32]) {
        let mut d = vec![0.0; h.len()];
        forward(&self.v, self.shape.layers().parts[p].rounds[round].1, &[h, sum, correction].concat(), &mut d);
        relu(&mut d);
        h.iter_mut().zip(&d).for_each(|(h, d)| *h += d);
    }

    /// The outputs of part `p`, in their own units.
    pub fn output(&self, p: usize, h: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; self.shape.outputs[p]];
        forward(&self.v, self.shape.layers().parts[p].output, h, &mut y);
        y.iter().zip(&self.output[Self::offsets(&self.shape.outputs, p)]).map(|(y, (mean, deviation))| y * deviation + mean).collect()
    }

    /// The whole model on one device. `x` and the result go part by part. With `alone` every message and correction is zero.
    pub fn run(&self, x: &[f32], alone: bool) -> Vec<f32> {
        let s = &self.shape;
        let n = s.parts();
        let mut h: Vec<Vec<f32>> = (0..n).map(|p| self.encode(p, &x[Self::offsets(&s.inputs, p)])).collect();
        let summaries: Vec<f32> = h.iter().enumerate().flat_map(|(p, h)| self.summary(p, h)).collect();
        let g = if alone { vec![0.0; n * s.summary] } else { self.corrections(&summaries) };
        for r in 0..s.rounds {
            let m: Vec<Vec<f32>> = (0..n).map(|p| self.message(p, r, &h[p])).collect();
            for (p, h) in h.iter_mut().enumerate() {
                let mut sum = vec![0.0f32; s.message];
                s.joined[p].iter().filter(|_| !alone).for_each(|&q| add(&mut sum, &m[q]));
                self.update(p, r, h, &sum, &g[p * s.summary..(p + 1) * s.summary]);
            }
        }
        h.iter().enumerate().flat_map(|(p, h)| self.output(p, h)).collect()
    }
}

/// `to += from`.
pub fn add(to: &mut [f32], from: &[f32]) {
    to.iter_mut().zip(from).for_each(|(a, b)| *a += b);
}

/// The sum of squared differences of some samples in units of the outputs' deviations, with its gradient added to `grad`.
#[inline(always)]
fn piece(net: &Net, l: &Layers, samples: &[(&[f32], &[f32])], grad: &mut [f32]) -> f64 {
    let s = &net.shape;
    let (n, w, d, k, v) = (s.parts(), s.width, s.summary, s.message, &net.v[..]);
    let mut loss = 0.0f64;
    let mut dy = vec![0.0f32; s.outputs.iter().copied().max().unwrap_or(0)];
    for (x, want) in samples {
        // forward, keeping what the way back needs: h[r][p], m[r][p], z[r][p], u[r][p]
        let xs: Vec<Vec<f32>> = (0..n).map(|p| net.scaled(p, &x[Net::offsets(&s.inputs, p)])).collect();
        let mut h = vec![vec![0.0f32; n * w]; s.rounds + 1];
        let mut sums = vec![0.0f32; n * d];
        for p in 0..n {
            forward(v, l.parts[p].encoder, &xs[p], &mut h[0][p * w..(p + 1) * w]);
            relu(&mut h[0][p * w..(p + 1) * w]);
            forward(v, l.parts[p].summary, &h[0][p * w..(p + 1) * w], &mut sums[p * d..(p + 1) * d]);
        }
        let (mut hidden, mut g) = (vec![0.0f32; w], vec![0.0f32; n * d]);
        if let Some((a, b)) = l.global {
            forward(v, a, &sums, &mut hidden);
            relu(&mut hidden);
            forward(v, b, &hidden, &mut g);
        }
        let zl = w + k + d;
        let mut m = vec![vec![0.0f32; n * k]; s.rounds];
        let mut z = vec![vec![0.0f32; n * zl]; s.rounds];
        let mut u = vec![vec![0.0f32; n * w]; s.rounds];
        for r in 0..s.rounds {
            for p in 0..n {
                forward(v, l.parts[p].rounds[r].0, &h[r][p * w..(p + 1) * w], &mut m[r][p * k..(p + 1) * k]);
                relu(&mut m[r][p * k..(p + 1) * k]);
            }
            for p in 0..n {
                let z = &mut z[r][p * zl..(p + 1) * zl];
                z[..w].copy_from_slice(&h[r][p * w..(p + 1) * w]);
                for &q in &s.joined[p] {
                    add(&mut z[w..w + k], &m[r][q * k..(q + 1) * k]);
                }
                z[w + k..].copy_from_slice(&g[p * d..(p + 1) * d]);
                let u = &mut u[r][p * w..(p + 1) * w];
                forward(v, l.parts[p].rounds[r].1, z, u);
                relu(u);
                for c in 0..w {
                    h[r + 1][p * w + c] = h[r][p * w + c] + u[c];
                }
            }
        }
        // back
        let mut dh = vec![0.0f32; n * w];
        let mut dg = vec![0.0f32; n * d];
        for p in 0..n {
            let o = l.parts[p].output;
            let y = &mut dy[..o.n_out];
            y.fill(0.0);
            forward(v, o, &h[s.rounds][p * w..(p + 1) * w], y);
            let range = Net::offsets(&s.outputs, p);
            for ((y, want), (mean, deviation)) in y.iter_mut().zip(&want[range.clone()]).zip(&net.output[range]) {
                *y -= (want - mean) / deviation;
                loss += f64::from(*y) * f64::from(*y);
                *y *= 2.0;
            }
            backward(v, grad, o, &h[s.rounds][p * w..(p + 1) * w], y, Some(&mut dh[p * w..(p + 1) * w]));
        }
        for r in (0..s.rounds).rev() {
            let mut dm = vec![0.0f32; n * k];
            for p in 0..n {
                let mut du = dh[p * w..(p + 1) * w].to_vec();
                through(&mut du, &u[r][p * w..(p + 1) * w]);
                let mut dz = vec![0.0f32; zl];
                backward(v, grad, l.parts[p].rounds[r].1, &z[r][p * zl..(p + 1) * zl], &du, Some(&mut dz));
                add(&mut dh[p * w..(p + 1) * w], &dz[..w]);
                for &q in &s.joined[p] {
                    add(&mut dm[q * k..(q + 1) * k], &dz[w..w + k]);
                }
                add(&mut dg[p * d..(p + 1) * d], &dz[w + k..]);
            }
            for p in 0..n {
                let dm = &mut dm[p * k..(p + 1) * k];
                through(dm, &m[r][p * k..(p + 1) * k]);
                backward(v, grad, l.parts[p].rounds[r].0, &h[r][p * w..(p + 1) * w], dm, Some(&mut dh[p * w..(p + 1) * w]));
            }
        }
        if let Some((a, b)) = l.global {
            let mut dhidden = vec![0.0f32; w];
            backward(v, grad, b, &hidden, &dg, Some(&mut dhidden));
            through(&mut dhidden, &hidden);
            let mut ds = vec![0.0f32; n * d];
            backward(v, grad, a, &sums, &dhidden, Some(&mut ds));
            for p in 0..n {
                backward(v, grad, l.parts[p].summary, &h[0][p * w..(p + 1) * w], &ds[p * d..(p + 1) * d], Some(&mut dh[p * w..(p + 1) * w]));
            }
        }
        for p in 0..n {
            through(&mut dh[p * w..(p + 1) * w], &h[0][p * w..(p + 1) * w]);
            backward(v, grad, l.parts[p].encoder, &xs[p], &dh[p * w..(p + 1) * w], None);
        }
    }
    loss
}

/// [`piece`] compiled for wider registers: the same operations in the same order, so the same bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn piece_avx2(net: &Net, l: &Layers, samples: &[(&[f32], &[f32])], grad: &mut [f32]) -> f64 {
    piece(net, l, samples, grad)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn piece_avx512(net: &Net, l: &Layers, samples: &[(&[f32], &[f32])], grad: &mut [f32]) -> f64 {
    piece(net, l, samples, grad)
}

fn fastest(net: &Net, l: &Layers, samples: &[(&[f32], &[f32])], grad: &mut [f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: the processor has the instructions the function is compiled for
        return unsafe { piece_avx512(net, l, samples, grad) };
    } else if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has the instructions the function is compiled for
        return unsafe { piece_avx2(net, l, samples, grad) };
    }
    piece(net, l, samples, grad)
}

/// The samples: `inputs` and `outputs` numbers each, part by part.
pub struct Samples<'a> {
    pub x: &'a [f32],
    pub y: &'a [f32],
}

/// Where a training is: what a later one goes on from.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    pub steps: u64,
    /// The seconds of processor time of all trainings so far.
    pub cpu_seconds: f64,
    /// The two means that Adam keeps per number.
    pub first: Vec<f32>,
    pub second: Vec<f32>,
}

/// How to train.
#[derive(Clone, Debug, PartialEq)]
pub struct Training {
    pub steps: u64,
    pub batch: usize,
    pub rate: f64,
    pub seed: u64,
    /// Stop when all trainings together have taken this many seconds of processor time.
    pub cpu_seconds: Option<f64>,
}

/// The processor time this process has used, in seconds; where the system does not say it, the time since `began` on all `threads`.
pub fn cpu_seconds(began: std::time::Instant, threads: usize) -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").ok();
    let ticks = stat.as_deref().and_then(|t| t.rsplit(')').next()).and_then(|t| {
        let mut words = t.split_whitespace().skip(11);
        Some(words.next()?.parse::<f64>().ok()? + words.next()?.parse::<f64>().ok()?)
    });
    // (Linux counts in hundredths of a second)
    ticks.map_or_else(|| began.elapsed().as_secs_f64() * threads as f64, |t| t / 100.0)
}

/// Trains `net` (Adam) and returns the mean squared difference, in units of the outputs' deviations, of the last 100 steps.
/// The samples of step `k` are drawn from the seed and `k` alone, so a training that goes on from `progress` draws as one that never stopped.
pub fn fit(net: &mut Net, progress: &mut Progress, data: &Samples<'_>, how: &Training) -> f64 {
    let (nx, ny) = (net.shape.inputs.iter().sum::<usize>(), net.shape.outputs.iter().sum::<usize>());
    let count = data.x.len() / nx.max(1);
    steps(net, progress, how, |net, layers, step, threads| {
        let picked: Vec<(&[f32], &[f32])> = drawn(how.seed, step, how.batch, count).map(|k| (&data.x[k * nx..(k + 1) * nx], &data.y[k * ny..(k + 1) * ny])).collect();
        let pieces: Vec<&[(&[f32], &[f32])]> = picked.chunks(PIECE).collect();
        let done = side_by_side(pieces.len(), threads, |k| {
            let mut grad = vec![0.0f32; layers.len];
            let loss = fastest(net, layers, pieces[k], &mut grad);
            (loss, grad)
        });
        (done, 1.0 / (how.batch * ny).max(1) as f64)
    })
}

/// `one(k)` for every `k` below `count`, on up to `threads` threads; the results in the order of `k`.
pub(super) fn side_by_side<R: Send>(count: usize, threads: usize, one: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut done: Vec<(usize, R)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.min(count))
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= count {
                            return out;
                        }
                        out.push((k, one(k)));
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().expect("a training thread stopped")).collect()
    });
    done.sort_unstable_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

/// The steps of a training. `pieces(net, layers, step, threads)` gives the loss and the gradient of every piece of a step's samples, and what the sums
/// are multiplied by.
pub(super) fn steps(net: &mut Net, progress: &mut Progress, how: &Training, pieces: impl Fn(&Net, &Layers, u64, usize) -> (Vec<(f64, Vec<f32>)>, f64)) -> f64 {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (began, before, already) = (std::time::Instant::now(), cpu_seconds(std::time::Instant::now(), threads), progress.cpu_seconds);
    let layers = net.shape.layers();
    let mut recent = std::collections::VecDeque::new();
    for _ in 0..how.steps {
        progress.steps += 1;
        let (done, per) = pieces(net, &layers, progress.steps, threads);
        let mut loss = 0.0;
        let mut grad = vec![0.0f32; layers.len];
        for (l, g) in &done {
            loss += l;
            add(&mut grad, g);
        }
        recent.push_back(loss * per);
        if recent.len() > 100 {
            recent.pop_front();
        }
        adam(net, progress, &grad, per as f32, how.rate);
        if progress.steps % 20 == 0 {
            progress.cpu_seconds = already + cpu_seconds(began, threads) - before;
            if how.cpu_seconds.is_some_and(|most| progress.cpu_seconds >= most) {
                break;
            }
        }
    }
    progress.cpu_seconds = already + (cpu_seconds(began, threads) - before).max(0.0);
    recent.iter().sum::<f64>() / recent.len().max(1) as f64
}

/// The `batch` samples of a step, of `count`. Every step has a state of the generator of its own that is itself drawn: the generator counts
/// up by a constant, so states that lie a few counts apart would draw nearly the same samples step after step.
pub(super) fn drawn(seed: u64, step: u64, batch: usize, count: usize) -> impl Iterator<Item = usize> {
    let mut rng = Rng(Rng(seed.rotate_left(32) ^ step).next_u64());
    (0..batch).map(move |_| ((rng.unit() * count as f64) as usize).min(count - 1))
}

fn adam(net: &mut Net, progress: &mut Progress, grad: &[f32], per: f32, rate: f64) {
    let t = progress.steps.min(1 << 20) as f64;
    let (c1, c2) = ((1.0 - libm::pow(0.9, t)) as f32, (1.0 - libm::pow(0.999, t)) as f32);
    let rate = rate as f32;
    for (((v, g), a), b) in net.v.iter_mut().zip(grad).zip(&mut progress.first).zip(&mut progress.second) {
        let g = g * per;
        *a = 0.9 * *a + 0.1 * g;
        *b = 0.999 * *b + 0.001 * (g * g);
        *v -= rate * (*a / c1) / (libm::sqrtf(*b / c2) + 1e-8);
    }
}

/// The mean and the deviation of every column of `count` rows.
pub fn columns(rows: &[f32], width: usize) -> Vec<(f64, f64)> {
    let count = (rows.len() / width.max(1)).max(1) as f64;
    let mut mean = vec![0.0f64; width];
    rows.chunks_exact(width).for_each(|r| mean.iter_mut().zip(r).for_each(|(m, v)| *m += f64::from(*v)));
    mean.iter_mut().for_each(|m| *m /= count);
    let mut square = vec![0.0f64; width];
    rows.chunks_exact(width).for_each(|r| square.iter_mut().zip(r).zip(&mean).for_each(|((s, v), m)| *s += (f64::from(*v) - m) * (f64::from(*v) - m)));
    mean.into_iter().zip(square).map(|(m, s)| (m, libm::sqrt(s / count))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small(seed: u64) -> Net {
        let shape = Shape { inputs: vec![3, 2, 4], outputs: vec![1, 2, 1], joined: vec![vec![1], vec![0, 2], vec![1]], width: 5, summary: 2, message: 3, rounds: 2, has_global: true };
        let mut rng = Rng(seed);
        let mut scale = |n: usize| (0..n).map(|_| (rng.symmetric() as f32 * 0.3, 1.0 + rng.symmetric() as f32 * 0.4)).collect::<Vec<_>>();
        let (input, output) = (scale(9), scale(4));
        Net { v: shape.initial(seed), shape, input, output }
    }

    fn draw(seed: u64, n: usize) -> Vec<f32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| rng.symmetric() as f32).collect()
    }

    #[test]
    fn the_gradient_agrees_with_differences_of_the_model_s_own_outputs() {
        let mut net = small(3);
        // (away from the corners of `relu`, which a difference would step over)
        net.v.iter_mut().for_each(|v| *v = *v * 0.7 + 0.11);
        let (x, y) = (draw(5, 9), draw(6, 4));
        let loss = |net: &Net| net.run(&x, false).iter().zip(&y).zip(&net.output).map(|((a, b), (_, d))| f64::from((a - b) / d).powi(2)).sum::<f64>();
        let mut grad = vec![0.0f32; net.v.len()];
        let got = fastest(&net, &net.shape.layers(), &[(&x, &y)], &mut grad);
        assert!((got - loss(&net)).abs() < 1e-5 * (1.0 + got), "{got} {}", loss(&net));
        for k in 0..net.v.len() {
            let (old, eps) = (net.v[k], 2e-3f32);
            net.v[k] = old + eps;
            let up = loss(&net);
            net.v[k] = old - eps;
            let down = loss(&net);
            net.v[k] = old;
            let numeric = (up - down) / (2.0 * f64::from(eps));
            assert!((numeric - f64::from(grad[k])).abs() < 0.02 * (1.0 + numeric.abs()), "number {k}: {numeric} against {}", grad[k]);
        }
    }

    #[test]
    fn every_way_it_is_compiled_gives_the_same_bits() {
        let net = small(4);
        let (x, y) = (draw(7, 9), draw(8, 4));
        let mut a = vec![0.0f32; net.v.len()];
        let mut b = a.clone();
        let (la, lb) = (fastest(&net, &net.shape.layers(), &[(&x, &y)], &mut a), piece(&net, &net.shape.layers(), &[(&x, &y)], &mut b));
        assert!(la.to_bits() == lb.to_bits() && a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn the_steps_draw_all_samples_and_no_two_the_same_ones() {
        let (count, batch, steps) = (5000, 100, 200);
        let mut times = vec![0u32; count];
        (1..=steps).for_each(|s| drawn(7, s, batch, count).for_each(|k| times[k] += 1));
        // 4 draws per sample on average: e^-4 of them are never drawn, and hardly one more than 15 times
        let never = times.iter().filter(|&&t| t == 0).count();
        assert!((60..=125).contains(&never) && times.iter().all(|&t| t <= 15), "{never} {:?}", times.iter().max());
        assert_ne!(drawn(7, 1, batch, count).collect::<Vec<_>>(), drawn(8, 1, batch, count).collect::<Vec<_>>());
    }

    #[test]
    fn a_training_that_goes_on_is_one_that_never_stopped() {
        // the outputs of another network of the form: they can be learnt
        let teacher = small(9);
        let x = draw(10, 9 * 400);
        let y: Vec<f32> = x.chunks(9).flat_map(|x| teacher.run(x, false)).collect();
        let data = Samples { x: &x, y: &y };
        let fresh = || (Net { v: teacher.shape.initial(1), ..teacher.clone() }, Progress { steps: 0, cpu_seconds: 0.0, first: vec![0.0; teacher.v.len()], second: vec![0.0; teacher.v.len()] });
        let how = |steps| Training { steps, batch: 80, rate: 0.01, seed: 2, cpu_seconds: None };
        let (mut a, mut pa) = fresh();
        let early = fit(&mut a, &mut pa, &data, &how(10));
        let late = fit(&mut a, &mut pa, &data, &how(290));
        assert!(late < 0.1 * early, "{early} {late}");
        let (mut b, mut pb) = fresh();
        fit(&mut b, &mut pb, &data, &how(300));
        assert_eq!((&a.v, pa.steps, &pa.first), (&b.v, pb.steps, &pb.first));
        // and no more time than allowed: it stops at the first look at the clock
        let (mut c, mut pc) = fresh();
        pc.cpu_seconds = 100.0;
        fit(&mut c, &mut pc, &data, &Training { cpu_seconds: Some(1.0), ..how(300) });
        assert_eq!(pc.steps, 20);
    }
}
