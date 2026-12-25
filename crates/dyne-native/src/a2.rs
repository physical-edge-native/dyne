//! G2 (issue #528, design record `docs/design/2026-12-25-g2-local-learned-models.md`): stokes's local learned heat
//! model A2, split into regions that exchange only with their neighbours, bit-exact with the one-machine run.
//!
//! # The model
//!
//! One dense network `[10, 39, 39, 1]`, the same weights at every grid point. Its inputs are the point's 3×3
//! neighbourhood of the current field, row by row (`dj = −1..1` outer, `di = −1..1` inner), then the source density at
//! the point, each divided by its `scale_in`. Each neuron computes `(0.0 + x0·w0 + x1·w1 + …) + b` in input order
//! (mlp-core's forward pass), with `libm::tanh` after each hidden layer and a linear output. The new value is
//! `current + out · scale_out`. The border of the grid is a Dirichlet face: it keeps its value (0 here), and a
//! neighbourhood that reaches it reads that value. (stokes main 8c8aa6e, `stokes/models.py`, `SwarmA2`, as relayed
//! by the coordinator on 2026-12-25.)
//!
//! # The split
//!
//! The interior points are split into rectangles ([`crate::split_train::regions`]). Each step, every region
//! computes its own points from its own copy of the field, on its own thread, and needs a one-point halo of its
//! neighbours' current values, corners included. Two schedules ([`Schedule`]):
//! - **Direct**: each region receives its halo from every region it touches, the diagonal ones included (an inner
//!   region of a 4×4 split has 8 neighbours);
//! - **Relayed**: two phases. First the regions side by side along x exchange their edge columns; then the regions
//!   one above the other exchange their edge rows extended by one point at each end, which carry the corner values
//!   received in the first phase. At most 4 neighbours, the boards' limit.
//!
//! Both must equal [`run_single`] bit for bit (L-H1, L-H2).
//!
//! Written by an AI assistant (Claude Code), 2026-12-25.

use crate::split_train::Rect;

/// Layer widths of A2 for heat.
pub const LAYERS: [usize; 4] = [10, 39, 39, 1];

/// The model: weights `W` shaped (in, out) row-major, biases, and the input and output scales.
#[derive(Clone, Debug, PartialEq)]
pub struct A2 {
    /// Per layer: weights `w[i * out + j]` and biases `b[j]`.
    pub layers: Vec<(Vec<f64>, Vec<f64>)>,
    /// One scale per input.
    pub scale_in: [f64; 10],
    /// The output's scale.
    pub scale_out: f64,
}

impl A2 {
    /// Number of parameters (2029).
    pub fn parameters(&self) -> usize {
        self.layers.iter().map(|(w, b)| w.len() + b.len()).sum()
    }

    /// Fixed-seed weights, until stokes's trained model arrives: uniform in ±√3/√fan_in (the variance of
    /// N(0, 1/fan_in)) from splitmix64, biases 0, all scales 1 except `scale_out`.
    pub fn seeded(seed: u64, scale_out: f64) -> Self {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let layers = LAYERS
            .windows(2)
            .map(|io| {
                let (i, o) = (io[0], io[1]);
                let a = libm::sqrt(3.0 / i as f64);
                ((0..i * o).map(|_| a * next()).collect(), vec![0.0; o])
            })
            .collect();
        A2 { layers, scale_in: [1.0; 10], scale_out }
    }

    /// The network's output for raw inputs `x` (scaled here), in mlp-core's operation order.
    pub fn forward(&self, x: &[f64; 10]) -> f64 {
        let mut h: Vec<f64> = x.iter().zip(&self.scale_in).map(|(v, s)| v / s).collect();
        let last = self.layers.len() - 1;
        for (l, (w, b)) in self.layers.iter().enumerate() {
            let (inp, out) = (h.len(), b.len());
            let mut y = vec![0.0; out];
            for (j, yj) in y.iter_mut().enumerate() {
                let mut a = 0.0;
                for i in 0..inp {
                    a += h[i] * w[i * out + j];
                }
                let a = a + b[j];
                *yj = if l < last { libm::tanh(a) } else { a };
            }
            h = y;
        }
        h[0]
    }

    /// The new value of interior point (x, y) of `u` (row-major, `nx` columns), with source `src`.
    fn point(&self, u: &[f64], src: &[f64], nx: usize, x: usize, y: usize) -> f64 {
        let mut inp = [0.0; 10];
        let mut k = 0;
        for dj in [-1isize, 0, 1] {
            for di in [-1isize, 0, 1] {
                let c = (x as isize + di) as usize + nx * (y as isize + dj) as usize;
                inp[k] = u[c];
                k += 1;
            }
        }
        let c = x + nx * y;
        inp[9] = src[c];
        u[c] + self.forward(&inp) * self.scale_out
    }
}

/// One machine: `steps` steps of every interior point; the border keeps its values.
pub fn run_single(m: &A2, n: [usize; 2], u0: &[f64], src: &[f64], steps: usize) -> Vec<f64> {
    let [nx, ny] = n;
    let mut u = u0.to_vec();
    for _ in 0..steps {
        let old = u.clone();
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                u[x + nx * y] = m.point(&old, src, nx, x, y);
            }
        }
    }
    u
}

/// How the halo is exchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    /// From every region touched, diagonals included.
    Direct,
    /// Along x, then along y with the corners passed on.
    Relayed,
}

/// What a split run sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitStats {
    /// Values received per step, summed over the regions.
    pub values: usize,
    /// Messages per step: one per (sender, receiver, phase) that sends at least one value.
    pub messages: usize,
    /// The most regions one region receives from.
    pub most_neighbours: usize,
    /// The most points one region holds: its own and its halo.
    pub most_held: usize,
}

/// The split run: `regions` cover the interior; each region steps on its own thread. Returns the field and the
/// exchange counts.
pub fn run_split(m: &A2, n: [usize; 2], u0: &[f64], src: &[f64], regions: &[Rect], steps: usize, schedule: Schedule) -> (Vec<f64>, SplitStats) {
    let [nx, ny] = n;
    let cells = nx * ny;
    let border = |c: usize| {
        let (x, y) = (c % nx, c / nx);
        x == 0 || y == 0 || x == nx - 1 || y == ny - 1
    };
    let mut owner = vec![usize::MAX; cells];
    for (k, r) in regions.iter().enumerate() {
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                owner[x + nx * y] = k;
            }
        }
    }
    assert!((0..cells).all(|c| border(c) || owner[c] != usize::MAX), "the regions cover the interior");
    // each region's halo: the interior points next to it (8-neighbourhood) that it does not own
    let halo: Vec<Vec<usize>> = regions
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let mut v = Vec::new();
            for y in r.y0 - 1..r.y1 + 1 {
                for x in r.x0 - 1..r.x1 + 1 {
                    let c = x + nx * y;
                    if !border(c) && owner[c] != k {
                        v.push(c);
                    }
                }
            }
            v
        })
        .collect();
    // the transfers of one step, in order: (phase, from, to, cell); a region reads the sender's copy as it is then
    let mut transfers: Vec<(usize, usize, usize, usize)> = Vec::new();
    match schedule {
        Schedule::Direct => {
            for (k, h) in halo.iter().enumerate() {
                for &c in h {
                    transfers.push((0, owner[c], k, c));
                }
            }
        }
        Schedule::Relayed => {
            for (k, r) in regions.iter().enumerate() {
                // phase 0: the columns left and right of the region, over its own rows, from the x-neighbours
                for x in [r.x0 - 1, r.x1] {
                    for y in r.y0..r.y1 {
                        let c = x + nx * y;
                        if !border(c) {
                            transfers.push((0, owner[c], k, c));
                        }
                    }
                }
            }
            for (k, r) in regions.iter().enumerate() {
                // phase 1: the rows above and below, one point wider at each end, from the y-neighbour that owns
                // the point straight above or below; it holds the corner points from phase 0
                for y in [r.y0 - 1, r.y1] {
                    for x in r.x0 - 1..r.x1 + 1 {
                        let c = x + nx * y;
                        if border(c) {
                            continue;
                        }
                        let col = x.clamp(r.x0, r.x1 - 1);
                        let via = owner[col + nx * y];
                        transfers.push((1, via, k, c));
                    }
                }
            }
        }
    }
    let mut pairs: Vec<(usize, usize, usize)> = transfers.iter().map(|&(p, f, t, _)| (p, f, t)).collect();
    pairs.sort_unstable();
    pairs.dedup();
    let mut senders: Vec<Vec<usize>> = vec![Vec::new(); regions.len()];
    for &(_, f, t) in &pairs {
        if !senders[t].contains(&f) {
            senders[t].push(f);
        }
    }
    let stats = SplitStats {
        values: transfers.len(),
        messages: pairs.len(),
        most_neighbours: senders.iter().map(|s| s.len()).max().unwrap_or(0),
        most_held: regions.iter().zip(&halo).map(|(r, h)| (r.x1 - r.x0) * (r.y1 - r.y0) + h.len()).max().unwrap_or(0),
    };
    // each region's copy: its own points and the border; everything else NaN, so a value it was not sent poisons it
    let mut own: Vec<Vec<f64>> = (0..regions.len())
        .map(|k| (0..cells).map(|c| if border(c) || owner[c] == k { u0[c] } else { f64::NAN }).collect())
        .collect();
    for _ in 0..steps {
        for phase in 0..2 {
            for &(p, f, t, c) in &transfers {
                if p == phase {
                    own[t][c] = own[f][c];
                }
            }
        }
        std::thread::scope(|sc| {
            for (copy, r) in own.iter_mut().zip(regions) {
                sc.spawn(move || {
                    let old = copy.clone();
                    for y in r.y0..r.y1 {
                        for x in r.x0..r.x1 {
                            copy[x + nx * y] = m.point(&old, src, nx, x, y);
                        }
                    }
                });
            }
        });
    }
    let field = (0..cells).map(|c| if border(c) { u0[c] } else { own[owner[c]][c] }).collect();
    (field, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split_train::regions;

    #[test]
    fn both_schedules_equal_one_machine() {
        let n = [12, 10];
        let m = A2::seeded(3, 0.05);
        assert_eq!(m.parameters(), 2029);
        let u0: Vec<f64> = (0..n[0] * n[1]).map(|c| if (c % 7) == 3 { 1.0 } else { 0.0 }).collect();
        let src: Vec<f64> = (0..n[0] * n[1]).map(|c| (c % 5) as f64 * 0.1).collect();
        let one = run_single(&m, n, &u0, &src, 5);
        for parts in [[2, 2], [3, 2]] {
            for s in [Schedule::Direct, Schedule::Relayed] {
                let (f, st) = run_split(&m, n, &u0, &src, &regions(n, parts), 5, s);
                assert_eq!(f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), one.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{parts:?} {s:?}");
                if s == Schedule::Relayed {
                    assert!(st.most_neighbours <= 4);
                }
            }
        }
    }
}
