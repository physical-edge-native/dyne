//! G2 (issue #528, design record `docs/design/2026-12-25-g2-local-learned-models.md`): stokes's local learned heat
//! model A2, split into regions that exchange only with their neighbours, bit-exact with the one-machine run.
//!
//! # The model
//!
//! One dense network `[10, 39, 39, 1]`, the same weights at every grid point. Its inputs are the point's 3×3
//! neighbourhood of the current field, row by row (`dj = −1..1` outer, `di = −1..1` inner), then the source density at
//! the point, each divided by its `scale_in`. Each neuron computes `(0.0 + x0·w0 + x1·w1 + …) + b` in input order
//! (mlp-core's forward pass), with `libm::tanh` after each hidden layer and a linear output. The new value is
//! `current + out · scale_out`. (stokes main 8c8aa6e, `stokes/models.py`, `SwarmA2`, as relayed by the coordinator on
//! 2026-12-25.)
//!
//! The network is a [`PointNet`]: [`A2`] with fixed-seed weights, or [`DynmNet`], stokes's trained model loaded from
//! its `.dynm` file and evaluated by mlp-core itself.
//!
//! # The grid's edge
//!
//! The field is held with a ring of one point around the grid. Two ways to treat that ring ([`Edge`]):
//! - [`Edge::Fixed`]: the ring keeps its values (a Dirichlet border at the ring);
//! - [`Edge::Faces`]: stokes's handoff (`crates/dyne-native/tests/data/a2-heat/manifest.json`). Before each step the
//!   ring is a halo: a zero-gradient face mirrors the grid about its edge point (the halo takes the point one in from
//!   the edge, u₋₁ = u₁), a Dirichlet face puts its value there, and the four corner points of the ring stay 0. (The
//!   manifest's "copy the adjacent interior value" reads this way: copying the edge point itself does not reproduce
//!   stokes's output, the mirror does, bit for bit.) After the step, the grid points on a Dirichlet face are set back to its
//!   value. Faces are in the order west, east, south, north (west = column 0, south = row 0).
//!
//! # The split
//!
//! The grid points are split into rectangles ([`crate::split_train::regions`] on the grid with its ring). Each step,
//! every region computes its own points from its own copy of the field, on its own thread, and needs a one-point halo of
//! its neighbours' current values, corners included. Two schedules ([`Schedule`]):
//! - **Direct**: each region receives its halo from every region it touches, the diagonal ones included (an inner
//!   region of a 4×4 split has 8 neighbours);
//! - **Relayed**: two phases. First the regions side by side along x exchange their edge columns; then the regions
//!   one above the other exchange their edge rows extended by one point at each end, which carry the corner values
//!   received in the first phase. At most 4 neighbours, the boards' limit.
//!
//! With [`Edge::Faces`], each region fills the ring points next to it from its own copy after the exchange. Both
//! schedules must equal [`run_single`] bit for bit (L-H1, L-H2).
//!
//! Written by an AI assistant (Claude Code), 2026-12-25.

use crate::split_train::Rect;

/// Layer widths of A2 for heat.
pub const LAYERS: [usize; 4] = [10, 39, 39, 1];

/// One thread's evaluator: the 3×3 neighbourhood and the source in, the change of the field out.
pub type Evaluator<'a> = Box<dyn FnMut(&[f64; 10]) -> f64 + Send + 'a>;

/// A network evaluated at one point.
pub trait PointNet: Sync {
    /// An evaluator for one thread (it may hold scratch state).
    fn evaluator(&self) -> Evaluator<'_>;
}

/// The model with weights held here: weights `W` shaped (in, out) row-major, biases, and the input and output scales.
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

    /// Fixed-seed weights: uniform in ±√3/√fan_in (the variance of N(0, 1/fan_in)) from splitmix64, biases 0, all
    /// scales 1 except `scale_out`.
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

    /// The change of the field for raw inputs `x` (scaled here), in mlp-core's operation order.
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
}

impl PointNet for A2 {
    fn evaluator(&self) -> Evaluator<'_> {
        Box::new(move |x| self.forward(x) * self.scale_out)
    }
}

/// stokes's trained model: its `.dynm` file, evaluated by mlp-core, with the scales of its `.dynm.json`.
#[derive(Clone, Debug)]
pub struct DynmNet {
    /// The `.dynm` file.
    pub bytes: Vec<u8>,
    /// One scale per input.
    pub scale_in: [f64; 10],
    /// The output's scale.
    pub scale_out: f64,
}

impl DynmNet {
    fn load(&self) -> Box<mlp_core::Mlp> {
        let mut m = Box::new(mlp_core::new_mlp());
        m.load_buf_mut()[..self.bytes.len()].copy_from_slice(&self.bytes);
        assert_eq!(m.model_load(self.bytes.len()), mlp_core::LOAD_OK, "mlp-core loads the .dynm");
        assert_eq!((m.n_in(), m.n_out()), (10, 1), "an A2 heat model: 10 inputs, 1 output");
        m
    }

    /// Number of parameters.
    pub fn parameters(&self) -> usize {
        self.load().n_params()
    }
}

impl PointNet for DynmNet {
    fn evaluator(&self) -> Evaluator<'_> {
        let mut m = self.load();
        Box::new(move |x| {
            let mut xs = [0.0; 10];
            for (k, v) in xs.iter_mut().enumerate() {
                *v = x[k] / self.scale_in[k];
            }
            let mut y = [0.0];
            assert_eq!(m.eval_point(&xs, &mut y), 1);
            y[0] * self.scale_out
        })
    }
}

/// One face of the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Face {
    /// The halo and the face's grid points hold this value.
    Dirichlet(f64),
    /// The halo mirrors the grid about the edge point: it takes the point one in from the edge.
    ZeroGrad,
}

/// How the ring around the grid is treated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// The ring keeps its values.
    Fixed,
    /// stokes's faces, in the order west, east, south, north.
    Faces([Face; 4]),
}

/// The new value of grid point (x, y) of `u` (with its ring, `nx` columns), with source `src`.
fn point(eval: &mut dyn FnMut(&[f64; 10]) -> f64, u: &[f64], src: &[f64], nx: usize, x: usize, y: usize) -> f64 {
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
    u[c] + eval(&inp)
}

/// The ring point at `c`'s value from the copy `u`, for `Edge::Faces` (None for a grid point).
fn ring_value(faces: &[Face; 4], n: [usize; 2], u: &[f64], c: usize) -> Option<f64> {
    let [nx, ny] = n;
    let (x, y) = (c % nx, c / nx);
    let (w, e, s, no) = (x == 0, x == nx - 1, y == 0, y == ny - 1);
    if !(w || e || s || no) {
        return None;
    }
    if (w || e) && (s || no) {
        return Some(0.0); // the four corner points stay 0
    }
    // a zero-gradient face mirrors the grid about its edge point: the halo takes the point one in from the edge
    // (u₋₁ = u₁), which reproduces stokes's output.f64 bit for bit (#528)
    let (face, mirror) = if w {
        (faces[0], c + 2)
    } else if e {
        (faces[1], c - 2)
    } else if s {
        (faces[2], c + 2 * nx)
    } else {
        (faces[3], c - 2 * nx)
    };
    Some(match face {
        Face::Dirichlet(v) => v,
        Face::ZeroGrad => u[mirror],
    })
}

/// Whether grid point `c` lies on a Dirichlet face, and its value.
fn dirichlet_point(faces: &[Face; 4], n: [usize; 2], c: usize) -> Option<f64> {
    let [nx, ny] = n;
    let (x, y) = (c % nx, c / nx);
    let on = [x == 1, x == nx - 2, y == 1, y == ny - 2];
    on.iter().zip(faces).find_map(|(&o, f)| match (o, f) {
        (true, Face::Dirichlet(v)) => Some(*v),
        _ => None,
    })
}

/// One machine: `steps` steps of every grid point. `n` counts the ring too.
pub fn run_single(net: &dyn PointNet, n: [usize; 2], u0: &[f64], src: &[f64], edge: Edge, steps: usize) -> Vec<f64> {
    let [nx, ny] = n;
    let mut eval = net.evaluator();
    let mut u = u0.to_vec();
    for _ in 0..steps {
        if let Edge::Faces(f) = edge {
            let before = u.clone();
            for (c, v) in u.iter_mut().enumerate() {
                if let Some(r) = ring_value(&f, n, &before, c) {
                    *v = r;
                }
            }
        }
        let old = u.clone();
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let c = x + nx * y;
                u[c] = point(&mut *eval, &old, src, nx, x, y);
                if let Edge::Faces(f) = edge {
                    if let Some(v) = dirichlet_point(&f, n, c) {
                        u[c] = v;
                    }
                }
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

/// The split run: `regions` cover the grid points (inside the ring); each region steps on its own thread. Returns the
/// field and the exchange counts.
#[allow(clippy::too_many_arguments)]
pub fn run_split(
    net: &dyn PointNet,
    n: [usize; 2],
    u0: &[f64],
    src: &[f64],
    regions: &[Rect],
    edge: Edge,
    steps: usize,
    schedule: Schedule,
) -> (Vec<f64>, SplitStats) {
    let [nx, ny] = n;
    let cells = nx * ny;
    let ring = |c: usize| {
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
    assert!((0..cells).all(|c| ring(c) || owner[c] != usize::MAX), "the regions cover the grid");
    // each region's halo: the grid points next to it (8-neighbourhood) that it does not own
    let halo: Vec<Vec<usize>> = regions
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let mut v = Vec::new();
            for y in r.y0 - 1..r.y1 + 1 {
                for x in r.x0 - 1..r.x1 + 1 {
                    let c = x + nx * y;
                    if !ring(c) && owner[c] != k {
                        v.push(c);
                    }
                }
            }
            v
        })
        .collect();
    // the ring points next to each region, which it fills itself with Edge::Faces
    let ring_near: Vec<Vec<usize>> = regions
        .iter()
        .map(|r| {
            let mut v = Vec::new();
            for y in r.y0 - 1..r.y1 + 1 {
                for x in r.x0 - 1..r.x1 + 1 {
                    let c = x + nx * y;
                    if ring(c) {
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
                        if !ring(c) {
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
                        if ring(c) {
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
    // each region's copy: its own points and the ring; everything else NaN, so a value it was not sent poisons it
    let mut own: Vec<Vec<f64>> = (0..regions.len())
        .map(|k| (0..cells).map(|c| if ring(c) || owner[c] == k { u0[c] } else { f64::NAN }).collect())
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
            for ((copy, r), near) in own.iter_mut().zip(regions).zip(&ring_near) {
                sc.spawn(move || {
                    if let Edge::Faces(f) = edge {
                        let before = copy.clone();
                        for &c in near {
                            copy[c] = ring_value(&f, n, &before, c).expect("a ring point");
                        }
                    }
                    let mut eval = net.evaluator();
                    let old = copy.clone();
                    for y in r.y0..r.y1 {
                        for x in r.x0..r.x1 {
                            let c = x + nx * y;
                            copy[c] = point(&mut *eval, &old, src, nx, x, y);
                            if let Edge::Faces(f) = edge {
                                if let Some(v) = dirichlet_point(&f, n, c) {
                                    copy[c] = v;
                                }
                            }
                        }
                    }
                });
            }
        });
    }
    // the ring as a region next to it last filled it, which is what the one-machine run holds; points no region
    // touches (none, for regions covering the grid) keep their first values
    let mut ring_from = vec![usize::MAX; cells];
    for (k, near) in ring_near.iter().enumerate() {
        for &c in near {
            if ring_from[c] == usize::MAX {
                ring_from[c] = k;
            }
        }
    }
    let field = (0..cells)
        .map(|c| {
            if !ring(c) {
                own[owner[c]][c]
            } else if ring_from[c] != usize::MAX {
                own[ring_from[c]][c]
            } else {
                u0[c]
            }
        })
        .collect();
    (field, stats)
}

/// The split run with `k` layers per exchange (#553, the design record's K-layer extra case): every `k` steps each
/// region receives a `k`-wide halo once (relayed: along x over its own rows, then along y, `k` points wider, from the
/// region straight above or below, which holds the corners from the first phase), then computes `k` steps locally on
/// an area that shrinks by one point per step (the points within distance `k - t` of the region at step `t`). The
/// ring is refreshed in each step as on one machine. Each region's copy holds NaN where it was not sent a value, so
/// a missing value would show. `k = 1` is [`run_split`] with [`Schedule::Relayed`]. `SplitStats` counts one exchange
/// (made every `k` steps), and `most_held` the points one region holds then: its own and its `k`-wide halo.
#[allow(clippy::too_many_arguments)]
pub fn run_split_k(
    net: &dyn PointNet,
    n: [usize; 2],
    u0: &[f64],
    src: &[f64],
    regions: &[Rect],
    edge: Edge,
    steps: usize,
    k: usize,
) -> (Vec<f64>, SplitStats) {
    assert!(k >= 1, "at least one layer per exchange");
    let [nx, ny] = n;
    let cells = nx * ny;
    let ring = |c: usize| {
        let (x, y) = (c % nx, c / nx);
        x == 0 || y == 0 || x == nx - 1 || y == ny - 1
    };
    let mut owner = vec![usize::MAX; cells];
    for (j, r) in regions.iter().enumerate() {
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                owner[x + nx * y] = j;
            }
        }
    }
    assert!((0..cells).all(|c| ring(c) || owner[c] != usize::MAX), "the regions cover the grid");
    // Chebyshev distance of point (x, y) from region r (0 inside)
    let dist = |r: &Rect, x: usize, y: usize| {
        let dx = if x < r.x0 { r.x0 - x } else if x >= r.x1 { x + 1 - r.x1 } else { 0 };
        let dy = if y < r.y0 { r.y0 - y } else if y >= r.y1 { y + 1 - r.y1 } else { 0 };
        dx.max(dy)
    };
    // the area within distance d of r, clipped to the whole grid (ring included)
    let area = |r: &Rect, d: usize| {
        (r.x0.saturating_sub(d)..(r.x1 + d).min(nx), r.y0.saturating_sub(d)..(r.y1 + d).min(ny))
    };
    // the transfers of one exchange, in order: (phase, from, to, cell)
    let mut transfers: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (j, r) in regions.iter().enumerate() {
        let (xs, _) = area(r, k);
        for x in xs.filter(|&x| x < r.x0 || x >= r.x1) {
            for y in r.y0..r.y1 {
                let c = x + nx * y;
                if !ring(c) {
                    transfers.push((0, owner[c], j, c));
                }
            }
        }
    }
    for (j, r) in regions.iter().enumerate() {
        let (xs, ys) = area(r, k);
        for y in ys.filter(|&y| y < r.y0 || y >= r.y1) {
            for x in xs.clone() {
                let c = x + nx * y;
                if ring(c) {
                    continue;
                }
                let col = x.clamp(r.x0, r.x1 - 1);
                transfers.push((1, owner[col + nx * y], j, c));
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
    let received: Vec<usize> = (0..regions.len()).map(|j| transfers.iter().filter(|t| t.2 == j).count()).collect();
    let stats = SplitStats {
        values: transfers.len(),
        messages: pairs.len(),
        most_neighbours: senders.iter().map(|s| s.len()).max().unwrap_or(0),
        most_held: regions.iter().zip(&received).map(|(r, h)| (r.x1 - r.x0) * (r.y1 - r.y0) + h).max().unwrap_or(0),
    };
    let mut own: Vec<Vec<f64>> = (0..regions.len())
        .map(|j| (0..cells).map(|c| if ring(c) || owner[c] == j { u0[c] } else { f64::NAN }).collect())
        .collect();
    let mut done = 0;
    while done < steps {
        let layers = k.min(steps - done);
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
                    let mut eval = net.evaluator();
                    for t in 1..=layers {
                        // this step computes the points within distance k - t of the region (the last step: the
                        // region itself); it reads the ring and the points one further out
                        let reach = layers - t;
                        let (xs, ys) = area(r, reach + 1);
                        if let Edge::Faces(f) = edge {
                            let before = copy.clone();
                            for y in ys.clone() {
                                for x in xs.clone() {
                                    let c = x + nx * y;
                                    if ring(c) {
                                        copy[c] = ring_value(&f, n, &before, c).expect("a ring point");
                                    }
                                }
                            }
                        }
                        let old = copy.clone();
                        for y in ys.clone() {
                            for x in xs.clone() {
                                let c = x + nx * y;
                                if ring(c) || dist(r, x, y) > reach {
                                    continue;
                                }
                                copy[c] = point(&mut *eval, &old, src, nx, x, y);
                                if let Edge::Faces(f) = edge {
                                    if let Some(v) = dirichlet_point(&f, n, c) {
                                        copy[c] = v;
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        done += layers;
    }
    // the ring as a region next to it last filled it (as in run_split)
    let mut ring_from = vec![usize::MAX; cells];
    for (j, r) in regions.iter().enumerate() {
        let (xs, ys) = area(r, 1);
        for y in ys {
            for x in xs.clone() {
                let c = x + nx * y;
                if ring(c) && ring_from[c] == usize::MAX {
                    ring_from[c] = j;
                }
            }
        }
    }
    let field = (0..cells)
        .map(|c| {
            if !ring(c) {
                own[owner[c]][c]
            } else if ring_from[c] != usize::MAX {
                own[ring_from[c]][c]
            } else {
                u0[c]
            }
        })
        .collect();
    (field, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split_train::regions;

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn both_schedules_equal_one_machine() {
        let n = [12, 10];
        let m = A2::seeded(3, 0.05);
        assert_eq!(m.parameters(), 2029);
        let u0: Vec<f64> = (0..n[0] * n[1]).map(|c| if (c % 7) == 3 { 1.0 } else { 0.0 }).collect();
        let src: Vec<f64> = (0..n[0] * n[1]).map(|c| (c % 5) as f64 * 0.1).collect();
        let faces = Edge::Faces([Face::Dirichlet(0.0), Face::ZeroGrad, Face::ZeroGrad, Face::ZeroGrad]);
        for edge in [Edge::Fixed, faces] {
            let one = run_single(&m, n, &u0, &src, edge, 5);
            for parts in [[2, 2], [3, 2]] {
                for s in [Schedule::Direct, Schedule::Relayed] {
                    let (f, st) = run_split(&m, n, &u0, &src, &regions(n, parts), edge, 5, s);
                    assert_eq!(bits(&f), bits(&one), "{edge:?} {parts:?} {s:?}");
                    if s == Schedule::Relayed {
                        assert!(st.most_neighbours <= 4);
                    }
                }
            }
        }
    }

    #[test]
    fn k_layers_per_exchange_equal_one_machine() {
        let n = [14, 12];
        let m = A2::seeded(5, 0.05);
        let u0: Vec<f64> = (0..n[0] * n[1]).map(|c| if (c % 7) == 3 { 1.0 } else { 0.0 }).collect();
        let src: Vec<f64> = (0..n[0] * n[1]).map(|c| (c % 5) as f64 * 0.1).collect();
        let faces = Edge::Faces([Face::Dirichlet(0.0), Face::ZeroGrad, Face::ZeroGrad, Face::ZeroGrad]);
        for edge in [Edge::Fixed, faces] {
            for steps in [1, 5, 6] {
                let one = run_single(&m, n, &u0, &src, edge, steps);
                for parts in [[2, 2], [3, 2]] {
                    let rs = regions(n, parts);
                    let (r1, _) = run_split(&m, n, &u0, &src, &rs, edge, steps, Schedule::Relayed);
                    for k in [1, 2, 3] {
                        let (f, st) = run_split_k(&m, n, &u0, &src, &rs, edge, steps, k);
                        assert_eq!(bits(&f), bits(&one), "{edge:?} {parts:?} k={k} steps={steps}");
                        assert!(st.most_neighbours <= 4, "k={k}");
                    }
                    assert_eq!(bits(&r1), bits(&one));
                }
            }
        }
    }
}
