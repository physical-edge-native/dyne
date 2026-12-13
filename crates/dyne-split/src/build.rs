//! Problem graphs of Dyne's solvers, and the splits Dyne uses today.
//!
//! Grid points are numbered row-major with axis 0 fastest (in 2D `k = j * nx + i`), and `n` points split into `p`
//! runs give every run `n / p` points and the first `n % p` runs one more: the conventions of `dyne-native`'s
//! decomposition and Dyne's simulators.

use alloc::vec::Vec;

use crate::{Problem, Split, Vertex};

/// Which neighbours a grid point needs each step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stencil {
    /// The two neighbours along each axis (5 points in 2D, 7 in 3D): Dyne's heat and wave solvers.
    Axis,
    /// Every point within distance 1 along all axes (9 points in 2D, 27 in 3D), as when edges and corners are
    /// exchanged too.
    Box,
}

/// Splits `n` points into `p` consecutive runs: `(first index, count)` for each run.
pub fn runs(n: usize, p: usize) -> Vec<(usize, usize)> {
    let (base, extra) = (n / p, n % p);
    let mut out = Vec::with_capacity(p);
    let mut start = 0;
    for i in 0..p {
        let count = base + usize::from(i < extra);
        out.push((start, count));
        start += count;
    }
    out
}

fn linear<const D: usize>(c: &[usize; D], dims: &[usize; D]) -> usize {
    let mut k = 0;
    for a in (0..D).rev() {
        k = k * dims[a] + c[a];
    }
    k
}

fn unlinear<const D: usize>(mut k: usize, dims: &[usize; D]) -> [usize; D] {
    let mut c = [0; D];
    for a in 0..D {
        c[a] = k % dims[a];
        k /= dims[a];
    }
    c
}

/// A grid of `points` where every point is `point` (its operations, memory and value size) and needs its
/// neighbours given by `stencil`.
pub fn grid<const D: usize>(points: [usize; D], stencil: Stencil, point: Vertex) -> Problem {
    let n: usize = points.iter().product();
    let mut p = Problem::default();
    for _ in 0..n {
        p.add(point);
    }
    for k in 0..n {
        let c = unlinear(k, &points);
        for code in 0..3usize.pow(D as u32) {
            let mut off = [0isize; D];
            let mut x = code;
            for o in off.iter_mut() {
                *o = (x % 3) as isize - 1;
                x /= 3;
            }
            let nz = off.iter().filter(|&&o| o != 0).count();
            let wanted = match stencil {
                Stencil::Axis => nz == 1,
                Stencil::Box => nz >= 1,
            };
            if !wanted {
                continue;
            }
            let mut nb = [0usize; D];
            let mut inside = true;
            for a in 0..D {
                let q = c[a] as isize + off[a];
                if q < 0 || q >= points[a] as isize {
                    inside = false;
                    break;
                }
                nb[a] = q as usize;
            }
            if inside {
                p.need(k, linear(&nb, &points));
            }
        }
    }
    p
}

/// A 1D chain of `n` points, each needing its two neighbours (the 1D heat solver).
pub fn chain(n: usize, point: Vertex) -> Problem {
    grid([n], Stencil::Axis, point)
}

/// The split into rectangular blocks that Dyne's solvers use: `parts[a]` blocks along axis `a`, block `b`
/// (row-major over block coordinates, axis 0 fastest) on device `b`.
pub fn rectangles<const D: usize>(points: [usize; D], parts: [usize; D]) -> Split {
    let r: Vec<Vec<(usize, usize)>> = (0..D).map(|a| runs(points[a], parts[a])).collect();
    // block coordinate of every index along each axis
    let mut which: Vec<Vec<usize>> = Vec::with_capacity(D);
    for a in 0..D {
        let mut w = Vec::with_capacity(points[a]);
        for (b, &(_, count)) in r[a].iter().enumerate() {
            w.extend(core::iter::repeat_n(b, count));
        }
        which.push(w);
    }
    let n: usize = points.iter().product();
    let mut device = Vec::with_capacity(n);
    for k in 0..n {
        let c = unlinear(k, &points);
        let mut bc = [0usize; D];
        for a in 0..D {
            bc[a] = which[a][c[a]];
        }
        device.push(linear(&bc, &parts));
    }
    Split { device }
}

/// A dense neural-network layer `y = f(W x + b)` with `inputs` inputs and `outputs` outputs, in f64.
///
/// Vertices `0..inputs` are the inputs (8 bytes each); vertices `inputs..inputs + outputs` are the output rows,
/// each needing every input, doing `2 * inputs` operations (a multiply and an add per weight) and keeping its row
/// of weights and its bias. A split of the rows keeps each row's sum in the same order as on one device, so the
/// split result is bit-exact (the sum over one row is never divided between devices).
pub fn dense(inputs: usize, outputs: usize) -> Problem {
    let mut p = Problem::default();
    let input = Vertex { ops: 0.0, memory: 8, out_bytes: 8, raw_owner: None };
    for _ in 0..inputs {
        p.add(input);
    }
    let row = Vertex { ops: 2.0 * inputs as f64, memory: 8 * (inputs as u64 + 1), out_bytes: 8, raw_owner: None };
    for _ in 0..outputs {
        let r = p.add(row);
        for i in 0..inputs {
            p.need(r, i);
        }
    }
    p
}

/// A split of [`dense`]: the inputs on `input_device`, the output rows in `parts` consecutive blocks on devices
/// `0..parts` (the first `outputs % parts` blocks one row more).
pub fn rows(inputs: usize, outputs: usize, parts: usize, input_device: usize) -> Split {
    let mut device = Vec::with_capacity(inputs + outputs);
    device.extend(core::iter::repeat_n(input_device, inputs));
    for (b, &(_, count)) in runs(outputs, parts).iter().enumerate() {
        device.extend(core::iter::repeat_n(b, count));
    }
    Split { device }
}

/// A multilayer perceptron with layer widths `widths` (`widths[0]` inputs, then the output width of every dense
/// layer), as one problem graph. Vertices are numbered layer by layer: the inputs first, then the rows of layer 1,
/// and so on ([`mlp_offsets`] gives where each layer starts). Every row of layer `l` needs every vertex of layer
/// `l − 1`, does `2 × widths[l − 1]` operations and keeps its weights and bias. [`dense`] is the one-layer case.
///
/// Run by [`crate::exec`] with every vertex updating every step, the values of layer `l` are final after `l`
/// steps: an `L`-layer network gives its output after `L` steps, as a pipeline would.
pub fn mlp(widths: &[usize]) -> Problem {
    assert!(widths.len() >= 2, "an input width and at least one layer");
    let mut p = Problem::default();
    let input = Vertex { ops: 0.0, memory: 8, out_bytes: 8, raw_owner: None };
    let off = mlp_offsets(widths);
    for _ in 0..widths[0] {
        p.add(input);
    }
    for l in 1..widths.len() {
        let n_in = widths[l - 1];
        let row = Vertex { ops: 2.0 * n_in as f64, memory: 8 * (n_in as u64 + 1), out_bytes: 8, raw_owner: None };
        for _ in 0..widths[l] {
            let r = p.add(row);
            for i in 0..n_in {
                p.need(r, off[l - 1] + i);
            }
        }
    }
    p
}

/// Where each layer of [`mlp`] starts: `offsets[l]` is the first vertex of layer `l` (layer 0 = the inputs), and
/// the last entry is the number of vertices.
pub fn mlp_offsets(widths: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(widths.len() + 1);
    let mut start = 0;
    for &w in widths {
        out.push(start);
        start += w;
    }
    out.push(start);
    out
}

/// A split of [`mlp`]: the inputs on `input_device`, and the rows of every layer in `parts` consecutive blocks on
/// devices `0..parts` (the first `width % parts` blocks one row more).
pub fn mlp_rows(widths: &[usize], parts: usize, input_device: usize) -> Split {
    let mut device = Vec::new();
    device.extend(core::iter::repeat_n(input_device, widths[0]));
    for &w in &widths[1..] {
        for (b, &(_, count)) in runs(w, parts).iter().enumerate() {
            device.extend(core::iter::repeat_n(b, count));
        }
    }
    Split { device }
}
