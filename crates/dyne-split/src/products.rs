//! The sums of a matrix product over whole rows (issue #561): the order of the operations of every output element is
//! that of [`crate::oprun`] (over the inner index, from 0, each product rounded, then each sum), so the bits are the
//! same as element by element. Only the order between output elements differs, which no bit depends on.
//!
//! In 32 bits the operations are done on `f32`. The runner rounds the 64-bit result of two 32-bit numbers to 32 bits
//! after every operation; for a product and a sum that is the 32-bit operation itself (64 bits hold a product of two
//! 32-bit numbers exactly, and more than twice the digits for a sum).
//!
//! **Side by side** (issue #623, `docs/design/2027-01-01-faster-operators.md`). [`tile`] computes the sums of a few rows by a
//! few dozen columns at once and keeps them in the processor's registers. It is portable code, compiled once for every
//! processor of the architecture and, on x86-64, again for those with AVX2 and with AVX-512; which one runs is decided when
//! the program runs. An addition or a multiplication has the same result at every width, and Rust fuses none of them, so
//! the bits do not depend on the choice.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28, the tiles 2027-01-01.

use core::ops::{Add, Mul};
use std::vec;
use std::vec::Vec;

/// A number of one of the two formats.
pub(crate) trait Real: Copy + Default + Add<Output = Self> + Mul<Output = Self> + Into<f64> {
    /// The number, if the format holds it (or it is not a number).
    fn of(x: f64) -> Option<Self>;
    /// Adds these numbers at the end of `into`; `false` if one is not of the format.
    fn extend_narrow(into: &mut Vec<Self>, x: impl ExactSizeIterator<Item = f32>) -> bool;
    /// [`Real::extend_narrow`] of numbers that lie side by side.
    fn extend_slice(into: &mut Vec<Self>, x: &[f32]) -> bool {
        Self::extend_narrow(into, x.iter().copied())
    }
}

impl Real for f32 {
    #[inline]
    fn of(x: f64) -> Option<f32> {
        let y = x as f32;
        (f64::from(y) == x || x.is_nan()).then_some(y)
    }
    #[inline]
    fn extend_narrow(into: &mut Vec<f32>, x: impl ExactSizeIterator<Item = f32>) -> bool {
        into.extend(x);
        true
    }
    #[inline]
    fn extend_slice(into: &mut Vec<f32>, x: &[f32]) -> bool {
        into.extend_from_slice(x);
        true
    }
}

impl Real for f64 {
    #[inline]
    fn of(x: f64) -> Option<f64> {
        Some(x)
    }
    #[inline]
    fn extend_narrow(into: &mut Vec<f64>, x: impl ExactSizeIterator<Item = f32>) -> bool {
        into.extend(x.map(f64::from));
        true
    }
}

/// Inner positions handled at one time: a packed strip of `b` of this length stays in the processor's first cache.
const INNER: usize = 256;
/// Rows of one tile.
const ROWS: usize = 6;
/// With fewer rows than this, packing `b` takes longer than it saves.
const FEW: usize = 4;

/// Where the numbers of a product are: `a` holds rows of `inner` numbers, of which those from `first` on are used, one per
/// row of `b`; `b` holds rows of `width`; the sums are `width` columns from `first_col` on in rows of `cols`.
#[derive(Clone, Copy)]
struct Shape {
    inner: usize,
    first: usize,
    width: usize,
    cols: usize,
    first_col: usize,
}

/// Adds to `C` columns of `R` rows of sums (`cols` apart) the products of the rows `a` with `strip`, which holds
/// `C` columns of `b` side by side, row after row, in increasing row of `b`.
#[inline(always)]
fn tile<T: Real, const R: usize, const C: usize>(a: [&[T]; R], strip: &[T], sum: &mut [T], cols: usize) {
    let mut held = [[T::default(); C]; R];
    for (r, held) in held.iter_mut().enumerate() {
        held.copy_from_slice(&sum[r * cols..][..C]);
    }
    let count = strip.len() / C;
    let a: [&[T]; R] = core::array::from_fn(|r| &a[r][..count]);
    for (q, b) in strip.chunks_exact(C).enumerate() {
        let b: &[T; C] = b.try_into().expect("a strip is C wide");
        for r in 0..R {
            let x = a[r][q];
            for c in 0..C {
                held[r][c] = held[r][c] + x * b[c];
            }
        }
    }
    for (r, held) in held.iter().enumerate() {
        sum[r * cols..][..C].copy_from_slice(held);
    }
}

/// [`tile`] where only `w` columns are left: on a copy that is `C` wide, so that the sums of a whole tile, whose size the
/// compiler knows, can stay in registers.
#[inline(always)]
fn tile_of<T: Real, const R: usize, const C: usize>(a: [&[T]; R], strip: &[T], sum: &mut [T], cols: usize, w: usize) {
    if w == C {
        return tile::<T, R, C>(a, strip, sum, cols);
    }
    let mut wide = [[T::default(); C]; R];
    for (r, wide) in wide.iter_mut().enumerate() {
        wide[..w].copy_from_slice(&sum[r * cols..][..w]);
    }
    tile::<T, R, C>(a, strip, wide.as_flattened_mut(), C);
    for (r, wide) in wide.iter().enumerate() {
        sum[r * cols..][..w].copy_from_slice(&wide[..w]);
    }
}

/// The products by tiles of [`ROWS`] rows and `C` columns.
#[inline(always)]
fn by_tiles<T: Real, const C: usize>(a: &[T], b: &[T], sum: &mut [T], s: Shape) {
    let Shape { inner, first, width, cols, first_col } = s;
    let (rows, count) = (a.len() / inner, b.len() / width);
    let mut pack: Vec<T> = vec![T::default(); C * count.min(INNER)];
    for c0 in (0..width).step_by(C) {
        let w = C.min(width - c0);
        for q0 in (0..count).step_by(INNER) {
            let n = INNER.min(count - q0);
            let strip = &mut pack[..C * n];
            // (what lies beyond `w` is computed with and not used)
            for (to, line) in strip.chunks_exact_mut(C).zip(b[q0 * width..].chunks_exact(width)) {
                to[..w].copy_from_slice(&line[c0..c0 + w]);
            }
            let row = |r: usize| &a[r * inner + first + q0..][..n];
            let mut r = 0;
            while r < rows {
                let sums = &mut sum[r * cols + first_col + c0..];
                match rows - r {
                    1 => tile_of::<T, 1, C>([row(r)], strip, sums, cols, w),
                    2 => tile_of::<T, 2, C>([row(r), row(r + 1)], strip, sums, cols, w),
                    3 => tile_of::<T, 3, C>([row(r), row(r + 1), row(r + 2)], strip, sums, cols, w),
                    4 | 5 => tile_of::<T, 4, C>(core::array::from_fn(|i| row(r + i)), strip, sums, cols, w),
                    _ => tile_of::<T, ROWS, C>(core::array::from_fn(|i| row(r + i)), strip, sums, cols, w),
                }
                r += match rows - r {
                    left @ 1..=3 => left,
                    4 | 5 => 4,
                    _ => ROWS,
                };
            }
        }
    }
}

/// The products of a few rows, straight from `b`, four rows of it at a time.
#[inline(always)]
fn by_lines<T: Real>(a: &[T], b: &[T], sum: &mut [T], s: Shape) {
    /// Columns handled at one time.
    const COLUMNS: usize = 2048;
    let Shape { inner, first, width, cols, first_col } = s;
    let count = b.len() / width;
    for c0 in (0..width).step_by(COLUMNS) {
        let c1 = (c0 + COLUMNS).min(width);
        for (row, sums) in a.chunks_exact(inner).zip(sum.chunks_mut(cols)) {
            let sums = &mut sums[first_col + c0..first_col + c1];
            let line = |q: usize| &b[q * width + c0..q * width + c1];
            let mut q = 0;
            while q + 4 <= count {
                let x = &row[first + q..first + q + 4];
                let (b0, b1, b2, b3) = (line(q), line(q + 1), line(q + 2), line(q + 3));
                for ((((s, &w0), &w1), &w2), &w3) in sums.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3) {
                    *s = *s + x[0] * w0 + x[1] * w1 + x[2] * w2 + x[3] * w3;
                }
                q += 4;
            }
            while q < count {
                let x = row[first + q];
                for (s, &w) in sums.iter_mut().zip(line(q)) {
                    *s = *s + x * w;
                }
                q += 1;
            }
        }
    }
}

/// `WIDE`: columns of a tile in 32 bits; half as many in 64.
#[inline(always)]
fn add<T: Real, const WIDE: usize, const HALF: usize>(a: &[T], b: &[T], sum: &mut [T], s: Shape) {
    if a.len() / s.inner < FEW {
        by_lines(a, b, sum, s);
    } else if core::mem::size_of::<T>() == 4 {
        by_tiles::<T, WIDE>(a, b, sum, s);
    } else {
        by_tiles::<T, HALF>(a, b, sum, s);
    }
}

/// [`add`] for processors with AVX-512: 32 registers of 16 numbers in 32 bits.
///
/// # Safety
/// The processor must have AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_avx512<T: Real>(a: &[T], b: &[T], sum: &mut [T], s: Shape) {
    add::<T, 64, 32>(a, b, sum, s);
}

/// [`add`] for processors with AVX2: 16 registers of 8 numbers in 32 bits.
///
/// # Safety
/// The processor must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_avx2<T: Real>(a: &[T], b: &[T], sum: &mut [T], s: Shape) {
    add::<T, 16, 8>(a, b, sum, s);
}

/// [`add`] for every processor of the architecture: registers of 4 numbers in 32 bits, 16 of them on x86-64 and 32 on
/// aarch64.
fn add_plain<T: Real>(a: &[T], b: &[T], sum: &mut [T], s: Shape) {
    if cfg!(target_arch = "aarch64") {
        add::<T, 16, 8>(a, b, sum, s);
    } else {
        add::<T, 8, 4>(a, b, sum, s);
    }
}

/// Adds to every `sum[r * cols + first_col + c]` the products `a[r * inner + first + q] * b[q * width + c]`, in
/// increasing `q`. `b` holds rows of `width` numbers; `sum` has rows of `cols`, `a` rows of `inner`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_products<T: Real>(a: &[T], inner: usize, first: usize, b: &[T], width: usize, sum: &mut [T], cols: usize, first_col: usize) {
    if width == 0 || inner == 0 || cols == 0 {
        return;
    }
    let s = Shape { inner, first, width, cols, first_col };
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the processor has what the function needs, as just asked
            return unsafe { add_avx512(a, b, sum, s) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: as above
            return unsafe { add_avx2(a, b, sum, s) };
        }
    }
    add_plain(a, b, sum, s);
}

#[cfg(test)]
mod tests {
    use super::*;

    type Way<T> = (&'static str, fn(&[T], &[T], &mut [T], Shape));

    /// Every way this processor can compute the products.
    fn ways<T: Real>() -> Vec<Way<T>> {
        let mut out: Vec<Way<T>> = vec![("plain", add_plain::<T>), ("lines", by_lines::<T>), ("tiles", by_tiles::<T, 16>)];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the processor has AVX2, as just asked
                out.push(("avx2", |a, b, sum, s| unsafe { add_avx2(a, b, sum, s) }));
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: the processor has AVX-512F, as just asked
                out.push(("avx512", |a, b, sum, s| unsafe { add_avx512(a, b, sum, s) }));
            }
        }
        out
    }

    /// Numbers of very different sizes and both signs, so that another order of a sum would show, with `special` ones among
    /// them: zeros of both signs, the smallest numbers, infinities and not-a-number.
    fn numbers(seed: u64, n: usize, special: bool) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let x = ((s >> 40) as f64 / 8388608.0 - 1.0) * f64::from(1u32 << (s >> 35 & 15));
                match (special, s >> 20 & 255) {
                    (true, 0) => 0.0,
                    (true, 1) => -0.0,
                    (true, 2) => 1e-45,
                    (true, 3) => f64::INFINITY,
                    (true, 4) => f64::NEG_INFINITY,
                    (true, 5) => f64::NAN,
                    (true, 6) => 3e38,
                    _ => x,
                }
            })
            .collect()
    }

    fn every_way_is_the_plain_loop<T: Real>() {
        let of = |v: Vec<f64>| -> Vec<T> { v.into_iter().map(|x| T::of(f64::from(x as f32)).expect("32 bits")).collect() };
        // what a not-a-number looks like is not fixed; that it is one is
        let bits = |v: &[T]| -> Vec<u64> { v.iter().map(|&x| if x.into().is_nan() { 1 } else { x.into().to_bits() }).collect() };
        // rows, inner, width, rows of b, first, first_col, columns beyond
        let shapes = [(1, 3, 5, 3, 0, 0, 0), (3, 70, 130, 70, 0, 0, 0), (4, 9, 64, 9, 0, 0, 0), (5, 300, 65, 300, 0, 0, 0), (7, 520, 17, 260, 260, 0, 0), (13, 31, 200, 20, 7, 3, 9), (11, 1, 1, 1, 0, 0, 0), (6, 257, 129, 257, 0, 1, 0)];
        for (k, &(rows, inner, width, count, first, first_col, beyond)) in shapes.iter().enumerate() {
            for special in [false, true] {
                let cols = first_col + width + beyond;
                let seed = k as u64 * 3 + 1;
                let (a, b, start) = (of(numbers(seed, rows * inner, special)), of(numbers(seed + 1, count * width, special)), of(numbers(seed + 2, rows * cols, special)));
                let mut want = start.clone();
                for r in 0..rows {
                    for c in 0..width {
                        for q in 0..count {
                            let s = &mut want[r * cols + first_col + c];
                            *s = *s + a[r * inner + first + q] * b[q * width + c];
                        }
                    }
                }
                for (name, way) in ways::<T>() {
                    let mut got = start.clone();
                    way(&a, &b, &mut got, Shape { inner, first, width, cols, first_col });
                    assert_eq!(bits(&got), bits(&want), "{name}, shape {k}, special numbers {special}");
                }
                let mut got = start.clone();
                add_products(&a, inner, first, &b, width, &mut got, cols, first_col);
                assert_eq!(bits(&got), bits(&want), "shape {k}");
            }
        }
    }

    #[test]
    fn products_have_the_bits_of_the_plain_loop_at_every_width() {
        every_way_is_the_plain_loop::<f32>();
        every_way_is_the_plain_loop::<f64>();
    }
}
