//! The sums of a matrix product over whole rows (issue #561): the order of the operations of every output element is
//! that of [`crate::oprun`] (over the inner index, from 0, each product rounded, then each sum), so the bits are the
//! same as element by element. Only the order between output elements differs, which no bit depends on.
//!
//! In 32 bits the operations are done on `f32`. The runner rounds the 64-bit result of two 32-bit numbers to 32 bits
//! after every operation; for a product and a sum that is the 32-bit operation itself (64 bits hold a product of two
//! 32-bit numbers exactly, and more than twice the digits for a sum).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use core::ops::{Add, Mul};
use std::vec::Vec;

/// A number of one of the two formats.
pub(crate) trait Real: Copy + Default + Add<Output = Self> + Mul<Output = Self> + Into<f64> {
    /// The number, if the format holds it (or it is not a number).
    fn of(x: f64) -> Option<Self>;
    /// Adds 32-bit numbers, which both formats hold.
    fn narrow(x: &[f32], into: &mut Vec<Self>);
    /// 32-bit, or 64-bit, numbers as they are, if they are of this format.
    fn same32(x: &[f32]) -> Option<&[Self]>;
    fn same64(x: &[f64]) -> Option<&[Self]>;
}

impl Real for f32 {
    #[inline]
    fn of(x: f64) -> Option<f32> {
        let y = x as f32;
        (f64::from(y) == x || x.is_nan()).then_some(y)
    }
    #[inline]
    fn narrow(x: &[f32], into: &mut Vec<f32>) {
        into.extend_from_slice(x);
    }
    fn same32(x: &[f32]) -> Option<&[f32]> {
        Some(x)
    }
    fn same64(_: &[f64]) -> Option<&[f32]> {
        None
    }
}

impl Real for f64 {
    #[inline]
    fn of(x: f64) -> Option<f64> {
        Some(x)
    }
    #[inline]
    fn narrow(x: &[f32], into: &mut Vec<f64>) {
        into.extend(x.iter().map(|&x| f64::from(x)));
    }
    fn same32(_: &[f32]) -> Option<&[f64]> {
        None
    }
    fn same64(x: &[f64]) -> Option<&[f64]> {
        Some(x)
    }
}

/// Columns and inner positions handled at one time: a piece of `b` of this size stays in the processor's cache.
const COLUMNS: usize = 512;
const INNER: usize = 64;

/// Adds to every `sum[r * cols + first_col + c]` the products `a[r * inner + first + q] * b[q * width + c]`, in
/// increasing `q`. `b` holds rows of `width` numbers; `sum` has rows of `cols`, `a` rows of `inner`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_products<T: Real>(a: &[T], inner: usize, first: usize, b: &[T], width: usize, sum: &mut [T], cols: usize, first_col: usize) {
    if width == 0 || inner == 0 || cols == 0 {
        return;
    }
    let count = b.len() / width;
    for c0 in (0..width).step_by(COLUMNS) {
        let c1 = (c0 + COLUMNS).min(width);
        for q0 in (0..count).step_by(INNER) {
            let q1 = (q0 + INNER).min(count);
            for (row, sums) in a.chunks_exact(inner).zip(sum.chunks_exact_mut(cols)) {
                let sums = &mut sums[first_col + c0..first_col + c1];
                let line = |q: usize| &b[q * width + c0..q * width + c1];
                let mut q = q0;
                while q + 4 <= q1 {
                    let x = &row[first + q..first + q + 4];
                    let (b0, b1, b2, b3) = (line(q), line(q + 1), line(q + 2), line(q + 3));
                    for ((((s, &w0), &w1), &w2), &w3) in sums.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3) {
                        *s = *s + x[0] * w0 + x[1] * w1 + x[2] * w2 + x[3] * w3;
                    }
                    q += 4;
                }
                while q < q1 {
                    let x = row[first + q];
                    for (s, &w) in sums.iter_mut().zip(line(q)) {
                        *s = *s + x * w;
                    }
                    q += 1;
                }
            }
        }
    }
}
