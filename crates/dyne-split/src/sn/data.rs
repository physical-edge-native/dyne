//! The data a conversion is trained and measured on, and the measure (issue #561).
//!
//! The data are inputs of the original model: either read from a file, or generated from a seed. Generation
//! uses whole-number arithmetic for the random bits and additions, multiplications, divisions and square roots of
//! IEEE 754 for the rest, in a fixed order, so the same seed gives the same bits on every platform. A part of the
//! data is set aside: training never reads it, and the measure is computed on it.
//!
//! **The measure**, on the data set aside: `1 − ‖converted − original‖₂ / ‖original‖₂` over all outputs of all
//! samples (`one_minus_relative_l2`). When the data come with the right answers:
//! `(1 − ‖converted − answer‖₂ / ‖answer‖₂) / (1 − ‖original − answer‖₂ / ‖answer‖₂)` (`score_ratio`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::format;

use crate::error::{SplitError, SplitResult};
use crate::sha256::Sha256;

/// The distribution of generated inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Distribution {
    /// Independent standard normal values.
    Normal,
    /// Independent values uniform in `[-1, 1)`.
    Uniform,
}

impl Distribution {
    pub fn name(self) -> &'static str {
        match self {
            Distribution::Normal => "normal",
            Distribution::Uniform => "uniform",
        }
    }

    pub fn from_name(s: &str) -> Option<Distribution> {
        match s {
            "normal" => Some(Distribution::Normal),
            "uniform" => Some(Distribution::Uniform),
            _ => None,
        }
    }
}

/// Where the data come from.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    /// `count` inputs for training and `held_out` more for the measure, generated from `seed`.
    Generated { seed: u64, count: usize, held_out: usize, distribution: Distribution },
    /// Inputs given by the caller (a data file): `held_out` of them, the last ones, are set aside for the
    /// measure. `answers`, if given, holds the right output for every input. `sha256` is the hash of the file.
    Given { inputs: Vec<Vec<f64>>, answers: Option<Vec<Vec<f64>>>, held_out: usize, sha256: String },
}

impl Default for Data {
    fn default() -> Self {
        Data::Generated { seed: 0, count: 1024, held_out: 128, distribution: Distribution::Normal }
    }
}

impl Data {
    /// Generated data with one eighth as many inputs again set aside for the measure (at least one).
    pub fn generated(seed: u64, count: usize, distribution: Distribution) -> Data {
        Data::Generated { seed, count, held_out: (count / 8).max(1), distribution }
    }

    /// Reads the text of a data file: one sample per line, numbers separated by spaces or commas; `n` numbers
    /// (the input) or `n + outputs` numbers (the input, then the right output), the same on every line. Empty lines and
    /// lines starting with `#` are skipped. One eighth of the samples, the last ones, are set aside (at least
    /// one). `E_BAD_INPUT` with the line otherwise.
    pub fn from_text(text: &str, n: usize, outputs: usize) -> SplitResult<Data> {
        let mut inputs = Vec::new();
        let mut answers = Vec::new();
        for (k, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let bad = |reason: String| SplitError::bad_input(format!("data: line {}", k + 1), reason);
            let mut row = Vec::new();
            for word in line.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()) {
                row.push(word.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| bad(format!("{word:?} is not a finite number")))?);
            }
            if row.len() == n + outputs {
                answers.push(row.split_off(n));
            } else if row.len() != n {
                return Err(bad(format!("{} numbers; the model has {n} inputs (a line holds {n} numbers, or {} with the right outputs)", row.len(), n + outputs)));
            }
            inputs.push(row);
        }
        if !answers.is_empty() && answers.len() != inputs.len() {
            return Err(SplitError::bad_input("data", "some lines hold the right outputs and some do not"));
        }
        if inputs.is_empty() {
            return Err(SplitError::bad_input("data", "there is no sample"));
        }
        let held_out = (inputs.len() / 8).max(1);
        Ok(Data::Given { inputs, answers: (!answers.is_empty()).then_some(answers), held_out, sha256: crate::sha256::sha256_hex(text.as_bytes()) })
    }
}

impl Data {
    /// Reads a data file by its content: a NumPy array file ([`Data::from_npy`]) if it starts as one, else text
    /// ([`Data::from_text`]).
    pub fn from_bytes(bytes: &[u8], n: usize, outputs: usize) -> SplitResult<Data> {
        if bytes.starts_with(NPY_MAGIC) {
            return Data::from_npy(bytes, n, outputs);
        }
        let text = core::str::from_utf8(bytes).map_err(|_| SplitError::bad_input("data", "neither text nor a NumPy array file (.npy)"))?;
        Data::from_text(text, n, outputs)
    }

    /// Reads a NumPy array file (`.npy`): an array of two dimensions in row-major order, little-endian floating
    /// point of 32 or 64 bits, one row per sample with the same numbers a line of [`Data::from_text`] holds. The
    /// samples set aside are chosen likewise. `E_BAD_INPUT` for any other array or a value that is not finite.
    pub fn from_npy(bytes: &[u8], n: usize, outputs: usize) -> SplitResult<Data> {
        let bad = |reason: String| SplitError::bad_input("data", reason);
        let (rows, cols, width, end) = npy_shape(bytes, n, outputs)?;
        let body = &bytes[end..];
        if rows.checked_mul(cols).and_then(|v| v.checked_mul(width)) != Some(body.len()) {
            return Err(bad(format!("{} bytes of values for an array of {rows} by {cols} numbers of {width} bytes", body.len())));
        }
        let mut inputs = Vec::with_capacity(rows);
        let mut answers = Vec::new();
        for (r, row) in body.chunks_exact(cols * width).enumerate() {
            let mut v: Vec<f64> = match width {
                4 => row.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().expect("4 bytes")))).collect(),
                _ => row.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes"))).collect(),
            };
            if let Some(k) = v.iter().position(|x| !x.is_finite()) {
                return Err(bad(format!("sample {r}: number {k} is not finite")));
            }
            if cols == n + outputs {
                answers.push(v.split_off(n));
            }
            inputs.push(v);
        }
        Ok(Data::Given { inputs, answers: (!answers.is_empty()).then_some(answers), held_out: (rows / 8).max(1), sha256: crate::sha256::sha256_hex(bytes) })
    }
}

/// The rows, the columns and the bytes per number of a NumPy array file, and where its numbers begin.
fn npy_shape(bytes: &[u8], n: usize, outputs: usize) -> SplitResult<(usize, usize, usize, usize)> {
    let bad = |reason: String| SplitError::bad_input("data", reason);
    let short = || SplitError::bad_input("data", "the array file ends inside its header");
    let major = *bytes.get(6).ok_or_else(short)?;
    let (len, at) = match major {
        1 => (bytes.get(8..10).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize), 10),
        _ => (bytes.get(8..12).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize), 12),
    };
    let end = len.and_then(|l| l.checked_add(at)).ok_or_else(short)?;
    let header = bytes.get(at..end).and_then(|h| core::str::from_utf8(h).ok()).ok_or_else(short)?;
    // the header is a Python dictionary with the keys descr, fortran_order and shape
    let after = |key: &str| header.split_once(key).map(|(_, rest)| rest.trim_start_matches([' ', ':']));
    let width = match after("'descr'") {
        Some(d) if d.starts_with("'<f4'") => 4,
        Some(d) if d.starts_with("'<f8'") => 8,
        _ => return Err(bad("the array must hold little-endian floating-point numbers of 32 or 64 bits ('<f4' or '<f8')".into())),
    };
    if !after("'fortran_order'").is_some_and(|d| d.starts_with("False")) {
        return Err(bad("the array must be in row-major order (fortran_order False)".into()));
    }
    let shape: Option<Vec<usize>> = after("'shape'")
        .and_then(|d| d.strip_prefix('('))
        .and_then(|d| d.split_once(')'))
        .and_then(|(d, _)| d.split(',').map(str::trim).filter(|w| !w.is_empty()).map(|w| w.parse().ok()).collect());
    let Some([rows, cols]) = shape.as_deref().and_then(|s| <[usize; 2]>::try_from(s).ok()) else {
        return Err(bad("the array must have two dimensions: samples, numbers per sample".into()));
    };
    if cols != n && cols != n + outputs {
        return Err(bad(format!("{cols} numbers per sample; the model has {n} inputs (a sample holds {n} numbers, or {} with the right outputs)", n + outputs)));
    }
    if rows == 0 {
        return Err(bad("there is no sample".into()));
    }
    Ok((rows, cols, width, end))
}

/// The samples of a data file as numbers of 32 bits, one after the other, and how many each has: for data too many to hold as [`Data`].
pub(crate) fn rows_f32(bytes: &[u8], n: usize, outputs: usize) -> SplitResult<(Vec<f32>, usize)> {
    if !bytes.starts_with(NPY_MAGIC) {
        let Data::Given { inputs, answers, .. } = Data::from_bytes(bytes, n, outputs)? else { unreachable!("read from a file") };
        let width = n + if answers.is_some() { outputs } else { 0 };
        let mut answers = answers.into_iter().flatten();
        return Ok((inputs.into_iter().flat_map(|x| x.into_iter().chain(answers.next().unwrap_or_default())).map(|v| v as f32).collect(), width));
    }
    let (rows, cols, width, end) = npy_shape(bytes, n, outputs)?;
    let body = &bytes[end..];
    if rows.checked_mul(cols).and_then(|v| v.checked_mul(width)) != Some(body.len()) {
        return Err(SplitError::bad_input("data", format!("{} bytes of values for an array of {rows} by {cols} numbers of {width} bytes", body.len())));
    }
    let all: Vec<f32> = match width {
        4 => body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes"))).collect(),
        _ => body.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")) as f32).collect(),
    };
    match all.iter().position(|v| !v.is_finite()) {
        Some(k) => Err(SplitError::bad_input("data", format!("sample {}: number {} is not finite", k / cols, k % cols))),
        None => Ok((all, cols)),
    }
}

/// The first bytes of a NumPy array file.
const NPY_MAGIC: &[u8] = b"\x93NUMPY";

/// The data ready for use.
#[derive(Clone, Debug, PartialEq)]
pub struct Samples {
    pub train: Vec<Vec<f64>>,
    /// The right outputs of the training inputs, if the data came with them.
    pub train_answers: Option<Vec<Vec<f64>>>,
    pub held_out: Vec<Vec<f64>>,
    /// The right outputs of the held-out inputs, if the data came with them.
    pub held_out_answers: Option<Vec<Vec<f64>>>,
    /// SHA-256 of the data: of the file, or of the generated values (64-bit, little-endian, training inputs
    /// first).
    pub sha256: String,
}

/// A generator of random bits with a 64-bit state (SplitMix64): whole-number arithmetic only.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`: 53 random bits plus one half, over `2^53`.
    pub fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Uniform in `[-1, 1)`.
    pub fn symmetric(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }

    /// Standard normal: the inverse of the normal distribution function at a uniform value.
    pub fn normal(&mut self) -> f64 {
        inverse_normal(self.unit())
    }
}

/// The natural logarithm of a positive, normal number, from additions, multiplications and divisions in a fixed
/// order: `x = m * 2^k` with `m` in `[1/√2, √2)`, `ln m = 2 atanh((m − 1) / (m + 1))` by its series.
fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut k = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    // |z| < 0.1716, so 20 terms leave less than 1e-30
    let mut sum = 0.0f64;
    let mut n = 39.0f64;
    while n >= 1.0 {
        sum = sum * z2 + 1.0 / n;
        n -= 2.0;
    }
    2.0 * z * sum + k as f64 * core::f64::consts::LN_2
}

/// The inverse of the standard normal distribution function for `0 < p < 1` (P. J. Acklam's rational
/// approximation, relative error below 1.2e-9).
fn inverse_normal(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    const LOW: f64 = 0.02425;
    let tail = |q: f64| (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    if p < LOW {
        tail(libm::sqrt(-2.0 * ln(p)))
    } else if p <= 1.0 - LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail(libm::sqrt(-2.0 * ln(1.0 - p)))
    }
}

/// Makes the samples for a model of `n` inputs and `outputs` outputs. `E_BAD_INPUT` for data of another width,
/// for no training sample or for none set aside.
pub fn samples(data: &Data, n: usize, outputs: usize) -> SplitResult<Samples> {
    match data {
        Data::Generated { seed, count, held_out, distribution } => {
            if *count == 0 || *held_out == 0 {
                return Err(SplitError::bad_input("data-gen", "at least one sample to train on and one set aside are needed"));
            }
            let mut rng = Rng(*seed);
            let mut hash = Sha256::new();
            let mut draw = |many: usize| -> Vec<Vec<f64>> {
                (0..many)
                    .map(|_| {
                        (0..n)
                            .map(|_| {
                                let v = match distribution {
                                    Distribution::Normal => rng.normal(),
                                    Distribution::Uniform => rng.symmetric(),
                                };
                                hash.update(&v.to_le_bytes());
                                v
                            })
                            .collect()
                    })
                    .collect()
            };
            let train = draw(*count);
            let held = draw(*held_out);
            Ok(Samples { train, train_answers: None, held_out: held, held_out_answers: None, sha256: hash.finish_hex() })
        }
        Data::Given { inputs, answers, held_out, sha256 } => {
            if let Some(k) = inputs.iter().position(|x| x.len() != n) {
                return Err(SplitError::bad_input(format!("data[{k}]"), format!("{} values; the model has {n} inputs", inputs[k].len())));
            }
            if let Some(a) = answers {
                if a.len() != inputs.len() || a.iter().any(|y| y.len() != outputs) {
                    return Err(SplitError::bad_input("data", "every input needs its right output, as many values as the model has outputs"));
                }
            }
            if *held_out == 0 || *held_out >= inputs.len() {
                return Err(SplitError::bad_input("data", "at least one sample to train on and one set aside are needed"));
            }
            let cut = inputs.len() - held_out;
            Ok(Samples {
                train: inputs[..cut].to_vec(),
                train_answers: answers.as_ref().map(|a| a[..cut].to_vec()),
                held_out: inputs[cut..].to_vec(),
                held_out_answers: answers.as_ref().map(|a| a[cut..].to_vec()),
                sha256: sha256.clone(),
            })
        }
    }
}

/// `1 − ‖got − want‖₂ / ‖want‖₂` over all values of all samples, summed in order. When `want` is all zero: 1 if
/// `got` is too, else 0.
pub fn one_minus_relative_l2(got: &[Vec<f64>], want: &[Vec<f64>]) -> f64 {
    let (diff, norm) = crate::norm::difference_squares(got.iter().zip(want).flat_map(|(g, w)| g.iter().copied().zip(w.iter().copied())));
    if norm == 0.0 {
        return if diff == 0.0 { 1.0 } else { 0.0 };
    }
    1.0 - libm::sqrt(diff / norm)
}

/// Outputs that have one unit: the numbers of one output tensor, and their standard deviation over the data.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub name: String,
    /// The positions of the numbers in a sample's outputs.
    pub numbers: Vec<usize>,
    pub deviation: f64,
}

/// The groups of a model with these output tensors (name, how many numbers), one after the other in every sample of
/// `want`.
pub fn groups(outputs: &[(String, usize)], want: &[Vec<f64>]) -> Vec<Group> {
    let mut at = 0;
    outputs
        .iter()
        .map(|(name, n)| {
            at += n;
            Group::of(name, (at - n..at).collect(), want)
        })
        .collect()
}

impl Group {
    /// The numbers at these positions of a sample, with their deviation over `want`; a number that is missing (not a
    /// number) does not count. Numbers that never change have the deviation 1.
    pub fn of(name: &str, numbers: Vec<usize>, want: &[Vec<f64>]) -> Group {
        let all: Vec<f64> = want.iter().flat_map(|w| numbers.iter().map(|&k| w[k])).filter(|v| !v.is_nan()).collect();
        let count = all.len().max(1) as f64;
        let mean = all.iter().sum::<f64>() / count;
        let deviation = libm::sqrt(all.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count);
        Group { name: name.to_string(), numbers, deviation: if deviation > 0.0 { deviation } else { 1.0 } }
    }
}

/// [`one_minus_relative_l2`] of every group, and of all of them with every group divided by its deviation, so that a
/// group in a small unit counts as much as one in a large unit. One group is taken as it is.
pub fn by_group(got: &[Vec<f64>], want: &[Vec<f64>], groups: &[Group]) -> (f64, Vec<(String, f64)>) {
    let pick = |all: &[Vec<f64>], g: &Group| all.iter().map(|x| g.numbers.iter().map(|&k| x[k]).collect()).collect::<Vec<Vec<f64>>>();
    let each = groups.iter().map(|g| (g.name.clone(), one_minus_relative_l2(&pick(got, g), &pick(want, g)))).collect();
    if groups.len() < 2 {
        return (one_minus_relative_l2(got, want), each);
    }
    let divided = |all: &[Vec<f64>]| all.iter().map(|x| groups.iter().flat_map(|g| g.numbers.iter().map(|&k| x[k] / g.deviation)).collect()).collect::<Vec<Vec<f64>>>();
    (one_minus_relative_l2(&divided(got), &divided(want)), each)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_logarithm_and_the_normal_values_are_close_to_the_library() {
        for &x in &[1e-300, 1e-9, 0.02, 0.5, 0.9, 1.0, 1.5, 7.0, 1e12] {
            assert!((ln(x) - libm::log(x)).abs() <= 1e-14 * libm::log(x).abs().max(1.0), "{x}");
        }
        // the distribution function of the inverse is the argument
        for &p in &[1e-9, 0.001, 0.02425, 0.3, 0.5, 0.7, 0.99, 1.0 - 1e-7] {
            let x = inverse_normal(p);
            let back = 0.5 * (1.0 + libm::erf(x / core::f64::consts::SQRT_2));
            assert!((back - p).abs() <= 1e-7 * p.min(1.0 - p), "{p} {x} {back}");
        }
    }

    #[test]
    fn generated_data_are_the_same_for_the_same_seed_and_normal() {
        let d = Data::generated(7, 4000, Distribution::Normal);
        let a = samples(&d, 3, 3).unwrap();
        let b = samples(&d, 3, 3).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.held_out.len(), 500);
        assert_ne!(a.sha256, samples(&Data::generated(8, 4000, Distribution::Normal), 3, 3).unwrap().sha256);
        let all: Vec<f64> = a.train.iter().flatten().copied().collect();
        let mean = all.iter().sum::<f64>() / all.len() as f64;
        let var = all.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / all.len() as f64;
        assert!(mean.abs() < 0.03 && (var - 1.0).abs() < 0.05, "{mean} {var}");
    }

    #[test]
    fn a_data_file_is_read_line_by_line() {
        let d = Data::from_text("# two inputs\n1 2\n3, 4\n\n5 6\n", 2, 2).unwrap();
        let s = samples(&d, 2, 2).unwrap();
        assert_eq!((s.train.len(), s.held_out.len()), (2, 1));
        assert_eq!(s.held_out[0], vec![5.0, 6.0]);
        let with = Data::from_text("1 2 3 4\n5 6 7 8\n", 2, 2).unwrap();
        assert_eq!(samples(&with, 2, 2).unwrap().held_out_answers, Some(vec![vec![7.0, 8.0]]));
        let e = Data::from_text("1 2\n3\n", 2, 2).unwrap_err();
        assert_eq!(e.code.as_str(), "E_BAD_INPUT");
        assert!(e.to_json().contains("line 2"));
    }

    fn npy(descr: &str, order: &str, shape: &str, body: &[u8]) -> Vec<u8> {
        let mut h = format!("{{'descr': '{descr}', 'fortran_order': {order}, 'shape': {shape}, }}");
        while (h.len() + 11) % 64 != 0 {
            h.push(' ');
        }
        h.push('\n');
        let mut out = NPY_MAGIC.to_vec();
        out.extend([1, 0]);
        out.extend((h.len() as u16).to_le_bytes());
        out.extend(h.as_bytes());
        out.extend(body);
        out
    }

    #[test]
    fn an_array_file_holds_the_same_samples_as_text() {
        let values = [1.5f32, -2.0, 3.25, 4.0, 5.0, 6.5, -7.0, 8.0];
        let body: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let a = samples(&Data::from_bytes(&npy("<f4", "False", "(2, 4)", &body), 3, 1).unwrap(), 3, 1).unwrap();
        let b = samples(&Data::from_bytes(b"1.5 -2 3.25 4\n5 6.5 -7 8\n", 3, 1).unwrap(), 3, 1).unwrap();
        assert_eq!((&a.train, &a.train_answers, &a.held_out, &a.held_out_answers), (&b.train, &b.train_answers, &b.held_out, &b.held_out_answers));
        let wide: Vec<u8> = values.iter().flat_map(|&v| f64::from(v).to_le_bytes()).collect();
        assert_eq!(samples(&Data::from_bytes(&npy("<f8", "False", "(2, 4)", &wide), 4, 9).unwrap(), 4, 9).unwrap().train[0], vec![1.5, -2.0, 3.25, 4.0]);
        // what is not such an array is refused
        let nan: Vec<u8> = [f32::NAN; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
        for wrong in [
            npy("<i4", "False", "(2, 4)", &body),
            npy("<f4", "True", "(2, 4)", &body),
            npy("<f4", "False", "(8,)", &body),
            npy("<f4", "False", "(2, 4)", &body[4..]),
            npy("<f4", "False", "(4, 2)", &body),
            npy("<f4", "False", "(2, 4)", &nan),
            NPY_MAGIC.to_vec(),
            npy("<f4", "False", "(2, 4)", &[])[..40].to_vec(),
        ] {
            assert_eq!(Data::from_bytes(&wrong, 3, 1).unwrap_err().code.as_str(), "E_BAD_INPUT");
        }
        // one sample is enough to measure on, and not to train with
        for one in [Data::from_bytes(&npy("<f4", "False", "(1, 4)", &body[..16]), 3, 1).unwrap(), Data::from_bytes(b"1.5 -2 3.25 4\n", 3, 1).unwrap()] {
            assert!(samples(&one, 3, 1).unwrap_err().message.contains("to train on"));
        }
        assert!(Data::from_bytes(b"# nothing\n", 3, 1).unwrap_err().message.contains("no sample"));
    }

    #[test]
    fn the_measure_is_one_for_equal_outputs() {
        let w = vec![vec![3.0, 4.0]];
        assert_eq!(one_minus_relative_l2(&w, &w), 1.0);
        // answers whose squares vanish are still answers
        assert_eq!(one_minus_relative_l2(&[vec![0.0, 0.0]], &[vec![1e-170, 1e-180]]), 0.0);
        assert_eq!(one_minus_relative_l2(&[vec![0.0, 0.0]], &w), 0.0);
        assert!((one_minus_relative_l2(&[vec![3.0, 4.5]], &w) - 0.9).abs() < 1e-15);
    }

    #[test]
    fn a_group_in_a_small_unit_counts_as_much_as_one_in_a_large_unit() {
        let want = vec![vec![1000.0, 3000.0, 0.001], vec![2000.0, 2000.0, 0.003]];
        let mut got = want.clone();
        got[0][2] = 0.002;
        let g = groups(&[("far".to_string(), 2), ("small".to_string(), 1)], &want);
        let (all, each) = by_group(&got, &want, &g);
        // taken together as they are, the error of the small numbers does not show
        assert!(one_minus_relative_l2(&got, &want) > 0.999_999);
        assert_eq!(each[0], ("far".to_string(), 1.0));
        assert!((each[1].1 - (1.0 - (1.0f64 / 10.0).sqrt())).abs() < 1e-12);
        // divided by 1000/sqrt(2) and 0.001: 36 and 10 in squares, and an error of 1
        assert!((all - (1.0 - (1.0f64 / 46.0).sqrt())).abs() < 1e-12, "{all}");
        // one group: the plain measure
        let one = groups(&[("y".to_string(), 3)], &want);
        assert_eq!(by_group(&got, &want, &one).0, one_minus_relative_l2(&got, &want));
    }
}
