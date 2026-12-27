//! Fixed-point arithmetic for devices that ask for it, and a bound on how far it is from 64-bit floating point
//! (issue #561).
//!
//! A device whose numeric format is `q<m>.<n>` ([`crate::device_map::Numeric::Fixed`]) computes with integers:
//! the integer `k` stands for `k / 2^n`, and magnitudes stay below `2^m`. Integers behave the same on every
//! device, so two devices of the same format agree bit for bit. Against a run in 64-bit floating point the
//! results differ, and this module says by how much at most.
//!
//! **The arithmetic** ([`Q`]):
//! - converting a number rounds to the nearest representable value (a tie away from zero): the error is at most
//!   half a unit, `2^-(n+1)` ([`Q::half_unit`]);
//! - a sum is exact;
//! - a product is the exact integer product rounded to the nearest unit (a tie upwards): the error is at most
//!   half a unit;
//! - a result of magnitude `2^m` or more, or a number that is not finite, stops with `E_BAD_INPUT` naming the
//!   format: nothing wraps round silently.
//!
//! **The bounds.** Both are upper bounds on `|fixed − exact|` for every value, where "exact" is the same
//! computation in real numbers; the 64-bit run is within its own rounding of that, many orders below a unit of any
//! format usable here.
//!
//! - *A linear update* `u' = Σ_k c_k · u_k` (one step of an explicit solver), [`linear_step_bound`]. With the
//!   coefficients as converted `c'_k`, a bound `U` on the magnitude of the exact values and `E` the error of the
//!   values going in: `E' ≤ L · E + ε`, where `L = Σ_k |c'_k|` and
//!   `ε = Σ_k (|c_k − c'_k| · U + 2^-(n+1))`. [`LinearBound::after`] applies it for a number of steps, starting
//!   from the conversion of the initial values. With `L ≤ 1` (a stable diffusion step) the bound grows by `ε` a
//!   step.
//! - *A dense network*, [`dense_bound`]: layer by layer, for row `i`,
//!   `e_i ≤ Σ_j (|w'_ij| · e_j + |w_ij − w'_ij| · A_j + 2^-(n+1)) + |b_i − b'_i|`, where `A_j` bounds the
//!   magnitude of the exact value of unit `j` (`A_i = Σ_j |w_ij| · A_j + |b_i|` for the sum). `Relu` and no
//!   activation leave `e` as it is; `LeakyRelu` adds the conversion of its slope and one product's rounding; an
//!   output clip adds the conversion of its limits. `Tanh`, `Sigmoid` and `Elu` have no fixed-point form here: a
//!   network that uses them stops with `E_UNSUPPORTED_OP` naming the activation.
//!
//! The bounds are computed in 64-bit floating point in a fixed order and then enlarged by one part in 2^40, so
//! that the rounding of the bound's own computation cannot make it too small; the same inputs give the same
//! bound on every platform. [`infer_fixed`] and [`linear_step`] are the fixed-point computations themselves, used
//! by the tests to check the bounds against 64-bit runs.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::format;
use std::string::{String, ToString};
use std::vec::Vec;

use mlp_core::{ACT_ELU, ACT_LEAKY_RELU, ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_TANH, LEAKY_RELU_ALPHA};

use crate::dense::Network;
use crate::device_map::Numeric;
use crate::error::{SplitError, SplitResult, UnsupportedOp};

/// A signed fixed-point format `q<int_bits>.<frac_bits>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q {
    pub int_bits: u8,
    pub frac_bits: u8,
}

/// One part in 2^40 more: covers the rounding of a bound's own computation.
fn enlarged(x: f64) -> f64 {
    x * (1.0 + 1.0 / (1u64 << 40) as f64)
}

impl Q {
    /// The format, if it has at least one fractional bit and at most 62 bits besides the sign.
    pub fn new(int_bits: u8, frac_bits: u8) -> SplitResult<Q> {
        if frac_bits == 0 || int_bits as u32 + frac_bits as u32 > 62 {
            return Err(SplitError::bad_input("numeric", format!("q{int_bits}.{frac_bits}: a fixed-point format needs 1 to 62 bits besides the sign, at least one of them after the point")));
        }
        Ok(Q { int_bits, frac_bits })
    }

    /// The format of a device's `numeric`, if that is a fixed-point one (`None` for floating point).
    pub fn of(numeric: &Numeric) -> SplitResult<Option<Q>> {
        match numeric {
            Numeric::Fixed { int_bits, frac_bits } => Q::new(*int_bits, *frac_bits).map(Some),
            _ => Ok(None),
        }
    }

    /// The format's name, `q<int_bits>.<frac_bits>`.
    pub fn name(&self) -> String {
        format!("q{}.{}", self.int_bits, self.frac_bits)
    }

    /// The value of the integer 1: `2^-frac_bits`.
    pub fn unit(&self) -> f64 {
        1.0 / (1u64 << self.frac_bits) as f64
    }

    /// Half a unit, `2^-(frac_bits + 1)`: the largest error of a conversion or of a product.
    pub fn half_unit(&self) -> f64 {
        self.unit() / 2.0
    }

    fn limit(&self) -> i128 {
        1i128 << (self.int_bits as u32 + self.frac_bits as u32)
    }

    fn in_range(&self, k: i128, what: &str) -> SplitResult<i64> {
        if k.abs() >= self.limit() {
            return Err(SplitError::bad_input(format!("numeric {}", self.name()), format!("{what} is outside the format's range of ±2^{}", self.int_bits)));
        }
        Ok(k as i64)
    }

    /// The nearest representable value to `x` (a tie away from zero).
    pub fn to_fixed(&self, x: f64) -> SplitResult<i64> {
        if !x.is_finite() {
            return Err(SplitError::bad_input(format!("numeric {}", self.name()), "a value is not a finite number"));
        }
        // scaling by a power of two is exact, and so is rounding to a whole number
        let scaled = (x * (1u64 << self.frac_bits) as f64).round();
        if scaled.abs() >= self.limit() as f64 {
            return Err(SplitError::bad_input(format!("numeric {}", self.name()), format!("the value {x} is outside the format's range of ±2^{}", self.int_bits)));
        }
        Ok(scaled as i64)
    }

    /// The number the integer `k` stands for (exact for magnitudes below 2^53 units).
    pub fn to_f64(&self, k: i64) -> f64 {
        k as f64 / (1u64 << self.frac_bits) as f64
    }

    /// `a + b`, exact.
    pub fn add(&self, a: i64, b: i64) -> SplitResult<i64> {
        self.in_range(a as i128 + b as i128, "a sum")
    }

    /// `a * b` rounded to the nearest unit (a tie upwards).
    pub fn mul(&self, a: i64, b: i64) -> SplitResult<i64> {
        let n = self.frac_bits as u32;
        let product = a as i128 * b as i128;
        // adding half a unit and shifting right rounds to the nearest (the shift rounds downwards)
        self.in_range((product + (1i128 << (n - 1))) >> n, "a product")
    }
}

/// The bound of a linear update's error: see the module documentation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearBound {
    /// `E_0`: the error of the initial values (one conversion).
    pub start: f64,
    /// `L`: the sum of the converted coefficients' magnitudes.
    pub gain: f64,
    /// `ε`: what one step adds.
    pub per_step: f64,
}

impl LinearBound {
    /// The bound after `steps` steps: `E_s = L · E_(s-1) + ε` from `E_0`.
    pub fn after(&self, steps: u64) -> f64 {
        if self.gain <= 1.0 {
            // no growth through the gain: E_0 + steps * ε bounds the recurrence
            return enlarged(self.start + steps as f64 * self.per_step);
        }
        let mut e = self.start;
        for _ in 0..steps {
            e = enlarged(self.gain * e + self.per_step);
            if !e.is_finite() {
                return f64::INFINITY;
            }
        }
        e
    }
}

/// The bound for the update `u' = Σ_k coefficients[k] · u_k` in format `q`, when the exact values never exceed
/// `magnitude` in size.
pub fn linear_step_bound(q: Q, coefficients: &[f64], magnitude: f64) -> SplitResult<LinearBound> {
    if !(magnitude.is_finite() && magnitude >= 0.0) {
        return Err(SplitError::bad_input("magnitude", "the bound on the values' size must be a finite number that is not negative"));
    }
    let (mut gain, mut per_step) = (0.0f64, 0.0f64);
    for &c in coefficients {
        let converted = q.to_f64(q.to_fixed(c)?);
        gain += converted.abs();
        per_step += (c - converted).abs() * magnitude + q.half_unit();
    }
    Ok(LinearBound { start: q.half_unit(), gain, per_step: enlarged(per_step) })
}

/// One linear update in fixed point: `Σ_k coefficients[k] * values[k]`, each product rounded, the sum exact.
pub fn linear_step(q: Q, coefficients: &[i64], values: &[i64]) -> SplitResult<i64> {
    let mut acc = 0i64;
    for (&c, &v) in coefficients.iter().zip(values) {
        acc = q.add(acc, q.mul(c, v)?)?;
    }
    Ok(acc)
}

fn activation_name(act: u32) -> &'static str {
    match act {
        ACT_TANH => "Tanh",
        ACT_SIGMOID => "Sigmoid",
        ACT_ELU => "Elu",
        _ => "an unknown activation",
    }
}

/// Stops if the network uses an activation that has no fixed-point form here.
fn require_fixed_activations(net: &Network) -> SplitResult<()> {
    let mut bad: Vec<UnsupportedOp> = Vec::new();
    for (l, ly) in net.layers.iter().enumerate() {
        if ![ACT_NONE, ACT_RELU, ACT_LEAKY_RELU].contains(&ly.act) {
            let name = activation_name(ly.act);
            match bad.iter_mut().find(|b| b.op == name) {
                Some(b) => b.count += 1,
                None => bad.push(UnsupportedOp { op: name.to_string(), count: 1, first_node: format!("the activation of layer {}", l + 1), first_node_index: l as u64 }),
            }
        }
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(SplitError::unsupported_op(bad))
    }
}

/// Runs the network in format `q`: inputs, weights, biases, the slope of `LeakyRelu` and the clip's limits are
/// converted once; a row is the exact sum of its rounded products and its bias, in the order of [`crate::dense::infer`].
/// The outputs are given as the numbers the integers stand for.
pub fn infer_fixed(net: &Network, q: Q, inputs: &[Vec<f64>]) -> SplitResult<Vec<Vec<f64>>> {
    net.check()?;
    require_fixed_activations(net)?;
    let mut weights: Vec<(Vec<i64>, Vec<i64>)> = Vec::with_capacity(net.layers.len());
    for ly in &net.layers {
        let w = ly.w.iter().map(|&v| q.to_fixed(v)).collect::<SplitResult<Vec<i64>>>()?;
        let b = ly.bias.iter().map(|&v| q.to_fixed(v)).collect::<SplitResult<Vec<i64>>>()?;
        weights.push((w, b));
    }
    let slope = q.to_fixed(LEAKY_RELU_ALPHA)?;
    let clip = match net.clip {
        Some((lo, hi)) => Some((q.to_fixed(lo)?, q.to_fixed(hi)?)),
        None => None,
    };
    let n_in = net.layers[0].n_in;
    let mut out = Vec::with_capacity(inputs.len());
    for (s, x) in inputs.iter().enumerate() {
        if x.len() != n_in {
            return Err(SplitError::bad_input(format!("inputs[{s}]"), format!("{} values for a network of {n_in} inputs", x.len())));
        }
        let mut a = x.iter().map(|&v| q.to_fixed(v)).collect::<SplitResult<Vec<i64>>>()?;
        for (ly, (w, b)) in net.layers.iter().zip(&weights) {
            let mut next = Vec::with_capacity(ly.n_out);
            for i in 0..ly.n_out {
                let mut acc = 0i64;
                for j in 0..ly.n_in {
                    acc = q.add(acc, q.mul(w[i * ly.n_in + j], a[j])?)?;
                }
                acc = q.add(acc, b[i])?;
                next.push(match ly.act {
                    ACT_RELU => acc.max(0),
                    ACT_LEAKY_RELU if acc <= 0 => q.mul(slope, acc)?,
                    _ => acc,
                });
            }
            a = next;
        }
        if let Some((lo, hi)) = clip {
            for y in a.iter_mut() {
                *y = (*y).clamp(lo.min(hi), hi);
            }
        }
        out.push(a.iter().map(|&k| q.to_f64(k)).collect());
    }
    Ok(out)
}

/// The largest `|fixed − exact|` any output of the network can have in format `q`, for inputs of size at most
/// `input_magnitude`. See the module documentation for the rule.
pub fn dense_bound(net: &Network, q: Q, input_magnitude: f64) -> SplitResult<f64> {
    net.check()?;
    require_fixed_activations(net)?;
    if !(input_magnitude.is_finite() && input_magnitude >= 0.0) {
        return Err(SplitError::bad_input("input_magnitude", "the bound on the inputs' size must be a finite number that is not negative"));
    }
    let h = q.half_unit();
    let converted = |v: f64| -> SplitResult<f64> { Ok(q.to_f64(q.to_fixed(v)?)) };
    let slope_error = (LEAKY_RELU_ALPHA - converted(LEAKY_RELU_ALPHA)?).abs();
    // per unit of the current layer: the error bound and the bound of the exact value's size
    let mut e: Vec<f64> = std::vec![h; net.layers[0].n_in];
    let mut size: Vec<f64> = std::vec![input_magnitude; net.layers[0].n_in];
    for ly in &net.layers {
        let (mut e_next, mut size_next) = (Vec::with_capacity(ly.n_out), Vec::with_capacity(ly.n_out));
        for i in 0..ly.n_out {
            let (mut ei, mut ai) = (0.0f64, 0.0f64);
            for j in 0..ly.n_in {
                let w = ly.w[i * ly.n_in + j];
                let wc = converted(w)?;
                ei += wc.abs() * e[j] + (w - wc).abs() * size[j] + h;
                ai += w.abs() * size[j];
            }
            ei += (ly.bias[i] - converted(ly.bias[i])?).abs();
            ai += ly.bias[i].abs();
            if ly.act == ACT_LEAKY_RELU {
                // the slope's conversion on a value of size at most `ai`, and one more rounded product
                ei += slope_error * ai + h;
            }
            e_next.push(enlarged(ei));
            size_next.push(enlarged(ai));
        }
        e = e_next;
        size = size_next;
    }
    let mut worst = e.iter().fold(0.0f64, |m, &v| m.max(v));
    if net.clip.is_some() {
        worst += h;
    }
    Ok(enlarged(worst))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{infer, Arithmetic, DenseLayer};
    use crate::error::ErrorCode;
    use std::vec;

    /// Deterministic numbers in (-1, 1).
    fn numbers(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    fn network(widths: &[usize], acts: &[u32], seed: u64) -> Network {
        let layers = (1..widths.len())
            .map(|l| DenseLayer {
                n_in: widths[l - 1],
                n_out: widths[l],
                act: acts[l - 1],
                w: numbers(seed + l as u64, widths[l - 1] * widths[l]),
                bias: numbers(seed + 50 + l as u64, widths[l]),
            })
            .collect();
        Network { layers, weights_f32: false, clip: None, arithmetic: Arithmetic::MLP_CORE }
    }

    #[test]
    fn conversion_and_products_round_to_the_nearest_unit() {
        let q = Q::new(15, 16).unwrap();
        assert_eq!(Q::of(&Numeric::Fixed { int_bits: 15, frac_bits: 16 }).unwrap(), Some(q));
        assert_eq!(Q::of(&Numeric::F64).unwrap(), None);
        assert_eq!((q.name(), q.unit(), q.half_unit()), ("q15.16".to_string(), 1.0 / 65536.0, 1.0 / 131072.0));
        assert_eq!(q.to_fixed(1.0).unwrap(), 65536);
        assert_eq!(q.to_fixed(-0.5).unwrap(), -32768);
        // 0.1 is not representable: the nearest unit, within half a unit
        let k = q.to_fixed(0.1).unwrap();
        assert_eq!(k, 6554);
        assert!((q.to_f64(k) - 0.1).abs() <= q.half_unit());
        // a product: 1.5 * 2.25 = 3.375 exactly; 0.1 * 0.1 rounds
        assert_eq!(q.to_f64(q.mul(q.to_fixed(1.5).unwrap(), q.to_fixed(2.25).unwrap()).unwrap()), 3.375);
        let p = q.mul(k, k).unwrap();
        let exact = q.to_f64(k) * q.to_f64(k);
        assert!((q.to_f64(p) - exact).abs() <= q.half_unit());
        // a negative product rounds to the nearest as well
        let pn = q.mul(-k, k).unwrap();
        assert!((q.to_f64(pn) + exact).abs() <= q.half_unit());
        // nothing wraps round
        assert_eq!(q.to_fixed(40000.0).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(q.to_fixed(f64::NAN).unwrap_err().code, ErrorCode::BadInput);
        let big = q.to_fixed(30000.0).unwrap();
        assert_eq!(q.add(big, big).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(q.mul(big, big).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Q::new(40, 30).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Q::new(8, 0).unwrap_err().code, ErrorCode::BadInput);
    }

    /// `steps` steps of `u'_i = c0 u_(i-1) + c1 u_i + c2 u_(i+1)` on a ring, in 64 bits and in format `q`;
    /// returns the largest difference.
    fn ring_difference(q: Q, c: [f64; 3], steps: u64) -> f64 {
        let n = 32;
        let start: Vec<f64> = numbers(9, n);
        let cf: Vec<i64> = c.iter().map(|&v| q.to_fixed(v).unwrap()).collect();
        let mut u = start.clone();
        let mut k: Vec<i64> = start.iter().map(|&v| q.to_fixed(v).unwrap()).collect();
        for _ in 0..steps {
            let (pu, pk) = (u.clone(), k.clone());
            for i in 0..n {
                let (l, r) = ((i + n - 1) % n, (i + 1) % n);
                u[i] = c[0] * pu[l] + c[1] * pu[i] + c[2] * pu[r];
                k[i] = linear_step(q, &cf, &[pk[l], pk[i], pk[r]]).unwrap();
            }
        }
        u.iter().zip(&k).map(|(a, &b)| (a - q.to_f64(b)).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn the_bound_of_a_linear_update_holds_and_is_not_idle() {
        let q = Q::new(15, 16).unwrap();
        // coefficients the format holds exactly: only the products round
        let exact = linear_step_bound(q, &[0.25, 0.5, 0.25], 1.0).unwrap();
        assert_eq!(exact.gain, 1.0);
        assert_eq!(exact.per_step, enlarged(3.0 * q.half_unit()));
        // coefficients it does not hold exactly (converted, they sum to one unit more than 1)
        let inexact = linear_step_bound(q, &[0.1, 0.8, 0.1], 1.0).unwrap();
        assert!(inexact.per_step > exact.per_step);
        for (c, bound) in [([0.25, 0.5, 0.25], exact), ([0.1, 0.8, 0.1], inexact)] {
            for steps in [1u64, 10, 200] {
                let d = ring_difference(q, c, steps);
                let b = bound.after(steps);
                assert!(d <= b, "{c:?}, {steps} steps: difference {d}, bound {b}");
                // the difference is real, and the bound is within a few hundred times of it
                assert!(d > 0.0 && b < 1000.0 * d, "{c:?}, {steps} steps: difference {d}, bound {b}");
            }
        }
        // more fractional bits, a smaller bound
        assert!(linear_step_bound(Q::new(7, 24).unwrap(), &[0.1, 0.8, 0.1], 1.0).unwrap().after(200) < inexact.after(200) / 100.0);
        // a gain above 1 grows step by step
        let growing = linear_step_bound(q, &[1.0, 1.0], 1.0).unwrap();
        assert!(growing.after(10) > 500.0 * growing.start);
    }

    #[test]
    fn the_bound_of_a_dense_network_holds_and_is_not_idle() {
        for (case, (widths, acts)) in [(vec![4usize, 8, 2], vec![ACT_RELU, ACT_NONE]), (vec![6, 12, 12, 3], vec![ACT_LEAKY_RELU, ACT_RELU, ACT_NONE])].into_iter().enumerate() {
            let mut net = network(&widths, &acts, 40 + case as u64);
            if case == 1 {
                net.clip = Some((-0.75, 0.75));
            }
            let inputs: Vec<Vec<f64>> = (0..50).map(|s| numbers(60 + s, widths[0])).collect();
            let reference = infer(&net, &inputs).unwrap();
            for q in [Q::new(15, 16).unwrap(), Q::new(7, 24).unwrap()] {
                let got = infer_fixed(&net, q, &inputs).unwrap();
                let bound = dense_bound(&net, q, 1.0).unwrap();
                let mut worst = 0.0f64;
                for (a, b) in got.iter().zip(&reference) {
                    for (x, y) in a.iter().zip(b) {
                        worst = worst.max((x - y).abs());
                    }
                }
                assert!(worst <= bound, "case {case}, {}: difference {worst}, bound {bound}", q.name());
                assert!(worst > 0.0 && bound < 1e-2 && bound < 1e5 * worst, "case {case}, {}: difference {worst}, bound {bound}", q.name());
            }
        }
    }

    #[test]
    fn an_activation_without_a_fixed_point_form_stops() {
        let net = network(&[3, 4, 4, 2], &[ACT_TANH, ACT_SIGMOID, ACT_TANH], 5);
        let q = Q::new(15, 16).unwrap();
        for e in [infer_fixed(&net, q, &[numbers(1, 3)]).unwrap_err(), dense_bound(&net, q, 1.0).unwrap_err()] {
            assert_eq!(e.code, ErrorCode::UnsupportedOp);
            assert_eq!(
                e.details.to_json(),
                "{\"ops\":[{\"count\":1,\"first_node\":\"the activation of layer 2\",\"first_node_index\":1,\"op\":\"Sigmoid\"},\
                 {\"count\":2,\"first_node\":\"the activation of layer 1\",\"first_node_index\":0,\"op\":\"Tanh\"}]}"
            );
        }
        // an input outside the format's range stops as well
        let plain = network(&[3, 2], &[ACT_NONE], 6);
        assert_eq!(infer_fixed(&plain, q, &[std::vec![1e6, 0.0, 0.0]]).unwrap_err().code, ErrorCode::BadInput);
    }
}
