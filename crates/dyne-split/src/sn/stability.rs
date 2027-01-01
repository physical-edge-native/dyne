//! The stability of a network that is applied again and again, by a certified bound of its gain (issue #561).
//!
//! When a network's output becomes its next input (`recurrent = true`), its repeated application cannot grow
//! if the network is a contraction. For a feed-forward network **without branches** whose activations have
//! slope at most 1, the product of the layers' spectral norms bounds the network's gain. This module computes an
//! upper bound of each spectral norm that is certain, not an estimate: `sqrt(‖W‖₁ × ‖W‖∞)` (largest absolute
//! column sum times largest absolute row sum), every step rounded **up** on a grid of `2^-40` in whole-number
//! arithmetic, and records it as a rational.
//!
//! - product below 1: `verified` (the small-gain argument);
//! - product 1 or more: `unverified`. That does not say the network is unstable: the bound may simply be loose.
//!
//! The method is not used for a network with residual connections, attention or normalisation, nor for an
//! activation whose slope can exceed 1: the product of norms does not bound those.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::{format, vec};

use mlp_core::{ACT_ELU, ACT_LEAKY_RELU, ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_TANH};

use crate::dense::Network;
use crate::error::{SplitError, SplitResult};
use crate::plan::Stability;
use crate::rational::Rational;
use crate::sn::model::{Local, Model, Weights};

/// The grid of the bounds: multiples of `2^-GRID_BITS`.
pub const GRID_BITS: u32 = 40;

/// The certified bounds of a network's gain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gain {
    /// An upper bound of each layer's spectral norm.
    pub layers: Vec<Rational>,
    /// An upper bound of their product.
    pub product: Rational,
}

impl Gain {
    /// Whether the bound proves a contraction.
    pub fn below_one(&self) -> bool {
        self.product < Rational::ONE
    }
}

/// `|x|` rounded up to the grid, as a count of grid steps. `None` if it does not fit.
fn up(x: f64) -> Option<u128> {
    let a = x.abs();
    if !a.is_finite() || a >= 1e15 {
        return None;
    }
    let scaled = a * (1u64 << GRID_BITS) as f64; // exact: a power of two
    let floor = scaled.floor();
    Some(floor as u128 + u128::from(floor < scaled))
}

fn isqrt_up(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) / 2;
        if y >= x {
            break;
        }
        x = y;
    }
    x + u128::from(x * x < n)
}

/// An upper bound, in grid steps, of the spectral norm of the matrix with the absolute row sums `rows` and the
/// absolute column sums `cols` (both in grid steps, rounded up).
fn norm_bound(rows: &[u128], cols: &[u128]) -> Option<u128> {
    let inf = rows.iter().copied().max().unwrap_or(0);
    let one = cols.iter().copied().max().unwrap_or(0);
    // sqrt(one * inf) in grid steps: both factors carry the grid once, and so does the root of their product
    Some(isqrt_up(one.checked_mul(inf)?))
}

fn rational(steps: u128) -> Rational {
    Rational::new(steps, 1u128 << GRID_BITS).expect("the grid is not zero")
}

/// `a × b` in grid steps, rounded up.
fn mul_up(a: u128, b: u128) -> Option<u128> {
    let p = a.checked_mul(b)?;
    Some((p >> GRID_BITS) + u128::from(p & ((1u128 << GRID_BITS) - 1) != 0))
}

/// The certified gain of a dense network, or why the method does not apply to it.
pub fn gain(net: &Network) -> Result<Gain, String> {
    let mut layers = Vec::with_capacity(net.layers.len());
    let mut product = 1u128 << GRID_BITS;
    for (k, l) in net.layers.iter().enumerate() {
        if ![ACT_NONE, ACT_TANH, ACT_RELU, ACT_SIGMOID, ACT_LEAKY_RELU, ACT_ELU].contains(&l.act) {
            return Err(format!("layer {k}: the slope of activation {} is not known to be at most 1", l.act));
        }
        let too_large = || format!("layer {k}: a weight is not finite or too large for the bound");
        let mut rows = vec![0u128; l.n_out];
        let mut cols = vec![0u128; l.n_in];
        for i in 0..l.n_out {
            for j in 0..l.n_in {
                let w = up(l.w[i * l.n_in + j]).ok_or_else(too_large)?;
                rows[i] += w;
                cols[j] += w;
            }
        }
        let b = norm_bound(&rows, &cols).ok_or_else(too_large)?;
        product = mul_up(product, b).ok_or_else(too_large)?;
        layers.push(rational(b));
    }
    Ok(Gain { layers, product: rational(product) })
}

/// The certified gain of a converted model with linear weights: the whole model is one matrix. A model with
/// network weights sums over its neighbours and feeds the place's own value past `phi`; those are branches, so
/// the method does not apply.
pub fn model_gain(model: &Model) -> Result<Gain, String> {
    let n = model.len();
    let (ci, co) = (model.values_in, model.values_out);
    let ulp = f64::EPSILON;
    let mut rows = vec![0u128; n * co];
    let mut cols = vec![0u128; n * ci];
    let too_large = || "a weight is not finite or too large for the bound".to_string();
    for i in 0..n {
        let w = match model.classical.get(&i).or(model.local.of_checked(i)) {
            Some(Weights::Linear(w)) => w,
            Some(Weights::Air(_)) => return Err("a part computes airflow, whose step is no weighted sum: no gain is worked out for it".to_string()),
            _ => return Err("the small models are networks that sum over their neighbours: the product of spectral norms does not bound a network with branches".to_string()),
        };
        // the coefficients of the place's own values: `own` plus every neighbour's own-term, with the rounding
        // of that sum added to the bound
        let mut diag = w.own.clone();
        let mut magnitude: Vec<f64> = w.own.iter().map(|v| v.abs()).collect();
        for &j in &model.neighbors[i] {
            let rel = model.places.relative(i, j);
            if let Some(t) = w.terms.iter().find(|t| t.rel.iter().zip(&rel).all(|(a, b)| a == b)) {
                for k in 0..co * ci {
                    diag[k] += t.own[k];
                    magnitude[k] += t.own[k].abs();
                    let c = up(t.neighbor[k]).ok_or_else(too_large)?;
                    rows[i * co + k / ci] += c;
                    cols[j * ci + k % ci] += c;
                }
            }
        }
        for k in 0..co * ci {
            let d = up(diag[k].abs() + (model.neighbors[i].len() + 1) as f64 * ulp * magnitude[k]).ok_or_else(too_large)?;
            rows[i * co + k / ci] += d;
            cols[i * ci + k % ci] += d;
        }
    }
    let one = norm_bound(&rows, &cols).ok_or_else(too_large)?;
    let mut product = 1u128 << GRID_BITS;
    for _ in 0..model.rounds {
        product = mul_up(product, one).ok_or_else(too_large)?;
    }
    Ok(Gain { layers: vec![rational(one); model.rounds as usize], product: rational(product) })
}

impl Local {
    fn of_checked(&self, place: usize) -> Option<&Weights> {
        match self {
            Local::Shared(w) => Some(w),
            Local::PerPlace(list) => list.get(place),
        }
    }
}

/// The stability record of a network applied repeatedly: `verified` with the method `small_gain` when the
/// certified product is below 1; otherwise `unverified`, with the product (when the method applies) or the
/// reason it does not.
pub fn record(gain: &Result<Gain, String>) -> Stability {
    match gain {
        Ok(g) => {
            let mut evidence: Vec<(String, String)> = g.layers.iter().enumerate().map(|(k, b)| (format!("layer {k}: upper bound of the spectral norm"), b.text())).collect();
            evidence.push(("gain_product".to_string(), g.product.text()));
            evidence.push(("limit (must be below)".to_string(), "1".to_string()));
            if !g.below_one() {
                evidence.push(("note".to_string(), "the bound is 1 or more: not verified, which does not mean unstable".to_string()));
            }
            Stability { status: if g.below_one() { "verified" } else { "unverified" }.to_string(), method: METHOD.to_string(), evidence }
        }
        Err(reason) => Stability { status: "unverified".to_string(), method: METHOD.to_string(), evidence: vec![("not_applicable".to_string(), reason.clone())] },
    }
}

/// The method of a record of a network applied again and again to its own output.
pub const METHOD: &str = "small_gain";

/// The name of the entry that says an unverified result was allowed when the conversion was made.
pub(crate) const ALLOWED: &str = "allowed";

/// Records in a plan that is not verified that this was allowed (`--allow-unverified`).
pub fn allow(stability: &mut Stability) {
    if stability.status != "verified" {
        stability.evidence.push((ALLOWED.to_string(), "--allow-unverified".to_string()));
    }
}

/// The method of a record about the realtime mode: nothing was shown about late values.
pub const LATE: &str = "late_values";

/// The methods of a record about the realtime mode that is `verified` ([`crate::sn::late`]): no value leaves the range of the first
/// ones; or every influence together is below 1.
pub const LATE_BOUNDED: &str = "late_values_bounded";
pub const LATE_CONTRACTION: &str = "late_values_contraction";

/// Whether a record is about the realtime mode.
pub(crate) fn is_late(said: &Stability) -> bool {
    [LATE, LATE_BOUNDED, LATE_CONTRACTION].contains(&said.method.as_str())
}

/// The record of a model that goes on from its own output in the realtime mode, where values can be late or lost. What is known of the
/// synchronous mode (`synchronous`) is kept as evidence and shows nothing for this one. `verified` only where [`crate::sn::late`] proves
/// one of its two statements about `model`, for any first values, every delay and every loss. Otherwise `unverified`, and such a plan is
/// only made when that was `allowed`.
pub fn late(synchronous: &Stability, model: &Model, allowed: bool) -> Stability {
    let mut evidence = vec![("synchronous_status".to_string(), synchronous.status.clone()), ("synchronous_method".to_string(), synchronous.method.clone())];
    evidence.extend(synchronous.evidence.iter().filter(|(k, _)| k != ALLOWED).cloned());
    let (status, method) = match super::late::claim(model) {
        Ok((claim, more)) => {
            evidence.extend(more.into_iter().map(|(k, v)| (format!("{PREFIX}{k}"), v)));
            match claim {
                super::late::Claim::Bounded => ("verified", LATE_BOUNDED),
                super::late::Claim::Contraction => ("verified", LATE_CONTRACTION),
                super::late::Claim::Nothing => ("unverified", LATE),
            }
        }
        Err(why) => {
            evidence.push((format!("{PREFIX}no bound of the influences"), why));
            ("unverified", LATE)
        }
    };
    if status == "verified" {
        // (of a network: that feeding it its own output was not examined; here it was)
        evidence.retain(|(k, _)| k != "note");
    }
    if allowed && status != "verified" {
        evidence.push((ALLOWED.to_string(), "--allow-unverified".to_string()));
    }
    Stability { status: status.to_string(), method: method.to_string(), evidence }
}

/// What the names of the evidence about the realtime mode begin with.
const PREFIX: &str = "realtime: ";

/// The record of the synchronous mode that a record holds: itself, or what [`late`] was given.
pub(crate) fn synchronous(said: &Stability) -> Stability {
    let of = |key: &str| said.evidence.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone());
    if !is_late(said) {
        return Stability { evidence: said.evidence.iter().filter(|(k, _)| k != ALLOWED).cloned().collect(), ..said.clone() };
    }
    let evidence = said.evidence.iter().filter(|(k, _)| !k.starts_with(PREFIX) && ![ALLOWED, "synchronous_status", "synchronous_method"].contains(&k.as_str())).cloned().collect();
    Stability { status: of("synchronous_status").unwrap_or_default(), method: of("synchronous_method").unwrap_or_default(), evidence }
}

/// `E_STABILITY_UNVERIFIED` for a record about the realtime mode that proves nothing, unless that is allowed.
pub(crate) fn require_late(said: &Stability, allowed: bool) -> SplitResult<()> {
    if said.status == "verified" || allowed {
        return Ok(());
    }
    let why = said.evidence.iter().filter(|(k, _)| k.starts_with(PREFIX)).map(|(k, v)| format!("{}: {v}", &k[PREFIX.len()..])).collect::<Vec<_>>().join("; ");
    Err(SplitError::stability_unverified(format!("in the realtime mode a model that reads its own output goes on with values that can be late or lost, and nothing shows that this is stable ({why}); --allow-unverified makes the plan, which says so")))
}

/// The method of the record for the synchronous mode that a record holds: its own, or that in the evidence of [`late`].
pub fn synchronous_method(said: &Stability) -> &str {
    let inner = said.evidence.iter().find(|(k, _)| k == "synchronous_method").filter(|_| is_late(said));
    inner.map_or(&said.method, |(_, m)| m)
}

/// The plan's note about a converted model in the realtime mode.
pub const LATE_NOTE: &str = "realtime mode: a value that is late or lost is replaced by the last one of the same exchange that came; the measure and the tolerance of a conversion are about the synchronous mode, and how far late values take a run from the synchronous one is measured by `dyne run` and bounded by nothing";

/// Whether a converted model may be fed its own output again and again: its stability was verified, or running it
/// unverified was allowed when it was made. `E_STABILITY_UNVERIFIED` otherwise.
pub fn repeated(stability: &Stability) -> SplitResult<()> {
    let allowed = stability.evidence.iter().any(|(k, _)| k == ALLOWED);
    if stability.status == "verified" || allowed {
        return Ok(());
    }
    Err(SplitError::stability_unverified("more than one step feeds the model its own output, and its stability was not shown: run one step (--steps 1), or convert with --recurrent (which examines it) or with --allow-unverified"))
}

/// `E_STABILITY_UNVERIFIED` for a record that is not `verified`, unless unverified results are allowed.
pub fn require(stability: &Stability, allow_unverified: bool) -> SplitResult<()> {
    if stability.status == "verified" || allow_unverified {
        return Ok(());
    }
    let reason = stability
        .evidence
        .iter()
        .find(|(k, _)| k == "gain_product" || k == "not_applicable")
        .map_or_else(|| "the gain could not be bounded".to_string(), |(k, v)| if k == "gain_product" { format!("the certified bound of the gain is {v}, which is not below 1 (this does not mean the network is unstable)") } else { v.clone() });
    Err(SplitError::stability_unverified(reason))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::Format;
    use crate::sn::model::{layer, network};

    fn scaled_identity(n: usize, s: f64, act: u32) -> crate::dense::DenseLayer {
        let mut l = layer(n, n, act);
        for i in 0..n {
            l.w[i * n + i] = s;
        }
        l
    }

    #[test]
    fn the_bound_is_certain_and_tight_for_scaled_identities() {
        let net = |s: f64| network(Format::F32, vec![scaled_identity(8, 1.0, ACT_RELU), scaled_identity(8, f64::from(s as f32), ACT_RELU)]);
        let g = gain(&net(0.8)).unwrap();
        assert_eq!(g.layers[0], Rational::ONE);
        let lo = Rational::parse("0.8").unwrap();
        let hi = Rational::parse("0.8000008").unwrap();
        assert!(g.product >= lo && g.product <= hi, "{}", g.product.text());
        assert!(g.below_one());
        let s = record(&Ok(g));
        assert_eq!((s.status.as_str(), s.method.as_str()), ("verified", "small_gain"));
        assert!(require(&s, false).is_ok());
        let g = gain(&net(1.5)).unwrap();
        assert_eq!(g.product, Rational::parse("1.5").unwrap());
        let s = record(&Ok(g));
        assert_eq!(s.status, "unverified");
        assert_eq!(require(&s, false).unwrap_err().code.as_str(), "E_STABILITY_UNVERIFIED");
        assert!(require(&s, true).is_ok());
    }

    #[test]
    fn the_bound_is_never_below_the_true_norm() {
        // [[3, 4], [0, 0]] has spectral norm 5; rows 7 and 0, columns 3 and 4: sqrt(4 * 7) = 5.29...
        let mut l = layer(2, 2, ACT_NONE);
        l.w = vec![3.0, 4.0, 0.0, 0.0];
        let g = gain(&network(Format::F64, vec![l])).unwrap();
        assert!(g.product >= Rational::from_int(5));
        assert!(g.product.to_f64() < 5.2916 && g.product.to_f64() >= 28f64.sqrt());
        // a value just above a grid point is rounded up, never down
        assert_eq!(up(1.0 + f64::EPSILON), Some((1u128 << GRID_BITS) + 1));
        assert_eq!(isqrt_up(10), 4);
        assert_eq!(isqrt_up(16), 4);
    }

    #[test]
    fn an_activation_of_unknown_slope_is_not_bounded() {
        let net = network(Format::F64, vec![scaled_identity(2, 0.5, 99)]);
        let s = record(&gain(&net));
        assert_eq!(s.status, "unverified");
        assert!(s.evidence[0].1.contains("slope"));
    }
}
