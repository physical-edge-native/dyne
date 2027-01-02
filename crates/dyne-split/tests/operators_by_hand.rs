//! Convolution, attention and scattered additions in 32 bits against loops written here (issue #659).
//!
//! The run of an operator model on one device and its split run are the same code, so that comparing one with the
//! other does not show a changed order of a sum or a term that is counted twice. Here every result is worked out again
//! by plain loops in `f32`, in the order the library documents, and has to have the same bits. The sums have more than
//! 64 terms, the length up to which the library works in one piece, and the operators follow one another as in a
//! real model. Each loop is also run with the sum in the other order, or with one term twice, which must not agree:
//! otherwise the numbers could not show it.
//!
//! Of the library only `exp` is used, one number at a time.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use common::*;
use dyne_split::num::Format;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::sgd_step;

/// How a sum is added up.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Way {
    /// From zero, one term after the other.
    InOrder,
    Backwards,
    FirstTwice,
}

const WRONG: [Way; 2] = [Way::Backwards, Way::FirstTwice];

fn sum(start: f32, terms: impl Iterator<Item = f32>, way: Way) -> f32 {
    let mut terms: Vec<f32> = terms.collect();
    match way {
        Way::InOrder => (),
        Way::Backwards => terms.reverse(),
        Way::FirstTwice => terms.insert(0, terms[0]),
    }
    terms.into_iter().fold(start, |s, t| s + t)
}

fn narrow(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The matrix product of `a` (`n` by `inner`) and `b` (`inner` by `m`).
fn product(a: &[f32], b: &[f32], n: usize, inner: usize, m: usize, way: Way) -> Vec<f32> {
    (0..n * m).map(|at| sum(0.0, (0..inner).map(|k| a[at / m * inner + k] * b[k * m + at % m]), way)).collect()
}

/// The library's result on one device and on every split of `check_split` against `by_hand`.
fn check(what: &str, model: &[u8], x_dims: &[usize], by_hand: impl Fn(&[f32], Way) -> Vec<f32>) {
    let g = OpGraph::from_onnx(model, &[]).unwrap_or_else(|e| panic!("{what}: {}", e.to_json()));
    let x = input(x_dims, 31, false);
    let target = input(&g.values[g.outputs[0]].dims, 41, false);
    let y = narrow(&check_split(&g, &[x.clone()], &[target])[0].data);
    let x = narrow(&x.data);
    assert_eq!(bits(&y), bits(&by_hand(&x, Way::InOrder)), "{what}");
    for way in WRONG {
        assert_ne!(bits(&y), bits(&by_hand(&x, way)), "{what}: a sum taken {way:?} does not show");
    }
}

#[test]
fn a_convolution_of_many_products() {
    // 7 channels into 3 and a kernel of 4 by 3: 84 products; strides 2 and 1, one row and one column of padding before
    let (n, c, h, w, m, kh, kw) = (2usize, 7usize, 9usize, 6usize, 3usize, 4usize, 3usize);
    let weights = numbers(1, m * c * kh * kw);
    let bias = numbers(2, m);
    let attrs = [ints_attr("strides", &[2, 1]), ints_attr("pads", &[1, 1, 0, 0]), ints_attr("kernel_shape", &[4, 3])];
    let model = model(&[node("Conv", &["x", "w", "b"], "y", &attrs)], &[tensor("w", &[m, c, kh, kw], &weights, false), tensor("b", &[m], &bias, false)], &[n, c, h, w], false);
    let (weights, bias) = (narrow(&weights), narrow(&bias));
    check("convolution", &model, &[n, c, h, w], |x, way| {
        let (oh, ow) = ((h + 1 - kh) / 2 + 1, w + 1 - kw + 1);
        let mut y = Vec::new();
        for at in 0..n * m * oh * ow {
            let (s, o, oy, ox) = (at / (m * oh * ow), at / (oh * ow) % m, at / ow % oh, at % ow);
            let mut terms = Vec::new();
            for k in 0..c * kh * kw {
                let (ch, ky, kx) = (k / (kh * kw), k / kw % kh, k % kw);
                // a place in the padding is skipped
                if oy * 2 + ky >= 1 && ox + kx >= 1 {
                    let (iy, ix) = (oy * 2 + ky - 1, ox + kx - 1);
                    terms.push(weights[o * c * kh * kw + k] * x[((s * c + ch) * h + iy) * w + ix]);
                }
            }
            y.push(sum(0.0, terms.into_iter(), way) + bias[o]);
        }
        y
    });
}

#[test]
fn an_attention_over_many_tokens() {
    // 70 tokens of 5 numbers: queries, keys and values of 4; every row of scores has 70 numbers
    let (tokens, width, inner) = (70usize, 5usize, 4usize);
    let w: Vec<Vec<f64>> = (1..4).map(|seed| numbers(seed, width * inner)).collect();
    let nodes = [
        node("MatMul", &["x", "wq"], "q", &[]),
        node("MatMul", &["x", "wk"], "k", &[]),
        node("MatMul", &["x", "wv"], "v", &[]),
        node("Transpose", &["k"], "kt", &[ints_attr("perm", &[1, 0])]),
        node("MatMul", &["q", "kt"], "s", &[]),
        node("Softmax", &["s"], "a", &[int_attr("axis", -1)]),
        node("MatMul", &["a", "v"], "y", &[]),
    ];
    let constants: Vec<Vec<u8>> = ["wq", "wk", "wv"].iter().zip(&w).map(|(name, w)| tensor(name, &[width, inner], w, false)).collect();
    let w: Vec<Vec<f32>> = w.iter().map(|w| narrow(w)).collect();
    let exp = |x: f32| Format::F32.exp(f64::from(x)) as f32;
    // in turn: the sum below the softmax's fraction bar, and the sum over the values
    for softmax in [true, false] {
        check(if softmax { "attention, the softmax" } else { "attention, the values" }, &model(&nodes, &constants, &[tokens, width], false), &[tokens, width], |x, way| {
            let of = |here: bool| if here { way } else { Way::InOrder };
            let [q, k, v] = [0, 1, 2].map(|i| product(x, &w[i], tokens, width, inner, Way::InOrder));
            let mut rows = Vec::new();
            for i in 0..tokens {
                let scores: Vec<f32> = (0..tokens).map(|j| sum(0.0, (0..inner).map(|c| q[i * inner + c] * k[j * inner + c]), Way::InOrder)).collect();
                let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let powers: Vec<f32> = scores.iter().map(|s| exp(s - largest)).collect();
                let below = sum(0.0, powers.iter().copied(), of(softmax));
                rows.extend(powers.iter().map(|p| p / below));
            }
            product(&rows, &v, tokens, tokens, inner, of(!softmax))
        });
    }
}

#[test]
fn messages_scattered_onto_places() {
    // 200 edges between 5 places: each takes the 4 numbers of its source times a matrix, and adds them at its end
    let (places, width, out, edges) = (5usize, 4usize, 3usize, 200usize);
    let pick = |seed: u64| -> Vec<i64> { numbers(seed, edges).iter().map(|v| ((v + 1.0) * 0.5 * places as f64) as i64).collect() };
    let (from, to) = (pick(5), pick(6));
    let (w, own) = (numbers(7, width * out), numbers(8, places * out));
    let nodes = [
        node("Gather", &["x", "from"], "e", &[int_attr("axis", 0)]),
        node("MatMul", &["e", "w"], "m", &[]),
        node("ScatterND", &["own", "to", "m"], "y", &[str_attr("reduction", "add")]),
    ];
    let constants = [int_tensor("from", &[edges], &from), int_tensor("to", &[edges, 1], &to), tensor("w", &[width, out], &w, false), tensor("own", &[places, out], &own, false)];
    let (w, own) = (narrow(&w), narrow(&own));
    check("scattered additions", &model(&nodes, &constants, &[places, width], false), &[places, width], |x, way| {
        let sent = product(&from.iter().flat_map(|&p| x[p as usize * width..][..width].to_vec()).collect::<Vec<_>>(), &w, edges, width, out, Way::InOrder);
        // the place's own number, then its edges by their number
        (0..places * out).map(|at| sum(own[at], (0..edges).filter(|&e| to[e] as usize == at / out).map(|e| sent[e * out + at % out]), way)).collect()
    });
}

/// The gradient of a matrix that 90 rows are multiplied with: one term per row, in the order of the rows.
#[test]
fn the_gradient_of_a_matrix_that_many_rows_use() {
    let (rows, width, out) = (90usize, 4usize, 3usize);
    let w = numbers(9, width * out);
    let bytes = model(&[node("MatMul", &["x", "w"], "y", &[])], &[tensor("w", &[width, out], &w, false)], &[rows, width], false);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let (x, t) = (input(&[rows, width], 31, false), input(&[rows, out], 41, false));
    check_split(&g, &[x.clone()], &[t.clone()]);
    let step = sgd_step(&g, &[x.clone()], &[t.clone()], 0.05).unwrap();
    let (x, t, w) = (narrow(&x.data), narrow(&t.data), narrow(&w));
    // the mean of the squared errors over all outputs
    let error: Vec<f32> = product(&x, &w, rows, width, out, Way::InOrder).iter().zip(&t).map(|(y, t)| 2.0 * (y - t) / (rows * out) as f32).collect();
    let gradient = |way: Way| -> Vec<f32> { (0..width * out).map(|at| sum(0.0, (0..rows).map(|r| error[r * out + at % out] * x[r * width + at / out]), way)).collect() };
    assert_eq!(bits(&narrow(&step.gradients[0].data)), bits(&gradient(Way::InOrder)));
    for way in WRONG {
        assert_ne!(bits(&gradient(way)), bits(&gradient(Way::InOrder)), "{way:?} does not show");
    }
    let updated: Vec<f32> = w.iter().zip(gradient(Way::InOrder)).map(|(w, g)| w - 0.05 * g).collect();
    assert_eq!(bits(&narrow(&step.updated[0].data)), bits(&updated));
}
