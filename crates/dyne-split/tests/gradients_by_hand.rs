//! The backward sums of a convolution and of a softmax in 32 bits against loops written here.
//!
//! The library compares its computation by blocks with one element by element, which is its own too, and a gradient with
//! a slope, which allows a tolerance. Here the gradients are worked out again by plain loops in `f32`, in the order the
//! library documents, and have to have the same bits. In another order, or with one term twice, they must not:
//! otherwise the numbers could not show it.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use common::*;
use dyne_split::num::Format;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::sgd_step;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Way {
    InOrder,
    Backwards,
    FirstTwice,
}

fn sum(mut terms: Vec<f32>, way: Way) -> f32 {
    match way {
        Way::InOrder => (),
        Way::Backwards => terms.reverse(),
        // (a number nobody uses has no term at all)
        Way::FirstTwice => terms.splice(0..0, terms.first().copied()).for_each(drop),
    }
    terms.into_iter().fold(0.0, |s, t| s + t)
}

fn narrow(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The library's gradient of every named parameter, on one device; every split has the same bits (`check_split`).
fn gradients(model: &[u8], x_dims: &[usize], names: &[&str]) -> (Vec<Vec<f32>>, Vec<f32>, Vec<f32>) {
    let g = OpGraph::from_onnx(model, &[]).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let x = input(x_dims, 31, false);
    let t = input(&g.values[g.outputs[0]].dims, 41, false);
    check_split(&g, &[x.clone()], &[t.clone()]);
    let step = sgd_step(&g, &[x.clone()], &[t.clone()], 0.05).unwrap();
    let of = |name: &str| g.params.iter().position(|&v| g.values[v].name == name).unwrap_or_else(|| panic!("no parameter {name}"));
    (names.iter().map(|n| narrow(&step.gradients[of(n)].data)).collect(), narrow(&x.data), narrow(&t.data))
}

fn compare(what: &str, got: &[f32], by_hand: impl Fn(Way) -> Vec<f32>) {
    let right = by_hand(Way::InOrder);
    for way in [Way::Backwards, Way::FirstTwice] {
        assert_ne!(bits(&by_hand(way)), bits(&right), "{what}: a sum taken {way:?} does not show");
    }
    assert_eq!(bits(got), bits(&right), "{what}");
}

/// The error the last operator gets: of the mean of the squared differences.
fn errors(y: &[f32], t: &[f32]) -> Vec<f32> {
    let n = y.len() as f32;
    y.iter().zip(t).map(|(y, t)| 2.0 * (y - t) / n).collect()
}

#[test]
fn a_convolutions_kernel_input_and_bias() {
    // 2 samples, 3 channels of 11 by 8 into 5 by a kernel of 3 by 2; strides 1 and 2, a row of padding above and below
    // and a column before. What is added to the input is a parameter: its gradient is the one of the convolution's input
    let (n, c, h, w, m, kh, kw) = (2usize, 3usize, 11usize, 8usize, 5usize, 3usize, 2usize);
    let (kernel, bias, added) = (numbers(1, m * c * kh * kw), numbers(2, m), numbers(3, n * c * h * w));
    let attrs = [ints_attr("strides", &[1, 2]), ints_attr("pads", &[1, 1, 1, 0]), ints_attr("kernel_shape", &[3, 2])];
    let nodes = [node("Add", &["x", "p"], "u", &[]), node("Conv", &["u", "k", "b"], "y", &attrs)];
    let constants = [tensor("p", &[n, c, h, w], &added, false), tensor("k", &[m, c, kh, kw], &kernel, false), tensor("b", &[m], &bias, false)];
    let (got, x, t) = gradients(&model(&nodes, &constants, &[n, c, h, w], false), &[n, c, h, w], &["k", "p", "b"]);
    let (kernel, bias, added) = (narrow(&kernel), narrow(&bias), narrow(&added));
    let u: Vec<f32> = x.iter().zip(&added).map(|(x, p)| x + p).collect();
    let (oh, ow) = (h + 2 - kh + 1, (w + 1 - kw) / 2 + 1);
    // every product of the convolution: (output, number of the kernel, number of the input), in the order of the
    // outputs and then of the kernel's numbers; a place in the padding has none
    let mut products = Vec::new();
    for at in 0..n * m * oh * ow {
        let (s, o, oy, ox) = (at / (m * oh * ow), at / (oh * ow) % m, at / ow % oh, at % ow);
        for k in 0..c * kh * kw {
            let (iy, ix) = (oy + k / kw % kh, 2 * ox + k % kw);
            if (1..=h).contains(&iy) && ix >= 1 {
                products.push((at, o * c * kh * kw + k, ((s * c + k / (kh * kw)) * h + iy - 1) * w + ix - 1));
            }
        }
    }
    let mut y = vec![0f32; n * m * oh * ow];
    products.iter().for_each(|&(at, k, i)| y[at] += kernel[k] * u[i]);
    y.iter_mut().enumerate().for_each(|(at, y)| *y += bias[at / (oh * ow) % m]);
    let e = errors(&y, &t);
    let gather = |len: usize, way: Way, of: &dyn Fn(&(usize, usize, usize)) -> (usize, f32)| {
        let mut terms = vec![Vec::new(); len];
        products.iter().map(of).for_each(|(to, term)| terms[to].push(term));
        terms.into_iter().map(|t| sum(t, way)).collect::<Vec<f32>>()
    };
    compare("the kernel", &got[0], |way| gather(kernel.len(), way, &|&(at, k, i)| (k, e[at] * u[i])));
    compare("the input", &got[1], |way| gather(u.len(), way, &|&(at, k, i)| (i, kernel[k] * e[at])));
    compare("the bias", &got[2], |way| (0..m).map(|o| sum((0..e.len()).filter(|at| at / (oh * ow) % m == o).map(|at| e[at]).collect(), way)).collect());
}

#[test]
fn a_softmaxs_input() {
    // rows of 70 numbers; what is added to the input is a parameter, as above
    let (rows, width) = (4usize, 70usize);
    let added = numbers(3, rows * width);
    let nodes = [node("Add", &["x", "p"], "u", &[]), node("Softmax", &["u"], "y", &[int_attr("axis", -1)])];
    let (got, x, t) = gradients(&model(&nodes, &[tensor("p", &[rows, width], &added, false)], &[rows, width], false), &[rows, width], &["p"]);
    let u: Vec<f32> = x.iter().zip(narrow(&added)).map(|(x, p)| x + p).collect();
    let mut y = Vec::new();
    for row in u.chunks_exact(width) {
        let largest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let powers: Vec<f32> = row.iter().map(|v| Format::F32.exp(f64::from(v - largest)) as f32).collect();
        let below = sum(powers.clone(), Way::InOrder);
        y.extend(powers.iter().map(|p| p / below));
    }
    let e = errors(&y, &t);
    // the slope of result i by input j is y[i] * ((i == j) - y[j]); one term per result, in their order
    compare("softmax", &got[0], |way| {
        (0..rows * width)
            .map(|at| {
                let (first, j) = (at / width * width, at % width);
                sum((0..width).map(|i| e[first + i] * (y[first + i] * (if i == j { 1.0 } else { 0.0 } - y[at]))).collect(), way)
            })
            .collect()
    });
}
