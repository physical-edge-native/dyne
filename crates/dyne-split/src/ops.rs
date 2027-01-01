//! The interface of an operator of a split model: its forward and its backward computation together (issue #561).
//!
//! An operator computes a tensor from input tensors. For a split, the unit is **one element of the output** (or a
//! group of them): each element belongs to one device, and a sum that makes one number is never divided between
//! devices. So an [`Operator`] is written element by element:
//!
//! - [`Operator::reads`] says which input elements an output element needs, in the order it reads them: the edges
//!   of the coupling graph;
//! - [`Operator::forward`] computes one output element from those input elements;
//! - [`Operator::backward`] takes the gradient of the loss by one output element and gives, for every input
//!   element that output element read, the term to add to that input element's gradient. The backward pass walks
//!   the same edges the other way.
//!
//! Inputs that are constants of the model (weights) are inputs like any other: the terms a backward pass gives for
//! their elements are the gradients of the parameters.
//!
//! **The rules that make a split run equal the single run, bit for bit**
//! 1. Every operation is done through the plan's [`Format`]: `n.add`, `n.mul`, `n.exp`, never `+`, `*` or a
//!    library function on raw numbers. A sum inside `forward` adds its terms one at a time in increasing index
//!    order of the ONNX axes (for a convolution: input channel, then height, then width); [`Format::sum_products`]
//!    does that.
//! 2. `forward` and `backward` read input values only through the [`Values`] they are given, and only the elements
//!    that `reads` names. They keep no state.
//! 3. The gradient of an input element is the sum of the terms it is given, **in increasing order of the output
//!    element that gives them**, and for one output element in the order `backward` emits them; the sum starts
//!    from zero. [`backward_pass`] is that rule; no operator adds gradient terms itself.
//!
//! With these rules the result does not depend on which device holds which output element: a device computes
//! `forward` and `backward` for its own elements, sends the values other devices read and the terms for input
//! elements other devices hold, and the receiver adds them in the fixed order. [`forward_pass`] and
//! [`backward_pass`] run one operator this way for an assignment of output elements to devices and count what is
//! sent; with one device they are the single run.
//!
//! **Cost** ([`Operator::cost`]): one multiply-add counts 2, one other operation on an element 1, one of Dyne's own
//! functions (`exp`, `tanh`, `erf`, `sigmoid`) 20; forward and backward are given apart.
//!
//! [`MatMul`], [`Add`] and [`Relu`] are implemented here as the examples the other operators follow.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::format;
use std::vec;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
pub use crate::num::Format;

/// The values of an operator's inputs, element by element. `input` is the position among the operator's inputs,
/// `element` the row-major index (the last axis varies fastest).
pub trait Values {
    fn get(&self, input: usize, element: usize) -> f64;
}

/// Input tensors held whole, as slices of row-major values.
pub struct Whole<'a>(pub &'a [&'a [f64]]);

impl Values for Whole<'_> {
    fn get(&self, input: usize, element: usize) -> f64 {
        self.0[input][element]
    }
}

/// An operator, element by element. `shapes` are the shapes of its inputs, in order.
pub trait Operator {
    /// The ONNX operator type, for example `"MatMul"`.
    fn op_type(&self) -> &'static str;

    /// The shape of the output for inputs of these shapes; `E_BAD_INPUT` if they do not fit.
    fn output_shape(&self, shapes: &[&[usize]]) -> SplitResult<Vec<usize>>;

    /// Calls `visit(input, element)` for every input element that output element `out` reads, in the order
    /// `forward` reads them. An element may be visited once only.
    fn reads(&self, shapes: &[&[usize]], out: usize, visit: &mut dyn FnMut(usize, usize));

    /// Output element `out`.
    fn forward(&self, n: Format, shapes: &[&[usize]], out: usize, x: &dyn Values) -> f64;

    /// The backward computation of output element `out`: `y` is its value, `g` the gradient of the loss by it.
    /// Calls `emit(input, element, term)` for every input element `out` read, in the order of `reads`; `term` is
    /// `g` times the derivative of `out` by that element, computed in the format.
    fn backward(&self, n: Format, shapes: &[&[usize]], out: usize, y: f64, g: f64, x: &dyn Values, emit: &mut dyn FnMut(usize, usize, f64));

    /// The work of one output element: `(forward, backward)`, counting a multiply-add 2, another operation on an
    /// element 1 and one of Dyne's own functions 20.
    fn cost(&self, shapes: &[&[usize]], out: usize) -> (u64, u64);
}

fn count(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// What one pass sent between devices: `bytes[a * devices + b]` from device `a` to device `b`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traffic {
    pub devices: usize,
    pub bytes: Vec<u64>,
}

impl Traffic {
    fn new(devices: usize) -> Traffic {
        Traffic { devices, bytes: vec![0; devices * devices] }
    }

    /// All bytes sent.
    pub fn total(&self) -> u64 {
        self.bytes.iter().sum()
    }
}

fn devices_of(assignments: &[&[usize]]) -> usize {
    assignments.iter().flat_map(|a| a.iter()).max().map_or(1, |&d| d + 1)
}

fn check_assignment(what: &str, assignment: &[usize], elements: usize) -> SplitResult<()> {
    if assignment.len() != elements {
        return Err(SplitError::bad_input(what, format!("{} devices given for {elements} elements", assignment.len())));
    }
    Ok(())
}

/// Runs the forward computation of one operator: `inputs[k]` are the values of input `k` (shape `shapes[k]`),
/// `input_device[k][e]` is the device that holds element `e` of input `k`, `output_device[o]` the device that
/// computes output element `o`. Returns the output's shape and values, and what was sent: each input element
/// goes once to every other device that has an output element reading it (one value of the format).
pub fn forward_pass(
    op: &dyn Operator,
    n: Format,
    shapes: &[&[usize]],
    inputs: &[&[f64]],
    input_device: &[&[usize]],
    output_device: &[usize],
) -> SplitResult<(Vec<usize>, Vec<f64>, Traffic)> {
    let out_shape = op.output_shape(shapes)?;
    let outs = count(&out_shape);
    check_assignment("output_device", output_device, outs)?;
    for (k, shape) in shapes.iter().enumerate() {
        check_assignment(&format!("input_device[{k}]"), input_device[k], count(shape))?;
        if inputs[k].len() != count(shape) {
            return Err(SplitError::bad_input(format!("inputs[{k}]"), format!("{} values for shape {shape:?}", inputs[k].len())));
        }
    }
    let nd = devices_of(&[&[output_device], input_device].concat());
    let mut traffic = Traffic::new(nd);
    // sent[k][e]: the devices element e of input k was already sent to (a bit per device would do; a list keeps it simple)
    let mut sent: Vec<Vec<Vec<usize>>> = shapes.iter().map(|s| vec![Vec::new(); count(s)]).collect();
    let x = Whole(inputs);
    let mut y = Vec::with_capacity(outs);
    for (o, &d) in output_device.iter().enumerate() {
        op.reads(shapes, o, &mut |k, e| {
            let owner = input_device[k][e];
            if owner != d && !sent[k][e].contains(&d) {
                sent[k][e].push(d);
                traffic.bytes[owner * nd + d] += n.bytes();
            }
        });
        y.push(op.forward(n, shapes, o, &x));
    }
    Ok((out_shape, y, traffic))
}

/// Runs the backward computation of one operator: `y` are the output's values and `gy` the gradient of the loss
/// by them. Returns the gradient by every input (in the inputs' shapes) and what was sent: the device of an
/// output element sends each term to the device of the input element it is for, if that is another device (one
/// value of the format a term). Every gradient is the sum of its terms from zero, in increasing order of the
/// output element, whoever computed them.
pub fn backward_pass(
    op: &dyn Operator,
    n: Format,
    shapes: &[&[usize]],
    inputs: &[&[f64]],
    y: &[f64],
    gy: &[f64],
    input_device: &[&[usize]],
    output_device: &[usize],
) -> SplitResult<(Vec<Vec<f64>>, Traffic)> {
    let outs = count(&op.output_shape(shapes)?);
    check_assignment("output_device", output_device, outs)?;
    if y.len() != outs || gy.len() != outs {
        return Err(SplitError::bad_input("gradient", format!("{} values and {} gradients for {outs} output elements", y.len(), gy.len())));
    }
    for (k, shape) in shapes.iter().enumerate() {
        check_assignment(&format!("input_device[{k}]"), input_device[k], count(shape))?;
    }
    let nd = devices_of(&[&[output_device], input_device].concat());
    let mut traffic = Traffic::new(nd);
    let mut grads: Vec<Vec<f64>> = shapes.iter().map(|s| vec![0.0; count(s)]).collect();
    let x = Whole(inputs);
    // output elements in increasing order: each input element's terms arrive in the order of rule 3
    for (o, &d) in output_device.iter().enumerate() {
        op.backward(n, shapes, o, y[o], gy[o], &x, &mut |k, e, term| {
            let owner = input_device[k][e];
            if owner != d {
                traffic.bytes[d * nd + owner] += n.bytes();
            }
            grads[k][e] = n.add(grads[k][e], term);
        });
    }
    Ok((grads, traffic))
}

/// `MatMul` of two matrices: `out[i][j] = Σ_k a[i][k] * b[k][j]`, `k` increasing.
pub struct MatMul;

impl MatMul {
    fn dims(shapes: &[&[usize]]) -> SplitResult<(usize, usize, usize)> {
        match shapes {
            [[r, k], [k2, c]] if k == k2 => Ok((*r, *k, *c)),
            _ => Err(SplitError::bad_input("MatMul", format!("shapes {shapes:?}: two matrices whose inner sizes agree are needed"))),
        }
    }
}

impl Operator for MatMul {
    fn op_type(&self) -> &'static str {
        "MatMul"
    }
    fn output_shape(&self, shapes: &[&[usize]]) -> SplitResult<Vec<usize>> {
        let (r, _, c) = Self::dims(shapes)?;
        Ok(vec![r, c])
    }
    fn reads(&self, shapes: &[&[usize]], out: usize, visit: &mut dyn FnMut(usize, usize)) {
        let Ok((_, inner, c)) = Self::dims(shapes) else { return };
        let (i, j) = (out / c, out % c);
        for k in 0..inner {
            visit(0, i * inner + k);
            visit(1, k * c + j);
        }
    }
    fn forward(&self, n: Format, shapes: &[&[usize]], out: usize, x: &dyn Values) -> f64 {
        let Ok((_, inner, c)) = Self::dims(shapes) else { return f64::NAN };
        let (i, j) = (out / c, out % c);
        n.sum_products((0..inner).map(|k| (x.get(0, i * inner + k), x.get(1, k * c + j))))
    }
    fn backward(&self, n: Format, shapes: &[&[usize]], out: usize, _y: f64, g: f64, x: &dyn Values, emit: &mut dyn FnMut(usize, usize, f64)) {
        let Ok((_, inner, c)) = Self::dims(shapes) else { return };
        let (i, j) = (out / c, out % c);
        for k in 0..inner {
            emit(0, i * inner + k, n.mul(g, x.get(1, k * c + j)));
            emit(1, k * c + j, n.mul(g, x.get(0, i * inner + k)));
        }
    }
    fn cost(&self, shapes: &[&[usize]], _out: usize) -> (u64, u64) {
        let inner = Self::dims(shapes).map_or(0, |d| d.1) as u64;
        // forward: one multiply-add per term; backward: two products and two additions per term
        (2 * inner, 4 * inner)
    }
}

/// `Add` of two tensors of the same shape.
pub struct Add;

impl Operator for Add {
    fn op_type(&self) -> &'static str {
        "Add"
    }
    fn output_shape(&self, shapes: &[&[usize]]) -> SplitResult<Vec<usize>> {
        match shapes {
            [a, b] if a == b => Ok(a.to_vec()),
            _ => Err(SplitError::bad_input("Add", format!("shapes {shapes:?}: two tensors of the same shape are needed here"))),
        }
    }
    fn reads(&self, _shapes: &[&[usize]], out: usize, visit: &mut dyn FnMut(usize, usize)) {
        visit(0, out);
        visit(1, out);
    }
    fn forward(&self, n: Format, _shapes: &[&[usize]], out: usize, x: &dyn Values) -> f64 {
        n.add(x.get(0, out), x.get(1, out))
    }
    fn backward(&self, _n: Format, _shapes: &[&[usize]], out: usize, _y: f64, g: f64, _x: &dyn Values, emit: &mut dyn FnMut(usize, usize, f64)) {
        emit(0, out, g);
        emit(1, out, g);
    }
    fn cost(&self, _shapes: &[&[usize]], _out: usize) -> (u64, u64) {
        (1, 2)
    }
}

/// `Relu`: the element if it is positive, else zero; its derivative at zero and below is zero.
pub struct Relu;

impl Operator for Relu {
    fn op_type(&self) -> &'static str {
        "Relu"
    }
    fn output_shape(&self, shapes: &[&[usize]]) -> SplitResult<Vec<usize>> {
        match shapes {
            [a] => Ok(a.to_vec()),
            _ => Err(SplitError::bad_input("Relu", format!("{} inputs: one is needed", shapes.len()))),
        }
    }
    fn reads(&self, _shapes: &[&[usize]], out: usize, visit: &mut dyn FnMut(usize, usize)) {
        visit(0, out);
    }
    fn forward(&self, _n: Format, _shapes: &[&[usize]], out: usize, x: &dyn Values) -> f64 {
        let v = x.get(0, out);
        if v > 0.0 {
            v
        } else if v.is_nan() {
            v
        } else {
            0.0
        }
    }
    fn backward(&self, _n: Format, _shapes: &[&[usize]], out: usize, _y: f64, g: f64, x: &dyn Values, emit: &mut dyn FnMut(usize, usize, f64)) {
        emit(0, out, if x.get(0, out) > 0.0 { g } else { 0.0 });
    }
    fn cost(&self, _shapes: &[&[usize]], _out: usize) -> (u64, u64) {
        (1, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 32-bit numbers in (-1, 1), as `f64`.
    fn numbers(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                f64::from((((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32)
            })
            .collect()
    }
    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn a_matrix_product_is_the_ordered_sum_in_the_format() {
        let (a, b) = (numbers(1, 3 * 4), numbers(2, 4 * 2));
        let shapes: [&[usize]; 2] = [&[3, 4], &[4, 2]];
        let one = [vec![0usize; 12], vec![0usize; 8]];
        let (shape, y32, t) = forward_pass(&MatMul, Format::F32, &shapes, &[&a, &b], &[&one[0], &one[1]], &[0; 6]).unwrap();
        assert_eq!((shape, t.total()), (vec![3, 2], 0));
        // against the plain loop in f32
        for i in 0..3 {
            for j in 0..2 {
                let mut acc = 0.0f32;
                for k in 0..4 {
                    acc += a[i * 4 + k] as f32 * b[k * 2 + j] as f32;
                }
                assert_eq!(y32[i * 2 + j].to_bits(), f64::from(acc).to_bits());
            }
        }
        // in 64 bits the numbers differ: the format is part of the result
        let (_, y64, _) = forward_pass(&MatMul, Format::F64, &shapes, &[&a, &b], &[&one[0], &one[1]], &[0; 6]).unwrap();
        assert_ne!(bits(&y32), bits(&y64));
        assert_eq!(MatMul.cost(&shapes, 0), (8, 16));
    }

    #[test]
    fn a_split_gives_the_bits_of_one_device_forward_and_backward() {
        let (a, b) = (numbers(3, 5 * 6), numbers(4, 6 * 4));
        let shapes: [&[usize]; 2] = [&[5, 6], &[6, 4]];
        let gy = numbers(5, 20);
        for n in [Format::F32, Format::F64] {
            let one = (vec![0usize; 30], vec![0usize; 24], vec![0usize; 20]);
            let (_, y, _) = forward_pass(&MatMul, n, &shapes, &[&a, &b], &[&one.0, &one.1], &one.2).unwrap();
            let (g, t) = backward_pass(&MatMul, n, &shapes, &[&a, &b], &y, &gy, &[&one.0, &one.1], &one.2).unwrap();
            assert_eq!(t.total(), 0);
            // three devices, elements scattered
            let scatter = |seed: u64, len: usize| -> Vec<usize> { numbers(seed, len).iter().map(|v| ((v + 1.0) * 1.5) as usize % 3).collect() };
            let (da, db, dy) = (scatter(6, 30), scatter(7, 24), scatter(8, 20));
            let (_, ys, tf) = forward_pass(&MatMul, n, &shapes, &[&a, &b], &[&da, &db], &dy).unwrap();
            let (gs, tb) = backward_pass(&MatMul, n, &shapes, &[&a, &b], &ys, &gy, &[&da, &db], &dy).unwrap();
            assert_eq!(bits(&ys), bits(&y));
            assert_eq!((bits(&gs[0]), bits(&gs[1])), (bits(&g[0]), bits(&g[1])));
            // something was sent both ways, in whole values of the format
            assert!(tf.total() > 0 && tb.total() > 0);
            assert_eq!((tf.total() % n.bytes(), tb.total() % n.bytes()), (0, 0));
        }
    }

    #[test]
    fn the_backward_computation_is_the_slope_of_the_forward_one() {
        // loss = Σ c_o * out_o for the chain MatMul -> Add -> Relu, in 64 bits; central differences
        let (a, b, bias, c) = (numbers(9, 6), numbers(10, 6), numbers(11, 4), numbers(12, 4));
        let s_mm: [&[usize]; 2] = [&[2, 3], &[3, 2]];
        let s_add: [&[usize]; 2] = [&[2, 2], &[2, 2]];
        let s_relu: [&[usize]; 1] = [&[2, 2]];
        let n = Format::F64;
        let z = |k: usize| vec![0usize; k];
        let run = |a: &[f64], b: &[f64], bias: &[f64]| {
            let (_, m, _) = forward_pass(&MatMul, n, &s_mm, &[a, b], &[&z(6), &z(6)], &z(4)).unwrap();
            let (_, s, _) = forward_pass(&Add, n, &s_add, &[&m, bias], &[&z(4), &z(4)], &z(4)).unwrap();
            let (_, r, _) = forward_pass(&Relu, n, &s_relu, &[&s], &[&z(4)], &z(4)).unwrap();
            (m, s, r)
        };
        let loss = |a: &[f64], b: &[f64], bias: &[f64]| run(a, b, bias).2.iter().zip(&c).map(|(r, c)| r * c).sum::<f64>();
        let (m, s, r) = run(&a, &b, &bias);
        let (g_s, _) = backward_pass(&Relu, n, &s_relu, &[&s], &r, &c, &[&z(4)], &z(4)).unwrap();
        let (g_add, _) = backward_pass(&Add, n, &s_add, &[&m, &bias], &s, &g_s[0], &[&z(4), &z(4)], &z(4)).unwrap();
        let (g_mm, _) = backward_pass(&MatMul, n, &s_mm, &[&a, &b], &m, &g_add[0], &[&z(6), &z(6)], &z(4)).unwrap();
        let h = 1e-6;
        let slope = |which: usize, k: usize| {
            let (mut pa, mut pb, mut pc) = (a.clone(), b.clone(), bias.clone());
            let (mut qa, mut qb, mut qc) = (a.clone(), b.clone(), bias.clone());
            match which {
                0 => (pa[k] += h, qa[k] -= h),
                1 => (pb[k] += h, qb[k] -= h),
                _ => (pc[k] += h, qc[k] -= h),
            };
            (loss(&pa, &pb, &pc) - loss(&qa, &qb, &qc)) / (2.0 * h)
        };
        for k in 0..6 {
            assert!((slope(0, k) - g_mm[0][k]).abs() < 1e-8, "a[{k}]: {} against {}", slope(0, k), g_mm[0][k]);
            assert!((slope(1, k) - g_mm[1][k]).abs() < 1e-8, "b[{k}]");
        }
        for k in 0..4 {
            assert!((slope(2, k) - g_add[1][k]).abs() < 1e-8, "bias[{k}]");
        }
        // some outputs were cut by Relu and some were not, so both branches of its derivative were used
        assert!(r.iter().any(|&v| v == 0.0) && r.iter().any(|&v| v > 0.0), "{r:?}");
    }

    #[test]
    fn shapes_that_do_not_fit_stop() {
        use crate::error::ErrorCode;
        let bad: [&[usize]; 2] = [&[2, 3], &[4, 2]];
        assert_eq!(MatMul.output_shape(&bad).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Add.output_shape(&bad).unwrap_err().code, ErrorCode::BadInput);
        let ok: [&[usize]; 2] = [&[1, 2], &[2, 1]];
        let (a, b) = (vec![1.0, 2.0], vec![3.0, 4.0]);
        let e = forward_pass(&MatMul, Format::F64, &ok, &[&a, &b], &[&[0, 0], &[0, 0]], &[0, 0]).unwrap_err();
        assert_eq!(e.code, ErrorCode::BadInput);
    }
}
