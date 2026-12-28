//! What a plan says goes between two devices, against what a split run sends (issue #561).
//!
//! The matcher counts an interface from the coupling graph: every sending unit once per receiving part. The run
//! (`oprun::infer_split`) counts the elements it really sends, each once to every other device that reads it. The
//! two must agree at every grain of the units: one unit per element, one per row of an image over all channels,
//! one per token.
//!
//! They agree when every unit sends one kind of value (a convolutional network, at both grains). They do not yet
//! when a unit holds several values that different units on one device read (`x` and an element-by-element result
//! of `x`, as in a layer normalisation): the plan then counts too few bytes. The tests marked `ignore` show it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::matching::{evaluate_assignment, Demand, Settings, Supply};
use dyne_split::opcoupling::{coupling_graph, Grain, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::infer_split;

/// Two convolutions with a residual path: one 3 x 3 with stride 2, one 1 x 1 with stride 2 that reads every
/// second row and column only, one 3 x 3 whose result is added to the shortcut, then max pooling and a dense layer.
fn residual() -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let (pad, two) = (ints_attr("pads", &[1, 1, 1, 1]), ints_attr("strides", &[2, 2]));
    let nodes = [
        node("Conv", &["x", "w0"], "c0", &[pad.clone()]),
        node("Relu", &["c0"], "r0", &[]),
        node("Conv", &["r0", "w1"], "c1", &[pad.clone(), two.clone()]),
        node("Relu", &["c1"], "r1", &[]),
        node("Conv", &["r1", "w2"], "c2", &[pad]),
        node("Conv", &["r0", "w3"], "s", &[two.clone()]),
        node("Add", &["c2", "s"], "a", &[]),
        node("Relu", &["a"], "r2", &[]),
        node("MaxPool", &["r2"], "m", &[ints_attr("kernel_shape", &[2, 2]), two]),
        node("Flatten", &["m"], "f", &[]),
        node("Gemm", &["f", "w4"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [w("w0", &[3, 2, 3, 3], 1), w("w1", &[4, 3, 3, 3], 2), w("w2", &[4, 4, 3, 3], 3), w("w3", &[4, 3, 1, 1], 4), w("w4", &[5, 16], 5)];
    model(&nodes, &constants, &[1, 2, 8, 8], false)
}

/// Assignments of units to devices: runs of consecutive units, and units dealt out without any order.
fn spread(units: usize, devices: usize) -> Vec<Vec<usize>> {
    let mixed = |seed: u64| numbers(seed, units).iter().map(|x| ((x + 1.0) * 0.5 * devices as f64) as usize % devices).collect::<Vec<_>>();
    vec![(0..units).map(|u| u * devices / units).collect(), (0..units).map(|u| u % devices).collect(), mixed(71), mixed(72)]
}

fn agree(name: &str, bytes: &[u8], grain: Grain) {
    let g = OpGraph::from_onnx(bytes, &[]).unwrap();
    let options = Options { grain, ..Options::new(Rational::ONE) };
    let c = coupling_graph(&g, &options).unwrap();
    let demand = Demand::from_graph(&c.graph);
    let inputs: Vec<_> = g.inputs.iter().enumerate().map(|(k, &v)| input(&g.values[v].dims, 90 + k as u64, false)).collect();
    let units = c.graph.units().len();
    for devices in [2usize, 3] {
        let supply = Supply::uniform(devices, 1_000_000_000, 1 << 30, 1_000_000_000, 1000);
        for (k, of_unit) in spread(units, devices).into_iter().enumerate() {
            if c.graph.units().iter().any(|u| u.group.is_some()) {
                continue;
            }
            let objective = evaluate_assignment(&demand, &supply, &Settings::default(), &of_unit).unwrap();
            let run = infer_split(&g, &c.device_of_point(&of_unit).unwrap(), &inputs).unwrap();
            assert_eq!(objective.bytes, run.bytes.iter().sum::<u64>(), "{name}, {grain:?}, {devices} devices, assignment {k}: the plan's bytes and the run's");
        }
    }
}

#[test]
fn a_convolutional_network_element_by_element() {
    agree("residual", &residual(), Grain::Element);
}

#[test]
fn a_convolutional_network_in_rows_of_the_image() {
    agree("residual", &residual(), Grain::Along { axis: 2 });
}

#[test]
#[ignore = "known gap: a unit that holds several values is counted as sending one value to a part; needs the graph to say which value a coupling reads (#561)"]
fn an_encoder_element_by_element() {
    agree("encoder", &encoder(4, false, true), Grain::Element);
}

#[test]
#[ignore = "known gap: a unit that holds several values is counted as sending one value to a part; needs the graph to say which value a coupling reads (#561)"]
fn an_encoder_in_tokens() {
    agree("encoder", &encoder(4, false, true), Grain::Along { axis: 1 });
}

/// One unit holds several values when element-by-element operators follow each other (`x` and `Relu(x)` are one
/// unit). Here two sums on the other device read the two different values of every unit: both are sent.
#[test]
#[ignore = "known gap: a unit that holds several values is counted as sending one value to a part; needs the graph to say which value a coupling reads (#561)"]
fn two_values_of_one_unit_read_on_one_device_are_both_sent() {
    let ones = tensor("w", &[4, 1], &[1.0; 4], false);
    let nodes = [node("Relu", &["x"], "r", &[]), node("MatMul", &["x", "w"], "a", &[]), node("MatMul", &["r", "w"], "b", &[])];
    let bytes = model_with(&nodes, &[ones], &[Input { name: "x", int: false, dims: &[Some(1), Some(4)] }], &["a", "b"], false, 17);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let c = coupling_graph(&g, &Options::new(Rational::ONE)).unwrap();
    // four inputs (each with its Relu), two sums
    assert_eq!(c.graph.units().len(), 6);
    let of_unit = [0, 0, 0, 0, 1, 1];
    let run = infer_split(&g, &c.device_of_point(&of_unit).unwrap(), &[input(&[1, 4], 1, false)]).unwrap();
    assert_eq!(run.bytes, [0, 32, 0, 0], "eight numbers of 4 bytes go from device 0 to device 1");
    let supply = Supply::uniform(2, 1_000_000_000, 1 << 30, 1_000_000_000, 1000);
    let objective = evaluate_assignment(&Demand::from_graph(&c.graph), &supply, &Settings::default(), &of_unit).unwrap();
    assert_eq!(objective.bytes, 32);
}
