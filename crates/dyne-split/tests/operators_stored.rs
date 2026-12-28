//! Weights of an operator model left in their file, against the same model held in memory (issue #561).
//!
//! `OpGraph::from_onnx_file` leaves large stored tensors where they are. Read with every tensor left there, a model
//! must give the same bits as in memory: results on one device and split, what the devices send and keep, the
//! coupling graph, and a training step. A stored weight that is reshaped, transposed, sliced and split is followed by
//! a rule instead of a list; it is compared with the same tensor given as an input and followed by a list.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use std::path::PathBuf;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::error::ErrorCode;
use dyne_split::numbers::leave_weights;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opcoupling::{coupling_graph, coupling_graph_with_blocks, Grain, Options};
use dyne_split::opgraph::{Elements, Kind, OpGraph};
use dyne_split::oprun::{infer, infer_split, sgd_step, sgd_step_split};

fn scratch(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-operators-stored-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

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

/// The same model from memory and with every stored tensor of `leave` bytes or more left in the file.
fn same(name: &str, bytes: &[u8], grain: Grain) {
    let path = scratch(&format!("{name}.onnx"), bytes);
    let held = OpGraph::from_onnx(bytes, &[]).unwrap();
    assert!(!held.leaves_weights());
    assert_eq!(OpGraph::from_onnx_file(&path, &[]).unwrap(), held, "a small model is read into memory");
    let left = OpGraph::from_onnx_file_leaving(&path, &[], Some(1)).unwrap();
    assert!(left.leaves_weights());
    assert_eq!((left.points(), left.params.len(), left.format), (held.points(), held.params.len(), held.format));
    for v in 0..held.values.len() {
        assert_eq!(left.stored(v), held.stored(v), "{name}: value {}", held.values[v].name);
    }
    let inputs: Vec<_> = held.inputs.iter().enumerate().map(|(k, &v)| input(&held.values[v].dims, 90 + k as u64, false)).collect();
    let single = infer(&held, &inputs).unwrap();
    assert!(same_bits(&infer(&left, &inputs).unwrap(), &single), "{name}: one device");
    for devices in assignments(held.points()) {
        let (a, b) = (infer_split(&left, &devices, &inputs).unwrap(), infer_split(&held, &devices, &inputs).unwrap());
        assert!(same_bits(&a.outputs, &single), "{name}: split");
        assert_eq!((a.bytes, a.memory_bytes), (b.bytes, b.memory_bytes), "{name}");
    }
    for options in [Options::new(Rational::ONE), Options { grain, ..Options::new(Rational::ONE) }] {
        assert_eq!(coupling_graph(&left, &options).unwrap(), coupling_graph(&held, &options).unwrap(), "{name}: the coupling graph");
        let (a, b) = (coupling_graph_with_blocks(&left, &options).unwrap(), coupling_graph_with_blocks(&held, &options).unwrap());
        assert_eq!(a, b, "{name}: the coupling graph with blocks");
        assert_eq!(a.expanded(&left).unwrap(), b.expanded(&held).unwrap());
    }
    // a training step brings the weights into memory
    let targets: Vec<_> = single.iter().enumerate().map(|(k, t)| input(&t.dims, 190 + k as u64, false)).collect();
    let (a, b) = (sgd_step(&left, &inputs, &targets, 0.1).unwrap(), sgd_step(&held, &inputs, &targets, 0.1).unwrap());
    assert!(a.same_bits(&b), "{name}: a training step");
    assert_eq!(a.apply(&left), b.apply(&held));
    let devices = &assignments(held.points())[1];
    assert_eq!(sgd_step_split(&left, devices, &inputs, &targets, 0.1).unwrap(), sgd_step_split(&held, devices, &inputs, &targets, 0.1).unwrap());
}

#[test]
fn a_convolutional_network() {
    same("residual", &residual(), Grain::Along { axis: 2 });
}

#[test]
fn an_encoder() {
    same("encoder", &encoder(4, false, true), Grain::Along { axis: 1 });
}

/// The weight goes through Reshape, Transpose, Slice (with a step of -2), Split and Unsqueeze before it is used.
fn moved(stored: bool) -> Vec<u8> {
    let mut nodes = vec![
        node("Reshape", &["w", "s1"], "r", &[]),
        node("Transpose", &["r"], "t", &[ints_attr("perm", &[2, 0, 1])]),
        node("Slice", &["t", "from", "to", "axes", "steps"], "c", &[]),
        node_with_outputs("Split", &["c"], &["p", "q"], &[int_attr("axis", 1)]),
        // the two dimensions left of 5 x 3 and 5 x 3 are not evenly spaced in one run: a new shape across them
        node("Reshape", &["t", "s2"], "u", &[]),
        node("Unsqueeze", &["u", "zero"], "v", &[]),
        node("Transpose", &["w"], "wt", &[]),
        node("MatMul", &["x", "p"], "a", &[]),
        node("MatMul", &["x", "q"], "b", &[]),
        node("MatMul", &["y", "v"], "d", &[]),
        node("MatMul", &["z", "wt"], "e", &[]),
    ];
    let mut constants = vec![
        int_tensor("s1", &[3], &[4, 6, 5]),
        int_tensor("from", &[2], &[4, 1]),
        int_tensor("to", &[2], &[-100, 4]),
        int_tensor("axes", &[2], &[0, 2]),
        int_tensor("steps", &[2], &[-2, 1]),
        int_tensor("s2", &[2], &[10, 12]),
        int_tensor("zero", &[1], &[0]),
    ];
    let mut inputs = vec![
        Input { name: "x", int: false, dims: &[Some(3), Some(2), Some(2)] },
        Input { name: "y", int: false, dims: &[Some(1), Some(2), Some(10)] },
        Input { name: "z", int: false, dims: &[Some(2), Some(15)] },
    ];
    if stored {
        constants.push(tensor("w", &[8, 15], &numbers(5, 120), false));
    } else {
        // every row chosen once, in order: the same tensor, followed by a list of its elements
        nodes.insert(0, node("Gather", &["given", "rows"], "w", &[]));
        constants.push(int_tensor("rows", &[8], &[0, 1, 2, 3, 4, 5, 6, 7]));
        inputs.push(Input { name: "given", int: false, dims: &[Some(8), Some(15)] });
    }
    model_with(&nodes, &constants, &inputs, &["a", "b", "d", "e"], false, 17)
}

#[test]
fn a_weight_that_is_moved_about_is_the_same_as_an_input_that_is() {
    let path = scratch("moved.onnx", &moved(true));
    let as_input = OpGraph::from_onnx(&moved(false), &[]).unwrap();
    let mut inputs: Vec<_> = [vec![3, 2, 2], vec![1, 2, 10], vec![2, 15]].iter().enumerate().map(|(k, d)| input(d, 7 + k as u64, false)).collect();
    let rest = inputs.clone();
    inputs.push(dyne_split::onnx_run::Tensor::new(dyne_split::onnx_run::Dtype::F32, vec![8, 15], numbers(5, 120).iter().map(|&v| f64::from(v as f32)).collect()).unwrap());
    assert!(as_input.values.iter().filter(|v| matches!(v.kind, Kind::View(Elements::List(_)))).count() >= 6);
    let want = infer(&as_input, &inputs).unwrap();
    for g in [OpGraph::from_onnx(&moved(true), &[]).unwrap(), OpGraph::from_onnx_file_leaving(&path, &[], Some(100)).unwrap()] {
        // at least the plainly moved ones have no list
        let even = g.values.iter().filter(|v| matches!(v.kind, Kind::View(Elements::Even(..)))).count();
        assert!(even >= 6, "{even} views without a list");
        assert!(same_bits(&infer(&g, &rest).unwrap(), &want));
    }
}

#[test]
fn a_file_is_read_without_its_weights_and_a_cut_file_stops_the_run() {
    let bytes = residual();
    let path = scratch("cut.onnx", &bytes);
    let without = leave_weights(&path, 100).unwrap();
    // all kernels and the dense layer's weights hold more than 100 bytes, but for the 4 x 3 x 1 x 1 shortcut
    let weights = 4 * (3 * 2 * 9 + 4 * 3 * 9 + 4 * 4 * 9 + 5 * 16);
    assert!(without.len() < bytes.len() - weights + 5 * 100, "{} of {} bytes", without.len(), bytes.len());
    assert_eq!(leave_weights(&path, u64::MAX).unwrap(), bytes);
    let g = OpGraph::from_onnx_file_leaving(&path, &[], Some(1)).unwrap();
    let x = [input(&[1, 2, 8, 8], 1, false)];
    infer(&g, &x).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert_eq!(infer(&g, &x).unwrap_err().code, ErrorCode::BadInput);
}

/// Long `Gather`s and `Concat`s are kept by rows and parts, short ones as lists: the same elements either way, also
/// through a second `Gather`, a `Transpose` and a `Reshape`, and the same run and split.
#[test]
fn chosen_rows_and_joined_parts_are_the_elements_they_name() {
    // x is [n, 3, 4] and k (stored) [n, 2, 4]; long: 40 rows of 5 * 4 = 800 elements a copy, 8 copies
    let picks = |count: usize, of: usize| (0..count).map(|k| ((k * k * 7 + k) % of) as i64 - if k % 5 == 0 { of as i64 } else { 0 }).collect::<Vec<i64>>();
    let build = |n: usize, copies: usize| {
        let nodes = [
            node("Concat", &["x", "k", "x"], "c", &[int_attr("axis", 1)]),
            node("Gather", &["c", "rows"], "g", &[int_attr("axis", 0)]),
            node("Gather", &["x", "rows"], "gx", &[int_attr("axis", 0)]),
            node("Gather", &["gx", "inner"], "gg", &[int_attr("axis", 1)]),
            node("Concat", &["g", "gg"], "j", &[int_attr("axis", 1)]),
            node("Transpose", &["j"], "t", &[ints_attr("perm", &[0, 2, 1])]),
            node("Reshape", &["t", "shape"], "r", &[]),
            node("MatMul", &["r", "w"], "y", &[]),
        ];
        let constants = [
            tensor("k", &[n, 2, 4], &numbers(5, n * 8), true),
            int_tensor("rows", &[n * copies], &picks(n * copies, n)),
            int_tensor("inner", &[2], &[2, -3]),
            int_tensor("shape", &[2], &[(n * copies * 4) as i64, 10]),
            tensor("w", &[10, 2], &numbers(6, 20), true),
        ];
        model(&nodes, &constants, &[n, 3, 4], true)
    };
    for (n, copies, kept) in [(2usize, 2usize, false), (40, 8, true)] {
        let g = OpGraph::from_onnx(&build(n, copies), &[]).unwrap();
        let forms = g.values.iter().filter(|v| matches!(v.kind, Kind::View(Elements::Rows { .. } | Elements::Parts { .. } | Elements::Chosen { .. }))).count();
        assert_eq!(forms > 0, kept, "{forms} views by rows or parts");
        let x = input(&[n, 3, 4], 9, true);
        let (k, w) = (numbers(5, n * 8), numbers(6, 20));
        // by hand: element (row, position 0..10, channel 0..4) of the joined tensor
        let rows: Vec<usize> = picks(n * copies, n).iter().map(|&p| p.rem_euclid(n as i64) as usize).collect();
        let at = |r: usize, p: usize, c: usize| {
            let from = rows[r];
            match p {
                0..3 => x.data[(from * 3 + p) * 4 + c],
                3..5 => k[(from * 2 + p - 3) * 4 + c],
                5..8 => x.data[(from * 3 + p - 5) * 4 + c],
                8 => x.data[(from * 3 + 2) * 4 + c],
                _ => x.data[from * 3 * 4 + c],
            }
        };
        let mut want = Vec::new();
        for r in 0..rows.len() {
            for c in 0..4 {
                for col in 0..2 {
                    want.push((0..10).fold(0.0, |sum, p| sum + at(r, p, c) * w[p * 2 + col]));
                }
            }
        }
        let got = infer(&g, &[x.clone()]).unwrap();
        assert!(got[0].data.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        let devices: Vec<usize> = (0..g.points()).map(|p| p % 3).collect();
        assert!(same_bits(&infer_split(&g, &devices, &[x]).unwrap().outputs, &got));
    }
}

/// `Max` and `Min` of stored whole numbers are computed when the model is read, exactly (GraphCast's export tests this
/// way that its edges' ends are in range); whole numbers with floating-point numbers are refused.
#[test]
fn largest_and_smallest_of_stored_whole_numbers() {
    let nodes = [
        node("Max", &["low", "i"], "a", &[]),
        node("Min", &["high", "a"], "b", &[]),
        node("Equal", &["b", "i"], "inside", &[]),
        node("Where", &["inside", "x", "zero"], "y", &[]),
    ];
    let constants = [int_tensor("low", &[], &[0]), int_tensor("high", &[1], &[4]), int_tensor("i", &[4], &[-1, 0, 4, 5]), tensor("zero", &[1], &[0.0], true)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[4], true), &[]).unwrap();
    let x = input(&[4], 2, true);
    assert_eq!(infer(&g, &[x.clone()]).unwrap()[0].data, [0.0, x.data[1], x.data[2], 0.0]);
    let mixed = OpGraph::from_onnx(&model(&[node("Max", &["i", "x"], "y", &[])], &constants, &[4], true), &[]);
    assert_eq!(mixed.unwrap_err().code, dyne_split::error::ErrorCode::BadInput);
}

/// With one unit per token a coupling holds only the sum of the weights' magnitudes. The graph names the stored numbers
/// its units read by their hash, so that a model with the signs of its weights turned, whose units and couplings are
/// the same, has another hash.
#[test]
fn a_graph_of_token_units_names_the_weights_its_units_read() {
    let build = |sign: f64| {
        let nodes = [node("MatMul", &["x", "w"], "h", &[]), node("Relu", &["h"], "r", &[]), node("MatMul", &["r", "v"], "y", &[])];
        let constants = [tensor("w", &[4, 6], &numbers(5, 24).iter().map(|x| sign * x).collect::<Vec<_>>(), false), tensor("unread", &[3], &numbers(1, 3), false), tensor("v", &[6, 2], &numbers(7, 12), false)];
        model(&nodes, &constants, &[1, 5, 4], false)
    };
    let along = Options { grain: Grain::Along { axis: 1 }, ..Options::new(Rational::ONE) };
    let graph = |bytes: &[u8]| coupling_graph(&OpGraph::from_onnx(bytes, &[]).unwrap(), &along).unwrap().graph;
    let hash = |seed, n| dyne_split::sha256::sha256_hex(&numbers(seed, n).iter().flat_map(|&x| (x as f32).to_le_bytes()).collect::<Vec<u8>>());
    let (a, b) = (graph(&build(1.0)), graph(&build(-1.0)));
    assert_eq!(a.weights().iter().map(|w| (w.count, w.sha256.clone())).collect::<Vec<_>>(), [(24, hash(5, 24)), (12, hash(7, 12))]);
    let of = dyne_split::dcg::sha256_hex;
    assert_ne!(of(&a), of(&b));
    assert_eq!(of(&a.clone().with_weights(Vec::new()).unwrap()), of(&b.clone().with_weights(Vec::new()).unwrap()));
    // left in the file or in memory: the same names
    let path = scratch("named.onnx", &build(1.0));
    let left = OpGraph::from_onnx_file_leaving(&path, &[], Some(1)).unwrap();
    assert!(left.leaves_weights());
    assert_eq!(of(&coupling_graph(&left, &along).unwrap().graph), of(&a));
    // a training step's graph names them too, and so does the graph read back from its file
    let (plain, bytes) = (OpGraph::from_onnx(&build(1.0), &[]).unwrap(), dyne_split::dcg::to_text(&a));
    let training = dyne_split::optrain::training_coupling(&plain, &along, dyne_split::train::Optimizer::Sgd).unwrap().graph;
    assert_eq!(training.weights(), a.weights());
    assert_eq!(dyne_split::dcg::from_text(&bytes).unwrap().weights(), a.weights());
}

/// Which views hold every number of a stored tensor exactly once.
#[test]
fn a_transposed_or_reshaped_weight_is_the_whole_weight() {
    let nodes = [
        node("Transpose", &["w"], "turned", &[ints_attr("perm", &[2, 0, 1])]),
        node("Reshape", &["turned", "flat"], "reshaped", &[]),
        node("Slice", &["w", "one", "three", "zero"], "cut", &[]),
        node("Expand", &["w", "twice"], "repeated", &[]),
        node("Slice", &["w", "minus", "far", "zero", "minus"], "backwards", &[]),
        node("Add", &["x", "x"], "y", &[]),
    ];
    let one = |name: &str, v: i64| int_tensor(name, &[1], &[v]);
    let constants = [
        tensor("w", &[4, 2, 3], &numbers(5, 24), false),
        int_tensor("flat", &[2], &[6, 4]),
        int_tensor("twice", &[4], &[2, 4, 2, 3]),
        one("one", 1),
        one("three", 3),
        one("zero", 0),
        one("minus", -1),
        one("far", -100),
    ];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[2], false), &[]).unwrap();
    let of = |name: &str| g.values.iter().position(|v| v.name == name).unwrap_or_else(|| panic!("no value {name}"));
    let w = of("w");
    // a transposed value has no name of its own; the reshaped one is made from it
    assert_eq!([of("w"), of("reshaped")].map(|v| g.whole_stored(v)), [Some(w), Some(w)]);
    for other in ["cut", "repeated", "backwards", "x", "y"] {
        assert_eq!(g.whole_stored(of(other)), None, "{other}");
    }
}

/// Long tensors that are joined and then turned, cut, stretched or chosen from are views without a list of their elements,
/// and hold the same numbers as the operators' definitions give.
#[test]
fn views_of_joined_tensors_need_no_list() {
    let (n, m) = (70usize, 60usize);
    let (x, k) = (numbers(1, n * m), numbers(2, n * m));
    let condition: Vec<f64> = (0..n * m).map(|e| f64::from(u8::from(e % 7 < 3))).collect();
    let raw: Vec<u8> = condition.iter().map(|&c| c as u8).collect();
    let constants = [
        raw_tensor("c", &[n, m], 9, &raw),
        raw_tensor("all", &[1, 1], 9, &[1]),
        int_tensor("start", &[2], &[-1, 3]),
        int_tensor("end", &[2], &[-1000, 1000]),
        int_tensor("axes", &[2], &[0, 1]),
        int_tensor("step", &[2], &[-1, 1]),
        int_tensor("stretched", &[3], &[2, 1, 1]),
    ];
    let nodes = [
        node("Concat", &["x", "k"], "j", &[int_attr("axis", 1)]),
        node("Transpose", &["j"], "t", &[]),
        node("Slice", &["t", "start", "end", "axes", "step"], "s", &[]),
        node("Expand", &["s", "stretched"], "e", &[]),
        node("Transpose", &["e"], "back", &[ints_attr("perm", &[2, 0, 1])]),
        node("Neg", &["back"], "y0", &[]),
        node("Where", &["c", "x", "k"], "w", &[]),
        node("Transpose", &["w"], "wt", &[]),
        node("Neg", &["wt"], "y1", &[]),
        node("Where", &["all", "k", "x"], "only", &[]),
        node("Add", &["only", "x"], "y2", &[]),
    ];
    let bytes = model_typed(&nodes, &constants, &[("x", 11, &[n, m]), ("k", 11, &[n, m])], &["y0", "y1", "y2"], true, 17);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let longest = g.values.iter().map(|v| if let Kind::View(Elements::List(list)) = &v.kind { list.len() } else { 0 }).max();
    assert_eq!(longest, Some(0));
    // rows of `j` are those of x and then of k; t[q][r] = j[r][q]; s runs through q backwards and leaves out r < 3
    let joined = |r: usize, q: usize| if q < m { x[r * m + q] } else { k[r * m + q - m] };
    let mut y0 = Vec::new();
    for r in 3..n {
        for _ in 0..2 {
            y0.extend((0..2 * m).rev().map(|q| -joined(r, q)));
        }
    }
    let y1: Vec<f64> = (0..m).flat_map(|q| (0..n).map(move |r| r * m + q)).map(|e| if condition[e] != 0.0 { -x[e] } else { -k[e] }).collect();
    let y2: Vec<f64> = (0..n * m).map(|e| k[e] + x[e]).collect();
    let given = [&x, &k].map(|v| Tensor::new(Dtype::F64, vec![n, m], v.clone()).unwrap());
    let targets: Vec<Tensor> = g.outputs.iter().map(|&v| Tensor::new(Dtype::F64, g.values[v].dims.clone(), vec![0.5; g.values[v].len()]).unwrap()).collect();
    let got = check_split(&g, &given, &targets);
    assert!(got[0].data == y0 && got[1].data == y1 && got[2].data == y2);
    // a view says which values its elements are from, not which the joined tensor has
    let roots = |name: &str| match &g.values.iter().find(|v| v.name == name).unwrap().kind {
        Kind::View(elements) => elements.roots().map(|r| g.values[r].name.clone()).collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    assert_eq!((roots("w").len(), roots("only")), (2, vec!["k".to_string()]));
}

/// Weights that do not fit on all devices together rule out every split; for a model whose units take minutes to make
/// `dyne partition` looks at this first. Counted: the weights of products, also behind a Transpose, and a table looked up in
/// the run, each once; not a weight of which only a part is read.
#[test]
fn weights_that_fit_on_no_devices_rule_out_every_split() {
    use dyne_split::opgrain::{weights_every_split_holds, weights_fit};
    let (tokens, width) = (64usize, 128usize);
    let nodes = [
        node("Gather", &["table", "ids"], "x", &[]),
        node("MatMul", &["x", "w"], "h", &[]),
        node("Transpose", &["w"], "turned", &[]),
        node("MatMul", &["h", "turned"], "i", &[]),
        node("Slice", &["v", "zero", "end", "zero"], "part", &[]),
        node("MatMul", &["i", "part"], "y", &[]),
    ];
    let constants = [
        tensor("table", &[300, width], &numbers(1, 300 * width), false),
        tensor("w", &[width, width], &numbers(2, width * width), false),
        tensor("v", &[2 * width, width], &numbers(3, 2 * width * width), false),
        int_tensor("zero", &[1], &[0]),
        int_tensor("end", &[1], &[width as i64]),
    ];
    let bytes = model_with(&nodes, &constants, &[Input { name: "ids", int: true, dims: &[Some(1), Some(tokens)] }], &["y"], false, 17);
    let graph = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let need = 4 * (300 * width + width * width) as u64;
    assert_eq!(weights_every_split_holds(&graph), need);
    weights_fit(&graph, need, 2).unwrap();
    let e = weights_fit(&graph, need - 1, 2).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleMemory);
    assert!(e.message.starts_with(&format!("{need} bytes are needed by the model's weights alone and {} are available on the 2 devices", need - 1)), "{}", e.message);
    assert!(e.to_json().contains("\"proved\":true"));
}

/// A `Where` whose stored condition is the same everywhere is one of its two sides, repeated if it is smaller, without
/// a list of elements; any other stored condition still chooses element by element.
#[test]
fn a_condition_that_is_the_same_everywhere_takes_one_side() {
    let run = |cond: [i64; 3]| {
        let nodes = [
            node("Gather", &["x", "rows"], "g", &[]),
            node("Equal", &["c", "ones"], "is_one", &[]),
            node("Where", &["is_one", "g", "small"], "h", &[]),
            node("MatMul", &["h", "w"], "y", &[]),
        ];
        let constants = [int_tensor("rows", &[3], &[2, 0, 2]), int_tensor("c", &[3, 1], &cond), int_tensor("ones", &[1], &[1]), tensor("small", &[1, 4], &numbers(4, 4), true), tensor("w", &[4, 1], &[1.0, 10.0, 100.0, 1000.0], true)];
        let g = OpGraph::from_onnx(&model(&nodes, &constants, &[3, 4], true), &[]).unwrap();
        let x = input(&[3, 4], 6, true);
        let (small, rows) = (numbers(4, 4), [2usize, 0, 2]);
        let want: Vec<f64> = (0..3).map(|r| (0..4).fold(0.0, |sum, c| sum + if cond[r] == 1 { x.data[rows[r] * 4 + c] } else { small[c] } * [1.0, 10.0, 100.0, 1000.0][c])).collect();
        assert_eq!(infer(&g, &[x]).unwrap()[0].data, want);
        let h = g.values.iter().find(|v| v.name == "h").unwrap();
        (matches!(h.kind, Kind::View(Elements::List(_))), h.dims.clone())
    };
    // (three rows of four are few: rows chosen from an input are a list here, a repeated constant is not)
    assert_eq!(run([1, 1, 1]), (true, vec![3, 4]));
    assert_eq!(run([0, 0, 0]), (false, vec![3, 4]));
    assert_eq!(run([1, 0, 1]), (true, vec![3, 4]));
}
