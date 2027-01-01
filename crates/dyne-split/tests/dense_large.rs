//! A dense layer too large for one device, from an ONNX file to a split run (issue #561).
//!
//! One layer of 1024 x 1024 weights in 32 bits is 4 MiB. Two devices of 3 MiB each may use 90 % of their memory,
//! so neither can hold the layer; the split has to cut inside it. The test goes the whole way: the ONNX bytes are
//! read without size limits (`dense::Network::from_onnx`), the coupling graph counts 4 bytes a weight
//! (`entries::dense_network_sized`), the matcher lays it on the device map (`plan::partition_graph`), and the split
//! run (`dense::infer_split` with the matcher's assignment) gives the bits of the run on one device
//! (`dense::infer`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::dense::{infer, infer_split, Network};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::dense_network_sized;
use dyne_split::error::ErrorCode;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_graph, PlanOptions, Provenance};
use dyne_split::rational::Rational;

// a small writer of the ONNX wire format
fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}
fn bytes_field(number: u64, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    varint(number << 3 | 2, &mut out);
    varint(body.len() as u64, &mut out);
    out.extend_from_slice(body);
    out
}
fn int_field(number: u64, v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(number << 3, &mut out);
    varint(v, &mut out);
    out
}
fn tensor_f32(name: &str, dims: &[u64], values: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        t.extend(int_field(1, d));
    }
    t.extend(int_field(2, 1));
    t.extend(bytes_field(8, name.as_bytes()));
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    t.extend(bytes_field(9, &raw));
    t
}
fn value_f32(name: &str, width: u64) -> Vec<u8> {
    let mut shape = bytes_field(1, &int_field(1, 1));
    shape.extend(bytes_field(1, &int_field(1, width)));
    let mut t = int_field(1, 1);
    t.extend(bytes_field(2, &shape));
    let mut v = bytes_field(1, name.as_bytes());
    v.extend(bytes_field(2, &bytes_field(1, &t)));
    v
}
/// An ONNX model of one layer `y = Relu(Gemm(x, w, b))` with `w` stored `[outputs][inputs]`, in 32-bit floats.
fn one_layer_onnx(n_in: usize, n_out: usize, w: &[f32], b: &[f32]) -> Vec<u8> {
    let mut trans_b = bytes_field(1, b"transB");
    trans_b.extend(int_field(3, 1));
    trans_b.extend(int_field(20, 2));
    let mut gemm = Vec::new();
    for i in ["x", "w", "b"] {
        gemm.extend(bytes_field(1, i.as_bytes()));
    }
    gemm.extend(bytes_field(2, b"h"));
    gemm.extend(bytes_field(3, b"layer"));
    gemm.extend(bytes_field(4, b"Gemm"));
    gemm.extend(bytes_field(5, &trans_b));
    let mut relu = bytes_field(1, b"h");
    relu.extend(bytes_field(2, b"y"));
    relu.extend(bytes_field(3, b"act"));
    relu.extend(bytes_field(4, b"Relu"));
    let mut g = bytes_field(1, &gemm);
    g.extend(bytes_field(1, &relu));
    g.extend(bytes_field(5, &tensor_f32("w", &[n_out as u64, n_in as u64], w)));
    g.extend(bytes_field(5, &tensor_f32("b", &[n_out as u64], b)));
    g.extend(bytes_field(11, &value_f32("x", n_in as u64)));
    g.extend(bytes_field(12, &value_f32("y", n_out as u64)));
    let mut m = bytes_field(7, &g);
    m.extend(bytes_field(8, &int_field(2, 17)));
    m
}
/// Deterministic 32-bit numbers in (-1, 1).
fn numbers(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32
        })
        .collect()
}

const MIB: u64 = 1024 * 1024;

fn two_devices(memory_bytes: u64) -> DeviceMapInput {
    let yaml = format!(
        "version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [a, b]\ndevices:\n  - id: a\n    class: cpu\n    memory_bytes: {memory_bytes}\n  - id: b\n    class: cpu\n    memory_bytes: {memory_bytes}\n"
    );
    DeviceMapInput::from_yaml(&yaml).unwrap()
}

#[test]
fn a_layer_of_four_mebibytes_is_split_inside_the_layer_and_runs_with_the_same_bits() {
    let n = 1024usize;
    let onnx = one_layer_onnx(n, n, &numbers(1, n * n), &numbers(2, n));
    let net = Network::from_onnx(&onnx).unwrap();
    assert_eq!(net.widths(), [n, n]);
    assert_eq!(net.bytes_per_weight(), 4);
    let rate = Rational::new(10, 1).unwrap();
    let graph = dense_network_sized(&net.widths(), &|l, i, j| net.weight(l, i, j), rate, net.bytes_per_weight()).unwrap();
    let settings = Settings { explain: false, ..Settings::default() };

    let devices = two_devices(3 * MIB);
    let p = partition_graph(&graph, &devices, &settings, &Provenance::default(), &PlanOptions::default()).unwrap();
    // both devices hold rows of the one layer, and every part is within 90 % of its device
    let assign = &p.matching.device;
    let rows_on = |d: usize| assign[n..].iter().filter(|&&x| x == d).count();
    assert!(rows_on(0) > 0 && rows_on(1) > 0, "rows per device: {} and {}", rows_on(0), rows_on(1));
    assert_eq!(rows_on(0) + rows_on(1), n);
    for part in &p.matching.parts {
        assert!(part.memory_bytes <= 3 * MIB * 9 / 10, "part {} keeps {} bytes", part.id, part.memory_bytes);
    }

    let inputs: Vec<Vec<f64>> = (0..3).map(|s| numbers(10 + s, n).iter().map(|&v| f64::from(v)).collect()).collect();
    let single = infer(&net, &inputs).unwrap();
    let split = infer_split(&net, assign, &inputs).unwrap();
    assert_eq!(split.outputs.len(), single.len());
    for (a, b) in split.outputs.iter().zip(&single) {
        assert!(a.len() == n && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    // the outputs are not trivial: Relu leaves some at zero and some positive
    let positive = single[0].iter().filter(|&&v| v > 0.0).count();
    assert!(positive > n / 8 && positive < n - n / 8, "{positive} of {n} outputs are positive");
    // what the run keeps per device agrees with the limit too
    assert!(split.memory_bytes.iter().all(|&b| b <= 3 * MIB * 9 / 10), "{:?}", split.memory_bytes);

    // devices on which even half the layer does not fit: the split stops and says that memory is the reason
    let e = partition_graph(&graph, &two_devices(2 * MIB), &settings, &Provenance::default(), &PlanOptions::default()).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleMemory);

    // counted at 8 bytes a weight the same layer does not fit the 3 MiB devices: the size of a weight matters
    let wide = dense_network_sized(&net.widths(), &|l, i, j| net.weight(l, i, j), rate, 8).unwrap();
    let e = partition_graph(&wide, &devices, &settings, &Provenance::default(), &PlanOptions::default()).unwrap_err();
    assert_eq!(e.code, ErrorCode::InfeasibleMemory);
}

/// The same network given to the split with its couplings as blocks: the same assignment as edge by edge, and
/// the plan records the hash of the graph with blocks.
#[test]
fn a_graph_with_blocks_is_split_like_the_same_graph_edge_by_edge() {
    use dyne_split::blocks::dense_blocks;
    use dyne_split::coupling::CouplingGraph;
    use dyne_split::plan::partition_graph_with_weights;
    let (n_in, n_out) = (24usize, 16usize);
    let onnx = one_layer_onnx(n_in, n_out, &numbers(3, n_in * n_out), &numbers(4, n_out));
    let net = Network::from_onnx(&onnx).unwrap();
    let rate = Rational::new(10, 1).unwrap();
    let by_edge = dense_network_sized(&net.widths(), &|l, i, j| net.weight(l, i, j), rate, net.bytes_per_weight()).unwrap();
    let blocks = dense_blocks(&net).unwrap();
    let with_blocks = CouplingGraph::with_blocks(by_edge.fields().to_vec(), by_edge.units().to_vec(), vec![], blocks).unwrap();
    let settings = Settings { explain: false, ..Settings::default() };
    let devices = two_devices(64 * MIB);
    let weight = |block: usize, row: u64, col: u64| net.weight(block, row as usize, col as usize);
    let p = partition_graph_with_weights(&with_blocks, &devices, &settings, &Provenance::default(), &PlanOptions::default(), &weight).unwrap();
    // the block's couplings carry one value of the format (4 bytes here); edge by edge the entry counts 8: compare the assignment with an edge-by-edge graph of the same bytes
    let mut same_bytes = by_edge.couplings().to_vec();
    same_bytes.iter_mut().for_each(|c| c.bytes = 4);
    let plain = CouplingGraph::new(by_edge.fields().to_vec(), by_edge.units().to_vec(), same_bytes).unwrap();
    let q = partition_graph(&plain, &devices, &settings, &Provenance::default(), &PlanOptions::default()).unwrap();
    assert_eq!(p.matching.device, q.matching.device);
    assert_eq!(p.plan.interfaces.len(), q.plan.interfaces.len());
    assert_eq!(p.plan.input.graph_sha256, dyne_split::dcg::sha256_hex(&with_blocks));
    assert_ne!(p.plan.input.graph_sha256, q.plan.input.graph_sha256);
    // other weights than the block's are refused
    let wrong = |_: usize, _: u64, _: u64| 1.0;
    let e = partition_graph_with_weights(&with_blocks, &devices, &settings, &Provenance::default(), &PlanOptions::default(), &wrong).unwrap_err();
    assert_eq!(e.code, ErrorCode::BadInput);
    // a graph without blocks goes through unchanged
    let r = partition_graph_with_weights(&plain, &devices, &settings, &Provenance::default(), &PlanOptions::default(), &wrong).unwrap();
    assert_eq!(r.plan.input.graph_sha256, q.plan.input.graph_sha256);
}
