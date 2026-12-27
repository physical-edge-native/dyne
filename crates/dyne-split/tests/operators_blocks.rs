//! A convolution's couplings held as blocks in the coupling graph of a model of operators (issue #561).
//!
//! The models are built in the tests. The check is against the edge-by-edge graph of the same model.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

mod common;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::dcg;
use dyne_split::opcoupling::{coupling_graph, coupling_graph_with_blocks, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::optrain::training_coupling_with_blocks;
use dyne_split::train::Optimizer;

fn hz() -> Rational {
    Rational::new(10, 1).unwrap()
}

#[test]
fn a_convolutional_network_as_blocks_is_the_edge_by_edge_graph_when_written_out() {
    // 1 x 8 x 8 input, two convolutions 3 x 3 with padding 1 and 4 channels, Relu, Flatten, a dense layer
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let pad = ints_attr("pads", &[1, 1, 1, 1]);
    let nodes = [
        node("Conv", &["x", "w1", "b1"], "c1", &[pad.clone()]),
        node("Relu", &["c1"], "r1", &[]),
        node("Conv", &["r1", "w2", "b2"], "c2", &[pad.clone()]),
        node("Relu", &["c2"], "r2", &[]),
        node("Flatten", &["r2"], "f", &[]),
        node("Gemm", &["f", "w3", "b3"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [w("w1", &[4, 1, 3, 3], 1), w("b1", &[4], 2), w("w2", &[4, 4, 3, 3], 3), w("b2", &[4], 4), w("w3", &[3, 256], 5), w("b3", &[3], 6)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[1, 1, 8, 8], false), &[]).unwrap();
    let edges = coupling_graph(&g, &Options::new(hz())).unwrap();
    let blocks = coupling_graph_with_blocks(&g, &Options::new(hz())).unwrap();
    // the two convolutions are two blocks; the dense layer's 3 x 256 couplings stay single
    assert_eq!(blocks.graph.blocks().len(), 2);
    assert_eq!(blocks.graph.couplings().len(), 3 * 256);
    let (first, second) = (&blocks.graph.blocks()[0], &blocks.graph.blocks()[1]);
    assert_eq!((first.src_first, first.src_count, first.dst_first, first.dst_count), (0, 64, 64, 256));
    assert_eq!((second.src_first, second.src_count, second.dst_first, second.dst_count), (64, 256, 320, 256));
    // 8 x 8 positions, 3 x 3 kernel with padding 1: (8 * 3 - 2)^2 pairs of positions per pair of channels
    assert_eq!((first.edges(), second.edges()), (4 * 22 * 22, 4 * 4 * 22 * 22));
    assert_eq!(edges.graph.couplings().len() as u128, first.edges() + second.edges() + 3 * 256);
    // units, work and memory are the same; written out, it is the edge-by-edge graph
    assert_eq!(blocks.graph.units(), edges.graph.units());
    assert_eq!(blocks.shared, edges.shared);
    let written = blocks.expanded(&g).unwrap();
    assert_eq!(written, edges.graph);
    assert_eq!(dcg::sha256_hex(&written), dcg::sha256_hex(&edges.graph));
    // the form with blocks has its own hash, and its text is a fraction of the other
    assert_ne!(dcg::sha256_hex(&blocks.graph), dcg::sha256_hex(&edges.graph));
    let (small, large) = (dcg::to_text(&blocks.graph).len(), dcg::to_text(&edges.graph).len());
    assert!(small * 3 < large, "{small} against {large}");
    assert_eq!(dcg::from_text(&dcg::to_text(&blocks.graph)).unwrap(), blocks.graph);
    // another kernel: another hash of the graph with blocks
    let mut other = constants.to_vec();
    other[2] = w("w2", &[4, 4, 3, 3], 33);
    let g2 = OpGraph::from_onnx(&model(&nodes, &other, &[1, 1, 8, 8], false), &[]).unwrap();
    assert_ne!(dcg::sha256_hex(&coupling_graph_with_blocks(&g2, &Options::new(hz())).unwrap().graph), dcg::sha256_hex(&blocks.graph));
    // a model's kernels are needed to write the blocks out: another model's are refused
    assert!(blocks.expanded(&g2).is_err());
    // the training graph keeps the blocks
    let train = training_coupling_with_blocks(&g, &Options::new(hz()), Optimizer::Adam).unwrap();
    assert_eq!(train.graph.blocks(), blocks.graph.blocks());
}

#[test]
fn a_batch_strides_and_groups_give_one_block_per_sample() {
    // 2 samples of 4 channels of 5 x 6; a convolution in 2 groups to 6 channels, kernel 2 x 3, strides 2 and 1,
    // padding 1 before the columns, dilation 2 along the columns
    let attrs = [ints_attr("strides", &[2, 1]), ints_attr("pads", &[0, 1, 0, 1]), ints_attr("dilations", &[1, 2]), int_attr("group", 2)];
    let kernel = tensor("w", &[6, 2, 2, 3], &numbers(4, 72), true);
    let g = OpGraph::from_onnx(&model(&[node("Conv", &["x", "w"], "y", &attrs)], &[kernel], &[2, 4, 5, 6], true), &[]).unwrap();
    let edges = coupling_graph(&g, &Options::new(hz())).unwrap();
    let blocks = coupling_graph_with_blocks(&g, &Options::new(hz())).unwrap();
    assert_eq!(blocks.graph.blocks().len(), 2);
    assert!(blocks.graph.couplings().is_empty());
    let b = &blocks.graph.blocks()[1];
    // the second sample's input starts after the first sample's 4 * 30 elements
    assert_eq!((b.src_first, b.src_count), (120, 120));
    assert_eq!(blocks.graph.blocks()[0].weights.sha256, b.weights.sha256);
    assert_eq!(blocks.expanded(&g).unwrap(), edges.graph);
}
