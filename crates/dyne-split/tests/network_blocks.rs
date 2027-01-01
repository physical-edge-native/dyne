//! A dense network's coupling graph holds one block per layer (issue #561): the graph the commands write, the
//! hash the plan records, and the split, which is the split of the graph written weight by weight.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::commands::{partition, Input, PartitionSettings};
use dyne_split::dcg;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::plan::{partition_graph, PlanOptions, Provenance};
use dyne_split::rational::Rational;
use std::path::Path;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");

#[test]
fn a_networks_graph_is_blocks_and_its_split_is_the_split_weight_by_weight() {
    let input = Input::read(Path::new(MODEL)).unwrap();
    let graph = input.graph().unwrap();
    // 67 + 48 + 48 + 8 units, three layers as three blocks, no coupling written singly
    assert_eq!((graph.len(), graph.blocks().len(), graph.couplings().len()), (171, 3, 0));
    // the text is read back to the same graph, and it is small: the weights are named by their hash
    let text = dcg::to_text(&graph);
    assert_eq!(dcg::from_text(&text).unwrap(), graph);
    assert!(text.len() < 100_000, "{}", text.len());

    let devices = DeviceMapInput::from_nodes(3).unwrap();
    let settings = PartitionSettings::default();
    let part = partition(&input, &devices, &settings).unwrap();
    assert_eq!(part.plan.input.graph_sha256, dcg::sha256_hex(&graph));

    // the same network written weight by weight: another hash, the same split
    let bytes = std::fs::read(MODEL).unwrap();
    let mut m = Box::new(mlp_core::new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
    assert_eq!(m.model_load(bytes.len()), mlp_core::LOAD_OK);
    let plain = dyne_split::entries::mlp(&*m, Rational::ONE).unwrap();
    assert_ne!(dcg::sha256_hex(&plain), dcg::sha256_hex(&graph));
    let options = PlanOptions { solver: "neural".to_string(), ..PlanOptions::default() };
    let by_weight = partition_graph(&plain, &devices, &settings.matcher, &Provenance::default(), &options).unwrap();
    let owners = |p: &dyne_split::plan::PartitionPlan| p.parts.iter().map(|q| (q.id, q.device.clone(), q.units.clone())).collect::<Vec<_>>();
    assert_eq!(owners(&part.plan), owners(&by_weight.plan));
}
