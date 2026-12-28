//! What a plan says about the numbers of a dense network from a `.dynm` file (issue #561): the format its parts
//! compute in, and the bytes its weights take. `mlp-core` computes in 64 bits whatever the file holds, and the file's
//! flag says whether a weight is stored in 32 or 64 bits.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::commands::{partition, Input, PartitionSettings};
use dyne_split::dense::Network;
use dyne_split::device_map::DeviceMapInput;

/// A network of 3 inputs, 4 rows with tanh and 2 rows, as a file. `narrow`: weights stored in 32 bits (flag bit 0).
fn file(narrow: bool, weight: impl Fn(usize) -> f64) -> Vec<u8> {
    let count = 4 * 4 + 2 * 4 + 2;
    let mut b = b"DYNM".to_vec();
    b.extend(1u16.to_le_bytes());
    b.extend(u16::from(narrow).to_le_bytes());
    for v in [3u32, 2, count as u32, 0, 1, 3, 4, mlp_core::ACT_TANH, 1, 4, 2, mlp_core::ACT_NONE] {
        b.extend(v.to_le_bytes());
    }
    for k in 0..count {
        if narrow {
            b.extend((weight(k) as f32).to_le_bytes());
        } else {
            b.extend(weight(k).to_le_bytes());
        }
    }
    b
}

#[test]
fn the_plan_names_the_format_the_run_computes_in() {
    let quarters = |k: usize| (k % 7) as f64 * 0.25 - 0.75; // every one is a 32-bit number as well
    let thirds = |k: usize| (k % 7) as f64 / 3.0 - 1.0;
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let settings = PartitionSettings::default();
    for (what, bytes, weight_bytes) in [
        ("64-bit weights that fit 32 bits", file(false, quarters), 8),
        ("64-bit weights", file(false, thirds), 8),
        ("weights stored in 32 bits", file(true, thirds), 4),
    ] {
        let net = Network::from_mlp(&load(&bytes)).unwrap();
        assert_eq!(net.bytes_per_weight(), weight_bytes, "{what}");
        for task in ["infer", "train"] {
            let settings = PartitionSettings { task: task.to_string(), ..settings.clone() };
            let part = partition(&Input::Network { bytes: bytes.clone() }, &devices, &settings).unwrap();
            assert!(part.plan.parts.iter().all(|p| p.target.1 == "f64"), "{what}, {task}: {:?}", part.plan.parts.iter().map(|p| p.target.clone()).collect::<Vec<_>>());
        }
        // the sums are formed in 64 bits: the outputs are not 32-bit numbers
        let y = dyne_split::dense::infer(&net, &[vec![0.3, -0.7, 0.1]]).unwrap();
        assert!(y[0].iter().any(|&v| f64::from(v as f32) != v), "{what}: {y:?}");
    }
}

fn load(bytes: &[u8]) -> Box<mlp_core::Mlp> {
    let mut m = Box::new(mlp_core::new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(bytes);
    assert_eq!(m.model_load(bytes.len()), mlp_core::LOAD_OK);
    m
}
