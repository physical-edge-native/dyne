//! `prune_zero_weights` for dense couplings held as blocks: one bit per weight says which pairs are coupled
//! (issue #561).
//!
//! The expected values are computed here from the weights alone: the pairs with a weight that is not zero, the
//! distinct values that cross between two parts, and the rows' sums without the zero terms.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use std::collections::BTreeSet;
use std::path::PathBuf;

use common::{model, node, numbers, tensor};
use dyne_split::commands::{self, Input, PartitionSettings, RunSettings};
use dyne_split::dense_stream::{self, DenseStream, Limits, Sends};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::ErrorCode;
use dyne_split::matching::Settings;
use dyne_split::plan::{PlanOptions, Provenance};
use dyne_split::rational::Rational;

/// Dense layers without bias or activation, `w[l][row][column]`: about one weight in `one_in` is kept, the others are
/// exactly zero (some of them negative zeros).
struct Sparse {
    widths: Vec<usize>,
    w: Vec<Vec<Vec<f64>>>,
}

impl Sparse {
    fn new(widths: &[usize], one_in: usize) -> Sparse {
        let w = (1..widths.len())
            .map(|l| {
                let (rows, cols) = (widths[l], widths[l - 1]);
                let v = numbers(l as u64, rows * cols);
                let keep = |r: usize, c: usize| (r * 31 + c * 17 + l) % one_in == 0 && (r / 5 + c / 7) % 3 != 1;
                let zero = |r: usize, c: usize| if (r + c) % 4 == 0 { -0.0 } else { 0.0 };
                (0..rows).map(|r| (0..cols).map(|c| if keep(r, c) { f64::from(v[r * cols + c] as f32) } else { zero(r, c) }).collect()).collect()
            })
            .collect();
        Sparse { widths: widths.to_vec(), w }
    }

    fn write(&self, name: &str) -> PathBuf {
        let (mut nodes, mut constants, mut cur) = (Vec::new(), Vec::new(), "x".to_string());
        for (l, w) in self.w.iter().enumerate() {
            let (rows, cols) = (w.len(), w[0].len());
            // ONNX's MatMul holds a column per output
            let by_column: Vec<f64> = (0..cols).flat_map(|c| (0..rows).map(move |r| w[r][c])).collect();
            constants.push(tensor(&format!("w{l}"), &[cols, rows], &by_column, false));
            let next = if l + 1 == self.w.len() { "y".to_string() } else { format!("h{l}") };
            nodes.push(node("MatMul", &[&cur, &format!("w{l}")], &next, &[]));
            cur = next;
        }
        let path = std::env::temp_dir().join(format!("dyne-pruned-{}-{name}.onnx", std::process::id()));
        std::fs::write(&path, model(&nodes, &constants, &[1, self.widths[0]], false)).unwrap();
        path
    }

    /// The number of the first unit of level `l`.
    fn first(&self, l: usize) -> usize {
        self.widths[..l].iter().sum()
    }

    /// The pairs (sender, receiver) with a weight that is not zero.
    fn pairs(&self) -> BTreeSet<(u64, u64)> {
        let of = |l: usize| self.w[l].iter().enumerate().flat_map(move |(r, row)| row.iter().enumerate().filter(|x| *x.1 != 0.0).map(move |(c, _)| ((self.first(l) + c) as u64, (self.first(l + 1) + r) as u64)));
        (0..self.w.len()).flat_map(of).collect()
    }

    /// Bytes from part `a` to part `b` per inference: every sender once, 4 bytes.
    fn sent(&self, part: &[usize], a: usize, b: usize) -> u64 {
        4 * self.pairs().iter().filter(|&&(s, r)| part[s as usize] == a && part[r as usize] == b).map(|p| p.0).collect::<BTreeSet<_>>().len() as u64
    }

    /// The outputs without the zero terms, in 32 bits.
    fn run(&self, x: &[f64]) -> Vec<f64> {
        let mut below: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        for w in &self.w {
            below = w.iter().map(|row| row.iter().zip(&below).filter(|(w, _)| **w != 0.0).fold(0.0f32, |sum, (&w, &v)| sum + w as f32 * v)).collect();
        }
        below.into_iter().map(f64::from).collect()
    }
}

fn pruned(path: &std::path::Path) -> DenseStream {
    DenseStream { prune_zero_weights: true, ..DenseStream::from_onnx_file(path).unwrap() }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_pruned_block_couples_the_pairs_whose_weight_is_not_zero() {
    let m = Sparse::new(&[70, 40, 9], 3);
    let path = m.write("pairs");
    let whole = DenseStream::from_onnx_file(&path).unwrap().analyse(Rational::ONE, &Limits::default()).unwrap().graph;
    let g = pruned(&path).analyse(Rational::ONE, &Limits::default()).unwrap().graph;
    let pairs = m.pairs();
    let of_blocks: BTreeSet<(u64, u64)> = (0..119).flat_map(|s| (0..119).map(move |r| (s, r))).filter(|&(s, r)| g.blocks().iter().any(|b| b.covers(s, r))).collect();
    assert_eq!(of_blocks, pairs);
    assert_eq!(g.blocks().iter().map(|b| b.edges()).sum::<u128>(), pairs.len() as u128);
    assert_eq!(whole.blocks().iter().map(|b| b.edges()).sum::<u128>(), 70 * 40 + 40 * 9);
    // written out: the same pairs
    let net = DenseStream::from_onnx_file(&path).unwrap().to_network().unwrap();
    let weight = |b: usize, r: u64, c: u64| net.weight(b, r as usize, c as usize);
    assert_eq!(dyne_split::blocks::expand(&g, &weight).unwrap().couplings().iter().map(|c| (c.src, c.dst)).collect::<BTreeSet<_>>(), pairs);
    // the network held in memory gives the same graph; the graph with all pairs has another hash
    let hash = dyne_split::dcg::sha256_hex;
    assert_eq!(hash(&dyne_split::blocks::dense_graph_with(&net, Rational::ONE, true).unwrap()), hash(&g));
    assert_ne!(hash(&whole), hash(&g));
    // what crosses a cut, for some assignments
    for k in 1..5usize {
        let part: Vec<usize> = (0..119).map(|u| u * k % 7 % 3).collect();
        let mut counted = std::collections::BTreeMap::new();
        g.blocks().iter().flat_map(|b| b.cut(&|u| part[u as usize])).for_each(|(p, n)| *counted.entry(p).or_insert(0) += 4 * n);
        for (a, b) in (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).filter(|(a, b)| a != b) {
            assert_eq!(counted.get(&(a, b)).copied().unwrap_or(0), m.sent(&part, a, b));
        }
    }
    // the file holds the table; a table of another shape or with another number of marks is refused
    let text = dyne_split::dcg::to_text(&g);
    let back = dyne_split::dcg::from_text(&text).unwrap();
    assert_eq!(back.blocks(), g.blocks());
    assert_eq!(hash(&back), hash(&g));
    let at = text.find("\"marks\":\"").unwrap() + 9;
    for bad in [format!("{}{}", &text[..at], &text[at + 16..]), text.replacen("\"nonzero\":{\"count\":", "\"nonzero\":{\"count\":1", 1)] {
        assert!(dyne_split::dcg::from_text(&bad).is_err());
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_pruned_run_does_not_read_what_a_zero_weight_would_multiply() {
    let m = Sparse::new(&[70, 40, 9], 5);
    let path = m.write("run");
    let (net, all) = (pruned(&path), DenseStream::from_onnx_file(&path).unwrap());
    let mut x: Vec<f64> = numbers(8, 70).iter().map(|&v| f64::from(v as f32)).collect();
    let limits = Limits { memory_bytes: 4096, ..Limits::default() };
    assert_eq!(bits(&dense_stream::infer(&net, &[x.clone()], &limits).unwrap()[0]), bits(&m.run(&x)));
    // an input that is not finite reaches only the rows with a weight for it
    x[3] = f64::INFINITY;
    let got = dense_stream::infer(&net, &[x.clone()], &limits).unwrap();
    assert!(got[0].iter().any(|v| v.is_finite()));
    assert!(dense_stream::infer(&all, &[x.clone()], &limits).unwrap()[0].iter().all(|v| v.is_nan()));
    for k in 1..4usize {
        let part: Vec<usize> = (0..119).map(|u| u * k % 5 % 3).collect();
        let split = dense_stream::infer_split(&net, &part, &[x.clone()], &limits).unwrap();
        assert_eq!(bits(&split.outputs[0]), bits(&got[0]));
        for (a, b) in (0..3).flat_map(|a| (0..3).map(move |b| (a, b))).filter(|(a, b)| a != b) {
            assert_eq!(split.bytes[a * split.devices + b], m.sent(&part, a, b));
        }
        // of every message the first value is left out: a row of the device that gets it reads it
        let sends = Sends::of(&net, &part, &limits).unwrap();
        for (l, m) in sends.0.iter().enumerate().flat_map(|(l, of)| (0..of.len()).map(move |m| (l, m))) {
            let mut fewer = sends.clone();
            fewer.0[l][m].2[0].0 += 1;
            let e = dense_stream::infer_with_sends(&net, &part, &fewer, &[x.clone()], &limits).unwrap_err();
            assert!(e.message.contains(&format!("of layer {l} reads value {} ", sends.0[l][m].2[0].0)), "{}", e.message);
        }
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn above_the_edge_limit_the_plan_counts_the_rows_that_are_read() {
    let m = Sparse::new(&[90, 80, 60, 20], 6);
    let path = m.write("runs");
    let net = pruned(&path);
    let limits = Limits { edge_limit: 100, runs_per_layer: 7, ..Limits::default() };
    let analysed = net.analyse(Rational::ONE, &limits).unwrap();
    assert!(analysed.coarse);
    for devices in [2, 3] {
        let map = DeviceMapInput::from_nodes(devices).unwrap();
        let p = dense_stream::partition(&net, &analysed, &map, &Settings { explain: false, ..Settings::default() }, &Provenance::default(), &PlanOptions::default()).unwrap();
        dense_stream::verify_plan(&analysed.graph, &p.plan).unwrap();
        let part = p.plan.part_of_units(net.units()).unwrap();
        for i in &p.plan.interfaces {
            assert_eq!((i.exchange.bytes_a_to_b, i.exchange.bytes_b_to_a), (m.sent(&part, i.a, i.b), m.sent(&part, i.b, i.a)));
            // a run of rows is less than all of its rows here
            assert_eq!(i.variables, (m.sent(&part, i.a, i.b) + m.sent(&part, i.b, i.a)) / 4);
        }
        let crossing: u64 = (0..devices).flat_map(|a| (0..devices).map(move |b| (a, b))).filter(|(a, b)| a != b).map(|(a, b)| m.sent(&part, a, b)).sum();
        assert_eq!(crossing, p.plan.interfaces.iter().map(|i| i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a).sum::<u64>());
        assert!(crossing > 0);
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_table_above_the_memory_limit_is_refused() {
    let m = Sparse::new(&[70, 40, 9], 3);
    let path = m.write("limit");
    let net = pruned(&path);
    // two words of 64 bits for each of 40 rows, one for each of 9
    let bytes = 8 * (2 * 40 + 9);
    let limits = |memory_bytes| Limits { memory_bytes, ..Limits::default() };
    assert!(net.analyse(Rational::ONE, &limits(bytes)).is_ok());
    let e = net.analyse(Rational::ONE, &limits(bytes - 1)).unwrap_err();
    assert_eq!(e.code, ErrorCode::BadInput);
    assert!(e.message.contains("prune_zero_weights"), "{}", e.message);
    // without the setting there is no table
    assert!(DenseStream::from_onnx_file(&path).unwrap().analyse(Rational::ONE, &limits(bytes - 1)).is_ok());
    std::fs::remove_file(&path).unwrap();
}

/// A .dynm file (version 1, 32-bit weights, no activation) of the same layers.
fn dynm(m: &Sparse) -> Vec<u8> {
    let mut b = b"DYNM".to_vec();
    [1u16, 1].iter().for_each(|v| b.extend(v.to_le_bytes()));
    let count: usize = m.w.iter().map(|w| w.len() * (w[0].len() + 1)).sum();
    [m.widths[0] as u32, m.w.len() as u32, count as u32, 0].iter().for_each(|v| b.extend(v.to_le_bytes()));
    m.w.iter().for_each(|w| [1u32, w[0].len() as u32, w.len() as u32, mlp_core::ACT_NONE].iter().for_each(|v| b.extend(v.to_le_bytes())));
    for w in &m.w {
        w.iter().flatten().for_each(|&v| b.extend((v as f32).to_le_bytes()));
        w.iter().for_each(|_| b.extend(0f32.to_le_bytes()));
    }
    b
}

#[test]
fn the_command_prunes_when_it_is_told_to_and_the_run_goes_by_the_plan() {
    let m = Sparse::new(&[30, 24, 8], 3);
    let onnx = m.write("command");
    let map = DeviceMapInput::from_nodes(2).unwrap();
    for input in [Input::read(&onnx).unwrap(), Input::Network { bytes: dynm(&m) }] {
        let mut settings = PartitionSettings::default();
        settings.set("prune_zero_weights", "true").unwrap();
        assert_eq!(settings.set("prune_zero_weights", "true").unwrap_err().code, ErrorCode::BadInput);
        let hashes: Vec<String> = [PartitionSettings::default(), settings]
            .iter()
            .map(|s| {
                let p = commands::partition(&input, &map, s).unwrap();
                let out = std::env::temp_dir().join(format!("dyne-pruned-{}-out", std::process::id()));
                let _ = std::fs::remove_dir_all(&out);
                commands::write_output(&out, &input, &map, &p).unwrap();
                commands::verify(&out).unwrap();
                let report = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
                assert_eq!(report.equal_to_single, Some(true));
                for i in &p.plan.interfaces {
                    // a direction may be sent in several messages
                    let measured = |from: usize| report.measured.iter().filter(|m| (m.0, m.1) == (i.id, from)).map(|m| m.3).sum::<u64>();
                    assert_eq!((measured(i.a), measured(i.b)), (i.exchange.bytes_a_to_b, i.exchange.bytes_b_to_a));
                }
                if s.prune_zero_weights {
                    let part = p.plan.part_of_units(62).unwrap();
                    let width = if matches!(input, Input::Network { .. }) { 2 } else { 1 }; // mlp-core computes in 64 bits
                    let i = &p.plan.interfaces[0];
                    assert_eq!((i.exchange.bytes_a_to_b, i.exchange.bytes_b_to_a), (width * m.sent(&part, 0, 1), width * m.sent(&part, 1, 0)));
                }
                std::fs::remove_dir_all(&out).unwrap();
                assert_eq!(p.plan.input.graph_sha256.len(), 64);
                p.plan.input.graph_sha256.clone() + &p.plan.input.config_sha256
            })
            .collect();
        assert_ne!(hashes[0][..64], hashes[1][..64]);
        assert_ne!(hashes[0][64..], hashes[1][64..]);
    }
    let mut settings = PartitionSettings::default();
    assert_eq!(settings.set("prune_zero_weights", "yes").unwrap_err().code, ErrorCode::BadInput);
    settings.set("prune_zero_weights", "true").unwrap();
    // training, and an input that is not a dense network, have no such form
    let training = PartitionSettings { task: "train".to_string(), ..settings.clone() };
    assert_eq!(commands::partition(&Input::Network { bytes: dynm(&m) }, &map, &training).unwrap_err().code, ErrorCode::ModeUnsupported);
    let bytes = model(&[node("Softmax", &["x"], "y", &[])], &[], &[2, 3], false);
    std::fs::write(&onnx, bytes).unwrap();
    assert_eq!(commands::partition(&Input::read(&onnx).unwrap(), &map, &settings).unwrap_err().code, ErrorCode::ModeUnsupported);
    std::fs::remove_file(&onnx).unwrap();
}
