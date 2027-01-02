//! A dense ONNX model whose weights stay in their file: import, split and run against the same model held in
//! memory (issue #561).
//!
//! The models are written by `common/dense_files.rs`, with the weights inside the ONNX file or in a separate file
//! (ONNX external data). The streamed path (`dense_stream`) must give what the in-memory path (`dense`, `blocks`,
//! `plan::partition_graph_with_weights`) gives: the same weights, the same graph hash, the same plan, the same
//! bits of a run. Above the edge limit the matcher works on runs of rows; the plan's figures are then checked
//! against the rows directly.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

#[path = "common/dense_files.rs"]
mod dense_files;

use dense_files::{devices_yaml, number, scratch, write_model, Form, Layer, Place};
use dyne_split::blocks::dense_graph;
use dyne_split::dense::{infer, infer_split, Network};
use dyne_split::dense_stream::{self, DenseStream, Limits, Sends};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::ErrorCode;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_graph_with_weights, PartitionPlan, PlanOptions, Provenance};
use dyne_split::rational::Rational;

fn rate() -> Rational {
    Rational::new(10, 1).unwrap()
}

fn settings() -> Settings {
    Settings { explain: false, ..Settings::default() }
}

fn inputs(n: usize, count: u64) -> Vec<Vec<f64>> {
    (0..count).map(|s| (0..n).map(|k| f64::from(number(900 + s, k as u64) as f32)).collect()).collect()
}

fn same_bits(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

/// The forms of a layer and the places of the weights, each against the model held in memory.
#[test]
fn a_model_read_in_a_stream_is_the_model_held_in_memory() {
    let layer = |n_in, n_out, form, bias, act| Layer { n_in, n_out, form, bias, act };
    let cases: Vec<(&str, Vec<Layer>, bool)> = vec![
        ("rows", vec![layer(12, 20, Form::GemmRows, true, Some("Relu")), layer(20, 9, Form::GemmRows, false, Some("Tanh")), layer(9, 4, Form::GemmRows, true, None)], false),
        ("cols", vec![layer(7, 16, Form::GemmCols, true, Some("Sigmoid")), layer(16, 5, Form::MatMul, true, None)], false),
        ("matmul-wide", vec![layer(10, 11, Form::MatMul, false, Some("Relu")), layer(11, 6, Form::GemmRows, true, Some("Tanh")), layer(6, 3, Form::MatMul, true, None)], true),
    ];
    for (name, layers, wide) in cases {
        let dir = scratch(name);
        let inside = write_model(&dir, "inside.onnx", &layers, wide, 5, Place::Inside);
        let outside = write_model(&dir, "outside.onnx", &layers, wide, 5, Place::External { file: "weights/all.bin", pad: 24 });
        let memory = Network::from_onnx(&std::fs::read(&inside).unwrap()).unwrap();
        let reference = dense_graph(&memory, rate()).unwrap();
        let devices = DeviceMapInput::from_yaml(&devices_yaml(2, 1 << 20)).unwrap();
        let by_edge = partition_graph_with_weights(&reference, &devices, &settings(), &Provenance::default(), &PlanOptions::default(), &|b, r, c| memory.weight(b, r as usize, c as usize)).unwrap();
        let x = inputs(layers[0].n_in, 3);
        let single = infer(&memory, &x).unwrap();
        // one row per band, so that every read is a read by position
        let limits = Limits { memory_bytes: 16, ..Limits::default() };
        for path in [&inside, &outside] {
            let net = DenseStream::from_onnx_file(path).unwrap();
            assert_eq!(net.weights_f32, !wide);
            assert!(net.to_network().unwrap().same_bits(&memory), "{name}: the weights differ");
            assert_eq!(net.to_network().unwrap(), memory);
            let analysed = net.analyse(rate(), &limits).unwrap();
            assert!(!analysed.coarse);
            // the same graph: same hash, and the same blocks but for where the weights are
            assert_eq!(dyne_split::dcg::sha256_hex(&analysed.graph), dyne_split::dcg::sha256_hex(&reference), "{name}");
            for (a, b) in analysed.graph.blocks().iter().zip(reference.blocks()) {
                assert_eq!(a.canonical(), b.canonical());
                assert_eq!(a.row_abs_sum, b.row_abs_sum);
            }
            let file = &analysed.graph.blocks()[0].weights.file;
            if path == &outside {
                assert_eq!(file, "weights/all.bin");
                assert_eq!(analysed.graph.blocks()[0].weights.offset, 24);
            } else {
                assert_eq!(file, "inside.onnx");
                assert!(analysed.graph.blocks()[0].weights.offset > 0);
            }
            // the same plan
            let p = dense_stream::partition(&net, &analysed, &devices, &settings(), &Provenance::default(), &PlanOptions::default()).unwrap();
            assert_eq!(p.plan.to_json(), by_edge.plan.to_json(), "{name}");
            // the same bits, on one device and split by the plan
            assert!(same_bits(&dense_stream::infer(&net, &x, &limits).unwrap(), &single), "{name}");
            let split = dense_stream::infer_split(&net, &p.matching.device, &x, &limits).unwrap();
            assert_eq!(split, infer_split(&memory, &p.matching.device, &x).unwrap(), "{name}");
            assert!(same_bits(&split.outputs, &single));
            assert!(split.devices > 1, "{name}: the plan uses one device only");
        }
    }
}

/// With runs of one row each, the split on runs is the split coupling by coupling: the same plan.
#[test]
fn runs_of_one_row_give_the_plan_of_the_split_coupling_by_coupling() {
    let layers = [
        Layer { n_in: 24, n_out: 40, form: Form::GemmRows, bias: true, act: Some("Relu") },
        Layer { n_in: 40, n_out: 30, form: Form::MatMul, bias: true, act: Some("Tanh") },
        Layer { n_in: 30, n_out: 6, form: Form::GemmCols, bias: false, act: None },
    ];
    let dir = scratch("one-row");
    let path = write_model(&dir, "model.onnx", &layers, false, 11, Place::External { file: "model.bin", pad: 0 });
    let net = DenseStream::from_onnx_file(&path).unwrap();
    // two devices: with more, the matcher takes most of a minute on a graph this dense
    for (devices, memory) in [(2usize, 1u64 << 20), (2, 6000), (2, 5000)] {
        let map = DeviceMapInput::from_yaml(&devices_yaml(devices, memory)).unwrap();
        let by_edge = dense_stream::partition(&net, &net.analyse(rate(), &Limits::default()).unwrap(), &map, &settings(), &Provenance::default(), &PlanOptions::default());
        // every model is above an edge limit of 0; 64 runs per layer are runs of one row for these widths
        let on_runs = Limits { edge_limit: 0, runs_per_layer: 64, ..Limits::default() };
        let analysed = net.analyse(rate(), &on_runs).unwrap();
        assert!(analysed.coarse && analysed.runs().iter().all(|level| level.iter().all(|&n| n == 1)));
        let p = dense_stream::partition(&net, &analysed, &map, &settings(), &Provenance::default(), &PlanOptions::default());
        // devices too small for the model: the same refusal both ways
        let (by_edge, mut p) = match (by_edge, p) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(a), Err(b)) => {
                assert_eq!(memory, 5000);
                assert_eq!(a.code, ErrorCode::InfeasibleMemory);
                assert_eq!(a.to_json(), b.to_json());
                continue;
            }
            (a, b) => panic!("one way splits and the other does not: {:?} and {:?}", a.map(|x| x.plan.to_json()), b.map(|x| x.plan.to_json())),
        };
        // the plan on runs says so in a note; everything else is the same text
        let notes = p.plan.analysis.notes.len();
        p.plan.analysis.notes.retain(|n| !n.contains("runs of consecutive rows"));
        assert_eq!(p.plan.analysis.notes.len(), notes - 1);
        assert_eq!(p.plan.to_json(), by_edge.plan.to_json(), "{devices} devices of {memory} bytes");
        assert_eq!(p.matching, by_edge.matching);
    }
}

/// Above the edge limit: runs of several rows. The plan's figures are those of the rows.
#[test]
fn a_split_on_runs_of_rows_counts_its_interfaces_on_the_rows() {
    let layers = [
        Layer { n_in: 96, n_out: 200, form: Form::GemmRows, bias: true, act: Some("Relu") },
        Layer { n_in: 200, n_out: 150, form: Form::MatMul, bias: true, act: Some("Tanh") },
        Layer { n_in: 150, n_out: 10, form: Form::GemmRows, bias: true, act: None },
    ];
    let dir = scratch("runs");
    let path = write_model(&dir, "model.onnx", &layers, false, 3, Place::External { file: "model.bin", pad: 8 });
    let net = DenseStream::from_onnx_file(&path).unwrap();
    let memory = net.to_network().unwrap();
    let limits = Limits { memory_bytes: 1 << 16, edge_limit: 1000, runs_per_layer: 8 };
    let analysed = net.analyse(rate(), &limits).unwrap();
    assert!(analysed.coarse);
    assert_eq!(analysed.runs()[1], [25; 8]);
    assert_eq!(analysed.runs()[2], [vec![19; 7], vec![17]].concat());
    assert_eq!(dyne_split::dcg::sha256_hex(&analysed.graph), dyne_split::dcg::sha256_hex(&dense_graph(&memory, rate()).unwrap()));
    // the model keeps about 200 kB of weights; devices of 120 kB force a cut inside a layer
    let map = DeviceMapInput::from_yaml(&devices_yaml(3, 120_000)).unwrap();
    let p = dense_stream::partition(&net, &analysed, &map, &settings(), &Provenance::default(), &PlanOptions::default()).unwrap();
    let part = &p.matching.part;
    assert_eq!(part.len(), net.units());
    assert_eq!(p.plan.part_of_units(net.units()).unwrap(), *part);
    assert_eq!(p.plan.input.graph_sha256, dyne_split::dcg::sha256_hex(&analysed.graph));
    assert!(p.matching.parts.len() > 1);
    for x in &p.matching.parts {
        assert!(x.memory_bytes <= 120_000 * 9 / 10, "part {} keeps {} bytes", x.id, x.memory_bytes);
        let listed: usize = x.units.iter().map(|&(a, b)| b - a + 1).sum();
        assert_eq!(listed, part.iter().filter(|&&q| q == x.id).count());
    }
    // a run of rows is on one device
    let mut unit = 0;
    for level in analysed.runs() {
        for &n in level {
            assert!(part[unit..unit + n].iter().all(|&q| q == part[unit]));
            unit += n;
        }
    }
    // every interface against the rows: the units sent, the bytes, the cut couplings and their strengths
    let widths = net.widths();
    let off: Vec<usize> = (0..=widths.len()).map(|l| widths[..l].iter().sum()).collect();
    assert!(!p.matching.interfaces.is_empty());
    let mut interfaces_bytes = 0;
    for i in &p.matching.interfaces {
        let mut cut = 0u64;
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        let mut sent = [Vec::new(), Vec::new()];
        let mut readers = [Vec::new(), Vec::new()];
        for (l, ly) in memory.layers.iter().enumerate() {
            for r in 0..ly.n_out {
                for c in 0..ly.n_in {
                    let (s, d) = (off[l] + c, off[l + 1] + r);
                    let dir = if (part[s], part[d]) == (i.a, i.b) {
                        0
                    } else if (part[s], part[d]) == (i.b, i.a) {
                        1
                    } else {
                        continue;
                    };
                    cut += 1;
                    let w = memory.weight(l, r, c).abs();
                    lo = lo.min(w);
                    hi = hi.max(w);
                    sent[dir].push(s);
                    readers[dir].push(d);
                }
            }
        }
        for v in sent.iter_mut().chain(readers.iter_mut()) {
            v.sort_unstable();
            v.dedup();
        }
        assert_eq!(i.cut_edges, cut);
        assert_eq!((i.strength_min, i.strength_max), (Rational::from_f64(lo).unwrap(), Rational::from_f64(hi).unwrap()));
        for (dir, d) in [&i.a_to_b, &i.b_to_a].into_iter().enumerate() {
            assert_eq!(d.units, sent[dir]);
            assert_eq!(d.readers, readers[dir]);
            // one 32-bit value per distinct unit sent
            assert_eq!(d.bytes, 4 * sent[dir].len() as u64);
            assert_eq!(d.reader_bytes, 4 * readers[dir].len() as u64);
        }
        assert_eq!(i.variables as usize, sent[0].len() + sent[1].len());
        interfaces_bytes += i.bytes();
        // the blocks count the same crossing
        let from_blocks: u64 = analysed.graph.blocks().iter().flat_map(|b| b.cut(&|u| part[u as usize]).into_iter().map(move |(pair, n)| (pair, n * b.bytes))).filter(|&((f, t), _)| (f, t) == (i.a, i.b) || (f, t) == (i.b, i.a)).map(|(_, bytes)| bytes).sum();
        assert_eq!(i.bytes(), from_blocks);
    }
    assert_eq!(p.matching.objective.bytes, interfaces_bytes);
    // bytes per second over the interfaces: every exchange once per evaluation, 10 a second
    assert_eq!(p.plan.traffic.total.interface, Rational::new(10 * interfaces_bytes as u128, 1).unwrap());
    // the plan agrees with the blocks, and a plan with another figure does not
    dense_stream::verify_plan(&analysed.graph, &p.plan).unwrap();
    let mut wrong = p.plan.clone();
    let i = wrong.interfaces.iter().position(|i| i.exchange.bytes_a_to_b > 0).unwrap();
    wrong.interfaces[i].exchange.bytes_a_to_b += 4;
    let e = dense_stream::verify_plan(&analysed.graph, &wrong).unwrap_err();
    assert_eq!(e.code, ErrorCode::PlanInvalid);
    let mut missing = p.plan.clone();
    missing.interfaces.pop();
    assert_eq!(dense_stream::verify_plan(&analysed.graph, &missing).unwrap_err().code, ErrorCode::PlanInvalid);
    // the plan can be written and read back, and says how it was made
    assert_eq!(PartitionPlan::from_json(&p.plan.to_json()).unwrap(), p.plan);
    assert!(p.plan.analysis.notes.iter().any(|n| n.contains("runs of consecutive rows (at most 25 rows in a run)")), "{:?}", p.plan.analysis.notes);
    // the run split by the plan has the bits of one device, and what goes between devices is what the plan says
    let x = inputs(96, 2);
    let single = infer(&memory, &x).unwrap();
    assert!(same_bits(&dense_stream::infer(&net, &x, &limits).unwrap(), &single));
    let device = &p.matching.device;
    let split = dense_stream::infer_split(&net, device, &x, &limits).unwrap();
    assert_eq!(split, infer_split(&memory, device, &x).unwrap());
    assert!(same_bits(&split.outputs, &single));
    assert_eq!(split.bytes.iter().sum::<u64>(), 2 * interfaces_bytes);
}

/// What the import refuses, each with `E_BAD_INPUT` and before anything is computed.
#[test]
fn weights_outside_the_models_directory_or_cut_short_are_refused() {
    let layers = [Layer { n_in: 4, n_out: 3, form: Form::GemmRows, bias: true, act: None }];
    let dir = scratch("refused");
    let model = dir.join("m");
    for location in ["../escape.bin", "/a/bb"] {
        // the writer puts the file where the name says; the import must not follow it
        let path = if location.starts_with('/') {
            // written under a harmless name of the same length, then renamed inside the model
            let p = write_model(&model, "model.onnx", &layers, false, 1, Place::External { file: "x.bin", pad: 0 });
            let mut bytes = std::fs::read(&p).unwrap();
            let at = bytes.windows(5).position(|w| w == b"x.bin").unwrap();
            bytes[at..at + 5].copy_from_slice(b"/a/bb");
            std::fs::write(&p, bytes).unwrap();
            p
        } else {
            write_model(&model, "model.onnx", &layers, false, 1, Place::External { file: location, pad: 0 })
        };
        let e = DenseStream::from_onnx_file(&path).unwrap_err();
        assert_eq!(e.code, ErrorCode::BadInput, "{location}: {}", e.to_json());
        assert!(e.to_json().contains("must be in the model's directory or below it"), "{}", e.to_json());
    }
    // the separate file is shorter than the model says
    let path = write_model(&dir, "short.onnx", &layers, false, 1, Place::External { file: "short.bin", pad: 0 });
    let all = std::fs::read(dir.join("short.bin")).unwrap();
    std::fs::write(dir.join("short.bin"), &all[..all.len() - 1]).unwrap();
    let e = DenseStream::from_onnx_file(&path).unwrap_err();
    assert_eq!(e.code, ErrorCode::BadInput);
    assert!(e.to_json().contains("of a file of 59 bytes"), "{}", e.to_json());
    // the separate file is not there
    std::fs::remove_file(dir.join("short.bin")).unwrap();
    assert_eq!(DenseStream::from_onnx_file(&path).unwrap_err().code, ErrorCode::BadInput);
    // a weight that is not a finite number stops the analysis, naming the weight
    let path = write_model(&dir, "nan.onnx", &layers, false, 1, Place::External { file: "nan.bin", pad: 0 });
    let mut all = std::fs::read(dir.join("nan.bin")).unwrap();
    all[20..24].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(dir.join("nan.bin"), &all).unwrap();
    let e = DenseStream::from_onnx_file(&path).unwrap().analyse(rate(), &Limits::default()).unwrap_err();
    assert_eq!(e.code, ErrorCode::BadInput);
    assert!(e.to_json().contains("block weight[1][1]"), "{}", e.to_json());
}

/// The command: `dyne partition model.onnx` with the weights in a separate file, then `dyne run` and
/// `dyne verify` of its output directory.
#[test]
fn the_command_splits_and_runs_a_model_with_its_weights_in_a_separate_file() {
    use dyne_split::commands::main;
    let layers = [
        Layer { n_in: 16, n_out: 24, form: Form::GemmRows, bias: false, act: Some("Relu") },
        Layer { n_in: 24, n_out: 24, form: Form::GemmRows, bias: true, act: Some("Relu") },
        Layer { n_in: 24, n_out: 5, form: Form::MatMul, bias: true, act: None },
    ];
    let dir = scratch("command");
    let model = write_model(&dir.join("in"), "net.onnx", &layers, false, 9, Place::External { file: "net.bin", pad: 0 });
    let yaml = dir.join("device.yaml");
    std::fs::write(&yaml, devices_yaml(2, 3000)).unwrap();
    let out = dir.join("out");
    let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<String>>();
    let (m, y, o) = (model.to_str().unwrap(), yaml.to_str().unwrap(), out.to_str().unwrap());
    main(&args(&["partition", m, "--devices", y, "-o", o])).unwrap();
    // the output directory holds the plan, the graph with its blocks, and the model with its weights
    let net = DenseStream::from_onnx_file(&model).unwrap();
    let analysed = net.analyse(Rational::ONE, &Limits::default()).unwrap();
    let graph = dyne_split::dcg::read_file(&out.join("graph.dcg")).unwrap();
    assert_eq!(graph.blocks().len(), 3);
    assert_eq!(graph, *analysed.graph);
    assert_eq!(graph.blocks()[0].weights.file, "net.bin");
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan.input.graph_sha256, dyne_split::dcg::sha256_hex(&graph));
    assert!(plan.parts.len() == 2 && !plan.interfaces.is_empty());
    assert_eq!(std::fs::read(out.join("model/net.bin")).unwrap(), std::fs::read(dir.join("in/net.bin")).unwrap());
    assert!(!std::fs::read_to_string(out.join("plan.json")).unwrap().contains(dir.to_str().unwrap()), "the plan names an input path");
    // the run reads the copy in the output directory: the originals may go
    std::fs::remove_dir_all(dir.join("in")).unwrap();
    let stats = dir.join("stats.json");
    let text = main(&args(&["run", o, "--verify-single", "--input-seed", "4", "--stats", stats.to_str().unwrap()])).unwrap();
    assert!(text.contains("equal to one device bit for bit: yes"), "{text}");
    assert!(text.contains("2 parts ran 3 steps"), "{text}");
    let stats = std::fs::read_to_string(stats).unwrap();
    assert!(stats.contains("\"equal_to_single\":true"), "{stats}");
    // one value per unit: 16 inputs and 53 rows
    assert_eq!(stats.split("\"values_bits\":[").nth(1).unwrap().split(']').next().unwrap().split(',').count(), 69);
    let verified = main(&args(&["verify", o]));
    assert!(verified.is_ok(), "{:?}", verified.map_err(|e| e.to_json()));
    // a model that is not a chain of dense layers is not read in a stream: it goes to the graph of operators (the
    // output then records the shapes that were fixed, which a streamed model's output does not have)
    let conv = dir.join("flatten.onnx");
    std::fs::write(&conv, dense_files::single_node_model("Flatten")).unwrap();
    main(&args(&["partition", conv.to_str().unwrap(), "--devices", y, "-o", dir.join("out2").to_str().unwrap()])).unwrap();
    assert!(dir.join("out2").join("model.shapes").exists() && !dir.join("out").join("model.shapes").exists());
}

/// The command on a model above the edge limit (2^20 weights): split on runs of rows, run, and checked on the
/// blocks.
#[test]
fn the_command_handles_a_model_above_the_edge_limit() {
    use dyne_split::commands::main;
    let layers = [
        Layer { n_in: 512, n_out: 1100, form: Form::GemmRows, bias: false, act: Some("Relu") },
        Layer { n_in: 1100, n_out: 1100, form: Form::GemmRows, bias: false, act: Some("Relu") },
        Layer { n_in: 1100, n_out: 8, form: Form::GemmRows, bias: false, act: None },
    ];
    let dir = scratch("command-large");
    let model = write_model(&dir.join("in"), "net.onnx", &layers, false, 13, Place::External { file: "net.bin", pad: 0 });
    let yaml = dir.join("device.yaml");
    // about 7.1 MB of weights; two devices of 5 MB
    std::fs::write(&yaml, devices_yaml(2, 5_000_000)).unwrap();
    let out = dir.join("out");
    let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<String>>();
    let o = out.to_str().unwrap();
    main(&args(&["partition", model.to_str().unwrap(), "--devices", yaml.to_str().unwrap(), "-o", o])).unwrap();
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan.parts.len(), 2);
    assert!(plan.analysis.notes.iter().any(|n| n.contains("runs of consecutive rows")), "{:?}", plan.analysis.notes);
    let text = main(&args(&["run", o, "--verify-single"])).unwrap();
    assert!(text.contains("equal to one device bit for bit: yes"), "{text}");
    let verified = main(&args(&["verify", o]));
    assert!(verified.is_ok(), "{:?}", verified.map_err(|e| e.to_json()));
    // a realtime split of such a model is refused, not made as one for the synchronous mode
    let e = main(&args(&["partition", model.to_str().unwrap(), "--devices", yaml.to_str().unwrap(), "--mode", "realtime", "-o", dir.join("out-rt").to_str().unwrap()])).unwrap_err();
    assert_eq!(e.code, ErrorCode::ModeUnsupported, "{}", e.to_json());
}

/// Every device of a split run is by itself (issue #636): it has its own values and those it was sent, and nothing else. So
/// a value that is left out of a message stops the run, whichever value it is, and the run that is complete is a measurement.
#[test]
fn a_device_that_was_not_sent_a_value_cannot_go_on() {
    let layers = [
        Layer { n_in: 7, n_out: 9, form: Form::GemmRows, bias: true, act: Some("Relu") },
        Layer { n_in: 9, n_out: 6, form: Form::MatMul, bias: true, act: Some("Tanh") },
        Layer { n_in: 6, n_out: 4, form: Form::GemmCols, bias: false, act: None },
    ];
    let dir = scratch("left-out");
    let path = write_model(&dir, "model.onnx", &layers, false, 17, Place::Inside);
    let (net, memory) = (DenseStream::from_onnx_file(&path).unwrap(), Network::from_onnx_file(&path).unwrap());
    let (x, limits) = (inputs(7, 3), Limits { memory_bytes: 16, ..Limits::default() });
    let single = infer(&memory, &x).unwrap();
    let units = net.units();
    // halves of every level's units taken together, units in turn, a device without units (1), and a device for every unit
    let assignments: [Vec<usize>; 4] = [(0..units).map(|u| u * 2 / units).collect(), (0..units).map(|u| u % 3).collect(), (0..units).map(|u| u % 2 * 2).collect(), (0..units).collect()];
    for device in assignments {
        let sends = Sends::of(&net, &device, &limits).unwrap();
        let split = dense_stream::infer_with_sends(&net, &device, &sends, &x, &limits).unwrap();
        assert_eq!(split, infer_split(&memory, &device, &x).unwrap());
        assert!(same_bits(&split.outputs, &single));
        let mut left_out = 0;
        for (l, of) in sends.0.iter().enumerate() {
            for (m, (_, _, stretches)) in of.iter().enumerate() {
                for (k, &(a, b)) in stretches.iter().enumerate() {
                    let mut fewer = sends.clone();
                    fewer.0[l][m].2.splice(k..=k, [(a, (a + b) / 2), ((a + b) / 2 + 1, b)]);
                    let e = dense_stream::infer_with_sends(&net, &device, &fewer, &x, &limits).unwrap_err();
                    assert!(e.message.contains(&format!("of layer {l} reads value {} ", (a + b) / 2)), "{}", e.message);
                    left_out += 1;
                }
                let mut fewer = sends.clone();
                fewer.0[l].remove(m);
                assert!(dense_stream::infer_with_sends(&net, &device, &fewer, &x, &limits).is_err());
            }
        }
        assert!(left_out > 0);
    }
    // messages of another assignment or model are refused before anything runs
    let device: Vec<usize> = (0..units).map(|u| u % 2).collect();
    let mut wrong = Sends::of(&net, &device, &limits).unwrap();
    wrong.0[0][0].1 = 2;
    assert!(dense_stream::infer_with_sends(&net, &device, &wrong, &x, &limits).is_err());
    wrong.0.pop();
    assert!(dense_stream::infer_with_sends(&net, &device, &wrong, &x, &limits).is_err());
}
