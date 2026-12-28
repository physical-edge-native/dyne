//! The memory a run of an operator model takes when its weights stay in their file, measured (issue #561).
//!
//! The model has eight matrices of 512 x 512 in 32 bits (8 MiB), half of them stored transposed, in the model's own
//! file. It is read, run on one device and run split over two; every allocation of this program is counted. A run
//! keeps the weights of one node at a time (1 MiB) and must stay under 4 MiB in all, half the weights.
//! Measured on 2026-12-28 (Linux, x86-64) with `dyne run` of a release build on a model of the same form with
//! 384 MiB of weights in six matrices: 76 MiB resident at most, against 2313 MiB before weights were left in the file.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use common::*;
use dyne_split::commands::{self, PartitionSettings, RunSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{infer, infer_split};

struct Counting;
static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            PEAK.fetch_max(HELD.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout);
        HELD.fetch_sub(layout.size(), Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn a_run_keeps_the_weights_of_one_node_and_not_the_models() {
    let (width, layers) = (512usize, 8usize);
    let path = std::env::temp_dir().join(format!("dyne-operators-stored-memory-{}.onnx", std::process::id()));
    {
        let (mut nodes, mut constants, mut cur) = (Vec::new(), Vec::new(), "x".to_string());
        for l in 0..layers {
            let (mut w, m, r, a) = (format!("w{l}"), format!("m{l}"), format!("r{l}"), format!("a{l}"));
            constants.push(tensor(&w, &[width, width], &numbers(l as u64, width * width).iter().map(|v| v / 20.0).collect::<Vec<_>>(), false));
            if l % 2 == 1 {
                nodes.push(node("Transpose", &[&w], &format!("t{l}"), &[]));
                w = format!("t{l}");
            }
            nodes.extend([node("MatMul", &[&cur, &w], &m, &[]), node("Relu", &[&m], &r, &[]), node("Add", &[&cur, &r], &a, &[])]);
            cur = a;
        }
        std::fs::write(&path, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(1), Some(width)] }], &[&cur], false, 17)).unwrap();
    }
    let x = [input(&[1, width], 3, false)];
    let weights = 4 * width * width * layers;

    let before = HELD.load(Relaxed);
    PEAK.store(before, Relaxed);
    let g = OpGraph::from_onnx_file(&path, &[]).unwrap();
    let single = infer(&g, &x).unwrap();
    // the inputs on device 0, then alternate halves of every layer
    let of_point: Vec<usize> = (0..g.points()).map(|p| usize::from(p % width >= width / 2)).collect();
    let split = infer_split(&g, &of_point, &x).unwrap();
    let peak = PEAK.load(Relaxed) - before;

    assert!(same_bits(&split.outputs, &single));
    // a device keeps the columns it computes: half of every matrix, and all the values
    assert!(split.memory_bytes.iter().all(|&b| b as usize >= weights / 2 && (b as usize) < weights * 6 / 10));
    println!("{weights} bytes of weights, peak {peak} bytes held");
    assert!(peak <= weights / 2, "{peak} bytes held at one time for {weights} bytes of weights");

    // `dyne run` on an output directory: the same bound, the model read again from the directory. This model adds one
    // row of each of eight tables of the same size, so it has as many weights and few couplings: planning it is quick
    {
        let (mut nodes, mut constants, mut cur) = (Vec::new(), Vec::new(), "x".to_string());
        for l in 0..layers {
            let (w, i, m, r, a) = (format!("w{l}"), format!("i{l}"), format!("m{l}"), format!("r{l}"), format!("a{l}"));
            constants.push(tensor(&w, &[width, width], &numbers(l as u64, width * width), false));
            constants.push(int_tensor(&i, &[1], &[(37 * l + 5) as i64]));
            nodes.extend([node("Gather", &[&w, &i], &m, &[]), node("Mul", &[&cur, &m], &r, &[]), node("Add", &[&r, &m], &a, &[])]);
            cur = a;
        }
        std::fs::write(&path, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(1), Some(width)] }], &[&cur], false, 17)).unwrap();
    }
    let out = path.with_extension("out");
    let _ = std::fs::remove_dir_all(&out);
    {
        let source = commands::Input::read(&path).unwrap();
        let commands::Input::Operators { graph, .. } = &source else { panic!("not read as operators") };
        assert!(graph.leaves_weights());
        let devices = DeviceMapInput::from_nodes(2).unwrap();
        let part = commands::partition(&source, &devices, &PartitionSettings::default()).unwrap();
        commands::write_output(&out, &source, &devices, &part).unwrap();
    }
    let before = HELD.load(Relaxed);
    PEAK.store(before, Relaxed);
    let report = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
    let peak = PEAK.load(Relaxed) - before;
    println!("dyne run: peak {peak} bytes held");
    assert!(report.text.trim_end().ends_with("equal to one device bit for bit: yes"), "{}", report.text);
    assert!(peak <= weights / 2, "{peak} bytes held at one time by dyne run for {weights} bytes of weights");
    std::fs::remove_dir_all(&out).unwrap();
    std::fs::remove_file(&path).unwrap();
    // in memory the same model takes at least 8 bytes a weight
    let bytes_held = 8 * width * width * layers;
    assert!(peak * 4 < bytes_held);
}
