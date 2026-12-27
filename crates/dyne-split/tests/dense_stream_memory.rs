//! The memory a streamed import, split and run of a dense model take, measured (issue #561).
//!
//! A model is written with its weights in a separate file, then read, analysed, split over two devices and run,
//! on one device and split. Every allocation of this test program is counted (a counting allocator), and the
//! largest amount held at one time must stay under a stated budget that is smaller than one layer's weights: so
//! no step holds a layer, whatever the model's size.
//!
//! | test | weights | one layer | `Limits::memory_bytes` (sizes the bands) | runs per layer | budget for the peak | measured peak |
//! |---|---|---|---|---|---|---|
//! | every run | 6.25 MiB | 4 MiB | 1 MiB | 16 | 3 MiB | 2.5 MiB |
//! | `--ignored`, in a release build | 225 MiB | 64 MiB | 32 MiB | 64 (the default) | 32 MiB | 25.8 MiB |
//!
//! The edge limit is the default in both (2^20 couplings); both models are above it, so the matcher works on
//! runs of rows. Most of the peak is the matcher's own memory for the runs (it does not depend on the size of
//! the weights); a band of weights is 1/16 of `Limits::memory_bytes`. The peaks were measured on Linux, x86-64,
//! 2026-12-28. The large test writes 225 MiB to the temporary directory and removes it; `scripts/ci-check.sh`
//! runs it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

#[path = "common/dense_files.rs"]
mod dense_files;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use dense_files::{devices_yaml, number, scratch, write_model, Form, Layer, Place};
use dyne_split::dense_stream::{self, DenseStream, Limits, DEFAULT_EDGE_LIMIT};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::Settings;
use dyne_split::plan::{PlanOptions, Provenance};
use dyne_split::rational::Rational;

struct Counting;

static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            let now = HELD.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout);
        HELD.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// One measurement at a time: the count is of the whole program.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const MIB: usize = 1 << 20;

/// Writes a model of `hidden` layers of `width` x `width` 32-bit weights (and a last layer of 64 rows), then
/// imports, splits and runs it, and returns the largest number of bytes held at one time during that.
fn peak_of(name: &str, width: usize, hidden: usize, memory_bytes: u64, runs_per_layer: usize) -> usize {
    let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut layers = vec![Layer { n_in: width / 2, n_out: width, form: Form::GemmRows, bias: false, act: Some("Relu") }];
    layers.extend((0..hidden).map(|_| Layer { n_in: width, n_out: width, form: Form::GemmRows, bias: false, act: Some("Relu") }));
    layers.push(Layer { n_in: width, n_out: 64, form: Form::GemmRows, bias: false, act: None });
    let dir = scratch(name);
    let path = write_model(&dir, "model.onnx", &layers, false, 21, Place::External { file: "model.bin", pad: 0 });
    let weight_bytes: u64 = layers.iter().map(|l| 4 * (l.n_in * l.n_out) as u64).sum();
    assert_eq!(std::fs::metadata(dir.join("model.bin")).unwrap().len(), weight_bytes);
    let inputs: Vec<Vec<f64>> = (0..2).map(|s| (0..width / 2).map(|k| f64::from(number(70 + s, k as u64) as f32)).collect()).collect();
    // two devices, each too small for the model and large enough for more than half of it
    let map = DeviceMapInput::from_yaml(&devices_yaml(2, weight_bytes * 3 / 4)).unwrap();
    let limits = Limits { memory_bytes, runs_per_layer, ..Limits::default() };
    assert_eq!(limits.edge_limit, DEFAULT_EDGE_LIMIT);

    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let net = DenseStream::from_onnx_file(&path).unwrap();
    assert_eq!(net.edges() as u64 * 4, weight_bytes);
    let analysed = net.analyse(Rational::new(10, 1).unwrap(), &limits).unwrap();
    assert!(analysed.coarse);
    let p = dense_stream::partition(&net, &analysed, &map, &Settings { explain: false, ..Settings::default() }, &Provenance::default(), &PlanOptions::default()).unwrap();
    let single = dense_stream::infer(&net, &inputs, &limits).unwrap();
    let split = dense_stream::infer_split(&net, &p.matching.device, &inputs, &limits).unwrap();
    let peak = PEAK.load(Ordering::Relaxed) - before;

    assert_eq!(split.devices, 2);
    for part in &p.matching.parts {
        assert!(part.memory_bytes <= weight_bytes * 3 / 4 * 9 / 10, "part {} keeps {} bytes", part.id, part.memory_bytes);
    }
    assert!(single.iter().zip(&split.outputs).all(|(a, b)| a.len() == 64 && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())));
    // the outputs are not trivial
    assert!(single[0].iter().any(|&v| v != 0.0) && single[0] != single[1]);
    std::fs::remove_dir_all(&dir).unwrap();
    println!("{name}: {} bytes of weights, peak {} bytes held", weight_bytes, peak);
    peak
}

#[test]
fn a_model_of_six_mebibytes_is_imported_split_and_run_within_three() {
    let peak = peak_of("memory-small", 1024, 1, MIB as u64, 16);
    assert!(peak <= 3 * MIB, "{peak} bytes held at one time; the budget is 3 MiB and one layer is 4 MiB");
}

#[test]
#[ignore = "writes 225 MiB and wants a release build: cargo test --release -p dyne-split --test dense_stream_memory -- --ignored"]
fn a_model_of_225_mebibytes_is_imported_split_and_run_within_32() {
    let peak = peak_of("memory-large", 4096, 3, 32 * MIB as u64, dyne_split::dense_stream::DEFAULT_RUNS_PER_LAYER);
    assert!(peak <= 32 * MIB, "{peak} bytes held at one time; the budget is 32 MiB and one layer is 64 MiB");
}
