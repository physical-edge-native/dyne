//! The memory `dyne partition` takes for the plans for the loss of a device (issue #561): of a model whose weights
//! stay in their file, no more than the split itself takes. An allocator that counts is the measure, so the figures
//! are the same in every build and on every system, apart from the threads.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[path = "common/dense_files.rs"]
#[allow(dead_code)]
mod dense_files;

use dense_files::{devices_yaml, scratch, write_model, Form, Layer, Place};

struct Counting;
static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn more(n: usize) {
    PEAK.fetch_max(HELD.fetch_add(n, Relaxed) + n, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        more(l.size());
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HELD.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn the_plans_for_a_loss_take_no_more_memory_than_the_split() {
    let dir = scratch("fallback-memory");
    let layer = |act| Layer { n_in: 750, n_out: 750, form: Form::MatMul, bias: false, act };
    let model = write_model(&dir.join("in"), "net.onnx", &[layer(Some("Relu")), layer(None)], false, 5, Place::External { file: "net.bin", pad: 0 });
    let yaml = dir.join("device.yaml");
    std::fs::write(&yaml, devices_yaml(3, 16 << 20)).unwrap();
    let peak = |name: &str, more: &[&str]| {
        let out = dir.join(name);
        let args: Vec<String> = ["partition", model.to_str().unwrap(), "--devices", yaml.to_str().unwrap(), "-o", out.to_str().unwrap()].iter().chain(more).map(|s| s.to_string()).collect();
        let before = HELD.load(Relaxed);
        PEAK.store(before, Relaxed);
        dyne_split::commands::main(&args).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let made = std::fs::read_dir(out.join("fallback")).map_or(0, |d| d.filter(|f| f.as_ref().unwrap().path().extension().is_some_and(|x| x == "json")).count());
        (PEAK.load(Relaxed) - before, made)
    };
    let (alone, none) = peak("never", &["--fallback-plans", "never"]);
    let (with_plans, made) = peak("default", &[]);
    assert_eq!((none, made), (0, 3));
    println!("{alone} bytes for the split, {with_plans} with 3 plans");
    // a few percent for the plan and the names of the files that are kept
    assert!(with_plans * 100 <= alone * 105, "{alone} bytes for the split alone, {with_plans} with the plans for a loss");
    std::fs::remove_dir_all(&dir).unwrap();
}
