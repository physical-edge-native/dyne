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

use std::path::Path;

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

/// The peak of `dyne partition` for `input` over three devices, without the plans for a loss and with them, in the kinds
/// `more` says.
fn no_more_with_plans(dir: &Path, input: &Path, memory: u64, options: &[&str], more: &[&[&str]]) {
    let yaml = dir.join("device.yaml");
    std::fs::write(&yaml, devices_yaml(3, memory)).unwrap();
    let peak = |more: &[&str]| {
        let out = dir.join("out");
        let args: Vec<String> = ["partition", input.to_str().unwrap(), "--devices", yaml.to_str().unwrap(), "-o", out.to_str().unwrap()].iter().chain(options).chain(more).map(|s| s.to_string()).collect();
        let before = HELD.load(Relaxed);
        PEAK.store(before, Relaxed);
        dyne_split::commands::main(&args).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let made = std::fs::read_dir(out.join("fallback")).map_or(0, |d| d.filter(|f| f.as_ref().unwrap().path().extension().is_some_and(|x| x == "json")).count());
        std::fs::remove_dir_all(&out).unwrap();
        (PEAK.load(Relaxed) - before, made)
    };
    let (alone, none) = peak(&["--fallback-plans", "never"]);
    assert_eq!(none, 0);
    for more in more {
        let (with_plans, made) = peak(more);
        println!("{options:?} {more:?}: {alone} bytes for the split, {with_plans} with {made} plans");
        assert_eq!(made, 3);
        // a few percent for the plan itself, which is held
        assert!(with_plans * 100 <= alone * 105, "{options:?} {more:?}: {alone} bytes for the split alone, {with_plans} with the plans for a loss");
    }
}

/// One test, since the count is of the whole program.
#[test]
fn the_plans_for_a_loss_take_no_more_memory_than_the_split() {
    let dir = scratch("fallback-memory");
    let layer = |n, act| Layer { n_in: n, n_out: n, form: Form::MatMul, bias: false, act };
    let external = Place::External { file: "net.bin", pad: 0 };
    // weights that stay in their file
    let model = write_model(&dir.join("large"), "net.onnx", &[layer(750, Some("Relu")), layer(750, None)], false, 5, external);
    no_more_with_plans(&dir, &model, 16 << 20, &[], &[&[]]);
    // a problem just too large for splits side by side: the tables of the matcher are most of the memory
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, "[problem]\nkind = \"heat\"\ngrid = [170, 160]\nspacing = 0.05\ndt = 0.0005\nsteps = 5\n\n[coefficients]\nalpha = 0.5\n").unwrap();
    no_more_with_plans(&dir, &heat, 32 << 20, &[], &[&["--recovery", "rollback"]]);
    // a graph with many couplings, also for training
    let small = write_model(&dir.join("small"), "net.onnx", &[layer(70, Some("Relu")), layer(70, Some("Relu")), layer(70, None)], false, 7, Place::Inside);
    no_more_with_plans(&dir, &small, 16 << 20, &["--task", "train"], &[&["--recovery", "rollback"]]);
    std::fs::remove_dir_all(&dir).unwrap();
}
