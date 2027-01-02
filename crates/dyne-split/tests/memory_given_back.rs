//! The memory of `dyne partition` as the system counts it (issue #658). Here the command runs inside this program: by how
//! much the program's peak grows is bounded, and the allocator is asked whether large freed buffers are given back at once.
//! Linux with glibc only; one test, because the setting and the peak are the whole program's.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.
#![cfg(all(target_os = "linux", target_env = "gnu"))]

#[path = "common/dense_files.rs"]
mod dense_files;

use core::ffi::c_int;

use dense_files::{scratch, write_model, Form, Layer, Place};

/// A number of kilobytes that the system states about this program.
fn stated(name: &str) -> i64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    status.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(':')).unwrap().trim().trim_end_matches(" kB").parse().unwrap()
}

/// glibc's `struct mallinfo`; the fourth number is that of the buffers mapped one by one.
#[repr(C)]
struct Info([c_int; 10]);

extern "C" {
    fn mallinfo() -> Info;
}

/// Of 40 buffers of 1 MiB held together, how many are mapped one by one, after one of the same size was freed. (A few can
/// be put into free memory that the program already has.)
fn mapped_one_by_one() -> c_int {
    drop(std::hint::black_box(vec![1u8; 1 << 20]));
    // SAFETY: the C library's own function; it reads counters.
    let mapped = || unsafe { mallinfo() }.0[3];
    let before = mapped();
    let buffers: Vec<Vec<u8>> = (0..40).map(|_| std::hint::black_box(vec![1u8; 1 << 20])).collect();
    let after = mapped();
    drop(buffers);
    after - before
}

#[test]
fn the_peak_of_a_partition_is_bounded_and_freed_buffers_are_given_back() {
    let dir = scratch("given-back");
    let layer = |n_in, n_out, act| Layer { n_in, n_out, form: Form::GemmRows, bias: true, act };
    // 34 MiB of weights in a file of their own
    let model = write_model(&dir, "model.onnx", &[layer(2048, 2048, Some("Relu")), layer(2048, 2048, Some("Relu")), layer(2048, 256, None)], false, 3, Place::External { file: "weights.bin", pad: 0 });
    let args = ["partition", model.to_str().unwrap(), "--devices", "2", "-o", dir.join("out").to_str().unwrap()].map(str::to_string);
    // the peak so far is forgotten, so that the one of the command is seen
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let before = stated("VmRSS");
    dyne_split::commands::main(&args).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let grown = stated("VmHWM") - before;
    // measured in an optimized build on 2027-01-02 (Linux, x86-64): 9.6 to 10.0 MB, of which a good part is the program's own
    // code; without the setting 10.7 to 10.9 MB, which is too near for a bound of its own, so it is asked for below
    let bound = if cfg!(debug_assertions) { 30 << 10 } else { 12 << 10 };
    assert!(grown < bound, "the peak grew by {grown} kB, the bound is {bound} kB");
    let with = mapped_one_by_one();
    assert!(with > 30, "{with} of 40");
    std::fs::remove_dir_all(&dir).unwrap();
}
