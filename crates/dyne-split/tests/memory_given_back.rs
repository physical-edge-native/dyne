//! `dyne partition` tells the system's allocator to give large freed buffers back at once (issue #658). Here the command
//! runs inside this program, and the allocator is asked afterwards. Linux with glibc only; one test, because the setting
//! is the whole program's.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.
#![cfg(all(target_os = "linux", target_env = "gnu"))]

use core::ffi::c_int;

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
fn partition_has_large_freed_buffers_given_back() {
    // by itself glibc takes them from memory that it keeps, once the first one is freed
    let without = mapped_one_by_one();
    assert!(without < 10, "{without} of 40");
    let out = std::env::temp_dir().join(format!("dyne-given-back-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");
    let args = ["partition", model, "--devices", "2", "-o", out.to_str().unwrap()].map(str::to_string);
    dyne_split::commands::main(&args).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let with = mapped_one_by_one();
    assert!(with > 30, "{with} of 40");
    std::fs::remove_dir_all(&out).unwrap();
}
