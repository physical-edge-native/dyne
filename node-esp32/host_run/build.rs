//! Compiles the firmware's C files with what stands in for ESP-IDF (csrc/, stubs/).
///
/// With `DYNE_APP_DIR` (folders with `;` between them) an application's C files too, as in the firmware (issue #697); the tests in
/// `tests/app.rs` then run.
fn main() {
    println!("cargo:rustc-check-cfg=cfg(dyne_app)");
    println!("cargo:rerun-if-env-changed=DYNE_APP_DIR");
    if std::env::var("CARGO_CFG_TARGET_FAMILY").as_deref() != Ok("unix") {
        return; // the firmware's code uses POSIX sockets
    }
    let firmware = ["node_v2.c", "dyne_part_core.c", "dyne_wire2.c", "dyne_sync_core.c", "dyne_member_core.c", "dyne_input_core.c", "dyne_perf_core.c", "dyne_sense_core.c", "dyne_shape_msg.c"];
    let mut c = cc::Build::new();
    c.std("gnu11").include("stubs").include("../main").include("../../scripts/fw-stubs");
    c.warnings(true).extra_warnings(true).flag_if_supported("-Wno-unused-parameter").flag_if_supported("-Wno-sign-compare");
    // the port a board listens on is given at the start, and it need not answer repeats for 3 s after its last step
    c.define("CONFIG_DYNE_UDP_PORT", "host_udp_port()").define("V2_DRAIN_MS", "1000");
    for f in firmware {
        c.file(format!("../main/{f}"));
    }
    for dir in std::env::var("DYNE_APP_DIR").unwrap_or_default().split(';').filter(|d| !d.is_empty()) {
        let mut files: Vec<_> = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("DYNE_APP_DIR: {dir}: {e}")).map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "c")).collect();
        assert!(!files.is_empty(), "DYNE_APP_DIR: no C files in {dir}");
        files.sort();
        c.files(files).include(dir).define("DYNE_APP", "1");
        println!("cargo:rerun-if-changed={dir}");
        println!("cargo:rustc-cfg=dyne_app");
    }
    c.file("csrc/host_shim.c").file("csrc/host_cjson.c");
    c.compile("firmware");
    for p in ["../main", "csrc", "stubs", "../../scripts/fw-stubs"] {
        println!("cargo:rerun-if-changed={p}");
    }
}
