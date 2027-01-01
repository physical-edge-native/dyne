//! Compiles the firmware's C files with what stands in for ESP-IDF (csrc/, stubs/).
fn main() {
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
    c.file("csrc/host_shim.c").file("csrc/host_cjson.c");
    c.compile("firmware");
    for p in ["../main", "csrc", "stubs", "../../scripts/fw-stubs"] {
        println!("cargo:rerun-if-changed={p}");
    }
}
