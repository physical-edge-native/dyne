//! dyne-native-flow3d and the device map (issue #561): `--parts` is a shorthand that generates a device map, and
//! a given device map must have as many devices as there are regions.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::process::Command;

fn flow(extra: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_dyne-native-flow3d"))
        .args(["--grid", "12x12x6", "--parts", "2x2x1", "--steps", "2", "--workers", "2"])
        .args(extra)
        .output()
        .unwrap()
}

/// The line that carries the hash of the final state.
fn hash_line(o: &std::process::Output) -> String {
    String::from_utf8_lossy(&o.stdout).lines().find(|l| l.contains("sha256")).expect("a sha256 line").to_string()
}

#[test]
fn parts_generate_a_device_map_and_a_given_one_must_agree() {
    let dir = std::env::temp_dir().join(format!("dyne-flow3d-device-map-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let map = dir.join("device.yaml");
    let plain = flow(&[]);
    assert!(plain.status.success());
    let o = flow(&["--device-map-out", map.to_str().unwrap()]);
    assert!(o.status.success());
    let text = std::fs::read_to_string(&map).unwrap();
    assert_eq!(text, dyne_split::device_map::DeviceMapInput::from_nodes(4).unwrap().yaml);
    // the written map given back, and the number: the same bits
    for devices in [map.to_str().unwrap(), "4"] {
        let o = flow(&["--devices", devices]);
        assert!(o.status.success());
        assert_eq!(hash_line(&o), hash_line(&plain));
    }
    // a device map with another number of devices is refused with the structured error
    let o = flow(&["--devices", "3"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).starts_with("{\"code\":\"E_BAD_INPUT\""));
    std::fs::remove_dir_all(&dir).unwrap();
}
