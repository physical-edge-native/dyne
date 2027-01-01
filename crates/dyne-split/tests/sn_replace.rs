//! One part's solver replaced by a network that gives face fluxes (`dyne_split::sn::replace`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::path::{Path, PathBuf};

use dyne_split::commands::{main, partition, write_output, Input, PartitionSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::plan::PartitionPlan;
use dyne_split::sn::replace::{self, FluxForm};

/// Heat on 8 x 8 points with insulated edges; alpha dt / dx² = 1/5.
const HEAT: &str = "\
[problem]
kind = \"heat\"
grid = [8, 8]
spacing = 0.05
dt = 0.001
steps = 60

[coefficients]
alpha = 0.5
";

/// A `.dynm` file (mlp-core's format, version 1) of 64-bit weights: per layer `(inputs, outputs, activation,
/// weights row by row, biases)`.
fn dynm(layers: &[(usize, usize, u32, Vec<f64>, Vec<f64>)]) -> Vec<u8> {
    let n_params: usize = layers.iter().map(|l| l.3.len() + l.4.len()).sum();
    let mut b = Vec::new();
    b.extend_from_slice(b"DYNM");
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&0u16.to_le_bytes());
    for v in [layers[0].0 as u32, layers.len() as u32, n_params as u32, 0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for l in layers {
        for v in [1u32, l.0 as u32, l.1 as u32, l.2] {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    for l in layers {
        for w in l.3.iter().chain(&l.4) {
            b.extend_from_slice(&w.to_le_bytes());
        }
    }
    b
}

/// The network `F = k (u_a - u_b)`.
fn proportional(k: f64) -> Vec<u8> {
    dynm(&[(2, 1, 0, vec![k, -k], vec![0.0])])
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-replace-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A split of the heat problem over four devices, written to `dir/out`.
fn split(dir: &Path) -> PathBuf {
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let input = Input::read(&heat).unwrap();
    let devices = DeviceMapInput::from_nodes(4).unwrap();
    let part = partition(&input, &devices, &PartitionSettings::default()).unwrap();
    let out = dir.join("out");
    write_output(&out, &input, &devices, &part).unwrap();
    out
}

fn plan_of(out: &Path) -> PartitionPlan {
    PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap()
}

#[test]
fn a_replaced_part_keeps_the_total_and_the_split_run_equals_the_same_mix_on_one_device() {
    let dir = scratch("keeps");
    let out = split(&dir);
    let before = plan_of(&out);
    assert!(before.parts.iter().all(|p| p.solver == "classical"));
    let nn = dir.join("nn.dynm");
    std::fs::write(&nn, proportional(0.2)).unwrap();
    let text = replace::replace(&out, 2, &nn, false).unwrap();
    assert!(text.contains("stability verified (flux_form)"), "{text}");
    let after = plan_of(&out);
    for (a, b) in before.parts.iter().zip(&after.parts) {
        if a.id == 2 {
            assert_eq!(b.solver, "neural");
            assert_ne!(a.artifact_sha256, b.artifact_sha256);
        } else {
            // nothing of the other parts changed
            assert_eq!(a, b);
        }
    }
    assert_eq!(after.interfaces, before.interfaces);
    assert_eq!((after.guarantees.stability.status.as_str(), after.guarantees.stability.method.as_str()), ("verified", "flux_form"));
    assert_eq!(after.guarantees.conservation, before.guarantees.conservation);
    // the plan still agrees with the files next to it
    main(&["verify".to_string(), out.to_str().unwrap().to_string()]).unwrap();
    // the mixed run: bit for bit the same mix on one device at every step, and the total does not move
    let report = replace::run_dir(&out, Some(500), true).unwrap().expect("a part was replaced");
    assert_eq!(report.equal_to_single, Some(true));
    assert!(report.total_drift <= 1e-12, "{}", report.total_drift);
    assert_eq!(report.steps, 500);
    assert!(!report.sent.is_empty());
    // a network computes k u_a - k u_b, the classical solver k (u_a - u_b): the mix is its own reference, not
    // the all-classical run
    let file = dyne_split::problem_file::parse(HEAT).unwrap();
    let n = 64;
    let initial: Vec<f64> = (0..n).map(|p| file.initial.value(&file.instance.grid, [p % 8, p / 8, 0])).collect();
    let part_of_unit = after.part_of_units(n).unwrap();
    let none = vec![None; 4];
    let classical = replace::run_mixed(&file.instance, &initial, &part_of_unit, &none, 20).unwrap();
    let builtin = dyne_split::builtin_run::run_builtin_single("heat", &file.instance, &initial, 20).unwrap();
    assert_eq!(classical.states, builtin);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_network_of_another_interface_form_is_refused_and_nothing_changes() {
    let dir = scratch("form");
    let out = split(&dir);
    let plan_before = std::fs::read(out.join("plan.json")).unwrap();
    let nn = dir.join("nn.dynm");
    // three values read per face instead of two
    std::fs::write(&nn, dynm(&[(3, 1, 0, vec![0.2, -0.2, 0.0], vec![0.0])])).unwrap();
    let e = replace::replace(&out, 2, &nn, false).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INTERFACE_MISMATCH");
    let json = e.to_json();
    assert!(json.contains("\"expected\"") && json.contains("\"actual\""), "{json}");
    assert!(json.contains("\"values_read_per_face\":2") && json.contains("\"values_read_per_face\":3"), "{json}");
    // two fluxes per face instead of one
    std::fs::write(&nn, dynm(&[(2, 2, 0, vec![0.2, -0.2, 0.2, -0.2], vec![0.0, 0.0])])).unwrap();
    assert_eq!(replace::replace(&out, 2, &nn, false).unwrap_err().code.as_str(), "E_INTERFACE_MISMATCH");
    assert_eq!(std::fs::read(out.join("plan.json")).unwrap(), plan_before);
    assert!(!out.join(replace::solver_path(2)).exists());
    assert_eq!(replace::replace(&out, 9, &nn, false).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_flux_form_alone_keeps_the_total_but_does_not_show_stability() {
    let dir = scratch("unverified");
    let out = split(&dir);
    let nn = dir.join("nn.dynm");
    // k = 3/10 is above 1/(2d) = 1/4 in two dimensions
    std::fs::write(&nn, proportional(0.3)).unwrap();
    assert_eq!(replace::replace(&out, 1, &nn, false).unwrap_err().code.as_str(), "E_STABILITY_UNVERIFIED");
    assert!(plan_of(&out).parts.iter().all(|p| p.solver == "classical"));
    replace::replace(&out, 1, &nn, true).unwrap();
    let plan = plan_of(&out);
    assert_eq!((plan.guarantees.stability.status.as_str(), plan.guarantees.stability.method.as_str()), ("unverified", "flux_form"));
    // the total is kept all the same
    let report = replace::run_dir(&out, Some(50), true).unwrap().unwrap();
    assert_eq!(report.equal_to_single, Some(true));
    assert!(report.total_drift <= 1e-12);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_form_of_a_flux_is_read_from_the_network_s_structure() {
    let net = |bytes: Vec<u8>| {
        let dir = scratch("structure");
        let p = dir.join("n.dynm");
        std::fs::write(&p, bytes).unwrap();
        let Input::Network { bytes } = Input::read(&p).unwrap() else { unreachable!() };
        let mut m = Box::new(mlp_core::new_mlp());
        m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
        assert_eq!(m.model_load(bytes.len()), mlp_core::LOAD_OK);
        dyne_split::dense::Network::from_mlp(&m).unwrap()
    };
    assert!(matches!(replace::flux_form(&net(proportional(0.2))), FluxForm::Proportional { k } if k.to_f64() == 0.2));
    // a bias, unequal weights, a negative k
    assert!(matches!(replace::flux_form(&net(dynm(&[(2, 1, 0, vec![0.2, -0.2], vec![0.1])]))), FluxForm::Unknown(_)));
    assert!(matches!(replace::flux_form(&net(dynm(&[(2, 1, 0, vec![0.2, -0.1], vec![0.0])]))), FluxForm::Unknown(_)));
    assert!(matches!(replace::flux_form(&net(proportional(-0.2))), FluxForm::Unknown(_)));
    // two tanh units of the difference, both pushing the way of the difference: slope at most 0.5*0.2 + 1*0.1
    let passive = dynm(&[(2, 2, 1, vec![0.5, -0.5, -1.0, 1.0], vec![0.0, 0.0]), (2, 1, 0, vec![0.2, -0.1], vec![0.0])]);
    match replace::flux_form(&net(passive)) {
        FluxForm::Passive { slope } => assert!(slope.to_f64() >= 0.2 && slope.to_f64() < 0.2000001, "{}", slope.text()),
        other => panic!("{other:?}"),
    }
    // one unit pushing against the difference
    let against = dynm(&[(2, 2, 1, vec![0.5, -0.5, 1.0, -1.0], vec![0.0, 0.0]), (2, 1, 0, vec![0.2, -0.1], vec![0.0])]);
    assert!(matches!(replace::flux_form(&net(against)), FluxForm::Unknown(_)));
}

#[test]
fn the_commands_replace_a_solver_and_run_the_mix() {
    let dir = scratch("commands");
    let out = split(&dir);
    let nn = dir.join("nn.dynm");
    std::fs::write(&nn, proportional(0.2)).unwrap();
    let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let (o, n) = (out.to_str().unwrap(), nn.to_str().unwrap());
    let text = main(&args(&["replace", o, "--part", "2", "--solver", n])).unwrap();
    assert!(text.contains("solver neural"), "{text}");
    assert_eq!(plan_of(&out).parts[2].solver, "neural");
    main(&args(&["verify", o])).unwrap();
    let text = main(&args(&["run", o, "--steps", "50", "--verify-single"])).unwrap();
    assert!(text.contains("bit for bit: yes"), "{text}");
    // one of --solver and --artifact, not both and not neither
    assert_eq!(main(&args(&["replace", o, "--part", "1"])).unwrap_err().code.as_str(), "E_BAD_INPUT");
    assert_eq!(main(&args(&["replace", o, "--part", "1", "--solver", n, "--artifact", n])).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let _ = std::fs::remove_dir_all(&dir);
}
