//! `dyne partition --actor` with the built solver (issue #561): every part on a microcontroller gets a module of
//! its own, `dyne verify` checks it, and `dyne run --verify-single` runs the modules on simulated boards.
//!
//! Build the solver first: `cargo build --release --target wasm32-unknown-unknown`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::{Path, PathBuf};

const ACTOR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/split_actor.wasm");

fn dyne(args: &[&str]) -> Result<String, String> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).map_err(|e| e.to_json())
}

fn ok(args: &[&str]) -> String {
    dyne(args).unwrap_or_else(|e| panic!("dyne {args:?}: {e}"))
}

fn fails(args: &[&str], code: &str) {
    let e = dyne(args).expect_err("an error");
    assert!(e.contains(&format!("\"code\":\"{code}\"")), "dyne {args:?}: {e}");
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-actor-command-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn map(formats: [&str; 3], last: &str) -> String {
    let devices: Vec<String> = formats.iter().enumerate().map(|(i, f)| format!("  - {{id: m{i}, class: {}, numeric: {f}}}\n", if i == 2 { last } else { "mcu" })).collect();
    format!("networks:\n  - {{id: radio, kind: wireless, devices: [m0, m1, m2]}}\ndevices:\n{}", devices.concat())
}

#[test]
fn parts_on_microcontrollers_are_modules_that_give_the_runs_values() {
    let dir = scratch("modules");
    let actor = std::fs::read(ACTOR).expect("build the solver first: cargo build --release --target wasm32-unknown-unknown");
    let start: Vec<u8> = (0..60).flat_map(|p| (((p * 7 + 3) % 11) as f64 / 11.0).to_le_bytes()).collect();
    std::fs::write(dir.join("start.f64"), &start).unwrap();
    let problem = |kind: &str, coefficients: &str| {
        format!(
            "[problem]\nkind = \"{kind}\"\ngrid = [10, 6]\nspacing = 0.1\ndt = 0.0025\nsteps = 40\n[coefficients]\n{coefficients}\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n",
            dyne_split::sha256::sha256_hex(&start)
        )
    };
    let (file, devices) = (dir.join("problem.toml"), dir.join("device.yaml"));
    let cases = [("heat", "alpha = 0.5", ["f64"; 3]), ("wave", "c = 1.0", ["f64"; 3]), ("vibration", "k = 1000\nm = 1", ["f64"; 3]), ("heat", "alpha = 0.5", ["f32"; 3]), ("advection_upwind", "u_x = 1.5\nu_y = 0.5", ["f64"; 3]), ("advection_upwind", "u_x = 1.5\nu_y = 0.5", ["f32"; 3]), ("anisotropic_diffusion", "alpha_x = 0.9\nalpha_y = 0.1", ["f64"; 3]), ("anisotropic_diffusion", "alpha_x = 0.9\nalpha_y = 0", ["f32"; 3]), ("fourth_order", "kappa = 0.0005", ["f64"; 3]), ("one_way_pair", "alpha = 0.5\nalpha_source = 0.3\ngamma = 2", ["f64"; 3]), ("wave", "c = 1.0", ["f32"; 3]), ("vibration", "k = 1000\nm = 1", ["f32"; 3]), ("heat", "alpha = 0.5", ["q15.16", "f64", "q7.24"])];
    for (n, (kind, coefficients, formats)) in cases.into_iter().enumerate() {
        std::fs::write(&file, problem(kind, coefficients)).unwrap();
        std::fs::write(&devices, map(formats, "mcu")).unwrap();
        let out = dir.join(format!("out-{n}"));
        let text = ok(&["partition", s(&file), "--devices", s(&devices), "--actor", ACTOR, "-o", s(&out)]);
        let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
        for part in 0..3 {
            let name = format!("parts/part-{part:04}.wasm");
            assert!(text.contains(&name) && plan.contains(&format!("\"artifact\":\"{name}\"")), "{text}{plan}");
            let module = std::fs::read(out.join(&name)).unwrap();
            assert!(module.len() > actor.len() && plan.contains(&dyne_split::sha256::sha256_hex(&module)));
            assert!(!out.join(format!("parts/part-{part:04}.json")).exists());
        }
        ok(&["verify", s(&out)]);
        let ran = ok(&["run", s(&out), "--verify-single"]);
        assert!(ran.contains("the parts' modules on simulated boards give the same values bit for bit: yes\n"), "{ran}");
        assert!(ran.trim_end().ends_with(": yes"), "{ran}");
        // a module is exchanged only for a module of the same part, and a changed one is found
        fails(&["replace", s(&out), "--part", "0", "--artifact", s(&file)], "E_BAD_INPUT");
        fails(&["replace", s(&out), "--part", "0", "--artifact", s(&out.join("parts/part-0001.wasm"))], "E_INTERFACE_MISMATCH");
        assert!(ok(&["replace", s(&out), "--part", "0", "--artifact", s(&out.join("parts/part-0000.wasm"))]).starts_with("part 0: parts/part-0000.wasm replaced"));
        std::fs::write(out.join("parts/part-0001.wasm"), &actor).unwrap();
        fails(&["verify", s(&out)], "E_PLAN_INVALID");
        fails(&["run", s(&out), "--verify-single"], "E_PLAN_INVALID");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_command_brings_its_own_solver_also_for_the_fallback_plans() {
    let dir = scratch("own");
    let (file, devices) = (dir.join("problem.toml"), dir.join("device.yaml"));
    std::fs::write(&file, "[problem]\nkind = \"heat\"\ngrid = [30]\nspacing = 0.1\ndt = 0.0025\nsteps = 20\n[coefficients]\nalpha = 0.5\n").unwrap();
    std::fs::write(&devices, map(["f64"; 3], "cpu").replace("class: mcu", "class: mcu, flops: 1000000000").replace("class: cpu", "class: cpu, flops: 1000000000")).unwrap();
    std::fs::write(dir.join("runtime.yaml"), "version: 1\nevents:\n  - {step: 5, stop_device: m1}\n").unwrap();
    let mut shas = Vec::new();
    for (n, more) in [&[][..], &["--recovery", "rollback"][..], &["--recovery", "rollback", "--actor", ACTOR][..]].into_iter().enumerate() {
        let out = dir.join(format!("out-{n}"));
        let text = ok(&[&["partition", s(&file), "--devices", s(&devices), "-o", s(&out)][..], more].concat());
        // the two microcontrollers have modules, the computer keeps its description
        assert_eq!(text.matches(".wasm (").count(), 2, "{text}");
        let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
        assert!(!plan.contains("\"artifact\":null") && plan.matches(".wasm\"").count() == 2, "{plan}");
        ok(&["verify", s(&out)]);
        assert!(ok(&["run", s(&out), "--verify-single"]).trim_end().ends_with("equal to one device bit for bit: yes"));
        assert!(ok(&["run", s(&out), "--runtime", s(&dir.join("runtime.yaml")), "--verify-single"]).contains("bit for bit: yes"));
        shas.push(std::fs::read(out.join("parts/part-0000.wasm")).or_else(|_| std::fs::read(out.join("parts/part-0001.wasm"))).unwrap());
        if n > 0 {
            // a device switches to a fallback plan: its parts on microcontrollers have modules too, beside the plan
            let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("fallback/without-m1.json")).unwrap()).unwrap();
            for part in &plan.parts {
                let name = part.artifact.as_ref().unwrap();
                assert_eq!(name.ends_with(".wasm"), part.target.0 == "mcu");
                let bytes = std::fs::read(out.join("fallback/without-m1").join(name)).unwrap();
                assert_eq!(part.artifact_sha256.as_deref(), Some(dyne_split::sha256::sha256_hex(&bytes).as_str()));
            }
            assert!(plan.parts.iter().any(|p| p.target.0 == "mcu"));
        }
    }
    assert_eq!(shas[0], shas[1]);
    assert_ne!(shas[0], shas[2]);
    // a problem the solver has no arithmetic for: planned as before, without artifacts, and the plan says why
    let flow = dir.join("flow.toml");
    std::fs::write(&flow, "[problem]\nkind = \"lbm2d\"\ngrid = [30, 30]\nspacing = 1\ndt = 1\nsteps = 20\n[coefficients]\ntau = 0.8\n").unwrap();
    let out = dir.join("flow");
    let text = ok(&["partition", s(&flow), "--devices", s(&devices), "-o", s(&out)]);
    let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
    assert!(text.contains("no artifact for part(s) ") && plan.contains("no artifact for part(s) ") && plan.contains("the lattice Boltzmann solver is the three-dimensional one"), "{text}{plan}");
    assert_eq!(plan.matches("\"artifact\":null").count(), 2, "{plan}");
    ok(&["verify", s(&out)]);
    // f32 beside f64, in the realtime mode: the two sides of a cut would not compute the same flux, so no modules
    let (mixed, out) = (dir.join("mixed.yaml"), dir.join("mixed"));
    std::fs::write(&mixed, map(["f32", "f64", "f64"], "mcu").replace("class: mcu", "class: mcu, flops: 1000000000").replace("kind: wireless", "kind: wireless, latency_s: 0.0001")).unwrap();
    let text = ok(&["partition", s(&file), "--devices", s(&mixed), "--mode", "realtime", "-o", s(&out)]);
    assert!(text.contains("no artifact for part(s) ") && text.contains("some parts compute in f32") && !text.contains("mode exact") && !text.contains("synchronous mode"), "{text}");
    // no device of the map takes the solver; a file that is not there, and one that is not a solver
    fails(&["partition", s(&file), "--devices", "3", "--actor", ACTOR, "-o", s(&dir.join("none"))], "E_BAD_INPUT");
    fails(&["partition", s(&file), "--devices", s(&devices), "--actor", s(&dir.join("absent.wasm")), "-o", s(&dir.join("none"))], "E_BAD_INPUT");
    fails(&["partition", s(&file), "--devices", s(&devices), "--actor", s(&file), "-o", s(&dir.join("none"))], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}
