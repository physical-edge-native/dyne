//! Linear physics solvers in place of small models (issue #606): flow, waves, vibration, diffusion along axes and of fourth order, each
//! converted and put in place of a trained small model, and compared with dyne's own split run of the same problem.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

#[allow(dead_code)]
mod common;

use std::path::{Path, PathBuf};

fn dyne(args: &[&str]) -> Result<String, String> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).map_err(|e| e.to_json())
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-solvers-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn problem(kind: &str, grid: &str, boundary: &str, rest: &str) -> String {
    format!("[problem]\nkind = \"{kind}\"\ngrid = [{grid}]\nspacing = 0.1\ndt = 0.001\nsteps = 25\n\n[boundary]\nkind = \"{boundary}\"\n\n{rest}\n")
}

/// The name, the problem, and the values of a place.
fn problems() -> Vec<(&'static str, String, usize)> {
    vec![
        ("heat", problem("heat", "8, 6", "insulated", "[coefficients]\nalpha = 0.5"), 1),
        ("flow", problem("advection_upwind", "8, 6", "periodic", "[flow]\nvelocity = [30, -20]"), 1),
        ("axes", problem("anisotropic_diffusion", "8, 6", "insulated", "[coefficients]\nalpha_x = 2\nalpha_y = 0.05"), 1),
        ("fourth", problem("fourth_order", "9, 7", "insulated", "[coefficients]\nkappa = 0.001"), 1),
        ("wave", problem("wave", "8, 6", "insulated", "[coefficients]\nc = 40"), 2),
        ("wave-3d", problem("wave", "5, 4, 3", "fixed", "[coefficients]\nc = 30"), 2),
        ("vibration", problem("vibration", "14", "fixed", "[coefficients]\nk = 40000\nm = 1"), 2),
        // (every population is compared)
        ("air", problem("lbm", "8, 6", "insulated", "[coefficients]\ntau = 0.8"), 1),
        ("air-3d", problem("lbm", "4, 4, 3", "periodic", "[coefficients]\ntau = 0.6"), 1),
    ]
}

/// The values after the run of `out`: of a place with two values the first.
fn values(dir: &Path, out: &Path, each: usize) -> Vec<f64> {
    let stats = dir.join("stats.json");
    dyne(&["run", s(out), "--verify-single", "--stats", s(&stats)]).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let text = std::fs::read_to_string(stats).unwrap();
    assert!(text.contains("\"equal_to_single\":true"), "{}", out.display());
    let all: Vec<f64> = text.split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|v| v.parse().unwrap()).collect();
    all.into_iter().step_by(each).collect()
}

fn far(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
    norm(&mut a.iter().zip(b).map(|(a, b)| a - b)) / norm(&mut b.iter().copied())
}

const TRAINED: [&str; 11] = ["--ai-mode", "structure-native", "--allow-unverified", "--direct-conversion", "forbid", "--max-steps", "3", "--metric-threshold", "none", "--data-gen", "seed=3,count=16"];

#[test]
fn a_solver_is_converted_and_takes_the_place_of_small_models() {
    for (name, text, each) in problems() {
        let dir = scratch(name);
        let file = dir.join("problem.toml");
        std::fs::write(&file, &text).unwrap();
        let split = |out: &str, more: &[&str]| {
            dyne(&[&["partition", s(&file), "--devices", "3", "-o", s(&dir.join(out))][..], more].concat()).unwrap_or_else(|e| panic!("{name}: {e}"));
            dir.join(out)
        };
        let solver = values(&dir, &split("exact", &[]), 1);
        // the problem's own step as small models: the solver's values but for rounding
        let own = split("own", &["--ai-mode", "structure-native"]);
        dyne(&["verify", s(&own)]).unwrap();
        assert!(far(&values(&dir, &own, each), &solver) < 1e-12, "{name}");
        // trained small models (hardly: 3 steps), of which one after the other is replaced by the solver
        let mixed = split("mixed", &TRAINED);
        let mut before = far(&values(&dir, &mixed, each), &solver);
        assert!(before > 1e-3, "{name}: {before}");
        let parts = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(mixed.join("plan.json")).unwrap()).unwrap().parts.len();
        for part in 0..parts {
            let other = std::fs::read(mixed.join(format!("parts/part-{:04}.weights.json", (part + 1) % parts))).unwrap();
            let said = dyne(&["replace", s(&mixed), "--part", &part.to_string(), "--solver", s(&file)]).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(said.contains(&format!("one step of the {} solver", text.split('"').nth(1).unwrap())), "{said}");
            assert_eq!(std::fs::read(mixed.join(format!("parts/part-{:04}.weights.json", (part + 1) % parts))).unwrap(), other, "{name}: another part's weights");
            dyne(&["verify", s(&mixed)]).unwrap();
            // (split, and on one device: the same bits)
            before = far(&values(&dir, &mixed, each), &solver);
        }
        assert!(before < 1e-12, "{name}: {before}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A solver with other values per place, one that reads farther than the part is sent, and one that is unstable: refused, and the
/// directory stays as it was.
#[test]
fn a_solver_that_does_not_fit_is_refused() {
    let dir = scratch("refused");
    let all = problems();
    let write = |name: &str, text: &str| {
        std::fs::write(dir.join(name), text).unwrap();
        dir.join(name)
    };
    let heat = write("heat.toml", &all[0].1);
    let out = dir.join("out");
    dyne(&[&["partition", s(&heat), "--devices", "3", "-o", s(&out)][..], &TRAINED].concat()).unwrap();
    let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
    for (name, text, code) in [
        ("wave.toml", all[4].1.clone(), "E_INTERFACE_MISMATCH"),
        ("fourth.toml", all[3].1.replace("9, 7", "8, 6"), "E_INTERFACE_MISMATCH"),
        ("air.toml", problem("lbm", "8, 6, 4", "insulated", "[coefficients]\ntau = 0.8"), "E_INTERFACE_MISMATCH"),
        ("fast.toml", all[1].1.replace("[30, -20]", "[300, -20]"), "E_UNSTABLE"),
    ] {
        let e = dyne(&["replace", s(&out), "--part", "0", "--solver", s(&write(name, &text))]).unwrap_err();
        assert!(e.contains(code), "{name}: {e}");
        assert_eq!(std::fs::read_to_string(out.join("plan.json")).unwrap(), plan);
    }
    // the flow reads what heat reads, and fits
    dyne(&["replace", s(&out), "--part", "1", "--solver", s(&write("flow.toml", &all[1].1.replace("periodic", "insulated")))]).unwrap();
    dyne(&["verify", s(&out)]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Airflow is the solver's own step, so the small models have its bits, also where the devices compute in f32. In the real-time mode
/// they go on with populations that are a step old.
#[test]
fn airflow_as_small_models_has_the_solvers_bits() {
    let dir = scratch("bits");
    let file = dir.join("problem.toml");
    std::fs::write(&file, problem("lbm", "9, 7", "insulated", "[coefficients]\ntau = 0.7")).unwrap();
    for numeric in ["f64", "f32"] {
        let map = format!("networks:\n  - {{id: lan, kind: wired, devices: [a, b, c]}}\ndevices:\n  - {{id: a, class: cpu, numeric: {numeric}}}\n  - {{id: b, class: cpu, numeric: {numeric}}}\n  - {{id: c, class: cpu, numeric: {numeric}}}\n");
        std::fs::write(dir.join("map.yaml"), map).unwrap();
        let split = |out: &str, more: &[&str]| {
            dyne(&[&["partition", s(&file), "--devices", s(&dir.join("map.yaml")), "-o", s(&dir.join(out))][..], more].concat()).unwrap_or_else(|e| panic!("{numeric}: {e}"));
            dir.join(out)
        };
        let solver = values(&dir, &split("exact", &[]), 1);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&values(&dir, &split("own", &["--ai-mode", "structure-native"]), 1)), bits(&solver), "{numeric}");
        let late = split("late", &["--ai-mode", "structure-native", "--mode", "realtime", "--allow-unverified", "--set", "latency_factor=1"]);
        dyne(&["verify", s(&late)]).unwrap();
        let said = dyne(&["run", s(&late)]).unwrap();
        assert!(said.contains("up to 1 steps old"), "{said}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model that Dyne knows only through recorded pairs: its directory keeps the pairs, so a part can be replaced there too.
#[test]
fn a_solver_takes_the_place_of_a_part_of_a_model_known_through_recorded_pairs() {
    let dir = scratch("recorded");
    let (nx, ny) = (8usize, 6usize);
    let n = nx * ny;
    // one step of heat with insulated edges, written out here: alpha dt / dx^2 = 0.5 x 0.001 / 0.01
    let step = |u: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let (x, y) = (i % nx, i / nx);
                let near = [(x > 0).then(|| i - 1), (x + 1 < nx).then(|| i + 1), (y > 0).then(|| i - nx), (y + 1 < ny).then(|| i + nx)];
                u[i] + near.into_iter().flatten().map(|j| 0.05 * (u[j] - u[i])).sum::<f64>()
            })
            .collect()
    };
    let line = |k: u64| {
        let u = common::numbers_in(k, n, -1.0, 1.0);
        u.iter().chain(&step(&u)).map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ") + "\n"
    };
    std::fs::write(dir.join("pairs.txt"), (0..40).map(line).collect::<String>()).unwrap();
    // the file's operators are not read: any with as many numbers in and out
    let onnx = common::model_with(&[common::node("Tanh", &["x"], "y", &[])], &[], &[common::Input { name: "x", int: false, dims: &[Some(1), Some(n)] }], &["y"], false, 17);
    std::fs::write(dir.join("m.onnx"), onnx).unwrap();
    std::fs::write(dir.join("heat.toml"), problem("heat", "8, 6", "insulated", "[coefficients]\nalpha = 0.5")).unwrap();
    let at = |f: &str| dir.join(f).to_str().unwrap().to_string();
    let out = dir.join("out");
    dyne(&["partition", &at("m.onnx"), "--devices", "3", "--ai-mode", "structure-native", "--places", "8x6", "--data", &at("pairs.txt"), "--metric-threshold", "none", "--max-steps", "5", "-o", s(&out)]).unwrap();
    dyne(&["verify", s(&out)]).unwrap();
    // the pairs the user gave are not needed any more
    std::fs::remove_file(dir.join("pairs.txt")).unwrap();
    let value = || {
        let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
        (plan.guarantees.task_metric.unwrap().value.parse::<f64>().unwrap(), plan.parts.iter().filter(|p| p.solver == "classical").count())
    };
    let mut last = value();
    assert_eq!(last.1, 0);
    for part in ["1", "0", "2"] {
        dyne(&["replace", s(&out), "--part", part, "--solver", &at("heat.toml")]).unwrap();
        dyne(&["verify", s(&out)]).unwrap();
        let now = value();
        // the recorded answers are the solver's, so every part that is replaced brings the measure nearer to 1
        assert!(now.0 > last.0 && now.1 == last.1 + 1, "{last:?} {now:?}");
        last = now;
    }
    // (the small models compute in 32 bits, as the file's numbers are)
    assert!(last.0 > 1.0 - 1e-6, "{last:?}");
    // a directory that says too little about the model is refused, and stays
    std::fs::write(out.join("original.json"), "{\"file\":\"m.onnx\",\"inputs\":48,\"outputs\":48}\n").unwrap();
    let e = dyne(&["replace", s(&out), "--part", "1", "--solver", &at("heat.toml")]).unwrap_err();
    assert!(e.contains("E_BAD_INPUT") && e.contains("original.json"), "{e}");
    assert_eq!(value(), last);
    std::fs::remove_dir_all(&dir).unwrap();
}
