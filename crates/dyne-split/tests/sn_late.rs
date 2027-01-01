//! What a plan says of a converted model with late and lost values in the real-time mode (`dyne_split::sn::late`, issue #669).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::{Path, PathBuf};

use dyne_split::plan::PartitionPlan;
use dyne_split::sn::mailbox::all_late;
use dyne_split::sn::realtime::{moving, series, Given, Model};
use dyne_split::sn::run::Loaded;

fn dyne(args: &[&str]) -> Result<String, String> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).map_err(|e| e.to_json())
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-late-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const REALTIME: [&str; 8] = ["--ai-mode", "structure-native", "--devices", "3", "--metric-threshold", "none", "--mode", "realtime"];

/// `kind` on 8 x 6 places, converted into `dir/out`.
fn convert(dir: &Path, kind: &str, edges: &str, coefficients: &str, more: &[&str]) -> Result<PathBuf, String> {
    let (file, out) = (dir.join("p.toml"), dir.join("out"));
    std::fs::write(&file, format!("[problem]\nkind = \"{kind}\"\ngrid = [8, 6]\nspacing = 0.1\ndt = 0.001\nsteps = 20\n\n[boundary]\nkind = \"{edges}\"\n\n{coefficients}\n")).unwrap();
    dyne(&[&["partition", s(&file), "-o", s(&out)][..], &REALTIME, more].concat()).map(|_| out)
}

fn stability(out: &Path) -> (String, String, Vec<(String, String)>) {
    let st = PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap().guarantees.stability;
    (st.status, st.method, st.evidence)
}

fn says<'a>(e: &'a [(String, String)], key: &str) -> &'a str {
    &e.iter().find(|(k, _)| k.contains(key)).unwrap_or_else(|| panic!("no {key:?} in {e:?}")).1
}

fn size(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(if v.is_nan() { f64::INFINITY } else { v.abs() }))
}

/// The largest value of any step over the largest first value, for delays and losses of many kinds.
fn worst(out: &Path, steps: u64) -> f64 {
    let model = Loaded::from_dir(out).unwrap();
    let n = model.arrangement.elements_in;
    let mut most = 0.0f64;
    for late in [0, 1, 3, 8] {
        for loss in [0.0, 0.3, 1.0] {
            for first in [moving(&[n], 5, 0).concat(), (0..n).map(|k| if k % 2 == 0 { 1.0 } else { -1.0 }).collect()] {
                series(&model, &Given::First(vec![first.clone()]), steps, all_late(model.workers(), late), loss, late, &mut |_, now, _| most = most.max(size(&now.concat()) / size(&first))).unwrap();
            }
        }
    }
    most
}

#[test]
fn what_is_shown_of_a_problems_own_coefficients_needs_no_permission() {
    for (kind, edges, rest, method) in [
        ("heat", "insulated", "[coefficients]\nalpha = 2.5", "late_values_bounded"),
        ("heat", "insulated", "[coefficients]\nalpha = 0.7", "late_values_bounded"),
        ("heat", "fixed", "[coefficients]\nalpha = 2.5", "late_values_contraction"),
        ("advection_upwind", "periodic", "[flow]\nvelocity = [30, -20]", "late_values_bounded"),
        ("anisotropic_diffusion", "insulated", "[coefficients]\nalpha_x = 2\nalpha_y = 0.05", "late_values_bounded"),
    ] {
        let dir = scratch(kind);
        let out = convert(&dir, kind, edges, rest, &[]).unwrap_or_else(|e| panic!("{kind} {rest}: {e}"));
        let (status, said, evidence) = stability(&out);
        assert_eq!((&*status, &*said), ("verified", method), "{kind} {rest}: {evidence:?}");
        assert!(says(&evidence, "what holds").starts_with("no value leaves the range of the first ones"));
        assert!(says(&evidence, "not shown").contains("one device") && says(&evidence, "holds for").contains("every loss"));
        dyne(&["verify", s(&out)]).unwrap();
        dyne(&["run", s(&out), "--steps", "5"]).unwrap();
        // (1e-13: the rounding of the steps)
        let most = worst(&out, 60);
        assert!(most <= 1.0 + 1e-13, "{kind} {rest}: {most}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn waves_are_not_verified_and_do_grow() {
    let dir = scratch("wave");
    let c = "[coefficients]\nc = 40";
    let e = convert(&dir, "wave", "insulated", c, &[]).unwrap_err();
    assert!(e.contains("E_STABILITY_UNVERIFIED") && e.contains("best weighted bound found: 2.") && !dir.join("out").exists(), "{e}");
    let out = convert(&dir, "wave", "insulated", c, &["--allow-unverified"]).unwrap();
    let (status, method, evidence) = stability(&out);
    assert_eq!((&*status, &*method), ("unverified", "late_values"), "{evidence:?}");
    dyne(&["verify", s(&out)]).unwrap();
    assert!(worst(&out, 300) > 100.0);
    // the plan cannot claim more
    let path = out.join("plan.json");
    let text = std::fs::read_to_string(&path).unwrap();
    for (from, to) in [
        ("\"status\":\"unverified\",\"method\":\"late_values\"", "\"status\":\"verified\",\"method\":\"late_values_bounded\""),
        ("\"status\":\"unverified\",\"method\":\"late_values\"", "\"status\":\"verified\",\"method\":\"late_values\""),
        ("best weighted bound found\",\"value\":\"2.", "best weighted bound found\",\"value\":\"0."),
        ("influences on a value\",\"value\":\"3.", "influences on a value\",\"value\":\"1."),
    ] {
        assert!(text.contains(from), "{from}: {text}");
        std::fs::write(&path, text.replace(from, to)).unwrap();
        let e = dyne(&["verify", s(&out)]).unwrap_err();
        assert!(e.contains("E_PLAN_INVALID"), "{from}: {e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_model_trained_under_a_limit_is_verified_and_one_without_is_not() {
    let dir = scratch("trained");
    let heat = "[coefficients]\nalpha = 0.5";
    const TRAIN: [&str; 6] = ["--direct-conversion", "forbid", "--max-steps", "250", "--data-gen", "seed=3,count=24"];
    let with = |more: &[&str]| convert(&dir, "heat", "insulated", heat, &[&TRAIN[..], more].concat());
    let e = with(&[]).unwrap_err();
    assert!(e.contains("E_STABILITY_UNVERIFIED") && e.contains("--max-influence"), "{e}");
    let measure = |out: &Path| PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap().guarantees.task_metric.unwrap().value.parse::<f64>().unwrap();
    let out = with(&["--allow-unverified"]).unwrap();
    let (status, _, evidence) = stability(&out);
    assert!(status == "unverified" && says(&evidence, "can give at all").parse::<f64>().unwrap() > 1.0, "{evidence:?}");
    let free = measure(&out);

    let out = with(&["--max-influence", "0.95"]).unwrap();
    let (status, method, evidence) = stability(&out);
    let bound: f64 = says(&evidence, "bound of all influences").parse().unwrap();
    assert!(status == "verified" && method == "late_values_contraction" && bound <= 0.95, "{evidence:?}");
    dyne(&["verify", s(&out)]).unwrap();
    // it has learned something, and the limit costs accuracy
    let limited = measure(&out);
    assert!(limited > 0.5 && limited < free, "{limited} and {free}");
    // what the plan says holds: the two numbers of the range
    let holds = says(&evidence, "what holds");
    let numbers: Vec<f64> = holds.split_whitespace().filter_map(|w| w.trim_end_matches(',').parse().ok()).collect();
    let model = Loaded::from_dir(&out).unwrap();
    let n = model.arrangement.elements_in;
    for amplitude in [0.0, 0.01, 1.0, 50.0] {
        let first: Vec<f64> = moving(&[n], 8, 0).concat().iter().map(|x| x * amplitude).collect();
        let allowed = (numbers[0] * size(&first)).max(numbers[1]);
        series(&model, &Given::First(vec![first]), 40, all_late(model.workers(), 2), 0.5, 3, &mut |_, now, _| assert!(size(&now.concat()) <= allowed, "{holds}: {}", size(&now.concat()))).unwrap();
    }
    // two runs from different first values come together
    let end = |seed: u64| series(&model, &Given::First(vec![moving(&[n], seed, 0).concat()]), 400, all_late(model.workers(), 1), 0.3, 3, &mut |_, _, _| {}).unwrap().last.concat();
    let apart = size(&end(1).iter().zip(&end(2)).map(|(a, b)| a - b).collect::<Vec<_>>());
    assert!(apart < 1e-3, "{apart}");

    for (value, more) in [("1", &TRAIN[..]), ("0", &TRAIN[..]), ("much", &TRAIN[..]), ("0.9", &[][..])] {
        let e = convert(&dir, "heat", "insulated", heat, &[more, &["--max-influence", value]].concat()).unwrap_err();
        assert!(e.contains("E_BAD_INPUT") && e.contains("--max-influence"), "{value}: {e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
