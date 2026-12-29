//! The number format of the devices (`numeric` in the device map, requirement REQ-MAP-3 of issue #561) and the
//! runs of the built-in problems: a run never computes in another format than the plan names and calls it equal.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-formats-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs `dyne` with these arguments. The tests here are not about the plans for the loss of a device, which
/// `dyne partition` makes without being asked and which take one more split per device, so they turn them off.
fn dyne(args: &[&str]) -> Output {
    let asked = ["--fallback-plans", "--recovery", "--replicas", "--checkpoint-interval", "--global-replica", "--allow-no-fallback"];
    let never: &[&str] = if args.first() == Some(&"partition") && !args.iter().any(|a| asked.contains(a)) { &["--fallback-plans", "never"] } else { &[] };
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).args(never).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace('\r', "")
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn problem(kind: &str) -> String {
    let (dt, coefficients) = match kind {
        "heat" => ("0.001", "alpha = 0.5"),
        "wave" => ("0.01", "c = 1.0"),
        "vibration" => ("0.01", "k = 1.0\nm = 1.0"),
        "lbm" => ("1", "tau = 0.8"),
        "poisson" => ("1", ""),
        "advection_upwind" => ("0.01", "u_x = 1.0\nu_y = 0.5"),
        other => panic!("{other}"),
    };
    let grid = if kind == "lbm" { "[8, 6, 4]" } else { "[12, 8]" };
    let spacing = if kind == "lbm" { "1" } else { "0.05" };
    let boundary = if kind == "poisson" { "\n[boundary]\nkind = \"fixed\"\n" } else { "" };
    format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = {spacing}\ndt = {dt}\nsteps = 20\n{boundary}\n[coefficients]\n{coefficients}\n")
}

/// Two processors with the given number formats (`None`: the class's own).
fn devices(class: &str, formats: [Option<&str>; 2]) -> String {
    let one = |id: &str, f: Option<&str>| format!("  - {{id: {id}, class: {class}, flops: 1000000000, memory_bytes: 1000000{}}}\n", f.map_or(String::new(), |f| format!(", numeric: {f}")));
    format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [left, right]}}\ndevices:\n{}{}", one("left", formats[0]), one("right", formats[1]))
}

/// The output directory of a split over both devices.
fn split(dir: &Path, kind: &str, devices: &str, more: &[&str]) -> PathBuf {
    let (model, map, out) = (dir.join("problem.toml"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&model, problem(kind)).unwrap();
    std::fs::write(&map, devices).unwrap();
    let mut args = vec!["partition", s(&model), "--devices", s(&map), "-o", s(&out)];
    args.extend(more);
    let o = dyne(&args);
    assert!(o.status.success(), "{kind}: {}", text(&o.stderr));
    out
}

/// The output directory of an exact plan over devices of two formats, which `dyne partition` does not make: made for
/// two devices of the format `first`, and the plan then names `second` for the device `right`.
fn split_mixed(dir: &Path, kind: &str, first: Option<&str>, second: &str) -> PathBuf {
    let out = split(dir, kind, &devices("cpu", [first, first]), &[]);
    let path = out.join("plan.json");
    let plan = std::fs::read_to_string(&path).unwrap();
    let place = plan.find("\"device\":\"right\"").unwrap();
    let old = format!("\"numeric\":\"{}\"", first.unwrap_or("f64"));
    let changed = format!("{}{}", &plan[..place], plan[place..].replacen(&old, &format!("\"numeric\":\"{second}\""), 1));
    assert_ne!(plan, changed);
    std::fs::write(&path, changed).unwrap();
    out
}

/// The run stops, and the error names the device and its format.
fn stops(args: &[&str], device: &str, format: &str) {
    let o = dyne(args);
    let error = text(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{args:?} ran: {}", text(&o.stdout));
    assert!(error.contains("E_MODE_UNSUPPORTED") && error.contains(device) && error.contains(format), "{args:?}: {error}");
}

/// The run stops at a plan that was edited to name another format than its inputs give.
fn stops_at_the_plan(args: &[&str]) {
    let o = dyne(args);
    let error = text(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{args:?} ran: {}", text(&o.stdout));
    assert!(error.contains("E_PLAN_INVALID") && error.contains("f32"), "{args:?}: {error}");
}

const KINDS: [&str; 6] = ["heat", "wave", "vibration", "lbm", "poisson", "advection_upwind"];

#[test]
fn a_format_a_run_does_not_compute_in_stops_it() {
    for kind in KINDS {
        let dir = scratch(&format!("half-{kind}"));
        let out = split(&dir, kind, &devices("cpu", [Some("f16"), Some("f16")]), &[]);
        stops(&["run", s(&out)], "left", "f16");
        stops(&["run", s(&out), "--verify-single"], "left", "f16");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn different_floating_point_formats_have_no_exact_run() {
    for kind in KINDS {
        let dir = scratch(&format!("mixed-{kind}"));
        let out = split_mixed(&dir, kind, None, "f32");
        // no split makes such a plan, and the command does not take it from a file
        stops_at_the_plan(&["run", s(&out), "--verify-single"]);
        // the check of the formats itself, for a caller that has such a plan
        let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
        let e = dyne_split::formats::problem_run(&plan, kind).err().unwrap_or_else(|| panic!("{kind}: a run over two formats"));
        assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("`right`") && e.message.contains("f32"), "{kind}: {}", e.message);
        std::fs::remove_dir_all(&dir).unwrap();
    }
    // fixed point goes with 64-bit floating point in the heat step, not with 32-bit
    let dir = scratch("mixed-fixed");
    let out = split_mixed(&dir, "heat", Some("q15.16"), "f32");
    stops_at_the_plan(&["run", s(&out)]);
    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert!(dyne_split::formats::problem_run(&plan, "heat").is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_self_healing_run_checks_the_formats_too() {
    for kind in KINDS {
        let dir = scratch(&format!("healing-{kind}"));
        // these two are computed in 64 bits only, and the others in one format
        let wide = matches!(kind, "poisson" | "advection_upwind");
        let out = if wide { split(&dir, kind, &devices("cpu", [Some("f32"), Some("f32")]), &[]) } else { split_mixed(&dir, kind, None, "f32") };
        let runtime = dir.join("runtime.yaml");
        std::fs::write(&runtime, "version: 1\nclock: mock\n").unwrap();
        let run = ["run", s(&out), "--runtime", s(&runtime)];
        if wide {
            stops(&run, "left", "f32");
        } else {
            stops_at_the_plan(&run);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The split says at once when `dyne run --runtime` cannot go on after a loss, and says it only then.
#[test]
fn a_split_says_when_a_loss_cannot_be_run_through() {
    for kind in KINDS {
        for (name, formats, mode) in [("f64", [None, None], "exact"), ("f32", [Some("f32"), Some("f32")], "exact"), ("both", [None, Some("f32")], "realtime")] {
            let dir = scratch(&format!("loss-{kind}-{name}"));
            let (model, map, out, runtime) = (dir.join("problem.toml"), dir.join("device.yaml"), dir.join("out"), dir.join("runtime.yaml"));
            std::fs::write(&model, problem(kind)).unwrap();
            std::fs::write(&map, devices("cpu", formats)).unwrap();
            let made = dyne(&["partition", s(&model), "--devices", s(&map), "--recovery", "rollback", "--mode", mode, "-o", s(&out)]);
            assert!(made.status.success(), "{kind}, {name}: {}", text(&made.stderr));
            let said = text(&made.stdout);
            std::fs::write(&runtime, format!("version: 1\nclock: mock\nevents:\n  - {{step: 3, stop_device: right}}\n")).unwrap();
            let run = dyne(&["run", s(&out), "--runtime", s(&runtime)]);
            let error = text(&run.stderr);
            assert!(run.status.success() || error.contains("E_MODE_UNSUPPORTED"), "{kind}, {name}: {error}");
            assert_eq!(said.contains("note: `dyne run"), !run.status.success(), "{kind}, {name}: {said}\n{error}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

#[test]
fn the_library_runs_of_a_plan_check_the_formats() {
    use dyne_split::{commands::{self, Input, PartitionSettings}, device_map::DeviceMapInput, error::ErrorCode};
    let dir = scratch("library");
    let model = dir.join("problem.toml");
    std::fs::write(&model, problem("heat")).unwrap();
    let file = dyne_split::problem_file::read_file(&model).unwrap();
    let mut made = commands::partition(&Input::read(&model).unwrap(), &DeviceMapInput::from_yaml(&devices("cpu", [None, None])).unwrap(), &PartitionSettings::default()).unwrap();
    made.plan.parts[1].target.1 = "f32".to_string();
    let start = file.initial_state().unwrap();
    let e = dyne_split::builtin_run::run_builtin_plan("heat", &file.instance, &start, &made.plan, &made.demand, 3).err().expect("another format ran");
    assert_eq!(e.code, ErrorCode::ModeUnsupported);
    // the realtime run computes every part in its own floating-point format, but knows f32 and f64 only
    let mut half = made.clone();
    half.plan.parts[1].target.1 = "f16".to_string();
    let e = dyne_split::realtime_run::run_builtin_realtime_plan("heat", &file.instance, &start, &half.plan, &half.demand, 3, &|_, s| Some(s), Some(1e-5)).err().expect("another format ran");
    assert_eq!(e.code, ErrorCode::ModeUnsupported);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run in 64 bits is what it was: naming the format changes nothing.
#[test]
fn devices_in_64_bits_run_as_before() {
    for kind in ["heat", "wave", "vibration", "lbm"] {
        let dir = scratch(&format!("double-{kind}"));
        let out = split(&dir, kind, &devices("gpu", [Some("f64"), Some("f64")]), &[]);
        let o = dyne(&["run", s(&out), "--verify-single"]);
        assert!(o.status.success() && text(&o.stdout).contains("equal to one device bit for bit: yes"), "{kind}: {}", text(&o.stderr));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_realtime_run_checks_the_formats_too() {
    for (kind, format) in [("vibration", "q12.3"), ("wave", "q12.3"), ("lbm", "f16"), ("heat", "f16")] {
        let dir = scratch(&format!("realtime-{kind}-{format}"));
        let out = split(&dir, kind, &devices("cpu", [None, Some(format)]), &["--mode", "realtime"]);
        stops(&["run", s(&out)], "right", format);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The explicit heat step on an insulated 2D grid, written here in `f32`.
fn heat_in_f32(start: &[f64], nx: usize, k: f32, steps: u64) -> Vec<f32> {
    let mut u: Vec<f32> = start.iter().map(|&x| x as f32).collect();
    let ny = u.len() / nx;
    for _ in 0..steps {
        let old = u.clone();
        for y in 0..ny {
            for x in 0..nx {
                let v = x + nx * y;
                let west = if x > 0 { -(k * (old[v] - old[v - 1])) } else { 0.0 };
                let east = if x + 1 < nx { k * (old[v + 1] - old[v]) } else { 0.0 };
                let south = if y > 0 { -(k * (old[v] - old[v - nx])) } else { 0.0 };
                let north = if y + 1 < ny { k * (old[v + nx] - old[v]) } else { 0.0 };
                u[v] = old[v] + (((west + east) + south) + north);
            }
        }
    }
    u
}

/// The same grid's wave step from rest, in `f32`.
fn wave_in_f32(start: &[f64], nx: usize, k: f32, steps: u64) -> Vec<f32> {
    let mut u: Vec<f32> = start.iter().map(|&x| x as f32).collect();
    let mut before = u.clone();
    let ny = u.len() / nx;
    for step in 0..steps {
        let k = if step == 0 { 0.5 * k } else { k };
        let old = u.clone();
        for y in 0..ny {
            for x in 0..nx {
                let v = x + nx * y;
                let west = if x > 0 { -(k * (old[v] - old[v - 1])) } else { 0.0 };
                let east = if x + 1 < nx { k * (old[v + 1] - old[v]) } else { 0.0 };
                let south = if y > 0 { -(k * (old[v] - old[v - nx])) } else { 0.0 };
                let north = if y + 1 < ny { k * (old[v + nx] - old[v]) } else { 0.0 };
                let sum = ((west + east) + south) + north;
                u[v] = if step == 0 { old[v] + sum } else { (2.0 * old[v] - before[v]) + sum };
            }
        }
        before = old;
    }
    u
}

#[test]
fn the_32_bit_runs_have_the_bits_of_plain_32_bit_loops() {
    use dyne_split::builtin_run::{run_builtin_single, run_builtin_single_in, Arithmetic};
    for kind in ["heat", "wave"] {
        let dir = scratch(&format!("loops-{kind}"));
        let model = dir.join("problem.toml");
        std::fs::write(&model, problem(kind)).unwrap();
        let file = dyne_split::problem_file::read_file(&model).unwrap();
        let start = file.initial_state().unwrap();
        let states = run_builtin_single_in(Arithmetic::F32, kind, &file.instance, &start, 20).unwrap();
        // k = 0.5 * 0.001 / 0.05^2 = 0.2 and (1.0 * 0.01 / 0.05)^2 = 0.04
        let expected = if kind == "heat" { heat_in_f32(&start, 12, 0.2, 20) } else { wave_in_f32(&start, 12, 0.04, 20) };
        let last = states.last().unwrap();
        assert!(last.iter().zip(&expected).all(|(a, &b)| a.to_bits() == f64::from(b).to_bits()), "{kind}");
        assert_ne!(last, run_builtin_single(kind, &file.instance, &start, 20).unwrap().last().unwrap(), "{kind}: 32 bits are not 64");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

fn hash(report: &str) -> String {
    report.split("sha256 of the final values ").nth(1).unwrap_or_else(|| panic!("{report}")).split_whitespace().next().unwrap().to_string()
}

fn runs(args: &[&str]) -> String {
    let o = dyne(args);
    assert!(o.status.success(), "{args:?}: {}", text(&o.stderr));
    text(&o.stdout)
}

#[test]
fn devices_that_all_compute_in_32_bits_give_the_bits_of_one_such_device() {
    for kind in ["heat", "wave", "vibration", "lbm"] {
        let dir = scratch(&format!("single-{kind}"));
        // a GPU's own format is f32
        let out = split(&dir, kind, &devices("gpu", [None, None]), &[]);
        let ran = runs(&["run", s(&out), "--verify-single"]);
        assert!(ran.contains("compared with: f32\n") && ran.contains("equal to one device bit for bit: yes"), "{kind}: {ran}");
        // in 64 bits it is another state, and every value of this one is an f32
        let wide = split(&scratch(&format!("single-wide-{kind}")), kind, &devices("gpu", [Some("f64"), Some("f64")]), &[]);
        assert_ne!(hash(&ran), hash(&runs(&["run", s(&wide)])), "{kind}");
        let report = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings::default()).unwrap();
        assert!(report.values.iter().all(|&x| f64::from(x as f32).to_bits() == x.to_bits()), "{kind}");
        // self-healing: a device is lost on the way, and the bits are those of the undisturbed run
        let runtime = dir.join("runtime.yaml");
        std::fs::write(&runtime, "version: 1\nevents:\n  - {step: 9, stop_device: right}\n").unwrap();
        let healed = runs(&["run", s(&out), "--runtime", s(&runtime), "--record", s(&dir.join("rec")), "--verify-single"]);
        assert!(healed.contains("equal to one device bit for bit: yes"), "{kind}: {healed}");
        assert_eq!(hash(&healed), hash(&ran), "{kind}");
        assert!(runs(&["replay", s(&dir.join("rec/record.txt"))]).contains("\"first_difference\":null"), "{kind}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_realtime_run_computes_every_part_in_its_own_format() {
    for kind in ["heat", "wave", "vibration", "lbm"] {
        let mut seen = Vec::new();
        for (name, formats) in [("f64", [None, None]), ("f32", [Some("f32"), Some("f32")]), ("both", [None, Some("f32")])] {
            let dir = scratch(&format!("realtime-floats-{kind}-{name}"));
            let out = split(&dir, kind, &devices("cpu", formats), &["--mode", "realtime"]);
            // the messages arrive in time here: what differs from one device is the rounding alone
            let ran = runs(&["run", s(&out), "--verify-single"]);
            assert!(ran.contains("within the tolerance 1e-5: yes"), "{kind} {name}: {ran}");
            let zero = ran.contains("from one device: 0e0 ");
            assert_eq!(zero, name != "both", "{kind} {name}: {ran}");
            seen.push(hash(&ran));
            std::fs::remove_dir_all(&dir).unwrap();
        }
        assert!(seen[0] != seen[1] && seen[1] != seen[2] && seen[0] != seen[2], "{kind}: {seen:?}");
    }
}

/// The number after `label` in a report.
fn number(report: &str, label: &str) -> f64 {
    let rest = report.split(label).nth(1).unwrap_or_else(|| panic!("{label}: {report}"));
    rest.split([' ', ';', ':', ',', '\n', ')']).next().unwrap().parse().unwrap()
}

#[test]
fn fixed_point_in_the_realtime_mode_shows_the_conversions_error() {
    let mut errors = Vec::new();
    for format in ["q12.3", "q7.12", "q7.24"] {
        let dir = scratch(&format!("realtime-{format}"));
        let out = split(&dir, "heat", &devices("cpu", [None, Some(format)]), &["--mode", "realtime"]);
        let ran = runs_or_not(&["run", s(&out)]);
        assert!(ran.contains(&format!("on right: {format}")), "{ran}");
        let error = number(&ran, "from one device: ");
        // the plan's tolerance is the one of a converted run, 1e-3; the coarse format is outside it, and says so
        assert_eq!(number(&ran, "within the tolerance "), 1e-3, "{ran}");
        assert!(ran.contains(if error <= 1e-3 { "1e-3: yes" } else { "1e-3: NO" }), "{ran}");
        // the bound of the conversion is stated, and that it proves nothing for the coarse format
        assert!(number(&ran, "after 20 steps: ") > 0.0, "{ran}");
        assert_eq!(ran.contains("says nothing about how good the result is"), format == "q12.3", "{ran}");
        errors.push(error);
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(errors[0] > 1e-3 && errors[0] > errors[1] && errors[1] > errors[2] && errors[2] > 0.0 && errors[2] < 1e-3, "{errors:?}");
}

fn runs_or_not(args: &[&str]) -> String {
    text(&dyne(args).stdout)
}

#[test]
fn a_bound_as_large_as_the_values_is_not_called_a_success() {
    for (format, useless) in [("q12.3", true), ("q7.24", false)] {
        let dir = scratch(&format!("bound-{format}"));
        let out = split(&dir, "heat", &devices("cpu", [Some(format), Some(format)]), &[]);
        let ran = runs(&["run", s(&out), "--verify-single"]);
        let (bound, size) = (number(&ran, "after 20 steps: "), number(&ran, "assumed magnitude of the values "));
        assert_eq!(bound >= size, useless, "{ran}");
        let last = ran.lines().find(|l| l.starts_with("within the bound of the fixed-point conversion: yes")).unwrap_or_else(|| panic!("{ran}"));
        assert_eq!(last.contains("says nothing about how good the result is"), useless, "{ran}");
        // without the comparison the report says it too
        assert_eq!(runs(&["run", s(&out)]).contains("says nothing about how good the result is"), useless);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// An exact split takes devices of one format only, and says which it left out and why; its run is bit-exact. The
/// realtime mode takes them all.
#[test]
fn an_exact_split_takes_devices_of_one_format() {
    for (kind, formats) in [("heat", [None, Some("f32")]), ("wave", [Some("f32"), None]), ("poisson", [None, Some("f32")])] {
        let dir = scratch(&format!("one-format-{kind}"));
        let out = split(&dir, kind, &devices("cpu", formats), &[]);
        let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
        assert_eq!(plan.matches("\"numeric\":").count(), 1, "{kind}: one part");
        assert!(plan.contains("\"device\":\"left\"") && plan.contains("another number format") && plan.contains("REQ-DET-2"), "{kind}: {plan}");
        assert!(runs(&["run", s(&out), "--verify-single"]).contains("bit for bit: yes"), "{kind}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
    let dir = scratch("one-format-realtime");
    let out = split(&dir, "heat", &devices("cpu", [None, Some("f32")]), &["--mode", "realtime"]);
    assert_eq!(std::fs::read_to_string(out.join("plan.json")).unwrap().matches("\"numeric\":").count(), 2);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The realtime run of heat sends values both ways, with a part in fixed point or without: the plan counts those, claims
/// no shared flux, and the run and `dyne verify` agree with it. The exact run has one flux per face.
#[test]
fn a_plan_with_a_fixed_point_part_counts_the_values_it_sends() {
    for mode in ["exact", "realtime"] {
        for format in ["q15.16", "f64"] {
            let form = if mode == "realtime" { "values" } else { "flux" };
            let dir = scratch(&format!("form-{mode}-{format}"));
            let out = split(&dir, "heat", &devices("cpu", [None, Some(format)]), &["--mode", mode]);
            let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
            assert_eq!(plan.matches("\"numeric\":").count(), 2);
            assert!(plan.contains(&format!("\"form\":\"{form}\"")), "{mode} {format}: {plan}");
            assert_eq!(plan.contains("conservation is not guaranteed") && plan.contains("not_guaranteed"), mode == "realtime", "{mode} {format}: {plan}");
            assert_eq!(plan.contains("shared_flux"), form == "flux" && mode == "exact", "{mode} {format}: {plan}");
            // (it compares what was sent with the plan, byte for byte)
            runs(&["run", s(&out), "--steps", "5"]);
            runs(&["verify", s(&out)]);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

/// The split says at once that its plan has no run here, and what to state for one; a plan with a run says nothing.
#[test]
fn the_split_says_when_its_plan_has_no_run() {
    let dir = scratch("note");
    let printed = |kind: &str, map: &str, more: &[&str]| {
        let (model, path, out) = (dir.join("problem.toml"), dir.join("device.yaml"), dir.join("out"));
        std::fs::write(&model, problem(kind)).unwrap();
        std::fs::write(&path, map).unwrap();
        let o = dyne(&[&["partition", s(&model), "--devices", s(&path), "-o", s(&out)][..], more].concat());
        assert!(o.status.success(), "{}", text(&o.stderr));
        let ran = dyne(&["run", s(&out)]);
        (text(&o.stdout), ran.status.success(), text(&ran.stderr))
    };
    let half = devices("cpu", [Some("f16"), None]);
    let both_half = devices("cpu", [Some("f16"), Some("f16")]);
    let cases = [
        // (in exact mode the device that computes in 64 bits is taken alone where there is one)
        ("heat", both_half.as_str(), &[][..], false),
        ("heat", half.as_str(), &[], true),
        ("heat", half.as_str(), &["--mode", "realtime"][..], false),
        ("wave", &devices("mcu", [Some("q15.16"), None]), &[], false),
        ("heat", &devices("mcu", [Some("q15.16"), None]), &[], true),
        ("wave", &devices("gpu", [Some("f64"), Some("f64")]), &[], true),
    ];
    for (kind, map, more, runs) in cases {
        let (out, ran, error) = printed(kind, map, more);
        assert_eq!((out.contains("note: `dyne run` cannot run this plan: the device `left`"), ran), (!runs, runs), "{kind} {more:?}: {out}{error}");
        assert_eq!(out.contains("state `numeric: f64`") && error.contains("state `numeric: f64`"), !runs, "{kind} {more:?}: {out}{error}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The bound a realtime run states: against the same run in 64 bits, with the same late and lost messages.
#[test]
fn the_conversions_bound_holds_with_late_and_lost_messages() {
    use dyne_split::{commands::{self, Input, PartitionSettings}, device_map::DeviceMapInput, fixed::Q, fixed_run::MixedDiffusion, realtime_run::{run_heat_realtime_fixed, RealtimeOptions}};
    let dir = scratch("late");
    let model = dir.join("problem.toml");
    std::fs::write(&model, problem("heat")).unwrap();
    let file = dyne_split::problem_file::read_file(&model).unwrap();
    let made = commands::partition(&Input::read(&model).unwrap(), &DeviceMapInput::from_yaml(&devices("cpu", [Some("q7.12"), None])).unwrap(), &PartitionSettings::default()).unwrap();
    let table = made.plan.exchange_table(&made.demand).unwrap();
    let start = file.initial_state().unwrap();
    let q = Q { int_bits: 7, frac_bits: 12 };
    let mixed = MixedDiffusion::new(&file, table.part.iter().map(|&p| (p == 0).then_some(q)).collect()).unwrap();
    // every message three steps late, and every fourth one lost
    let arrival = |_: usize, s: u64| (s % 4 != 1).then_some(s + 3);
    let options = RealtimeOptions { tolerance: 1.0, arrival: &arrival };
    let [a, b] = [mixed.clone(), mixed.floating()].map(|m| run_heat_realtime_fixed(&m, &file.instance, &start, &table, 20, &options).unwrap());
    let largest = a.states.last().unwrap().iter().zip(b.states.last().unwrap()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(largest > 0.0 && largest <= mixed.error_bound(20).unwrap(), "{largest:e} {:e}", mixed.error_bound(20).unwrap());
    assert!(b.final_error > 0.0 && a.deliveries.iter().all(|d| d.lost == 5 && d.late == 15), "{:?}", a.deliveries);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// In exact mode the owner of a cut face computes its flux and both sides apply it, in fixed point too. In realtime
/// mode a plan exchanges values and says so, and claims no conservation. The cut has
/// corners, where values and fluxes are different numbers of bytes.
#[test]
fn a_plan_with_fixed_point_states_what_its_run_sends() {
    for (name, formats) in [("mixed", ["q15.16", "f64", "q7.24"]), ("all", ["q15.16", "q3.20", "q7.24"]), ("float", ["f64", "f64", "f64"])] {
        for mode in ["exact", "realtime"] {
            let form = if mode == "exact" { "flux" } else { "values" };
            let dir = scratch(&format!("form-{name}-{mode}"));
            let map: String = formats.iter().enumerate().map(|(i, f)| format!("  - {{id: m{i}, class: mcu, flops: 1000000000, numeric: {f}}}\n")).collect();
            let map = format!("networks:\n  - {{id: radio, kind: wireless, latency_s: 0.0001, devices: [m0, m1, m2]}}\ndevices:\n{map}");
            let out = split(&dir, "heat", &map, &["--mode", mode]);
            let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
            assert!(!plan.interfaces.is_empty() && plan.interfaces.iter().all(|i| i.exchange.form.name() == form), "{form} {mode}");
            // in realtime mode the two sides use values of different ages, so nothing is kept to the last unit
            assert_eq!(!plan.guarantees.conservation.is_empty(), mode == "exact", "{form} {mode}");
            let report = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap();
            assert_eq!(report.equal_to_single, Some(true), "{}", report.text);
            for (interface, from, _, bytes, _) in &report.measured {
                let i = plan.interfaces.iter().find(|i| i.id == *interface).unwrap();
                assert_eq!(*bytes, if *from == i.a { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a }, "{form} {mode}");
            }
            let checked = dyne(&["verify", s(&out)]);
            assert!(checked.status.success(), "{name} {mode}: {}", String::from_utf8_lossy(&checked.stderr));
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

/// The transport step by a constant flow along both axes, insulated edges, written here in `f32`.
fn advection_in_f32(start: &[f64], nx: usize, c: [f32; 2], steps: u64) -> Vec<f32> {
    let mut u: Vec<f32> = start.iter().map(|&x| x as f32).collect();
    for _ in 0..steps {
        let old = u.clone();
        for v in 0..u.len() {
            let west = if v % nx > 0 { old[v - 1] } else { old[v] };
            let south = if v >= nx { old[v - nx] } else { old[v] };
            u[v] = old[v] - ((0.0 + c[0] * (old[v] - west)) + c[1] * (old[v] - south));
        }
    }
    u
}

/// Jacobi sweeps for `u = c + sum of the four neighbours / 4`, 0 outside, in `f32`.
fn poisson_in_f32(rhs: &[f64], nx: usize, sweeps: u64) -> Vec<f32> {
    let rhs: Vec<f32> = rhs.iter().map(|&x| x as f32).collect();
    let (mut u, n) = (vec![0.0f32; rhs.len()], rhs.len());
    for _ in 0..sweeps {
        let old = u.clone();
        for v in 0..n {
            let mut x = rhs[v];
            // the neighbours in the order of their numbers
            if v >= nx {
                x += 0.25 * old[v - nx];
            }
            if v % nx > 0 {
                x += 0.25 * old[v - 1];
            }
            if v % nx + 1 < nx {
                x += 0.25 * old[v + 1];
            }
            if v + nx < n {
                x += 0.25 * old[v + nx];
            }
            u[v] = x;
        }
    }
    u
}

#[test]
fn advection_and_the_poisson_solve_have_the_bits_of_plain_32_bit_loops() {
    use dyne_split::builtin_run::Arithmetic;
    let dir = scratch("loops-others");
    let model = dir.join("problem.toml");
    std::fs::write(&model, problem("advection_upwind")).unwrap();
    let file = dyne_split::problem_file::read_file(&model).unwrap();
    let start = file.initial_state().unwrap();
    let got = dyne_split::flow_run::run_advection_single_in(Arithmetic::F32, &file.instance, &file.velocity_schedule, &start, 20).unwrap();
    // 1.0 * 0.01 / 0.05 and 0.5 * 0.01 / 0.05
    let expected = advection_in_f32(&start, 12, [0.2, 0.1], 20);
    assert!(got.last().unwrap().iter().zip(&expected).all(|(a, &b)| a.to_bits() == f64::from(b).to_bits()));

    std::fs::write(&model, problem("poisson")).unwrap();
    let file = dyne_split::problem_file::read_file(&model).unwrap();
    let demand = dyne_split::matching::Demand::from_graph(&file.graph().unwrap().graph);
    let rhs = dyne_split::solvers::poisson_rhs(&file);
    // more sweeps than this tolerance allows are never done: it is 0
    let (got, sweeps, converged) = dyne_split::global::solve_single_in(Arithmetic::F32, &demand, &rhs, 0.0, 30);
    assert!(sweeps == 30 && !converged);
    let expected = poisson_in_f32(&rhs, 12, 30);
    assert!(got.iter().zip(&expected).all(|(a, &b)| a.to_bits() == f64::from(b).to_bits()));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every other equation on GPUs at their own format: the split gives one device's bits, all of them `f32`.
#[test]
fn the_other_equations_run_in_32_bits_too() {
    let others = [
        ("advection_upwind", problem("advection_upwind")),
        ("flow", problem("advection_upwind").replace("[coefficients]\nu_x = 1.0\nu_y = 0.5\n", "[flow]\nvelocity_schedule = [[0, 1.0, 0.5], [10, -1.0, 0.5]]\n")),
        ("anisotropic_diffusion", problem("heat").replace("\"heat\"", "\"anisotropic_diffusion\"").replace("alpha = 0.5", "alpha_x = 0.5\nalpha_y = 0.2")),
        ("fourth_order", problem("heat").replace("\"heat\"", "\"fourth_order\"").replace("alpha = 0.5", "kappa = 0.0001")),
        ("poisson", problem("poisson")),
    ];
    for (name, text_of) in others {
        let dir = scratch(&format!("others-{name}"));
        let model = dir.join("problem.toml");
        std::fs::write(&model, text_of).unwrap();
        let mut hashes = Vec::new();
        for format in [None, Some("f64")] {
            let (map, out) = (dir.join("device.yaml"), dir.join(format.unwrap_or("own")));
            std::fs::write(&map, devices("gpu", [format, format])).unwrap();
            runs(&["partition", s(&model), "--devices", s(&map), "-o", s(&out)]);
            let ran = runs(&["run", s(&out), "--verify-single"]);
            assert_eq!(ran.contains("compared with: f32\n"), format.is_none(), "{name}: {ran}");
            let report = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap();
            assert_eq!(report.equal_to_single, Some(true), "{name}: {ran}");
            assert_eq!(report.values.iter().all(|&x| f64::from(x as f32).to_bits() == x.to_bits()), format.is_none(), "{name}");
            hashes.push(hash(&ran));
        }
        assert_ne!(hashes[0], hashes[1], "{name}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// In `f32` the residual of a larger problem stops falling above the tolerance that is the default in `f64`; the run
/// says so and says what to do. The default in `f32` is a larger one, with which it converges.
#[test]
fn a_solve_that_32_bits_cannot_bring_within_the_tolerance_says_what_to_do() {
    let dir = scratch("poisson-32");
    let (model, map) = (dir.join("problem.toml"), dir.join("device.yaml"));
    std::fs::write(&model, problem("poisson").replace("[12, 8]", "[24, 24]")).unwrap();
    std::fs::write(&map, devices("gpu", [None, None])).unwrap();
    let mut ran = Vec::new();
    for (name, more) in [("small", &["--set", "solve_max_exchanges=3000", "--set", "solve_tolerance=1e-6"][..]), ("large", &[][..])] {
        let out = dir.join(name);
        runs(&[&["partition", s(&model), "--devices", s(&map), "-o", s(&out)][..], more].concat());
        ran.push(dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap());
    }
    let hint = "--set solve_tolerance=";
    assert!(ran[0].equal_to_single == Some(false) && ran[0].text.contains(hint) && ran[0].text.contains("within the plan's tolerance: NO"), "{}", ran[0].text);
    assert!(ran[1].equal_to_single == Some(true) && !ran[1].text.contains(hint), "{}", ran[1].text);
    // it stopped at its largest number of rounds, on rounding; the tolerance it proposes is one the solve reaches
    assert!(ran[0].text.contains("no larger than what rounding in f32 can make here") && ran[0].text.contains("compute in f64"), "{}", ran[0].text);
    let proposed = ran[0].text.split(hint).nth(1).unwrap().split(')').next().unwrap().to_string();
    assert!(proposed.parse::<f64>().unwrap() > 1e-6, "{proposed}");
    let retry = |name: &str, set: &[&str]| {
        let out = dir.join(name);
        runs(&[&["partition", s(&model), "--devices", s(&map), "-o", s(&out)][..], set].concat());
        dyne_split::commands::run(&out, &dyne_split::commands::RunSettings::default()).unwrap().text
    };
    let again = retry("proposed", &["--set", "solve_max_exchanges=3000", "--set", &format!("solve_tolerance={proposed}")]);
    assert!(again.contains("within the plan's tolerance: yes"), "{again}");
    // too few rounds is another reason, with another way out
    let few = retry("few", &["--set", "solve_max_exchanges=20"]);
    assert!(few.contains("within the plan's tolerance: NO") && few.contains("still larger than what rounding can make") && few.contains("more than 20 rounds"), "{few}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two messages that say what to change: a coefficient that is not given, and a periodic axis of two points.
#[test]
fn a_missing_coefficient_and_an_axis_of_two_points_are_named() {
    let dir = scratch("named");
    let (model, map) = (dir.join("problem.toml"), dir.join("device.yaml"));
    std::fs::write(&map, devices("cpu", [None, None])).unwrap();
    let missing = problem("heat").replace("alpha = 0.5", "");
    let two = problem("heat").replace("[12, 8]", "[12, 2]") + "\n[boundary]\nkind = \"periodic\"\n";
    for (text_of, says) in [(missing, &["[coefficients] alpha"][..]), (two, &["grid[1]", "periodic axis of 2 points"][..])] {
        std::fs::write(&model, text_of).unwrap();
        let o = dyne(&["partition", s(&model), "--devices", s(&map), "-o", s(&dir.join("out"))]);
        let error = text(&o.stderr);
        assert!(!o.status.success() && error.contains("E_BAD_INPUT") && says.iter().all(|x| error.contains(x)), "{error}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Where both sides of an interface compute in `f32`, a value travels as 4 bytes: the plan's bytes, the time to send
/// them, the traffic, the room for what is received and the run's own count, for every problem in both modes. The
/// same split on devices in `f64` has twice of each.
#[test]
fn values_between_two_parts_in_32_bits_are_4_bytes() {
    let all = [
        ("heat", problem("heat")),
        ("wave", problem("wave")),
        ("vibration", problem("vibration")),
        ("lbm", problem("lbm")),
        ("poisson", problem("poisson") + "\n"),
        ("advection_upwind", problem("advection_upwind")),
        ("flow", problem("advection_upwind").replace("[coefficients]\nu_x = 1.0\nu_y = 0.5\n", "[flow]\nvelocity_schedule = [[0, 1.0, 0.5], [10, -1.0, 0.5]]\n")),
        ("anisotropic_diffusion", problem("heat").replace("\"heat\"", "\"anisotropic_diffusion\"").replace("alpha = 0.5", "alpha_x = 0.5\nalpha_y = 0.2")),
        ("fourth_order", problem("heat").replace("\"heat\"", "\"fourth_order\"").replace("alpha = 0.5", "kappa = 0.0001")),
    ];
    for (name, text_of) in all {
        for mode in ["exact", "realtime"] {
            // (these have no realtime run)
            if mode == "realtime" && ["flow", "anisotropic_diffusion", "fourth_order"].contains(&name) {
                continue;
            }
            let dir = scratch(&format!("four-bytes-{name}-{mode}"));
            let model = dir.join("problem.toml");
            std::fs::write(&model, &text_of).unwrap();
            let made: Vec<_> = ["f64", "f32"]
                .map(|format| {
                    let (map, out) = (dir.join("device.yaml"), dir.join(format));
                    std::fs::write(&map, devices("gpu", [Some(format), Some(format)])).unwrap();
                    runs(&["partition", s(&model), "--devices", s(&map), "--mode", mode, "-o", s(&out)]);
                    runs(&["verify", s(&out)]);
                    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
                    // (the run compares what it sent with the plan, byte for byte)
                    let ran = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap();
                    assert_eq!(ran.equal_to_single, Some(true), "{name} {mode} {format}: {}", ran.text);
                    (plan, ran)
                })
                .into();
            let [(wide, wide_ran), (single, single_ran)] = &made[..] else { unreachable!() };
            assert_eq!(wide.parts.iter().map(|p| &p.units).collect::<Vec<_>>(), single.parts.iter().map(|p| &p.units).collect::<Vec<_>>(), "{name} {mode}");
            assert_eq!(wide.interfaces.len(), single.interfaces.len());
            assert!(!wide.interfaces.is_empty(), "{name} {mode}");
            let double = |x: dyne_split::rational::Rational| x.checked_add(x).unwrap();
            for (w, x) in wide.interfaces.iter().zip(&single.interfaces) {
                assert_eq!((w.exchange.bytes_a_to_b, w.exchange.bytes_b_to_a), (2 * x.exchange.bytes_a_to_b, 2 * x.exchange.bytes_b_to_a), "{name} {mode}");
                assert_eq!((w.bytes, w.transfer_s), (2 * x.bytes, double(x.transfer_s)), "{name} {mode}");
            }
            assert_eq!(wide.traffic.total.interface, double(single.traffic.total.interface), "{name} {mode}");
            assert_eq!(wide.traffic.total.summary, double(single.traffic.total.summary), "{name} {mode}");
            // the units' own memory is the graph's; what a part receives is halved
            for (w, x) in wide.parts.iter().zip(&single.parts) {
                let received: u64 = single.interfaces.iter().map(|i| if i.b == x.id { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a }).sum();
                assert_eq!(w.memory_bytes, x.memory_bytes + received, "{name} {mode}");
            }
            // per exchange, the runs sent what the plans say
            let of = |r: &dyne_split::commands::RunReport| r.measured.iter().map(|&(i, from, to, bytes, _)| (i, from, to, bytes)).collect::<Vec<_>>();
            assert_eq!(of(wide_ran), of(single_ran).into_iter().map(|(i, a, b, bytes)| (i, a, b, 2 * bytes)).collect::<Vec<_>>(), "{name} {mode}");
            assert!(single.analysis.notes.iter().any(|n| n.contains("4 bytes each")) && !wide.analysis.notes.iter().any(|n| n.contains("4 bytes each")));
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

/// With devices of both formats in realtime mode, only the values between two parts in `f32` are 4 bytes.
#[test]
fn an_interface_with_one_side_in_64_bits_keeps_8_bytes_per_value() {
    let dir = scratch("one-side");
    let formats = [("a", "f32"), ("b", "f32"), ("c", "f64")];
    let list: String = formats.iter().map(|(id, f)| format!("  - {{id: {id}, class: cpu, flops: 1000000, numeric: {f}}}\n")).collect();
    let map = format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [a, b, c]}}\ndevices:\n{list}");
    let out = split(&dir, "lbm", &map, &["--mode", "realtime"]);
    runs(&["verify", s(&out)]);
    runs(&["run", s(&out)]);
    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let graph = dyne_split::dcg::read_file(&out.join("graph.dcg")).unwrap();
    let mut demand = dyne_split::matching::Demand::from_graph(&graph);
    demand.values_in_device_format = true;
    let table = plan.exchange_table(&demand).unwrap();
    let mut seen = [0, 0];
    for f in &table.flows {
        let i = &plan.interfaces[f.interface];
        let single = [f.from, f.to].iter().all(|&p| plan.parts[p].target.1 == "f32");
        // nineteen populations per cell
        let bytes = f.units.len() as u64 * 19 * if single { 4 } else { 8 };
        assert_eq!(if f.from == i.a { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a }, bytes);
        seen[usize::from(single)] += 1;
    }
    assert!(seen[0] > 0 && seen[1] > 0, "{seen:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--set compute_format=f32`: devices of every format take part in one exact split, and its bits are those of one
/// device in `f32`. Without it one format's devices are used, and the plan names the setting.
#[test]
fn every_device_can_compute_in_32_bits_whatever_its_own_format() {
    let own = [("a", "f64"), ("b", "f32"), ("c", "q15.16")];
    let map = |list: &[(&str, &str)]| {
        let ids: Vec<&str> = list.iter().map(|x| x.0).collect();
        let devices: String = list.iter().map(|(id, f)| format!("  - {{id: {id}, class: cpu, flops: 1000000, numeric: {f}}}\n")).collect();
        format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))
    };
    for kind in ["heat", "wave", "vibration", "lbm", "poisson", "advection_upwind"] {
        let dir = scratch(&format!("all-32-{kind}"));
        // one device in f32, on the same problem
        let alone = split(&dir, kind, &map(&[("b", "f32")]), &["--allow-no-fallback"]);
        let alone = dyne_split::commands::run(&alone, &Default::default()).unwrap();
        for mode in ["exact", "realtime"] {
            let dir = scratch(&format!("all-32-{kind}-{mode}"));
            let more = vec!["--mode", mode, "--set", "compute_format=f32"];
            let out = split(&dir, kind, &map(&own), &more);
            runs(&["verify", s(&out)]);
            let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
            assert_eq!(plan.parts.iter().map(|p| (p.device.as_str(), p.target.1.as_str())).collect::<Vec<_>>(), [("a", "f32"), ("b", "f32"), ("c", "f32")], "{kind} {mode}");
            assert!(plan.guarantees.fixed_point.is_none() && plan.analysis.notes.iter().any(|n| n.contains("compute_format")), "{kind} {mode}");
            let ran = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap();
            assert_eq!(ran.equal_to_single, Some(true), "{kind} {mode}: {}", ran.text);
            // (a solve over parts has a global component, which one device has not; it is compared by the run itself)
            if mode == "exact" && kind != "poisson" {
                assert_eq!(ran.values_sha256, alone.values_sha256, "{kind}");
            }
            // self-healing: a device is lost on the way, and the bits stay
            if mode == "exact" && ["heat", "lbm"].contains(&kind) {
                let runtime = dir.join("runtime.yaml");
                std::fs::write(&runtime, "version: 1\nevents:\n  - {step: 9, stop_device: c}\n").unwrap();
                let healed = runs(&["run", s(&out), "--runtime", s(&runtime), "--verify-single"]);
                assert!(healed.contains("equal to one device bit for bit: yes") && healed.contains(&ran.values_sha256), "{kind}: {healed}");
            }
            std::fs::remove_dir_all(&dir).unwrap();
        }
        // without the setting one group of formats is used, and the reason says how to use them all
        let out = split(&scratch(&format!("all-32-{kind}-own")), kind, &map(&own[..2]), &[]);
        assert_eq!(std::fs::read_to_string(out.join("plan.json")).unwrap().matches("\"numeric\":").count(), 1, "{kind}");
        let folder = out.parent().unwrap();
        let printed = runs(&["partition", s(&folder.join("problem.toml")), "--devices", s(&folder.join("device.yaml")), "-o", s(&folder.join("again"))]);
        assert!(printed.contains("--set compute_format=f32"), "{kind}: {printed}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
    // for problems only, and f32 only
    let dir = scratch("all-32-refused");
    let (model, devices) = (dir.join("problem.toml"), dir.join("device.yaml"));
    std::fs::write(&model, problem("heat")).unwrap();
    std::fs::write(&devices, map(&own)).unwrap();
    let mut args = vec!["partition", s(&model), "--devices", s(&devices), "-o", "never", "--set", "compute_format=f16"];
    assert!(text(&dyne(&args).stderr).contains("compute_format"));
    let body = dir.join("body.xml");
    std::fs::write(&body, "<mujoco><worldbody><body name=\"a\"><joint name=\"j\"/><geom size=\"1\"/><body name=\"b\"><joint name=\"k\"/><geom size=\"1\"/></body></body></worldbody></mujoco>").unwrap();
    (args[1], args[7]) = (s(&body), "compute_format=f32");
    let o = dyne(&args);
    assert!(!o.status.success() && text(&o.stderr).contains("compute_format"), "{}", text(&o.stderr));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The tolerance at which a solve ends when none is given: 1e-6, and 1e-4 where all parts compute in `f32`, also on one
/// device, which has no interface to state it on. The realtime criterion is ten times it. A given one stays.
#[test]
fn a_solve_in_32_bits_ends_at_a_larger_default_tolerance() {
    let dir = scratch("default-tolerance");
    let (model, map) = (dir.join("problem.toml"), dir.join("device.yaml"));
    std::fs::write(&model, problem("poisson").replace("[12, 8]", "[32, 32]")).unwrap();
    let one = "version: 1\nnetworks: []\ndevices:\n  - {id: left, class: gpu, flops: 1000000000, memory_bytes: 1000000";
    let cases = [
        (devices("gpu", [None, None]), &[][..], 1e-4),
        (devices("gpu", [Some("f64"), Some("f64")]), &[][..], 1e-6),
        (devices("gpu", [Some("f64"), Some("f64")]), &["--set", "compute_format=f32"][..], 1e-4),
        (devices("gpu", [None, None]), &["--set", "solve_tolerance=1e-3"][..], 1e-3),
        (format!("{one}}}\n"), &["--allow-no-fallback"][..], 1e-4),
        (format!("{one}, numeric: f64}}\n"), &["--allow-no-fallback"][..], 1e-6),
    ];
    for (k, (devices, more, expected)) in cases.into_iter().enumerate() {
        std::fs::write(&map, devices).unwrap();
        let out = dir.join(format!("out-{k}"));
        runs(&[&["partition", s(&model), "--devices", s(&map), "-o", s(&out)][..], more].concat());
        runs(&["verify", s(&out)]);
        let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
        assert_eq!(dyne_split::global::convergence_of(&plan).0, expected, "case {k}");
        let ran = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap();
        assert_eq!(ran.equal_to_single, Some(true), "case {k}: {}", ran.text);
    }
    for (format, criterion) in [("f32", (1, 1000)), ("f64", (1, 100_000))] {
        std::fs::write(&map, devices("gpu", [Some(format), Some(format)])).unwrap();
        let out = dir.join(format!("realtime-{format}"));
        runs(&["partition", s(&model), "--devices", s(&map), "--mode", "realtime", "-o", s(&out)]);
        let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
        assert_eq!(plan.guarantees.equivalence_tolerance, dyne_split::rational::Rational::new(criterion.0, criterion.1), "{format}");
        assert!(runs(&["run", s(&out), "--verify-single"]).contains(&format!("within the tolerance {:e}: yes", criterion.0 as f64 / criterion.1 as f64)), "{format}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A part that is a WebAssembly module sends 64-bit numbers also where it computes in `f32`: the plan counts 8 bytes per
/// value there and says so, whatever the other side is, and 4 only between two parts that are none.
#[test]
fn modules_in_32_bits_are_counted_with_the_8_bytes_they_send() {
    for kind in ["heat", "wave", "vibration", "lbm", "advection_upwind"] {
        for mode in ["exact", "realtime"] {
            let dir = scratch(&format!("module-32-{kind}-{mode}"));
            let made = |format: &str| {
                let device = |id: &str, class: &str| format!("  - {{id: {id}, class: {class}, flops: 1000000, memory_bytes: 1000000, numeric: {format}}}\n");
                let map = format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [a, b, m]}}\ndevices:\n{}{}{}", device("a", "cpu"), device("b", "cpu"), device("m", "mcu"));
                let out = split(&dir, kind, &map, &["--mode", mode]);
                runs(&["verify", s(&out)]);
                // (the run compares what it sent with the plan, byte for byte)
                runs(&["run", s(&out), "--verify-single"]);
                let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
                let demand = dyne_split::matching::Demand::from_graph(&dyne_split::dcg::read_file(&out.join("graph.dcg")).unwrap());
                let table = plan.exchange_table(&demand).unwrap();
                std::fs::remove_dir_all(&out).unwrap();
                (plan, table)
            };
            let (wide, single) = (made("f64"), made("f32"));
            assert!(single.0.analysis.notes.iter().any(|n| n.contains("WebAssembly module sends")) && !wide.0.analysis.notes.iter().any(|n| n.contains("f32")), "{kind} {mode}");
            let mut seen = [0, 0];
            for (plan, table) in [&wide, &single] {
                for f in &table.flows {
                    let i = &plan.interfaces[f.interface];
                    let module = [i.a, i.b].iter().any(|&p| plan.parts[p].module.is_some());
                    let four = std::ptr::eq(plan, &single.0) && !module;
                    // the owner sends one flux per face in flux form; else each unit's values, nineteen for a fluid's cell
                    let numbers = if i.exchange.form == dyne_split::plan::Form::Flux && i.owner == Some(f.from) { i.variables } else { f.units.len() as u64 * if kind == "lbm" { 19 } else { 1 } };
                    let bytes = if f.from == i.a { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a };
                    assert_eq!(bytes, numbers * if four { 4 } else { 8 }, "{kind} {mode}");
                    seen[usize::from(module)] += 1;
                }
            }
            assert!(seen[1] > 0, "{kind} {mode}: {seen:?}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

/// A realtime run counts the values in its messages by itself: a plan that states other bytes than the run sends does
/// not get through it, in either format and with a solver on a microcontroller, whose messages hold 64-bit numbers.
#[test]
fn a_realtime_run_does_not_repeat_the_plans_bytes() {
    let cases = ["heat", "wave", "vibration", "lbm", "poisson", "advection_upwind"].into_iter().flat_map(|kind| [(kind, "gpu", ["f64", "f64"]), (kind, "gpu", ["f32", "f32"]), (kind, "mcu", ["f32", "f32"])]);
    let mut with_solver = 0;
    for (kind, class, formats) in cases.chain([("lbm", "gpu", ["f32", "f64"]), ("heat", "mcu", ["q15.16", "f64"])]) {
        let name = format!("{kind}-{class}-{}", formats.join("-"));
        let dir = scratch(&format!("own-count-{name}"));
        let out = split(&dir, kind, &devices(class, formats.map(Some)), &["--mode", "realtime"]);
        let run = || dyne_split::commands::run(&out, &Default::default());
        let ran = run().unwrap();
        let path = out.join("plan.json");
        let written = std::fs::read_to_string(&path).unwrap();
        let plan = dyne_split::plan::PartitionPlan::from_json(&written).unwrap();
        with_solver += plan.parts.iter().filter(|p| p.module.is_some()).count();
        // (a flow along the axes sends downstream only)
        assert_eq!(ran.measured.len(), if kind == "advection_upwind" { 1 } else { 2 }, "{name}");
        for (field, stated) in [("bytes_a_to_b", plan.interfaces[0].exchange.bytes_a_to_b), ("bytes_b_to_a", plan.interfaces[0].exchange.bytes_b_to_a)] {
            if stated == 0 {
                continue;
            }
            let old = format!("\"{field}\":{stated}");
            assert!(written.contains(&old), "{name}: {old}");
            for other in [stated / 2, 2 * stated, stated + 8] {
                std::fs::write(&path, written.replacen(&old, &format!("\"{field}\":{other}"), 1)).unwrap();
                let error = run().unwrap_err().to_string();
                assert!(error.contains("E_PLAN_INVALID") && error.contains(field) && error.contains("the run sent"), "{name}: {error}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(with_solver > 0, "no plan had a solver on a microcontroller");
}
