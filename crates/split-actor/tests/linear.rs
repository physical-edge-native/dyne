//! The linear heat update in the solver ([`MODEL_HEAT_LINEAR`], issue #561): the built split-actor.wasm, one module
//! per part of a split, gives the bits of `dyne_split::fixed_run::MixedDiffusion` in fixed point, in `f64` and in a
//! mix of both, over a network that loses and reorders messages.
//!
//! Needs the WebAssembly build first: `cargo build --release --target wasm32-unknown-unknown`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::exec::run;
use dyne_split::fixed::Q;
use dyne_split::fixed_run::MixedDiffusion;
use dyne_split::netrun::NetOptions;
use dyne_split::part_module::{part_modules, read_part_module, run_part_modules, PartModule, SECTION};
use dyne_split::problem_file::parse;
use dyne_split::sha256::sha256_hex;
use dyne_split::Split;

fn actor() -> Vec<u8> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/split_actor.wasm");
    std::fs::read(path).expect("build the solver first: cargo build --release --target wasm32-unknown-unknown")
}

/// Heat on `grid` with `alpha dt / dx² = r`, from a bump whose values differ from place to place.
fn heat(grid: &str, points: usize, r: &str, boundary: &str, format: &dyn Fn(usize) -> Option<Q>) -> MixedDiffusion {
    let values: Vec<f64> = (0..points)
        .map(|i| {
            let x = (i as f64 - points as f64 / 2.0) / (points as f64 / 8.0);
            if x.abs() < 2.0 { 40.0 * (-(x * x)).exp() + (i % 3) as f64 / 7.0 } else { 0.0 }
        })
        .collect();
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    let text = format!(
        "[problem]\nkind = \"heat\"\ngrid = {grid}\nspacing = 1\ndt = 1\nsteps = 1\n[coefficients]\nalpha = {r}\n[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"x.f64\"\nsha256 = \"{}\"\n",
        sha256_hex(&bytes)
    );
    let mut file = parse(&text).unwrap_or_else(|e| panic!("{e}"));
    file.apply_initial(&bytes).unwrap();
    MixedDiffusion::new(&file, (0..points).map(format).collect()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

fn bytes(modules: &[PartModule]) -> Vec<&[u8]> {
    modules.iter().map(|m| m.bytes.as_slice()).collect()
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn the_parts_modules_give_the_bits_of_the_reference() {
    let actor = actor();
    let q = |i, f| Some(Q::new(i, f).unwrap());
    // consecutive runs of units: 1D segments, 2D rows, 3D layers
    let grids: [(&str, usize, &str, usize); 3] = [("[60]", 60, "0.3", 4), ("[10, 8]", 80, "0.2", 3), ("[5, 4, 6]", 120, "0.15", 3)];
    for (grid, points, r, parts) in grids {
        for boundary in ["insulated", "fixed", "periodic"] {
            let part_of = |v: usize| v * parts / points;
            type Format<'a> = (&'a str, Box<dyn Fn(usize) -> Option<Q>>);
            let formats: Vec<Format> = vec![
                ("q15.16", Box::new(move |_| q(15, 16))),
                // wider than 31 bits: the products need more than 64
                ("q12.36", Box::new(move |_| q(12, 36))),
                ("f64", Box::new(|_| None)),
                ("mixed", Box::new(move |v| [q(15, 16), None, q(8, 20)][(v * parts / points) % 3])),
            ];
            for (name, format) in &formats {
                let model = heat(grid, points, r, boundary, format.as_ref());
                let split = Split { device: (0..points).map(part_of).collect() };
                let modules = part_modules(&actor, &model, &split).unwrap_or_else(|e| panic!("{}", e.to_json()));
                assert_eq!(modules.len(), parts);
                for steps in [0, 1, 120] {
                    let expected = run(&model.problem(), &split, &model, steps).unwrap().values;
                    let (values, done) = run_part_modules(&bytes(&modules), steps, &NetOptions::new(0.2, 1000, 1500)).unwrap_or_else(|e| panic!("{}", e.to_json()));
                    assert!(same_bits(&values, &expected), "{grid} {boundary} {name}, {steps} steps");
                    assert!(steps < 100 || done.stats.lost > 0, "the network lost nothing");
                }
                // the difference from 64-bit floating point is within the worked-out bound, and is there
                let floating = run(&model.problem(), &split, &model.floating(), 120).unwrap().values;
                let (values, _) = run_part_modules(&bytes(&modules), 120, &NetOptions::new(0.0, 1000, 0)).unwrap();
                let worst = values.iter().zip(&floating).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(worst <= model.error_bound(120).unwrap(), "{grid} {boundary} {name}: {worst}");
                assert_eq!(worst > 0.0, *name != "f64");
            }
        }
    }
}

#[test]
fn a_module_carries_its_part_and_the_same_split_gives_the_same_bytes() {
    let actor = actor();
    let model = heat("[60]", 60, "0.3", "insulated", &|_| Some(Q::new(15, 16).unwrap()));
    let split = Split { device: (0..60).map(|v| v / 20).collect() };
    let modules = part_modules(&actor, &model, &split).unwrap();
    assert_eq!(modules, part_modules(&actor, &model, &split).unwrap());
    for (i, m) in modules.iter().enumerate() {
        assert_eq!((m.part, m.path.as_str()), (i, format!("parts/part-000{i}.wasm").as_str()));
        assert_eq!(m.sha256, sha256_hex(&m.bytes));
        assert!(m.bytes.starts_with(&actor) && m.bytes.windows(SECTION.len()).any(|w| w == SECTION.as_bytes()));
        let c = read_part_module(&m.bytes).unwrap();
        assert_eq!((c.idx, c.own), (i, (20 * i..20 * i + 20).collect::<Vec<_>>()));
        assert_eq!(c.links.len(), if i == 1 { 2 } else { 1 });
    }
    assert!(modules[0].sha256 != modules[1].sha256 && modules[1].sha256 != modules[2].sha256);
    // what is not a part, not a module, or not a whole plan is refused
    let net = NetOptions::new(0.0, 1000, 0);
    assert!(read_part_module(&actor).is_err() && read_part_module(b"text").is_err());
    assert!(read_part_module(&modules[0].bytes[..modules[0].bytes.len() - 5]).is_err());
    assert!(part_modules(&modules[0].bytes, &model, &split).is_err());
    let all = bytes(&modules);
    assert!(run_part_modules(&all[..2], 1, &net).is_err());
    assert!(run_part_modules(&[all[0], all[0], all[2]], 1, &net).is_err());
    // one part with two number formats
    let mixed = heat("[60]", 60, "0.3", "insulated", &|v| (v < 5).then(|| Q::new(15, 16).unwrap()));
    assert!(part_modules(&actor, &mixed, &split).is_err());
}

#[test]
fn a_value_outside_the_format_stops_the_run() {
    let actor = actor();
    // an unstable step (r = 3): the values grow until they leave q8.16
    let model = heat("[20]", 20, "3", "insulated", &|_| Some(Q::new(8, 16).unwrap()));
    let split = Split { device: (0..20).map(|v| v / 10).collect() };
    let modules = part_modules(&actor, &model, &split).unwrap();
    let e = run_part_modules(&bytes(&modules), 50, &NetOptions::new(0.0, 1000, 0)).unwrap_err();
    assert!(e.to_json().contains("left the fixed-point format"), "{}", e.to_json());
}

/// From a device map with fixed-point microcontrollers to a plan whose parts' artifacts are the modules, which then
/// run within the plan's recorded bound of the 64-bit run on one device.
#[test]
fn a_plan_for_fixed_point_microcontrollers_has_modules_as_artifacts() {
    use dyne_split::device_map::DeviceMapInput;
    use dyne_split::entries::builtin_template;
    use dyne_split::matching::Settings;
    use dyne_split::part_module::record_modules;
    use dyne_split::plan::{partition_instance, PlanOptions};
    let ids: Vec<String> = (0..3).map(|i| format!("board-{i}")).collect();
    let mut y = format!("version: 1\nnetworks:\n  - id: air\n    kind: wireless\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in &ids {
        y.push_str(&format!("  - id: {id}\n    class: mcu\n    numeric: q15.16\n"));
    }
    let map = DeviceMapInput::from_yaml(&y).unwrap();
    let steps = 200u64;
    let file = parse(&format!("[problem]\nkind = \"heat\"\ngrid = [48]\nspacing = 1\ndt = 1\nsteps = {steps}\n[coefficients]\nalpha = 0.3\n")).unwrap();
    let options = PlanOptions { fixed_point_run: Some((steps, 3, dyne_split::rational::Rational::ONE)), ..PlanOptions::default() };
    let mut p = partition_instance(&builtin_template("heat").unwrap(), &file.instance, &map, &Settings::default(), &options).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let q = Q::of(&dyne_split::device_map::Numeric::Fixed { int_bits: 15, frac_bits: 16 }).unwrap();
    let model = MixedDiffusion::new(&file, vec![q; 48]).unwrap();
    let split = Split { device: p.plan.exchange_table(&p.demand).unwrap().part };
    let modules = part_modules(&actor(), &model, &split).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(modules.len(), p.plan.parts.len());
    record_modules(&mut p.plan, &mut p.artifacts, &modules).unwrap();
    assert!(p.artifacts.iter().all(|(path, _)| !path.starts_with("parts/")), "the modules replace the descriptions");
    for (part, m) in p.plan.parts.iter().zip(&modules) {
        assert_eq!((part.artifact.as_deref(), part.artifact_sha256.as_deref()), (Some(m.path.as_str()), Some(m.sha256.as_str())));
    }
    let (values, _) = run_part_modules(&bytes(&modules), steps, &NetOptions::new(0.1, 1000, 1500)).unwrap();
    let (again, _) = run_part_modules(&bytes(&modules), steps, &NetOptions::new(0.3, 500, 900)).unwrap();
    assert!(same_bits(&values, &again), "the network changes nothing");
    // the 64-bit run on one device, by the built-in solver
    let one = dyne_split::builtin_run::run_builtin_single("heat", &file.instance, &file.initial_state().unwrap(), steps).unwrap().pop().unwrap();
    let worst = values.iter().zip(&one).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst > 0.0 && worst <= model.error_bound(steps).unwrap(), "{worst}");
    // relative L2 difference below the default tolerance of fixed-point devices
    let (d, r) = values.iter().zip(&one).fold((0.0, 0.0), |(d, r), (a, b)| (d + (a - b) * (a - b), r + b * b));
    assert!((d / r as f64).sqrt() < 1e-3);
}

/// Every part in `f64`, or every part in `f32`: the modules give the bits of the built-in solver on one device in
/// that format, as a microcontroller must, for the three flux-form equations.
#[test]
fn the_flux_modules_give_the_bits_of_the_built_in_solver_on_one_device() {
    use dyne_split::builtin_run::{run_builtin_single, run_builtin_single_in, Arithmetic};
    use dyne_split::part_module::{flux_part_modules, flux_part_modules_in};
    let actor = actor();
    for (kind, coefficients) in [("heat", "alpha = 0.3"), ("wave", "c = 7"), ("vibration", "k = 90\nm = 2")] {
        for (grid, points, parts) in [("[60]", 60usize, 4usize), ("[10, 8]", 80, 3), ("[5, 4, 6]", 120, 3), ("[1, 12]", 12, 2)] {
            for boundary in ["insulated", "fixed", "periodic"] {
                let values: Vec<f64> = (0..points).map(|i| (i % 7) as f64 / 3.0 + if i > points / 2 { 0.7 } else { 0.0 }).collect();
                let bytes_of: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
                let text = format!(
                    "[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 0.7\ndt = 0.05\nsteps = 1\n[coefficients]\n{coefficients}\n[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"x.f64\"\nsha256 = \"{}\"\n",
                    sha256_hex(&bytes_of)
                );
                let mut file = parse(&text).unwrap();
                file.apply_initial(&bytes_of).unwrap();
                let split = Split { device: (0..points).map(|v| v * parts / points).collect() };
                let modules = flux_part_modules(&actor, &file, &split).unwrap_or_else(|e| panic!("{}", e.to_json()));
                let one = run_builtin_single(kind, &file.instance, &values, 150).unwrap_or_else(|e| panic!("{}", e.to_json()));
                for steps in [1u64, 2, 150] {
                    let (got, _) = run_part_modules(&bytes(&modules), steps, &NetOptions::new(0.2, 1000, 1500)).unwrap_or_else(|e| panic!("{}", e.to_json()));
                    assert!(same_bits(&got, &one[steps as usize - 1]), "{kind} {grid} {boundary}, {steps} steps");
                }
                assert_ne!(one[149], values);
                let modules = flux_part_modules_in(&actor, Arithmetic::F32, &file, &split).unwrap_or_else(|e| panic!("{}", e.to_json()));
                let single = run_builtin_single_in(Arithmetic::F32, kind, &file.instance, &values, 150).unwrap_or_else(|e| panic!("{}", e.to_json()));
                for steps in [1u64, 2, 150] {
                    let (got, _) = run_part_modules(&bytes(&modules), steps, &NetOptions::new(0.2, 1000, 1500)).unwrap_or_else(|e| panic!("{}", e.to_json()));
                    assert!(same_bits(&got, &single[steps as usize - 1]), "f32 {kind} {grid} {boundary}, {steps} steps");
                }
                assert_ne!(single[149], one[149], "{kind} {grid} {boundary}: 32 bits are not 64");
            }
        }
    }
    let lbm = parse("[problem]\nkind = \"lbm\"\ngrid = [4, 4, 4]\nspacing = 1\ndt = 1\nsteps = 1\n[coefficients]\ntau = 0.8\n").unwrap();
    assert!(flux_part_modules(&actor, &lbm, &Split { device: vec![0; 64] }).is_err());
}

/// What the modules send against what the flux form counts: the same on a straight cut, fewer bytes where a unit has
/// two cut faces to the same part.
#[test]
fn the_modules_never_send_more_than_the_flux_form_counts() {
    use dyne_split::builtin_run::run_builtin;
    use dyne_split::exec::ExchangeTable;
    use dyne_split::part_module::flux_part_modules;
    use dyne_wire::abi::split::{CFG_SEND_RUN, RUN_SCALE};
    let file = parse("[problem]\nkind = \"heat\"\ngrid = [10, 8]\nspacing = 1\ndt = 1\nsteps = 1\n[coefficients]\nalpha = 0.2\n").unwrap();
    let initial = file.initial_state().unwrap();
    let bytes_of = |device: Vec<usize>| {
        let split = Split { device };
        let modules = flux_part_modules(&actor(), &file, &split).unwrap();
        // values per step in the parts' send lists, 8 bytes each
        let sent: u64 = modules
            .iter()
            .flat_map(|m| read_part_module(&m.bytes).unwrap().cfg)
            .filter(|(k, _)| (CFG_SEND_RUN..CFG_SEND_RUN + 4).contains(k))
            .map(|(_, x)| 8 * (x as u64 / RUN_SCALE as u64))
            .sum();
        let problem = dyne_split::entries::builtin("heat", &file.instance).unwrap().graph.to_problem();
        let table = ExchangeTable::from_split(&problem, &split).unwrap();
        let counted: u64 = run_builtin("heat", &file.instance, &initial, Some(&table), 1).unwrap().measured.iter().map(|m| m.bytes).sum();
        (sent, counted)
    };
    assert_eq!(bytes_of((0..80).map(|v| usize::from(v % 10 >= 5)).collect()), (128, 128));
    // a 5 x 4 block in the corner: 9 cut faces; the block's corner unit has two of them
    let block = |inside: usize| (0..80).map(|v| if v % 10 < 5 && v / 10 < 4 { inside } else { 1 - inside }).collect::<Vec<usize>>();
    assert_eq!(bytes_of(block(0)), (8 * (8 + 9), 8 * (9 + 9)));
    // the other way round the faces' fluxes come from the outer part, whose units have one cut face each
    assert_eq!(bytes_of(block(1)), (8 * (8 + 9), 8 * (8 + 9)));
}

/// The call `dyne partition` makes: files and hashes for the microcontrollers' parts, in the update the plan's
/// number formats ask for; without the built solver, no artifact and a line that says so.
#[test]
fn an_output_directory_with_modules_for_the_microcontrollers() {
    use dyne_split::builtin_run::run_builtin_single;
    use dyne_split::device_map::DeviceMapInput;
    use dyne_split::entries::builtin_template;
    use dyne_split::matching::Settings;
    use dyne_split::part_module::{run_modules_of, write_modules};
    use dyne_split::plan::{partition_instance, PartitionPlan, PlanOptions};
    let file = parse("[problem]\nkind = \"heat\"\ngrid = [30]\nspacing = 1\ndt = 1\nsteps = 80\n[coefficients]\nalpha = 0.3\n").unwrap();
    let one = run_builtin_single("heat", &file.instance, &file.initial_state().unwrap(), 80).unwrap().pop().unwrap();
    let made = |devices: [&str; 3]| {
        let mut y = String::from("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [a, b, c]\ndevices:\n");
        for (id, d) in ["a", "b", "c"].iter().zip(devices) {
            y.push_str(&format!("  - {{id: {id}, {d}, flops: 1000000000, memory_bytes: 1000000}}\n"));
        }
        let map = DeviceMapInput::from_yaml(&y).unwrap();
        partition_instance(&builtin_template("heat").unwrap(), &file.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
    };
    let dir = std::env::temp_dir().join(format!("dyne-modules-{}", std::process::id()));
    let actor = actor();
    for (name, devices, module_parts) in [
        ("f64", ["class: mcu"; 3], 3usize),
        ("fixed", ["class: mcu, numeric: q15.16"; 3], 3),
        ("mixed", ["class: mcu, numeric: q15.16", "class: cpu", "class: mcu"], 2),
        ("none", ["class: cpu"; 3], 0),
    ] {
        let out = dir.join(name);
        std::fs::create_dir_all(&out).unwrap();
        let before = made(devices);
        let (after, text) = write_modules(before.clone(), &file, Some(&actor), &out).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
        assert_eq!(text.lines().count(), module_parts, "{name}: {text}");
        if module_parts == 0 {
            assert_eq!(after, before);
        }
        // what the plan says is what is there, and survives plan.json
        let plan = PartitionPlan::from_json(&after.plan.to_json()).unwrap();
        for (i, part) in plan.parts.iter().enumerate() {
            let path = part.artifact.as_ref().unwrap();
            if part.target.0 == "mcu" {
                assert_eq!(*path, format!("parts/part-{i:04}.wasm"));
                assert_eq!(part.artifact_sha256.as_deref(), Some(sha256_hex(&std::fs::read(out.join(path)).unwrap()).as_str()));
                assert!(after.artifacts.iter().all(|(p, _)| !p.contains(&format!("part-{i:04}"))));
            } else {
                assert!(path.ends_with(".json") && after.artifacts.iter().any(|(p, _)| p == path));
            }
        }
        let values = run_modules_of(&out, &plan, 80).unwrap();
        let given = values.clone();
        match name {
            "f64" => assert!(same_bits(&values.unwrap(), &one)),
            "fixed" => {
                let worst = values.unwrap().iter().zip(&one).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(worst > 0.0 && worst < 80.0 * 4.0 / 65536.0, "{worst}");
            }
            _ => assert!(values.is_none()),
        }
        if name == "f64" {
            std::fs::write(out.join("parts/part-0001.wasm"), b"other").unwrap();
            assert!(run_modules_of(&out, &plan, 80).is_err());
        }
        // without a solver of the caller's: the one built into dyne-split, whose modules give the same values
        let own = dir.join(format!("{name}-own"));
        std::fs::create_dir_all(&own).unwrap();
        let (mine, text) = write_modules(before, &file, None, &own).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
        assert_eq!(text.lines().count(), module_parts);
        let values = run_modules_of(&own, &mine.plan, 80).unwrap();
        assert_eq!(values.is_some(), module_parts == 3);
        if let (Some(a), Some(b)) = (values, given) {
            assert!(same_bits(&a, &b), "{name}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The boards compute what the PC does at the edges of a format: a coefficient that would round over the stability
/// limit, and large fluxes that cancel in a unit of a fine format.
#[test]
fn the_modules_agree_at_the_edges_of_a_format() {
    let q = |i, f| Some(Q::new(i, f).unwrap());
    let run_of = |grid: &str, alpha: &str, boundary: &str, start: &[f64], device: Vec<usize>, formats: &[Option<Q>], steps: u64| {
        let bytes_of: Vec<u8> = start.iter().flat_map(|x| x.to_le_bytes()).collect();
        let text = format!(
            "[problem]\nkind = \"heat\"\ngrid = {grid}\nspacing = 0.1\ndt = 0.0025\nsteps = 1\n[coefficients]\nalpha = {alpha}\n[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"x.f64\"\nsha256 = \"{}\"\n",
            sha256_hex(&bytes_of)
        );
        let mut file = parse(&text).unwrap();
        file.apply_initial(&bytes_of).unwrap();
        let model = MixedDiffusion::new(&file, device.iter().map(|&d| formats[d]).collect()).unwrap();
        let split = Split { device };
        let modules = part_modules(&actor(), &model, &split).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let (got, _) = run_part_modules(&bytes(&modules), steps, &NetOptions::new(0.1, 1000, 1500)).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let expected = run(&model.problem(), &split, &model, steps).unwrap().values;
        assert!(same_bits(&got, &expected), "{grid} {alpha}");
        got
    };
    let checkerboard: Vec<f64> = (0..64).map(|v| if (v % 4 + v / 4 % 4 + v / 16) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let got = run_of("[4, 4, 4]", "0.6664", "periodic", &checkerboard, (0..64).map(|v| v / 32).collect(), &[q(7, 8); 2], 100);
    assert!(got.iter().all(|x| x.abs() <= 1.0));
    let big = (1u64 << 30) as f64;
    run_of("[3, 2]", "0.4", "insulated", &[0.0, 1.1, big, 0.0, -big, 0.0], vec![0, 0, 1, 1, 2, 0], &[q(8, 44), q(40, 12), q(40, 12)], 1);
}

/// A module of another number format does not exchange in the same form: both sides of a cut work out its flux, each
/// from the formats it was told.
#[test]
fn a_module_of_another_format_is_not_a_replacement() {
    use dyne_split::part_module::check_replacement;
    let q = |i, f| Some(Q::new(i, f).unwrap());
    let modules = |second: Option<Q>| {
        let model = heat("[6]", 6, "0.2", "insulated", &|v| if v < 3 { q(15, 16) } else { second });
        part_modules(&actor(), &model, &Split { device: (0..6).map(|v| v / 3).collect() }).unwrap()
    };
    let (same, other) = (modules(q(15, 16)), modules(q(9, 4)));
    check_replacement(&same[1].bytes, &same[1].bytes).unwrap();
    assert_eq!(check_replacement(&same[1].bytes, &other[1].bytes).unwrap_err().code.as_str(), "E_INTERFACE_MISMATCH");
    // the neighbour, whose own format is the same, was told another one for its link
    assert_eq!(check_replacement(&same[0].bytes, &other[0].bytes).unwrap_err().code.as_str(), "E_INTERFACE_MISMATCH");
}

/// Transport by a constant flow, for flows along and against the axes, with parts that only send.
#[test]
fn the_transport_modules_give_the_bits_of_the_solver_on_one_device() {
    as_on_one_device("advection_upwind", &[("[60]", 60, "[1.3]"), ("[60]", 60, "[-1.3]"), ("[10, 8]", 80, "[0.7, -0.9]"), ("[10, 8]", 80, "[0, 0.9]"), ("[5, 4, 6]", 120, "[-0.4, 0.5, 0.6]")], |v| format!("[flow]\nvelocity = {v}\n"));
}

/// Diffusion with a coefficient per axis, one of them zero too, and on a grid that is two and one points wide.
#[test]
fn the_modules_of_diffusion_along_the_axes_give_the_bits_of_the_solver_on_one_device() {
    let cases = [("[60]", 60, "0.5"), ("[10, 8]", 80, "0.4, 0.05"), ("[10, 8]", 80, "0, 0.4"), ("[5, 4, 6]", 120, "0.2, 0.27, 0.01"), ("[3, 20]", 60, "0.3, 0.1"), ("[1, 60]", 60, "0.2, 0.3")];
    as_on_one_device("anisotropic_diffusion", &cases, |k| format!("[coefficients]\n{}", k.split(", ").zip(["x", "y", "z"]).map(|(k, a)| format!("alpha_{a} = {k}\n")).collect::<String>()));
}

/// The fourth-order equation, which reads diagonal neighbours and those two steps away.
#[test]
fn the_modules_of_the_fourth_order_equation_give_the_bits_of_the_solver_on_one_device() {
    let cases = [("[60]", 60, "0.04"), ("[10, 8]", 80, "0.01"), ("[5, 5, 6]", 150, "0.004"), ("[10, 8]", 80, "0")];
    as_on_one_device("fourth_order", &cases, |k| format!("[coefficients]\nkappa = {k}\n"));
}

/// A field that drives another one, the source changing in every step or in every third or fourth.
#[test]
fn the_modules_of_a_driven_field_give_the_bits_of_the_solver_on_one_device() {
    let cases = [("[60]", 60, "1 0.5 0.3 2"), ("[10, 8]", 80, "3 0.3 0.1 0.7"), ("[5, 4, 6]", 120, "4 0.2 0.05 1"), ("[1, 60]", 60, "4 0.3 0.05 1"), ("[10, 8]", 80, "3 0.3 0 1"), ("[10, 8]", 80, "3 0.3 0.1 0")];
    as_on_one_device("one_way_pair", &cases, |k| {
        let k: Vec<&str> = k.split(' ').collect();
        format!("source_every = {}\n[coefficients]\nalpha = {}\nalpha_source = {}\ngamma = {}\n", k[0], k[1], k[2], k[3])
    });
}

/// The modules of `kind` in `f64` and in `f32`, over a network that loses messages: the bits of the PC's solver on one
/// device. `cases`: the grid, its points and what `section` makes the equation's numbers of.
fn as_on_one_device(kind: &str, cases: &[(&str, usize, &str)], section: impl Fn(&str) -> String) {
    use dyne_split::builtin_run::Arithmetic;
    use dyne_split::exec::run_single;
    use dyne_split::part_module::flux_part_modules_in;
    use dyne_split::solvers::GridSolver;
    let actor = actor();
    for &(grid, points, numbers) in cases {
        for boundary in ["insulated", "fixed", "periodic"] {
            let values: Vec<f64> = (0..points).map(|i| (i % 7) as f64 / 3.0 + if i > points / 2 { 0.7 } else { 0.0 }).collect();
            let bytes_of: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            let text = format!(
                "[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 0.7\ndt = 0.3\nsteps = 1\n{}[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"x.f64\"\nsha256 = \"{}\"\n",
                section(numbers),
                sha256_hex(&bytes_of)
            );
            let mut file = parse(&text).unwrap();
            file.apply_initial(&bytes_of).unwrap();
            let problem = file.graph().unwrap().graph.to_problem();
            let units = problem.len(); // (a pair of fields has two per point)
            let split = Split { device: (0..units).map(|v| v * 3 / units).collect() };
            let mut last = Vec::new();
            for arithmetic in [Arithmetic::F64, Arithmetic::F32] {
                let modules = flux_part_modules_in(&actor, arithmetic, &file, &split).unwrap_or_else(|e| panic!("{}", e.to_json()));
                let solver = GridSolver::new(&file).unwrap_or_else(|e| panic!("{}", e.to_json())).in_arithmetic(arithmetic);
                for steps in [1u64, 2, 90] {
                    let one = run_single(&problem, &solver, steps).unwrap().values;
                    let (got, _) = run_part_modules(&bytes(&modules), steps, &NetOptions::new(0.2, 1000, 1500)).unwrap_or_else(|e| panic!("{}", e.to_json()));
                    assert!(same_bits(&got, &one), "{} {grid} {numbers} {boundary}, {steps} steps", arithmetic.name());
                    last = if steps == 90 { [last, vec![one]].concat() } else { last };
                }
            }
            assert_ne!(last[0], last[1], "{grid} {numbers} {boundary}: 32 bits are not 64");
        }
    }
}
