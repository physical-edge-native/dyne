//! Physics problems computed in turns (issue #570): whatever the slabs, the devices and the steps per load, the result has
//! the bits of the plain run on one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::{Path, PathBuf};

use dyne_split::builtin_run::{run_builtin_single_in, Arithmetic};
use dyne_split::commands::main;
use dyne_split::error::SplitError;
use dyne_split::grid_turns::{run, Slabs};
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::template::Boundary;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("dyne-grid-turns-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn problem(kind: &str, grid: &str, boundary: &str, steps: u64) -> ProblemFile {
    let coefficients = match kind {
        "heat" => "alpha = 0.15",
        "wave" => "c = 0.5",
        "vibration" => "k = 0.15\nm = 1",
        _ => "tau = 0.8",
    };
    let text = format!("[problem]\nkind = \"{kind}\"\ngrid = [{grid}]\nspacing = 1\ndt = 1\nsteps = {steps}\n\n[coefficients]\n{coefficients}\n");
    let mut pf = parse(&text).unwrap_or_else(|e| panic!("{e:?}: {text}"));
    pf.instance.boundary = match boundary {
        "insulated" => Boundary::Insulated,
        "fixed" => Boundary::Fixed,
        _ => Boundary::Periodic,
    };
    pf
}

/// Some cells become walls, and the initial values are not symmetric.
fn with_walls(mut pf: ProblemFile, walls: bool) -> ProblemFile {
    let points: usize = pf.instance.grid.iter().map(|&n| n as usize).product();
    if walls {
        pf.instance.solid = Some((0..points).map(|p| p % 11 == 3 || p % 17 == 5).collect());
    }
    pf.initial_values = Some((0..points).map(|p| ((p * 7919) % 101) as f64 / 101.0 - 0.3).collect());
    pf
}

fn slabs(layers: usize, devices: usize, turns: usize, block: u64, ahead: bool) -> Slabs {
    let n = devices * turns;
    let all: Vec<(usize, usize)> = (0..n).map(|i| (layers * i / n, layers * (i + 1) / n)).collect();
    Slabs { slabs: all.chunks(turns).map(<[_]>::to_vec).collect(), block, ahead }
}

#[test]
fn slabs_have_the_bits_of_the_plain_run() {
    let dir = Folder::new("bits");
    let steps = 7;
    for (kind, grid) in [("heat", "23"), ("heat", "7, 11"), ("heat", "4, 5, 9"), ("wave", "6, 11"), ("wave", "3, 4, 10"), ("vibration", "24"), ("lbm", "6, 10"), ("lbm", "4, 3, 9")] {
        for boundary in ["insulated", "fixed", "periodic"] {
            if kind == "lbm" && boundary == "fixed" {
                continue;
            }
            for (walls, arithmetic) in [(false, Arithmetic::F64), (false, Arithmetic::F32), (true, Arithmetic::F64), (true, Arithmetic::F32)] {
                let pf = with_walls(problem(kind, grid, boundary, steps), walls);
                let initial = pf.start().unwrap();
                let plain = run_builtin_single_in(arithmetic, kind, &pf.instance, &initial, steps).unwrap().pop().unwrap();
                let layers = *pf.instance.grid.last().unwrap() as usize;
                for (devices, turns, block, ahead) in [(1, 1, 1, false), (1, 3, 1, false), (1, 4, 3, true), (2, 2, 2, true), (3, 1, 7, false), (1, 9, 4, true)] {
                    let of = slabs(layers, devices, turns, block, ahead);
                    let r = run(&pf, arithmetic, &of, steps, &dir.0, usize::MAX, &mut |_| Ok(())).unwrap();
                    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(r.values.as_ref().unwrap()), bits(&plain), "{kind} on {grid}, {boundary}, walls: {walls}, {arithmetic:?}, {of:?}");
                    assert_eq!(r.rounds, if devices * turns == 1 { 0 } else { steps.div_ceil(block) });
                    assert_eq!(r.bytes.iter().any(|&b| b > 0), devices > 1, "devices send their borders");
                }
            }
        }
    }
}

#[test]
fn what_devices_send_is_their_border() {
    let dir = Folder::new("sent");
    let pf = problem("heat", "6, 12", "insulated", 4);
    let r = run(&pf, Arithmetic::F64, &slabs(12, 2, 2, 2, false), 4, &dir.0, 0, &mut |_| Ok(())).unwrap();
    // two rounds, two layers of six numbers each way
    assert_eq!(r.bytes, [0, 2 * 2 * 6 * 8, 2 * 2 * 6 * 8, 0]);
    assert!(r.values.is_none());
}

fn dyne(args: &[&str]) -> Result<String, SplitError> {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

fn devices(dir: &Folder, count: usize, memory: u64, more: &str) -> String {
    let ids: Vec<String> = (0..count).map(|d| format!("d{d}")).collect();
    let mut text = format!("networks:\n  - {{id: lan, kind: wired, latency_s: 0.00001, bandwidth_bps: 1e10, devices: [{}]}}\ndevices:\n", ids.join(", "));
    ids.iter().for_each(|id| text += &format!("  - {{id: {id}, class: cpu, memory_bytes: {memory}{more}}}\n"));
    let file = dir.path(&format!("devices-{count}-{memory}.yaml"));
    std::fs::write(&file, text).unwrap();
    file
}

fn digest(text: &str) -> &str {
    text.split("sha256 of the final values ").nth(1).expect("the digest").split_whitespace().next().unwrap()
}

#[test]
fn a_problem_that_does_not_fit_is_computed_in_turns() {
    let dir = Folder::new("command");
    std::fs::write(dir.path("heat.toml"), "[problem]\nkind = \"heat\"\ngrid = [64, 96]\nspacing = 1\ndt = 1\nsteps = 20\n\n[coefficients]\nalpha = 0.2\n").unwrap();
    let (input, out) = (dir.path("heat.toml"), dir.path("out"));
    // the plan for one large device gives the hash to compare with
    dyne(&["partition", &input, "--devices", &devices(&dir, 1, 1 << 20, ""), "-o", &dir.path("plan")]).unwrap();
    let whole = dyne(&["run", &dir.path("plan")]).unwrap();
    let small = devices(&dir, 1, 40_000, "");
    let e = dyne(&["partition", &input, "--devices", &small, "-o", &out]).unwrap_err();
    assert!(e.code.as_str() == "E_INFEASIBLE_MEMORY" && e.message.contains("give --parts auto"), "{}", e.message);
    let text = dyne(&["partition", &input, "--devices", &small, "--parts", "auto", "-o", &out]).unwrap();
    assert!(text.contains("steps per load") && text.contains("estimated time: "), "{text}");
    assert!(dyne(&["verify", &out]).unwrap().contains("the schedule is valid"));
    let run = dyne(&["run", &out, "--verify-single"]).unwrap();
    assert!(run.contains("equal to one device bit for bit: yes"), "{run}");
    assert_eq!(digest(&run), digest(&whole));
    assert!(!std::fs::read_dir(&out).unwrap().any(|f| f.unwrap().file_name().to_string_lossy().starts_with("state")), "the state's files are gone");
    // what fits is not split, a stated number of parts is kept, and several devices share
    let text = dyne(&["partition", &input, "--devices", &devices(&dir, 2, 1 << 20, ""), "--parts", "auto", "-o", &out]).unwrap();
    assert!(text.contains(": 1 parts: 1 device\n"), "{text}");
    assert_eq!(digest(&dyne(&["run", &out, "--verify-single"]).unwrap()), digest(&whole));
    let text = dyne(&["partition", &input, "--devices", &devices(&dir, 3, 40_000, ", flops: 1000000"), "--parts", "12", "-o", &out]).unwrap();
    assert!(text.contains(": 12 parts: 3 devices x 4 turns"), "{text}");
    let run = dyne(&["run", &out, "--verify-single"]).unwrap();
    assert!(digest(&run) == digest(&whole) && run.contains("d0 to d1: "), "{run}");
    // a device that the map says takes no part is in no schedule, and a schedule that names it is refused
    let map = Path::new(&out).join("device.yaml");
    let without = std::fs::read_to_string(&map).unwrap().replace("id: d0,", "id: d0, parts: false,");
    std::fs::write(&map, &without).unwrap();
    let e = dyne(&["verify", &out]).unwrap_err();
    assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("parts: false"), "{}", e.message);
    std::fs::write(dir.path("without.yaml"), without).unwrap();
    let text = dyne(&["partition", &input, "--devices", &dir.path("without.yaml"), "--parts", "12", "-o", &out]).unwrap();
    assert!(text.contains(": 12 parts: 2 devices x 6 turns") && !text.contains("d0: "), "{text}");
    assert_eq!(digest(&dyne(&["run", &out]).unwrap()), digest(&whole));
    // limits
    let e = dyne(&["partition", &input, "--devices", &small, "--parts", "auto", "--time-limit", "0.0000001", "-o", &out]).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_COMPUTE");
    let e = dyne(&["partition", &input, "--devices", &devices(&dir, 1, 2000, ""), "--parts", "auto", "-o", &out]).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_MEMORY");
    let file = Path::new(&out).join("schedule.json");
    let changed = std::fs::read_to_string(&file).unwrap().replacen("[0,", "[1,", 1);
    std::fs::write(&file, changed).unwrap();
    assert_eq!(dyne(&["run", &out]).unwrap_err().code.as_str(), "E_PLAN_INVALID");
}

#[test]
fn problems_that_are_not_computed_in_turns_say_so() {
    let dir = Folder::new("not");
    std::fs::write(dir.path("poisson.toml"), "[problem]\nkind = \"poisson\"\ngrid = [16, 16]\nspacing = 1\ndt = 1\nsteps = 1\nboundary = \"fixed\"\n").unwrap();
    let e = dyne(&["partition", &dir.path("poisson.toml"), "--devices", &devices(&dir, 1, 1 << 20, ""), "--parts", "auto", "-o", &dir.path("out")]).unwrap_err();
    assert!(["E_MODE_UNSUPPORTED", "E_BAD_INPUT"].contains(&e.code.as_str()), "{}", e.message);
    std::fs::write(dir.path("fast.toml"), "[problem]\nkind = \"heat\"\ngrid = [16, 16]\nspacing = 1\ndt = 1\nsteps = 1\n\n[coefficients]\nalpha = 2\n").unwrap();
    let e = dyne(&["partition", &dir.path("fast.toml"), "--devices", &devices(&dir, 1, 1 << 20, ""), "--parts", "auto", "-o", &dir.path("out")]).unwrap_err();
    assert_eq!(e.code.as_str(), "E_UNSTABLE");
}
