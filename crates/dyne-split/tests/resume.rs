//! A run whose process is killed and that goes on from its last save (issue #572): the same bits as a run that was never
//! interrupted. The processes are real ones, killed at moments that differ from run to run.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use common::*;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("dyne-resume-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Folder(dir)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }
    fn devices(&self, memory: u64) -> String {
        let file = self.path("device.yaml");
        std::fs::write(&file, format!("networks:\n  - {{id: lan, kind: wired, devices: [a, b]}}\ndevices:\n  - {{id: a, class: cpu, memory_bytes: {memory}}}\n  - {{id: b, class: cpu, memory_bytes: {memory}}}\n")).unwrap();
        file
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dyne(args: &[&str]) -> Result<String, String> {
    let out = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    if out.status.success() { Ok(text(&out.stdout)) } else { Err(text(&out.stderr)) }
}

/// The hash a run prints, whatever it is called there.
fn digest(text: &str) -> String {
    let line = text.lines().find(|l| l.contains("sha256 of the final values ") || l.contains("sha256 of the parameters after the last step ")).unwrap_or_else(|| panic!("no hash: {text}"));
    line.rsplit(' ').next().unwrap().to_string()
}

/// The number of the newest save in the folder `saves`, 0 if there is none.
fn newest(saves: &str) -> u64 {
    std::fs::read_dir(saves).into_iter().flatten().flatten().filter_map(|e| e.file_name().to_str()?.strip_prefix("save-")?.parse().ok()).max().unwrap_or(0)
}

/// Runs `args` until it ends, killing it `kills` times on the way, and returns what the last process printed.
fn with_kills(args: &[&str], saves: &str, kills: usize) -> (String, usize) {
    let killed = killed_often(args, saves, kills);
    (dyne(args).unwrap_or_else(|e| panic!("{e}")), killed)
}

/// Runs `args` again and again and kills it, `kills` times or until it ends, and returns how often. The process is
/// killed a while after a save appeared that was not there before, so that every process gets further, at a moment that the
/// seed draws: also while it writes the next save.
fn killed_often(args: &[&str], saves: &str, kills: usize) -> usize {
    let mut killed = 0;
    let mut wait = numbers_in(5, 2 * kills + 2, 0.0, 8.0).into_iter();
    while killed < kills {
        let before = newest(saves);
        let mut p = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        let started = Instant::now();
        let ended = loop {
            if p.try_wait().unwrap().is_some() {
                break true;
            }
            if newest(saves) > before {
                std::thread::sleep(Duration::from_micros((1000.0 * wait.next().unwrap_or(1.0)) as u64));
                break p.try_wait().unwrap().is_some();
            }
            assert!(started.elapsed() < Duration::from_secs(120), "no save in two minutes");
            std::thread::sleep(Duration::from_micros(200));
        };
        if ended {
            let out = p.wait_with_output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            break;
        }
        p.kill().unwrap();
        p.wait().unwrap();
        killed += 1;
    }
    killed
}

fn model(dir: &Folder, layers: usize, width: usize) -> String {
    let (mut nodes, mut constants, mut cur) = (Vec::new(), Vec::new(), "x".to_string());
    for l in 0..layers {
        let (w, m, r, a) = (format!("w{l}"), format!("m{l}"), format!("r{l}"), format!("a{l}"));
        constants.push(tensor(&w, &[width, width], &numbers(l as u64, width * width).iter().map(|v| v / 20.0).collect::<Vec<_>>(), false));
        nodes.extend([node("MatMul", &[&cur, &w], &m, &[]), node("Tanh", &[&m], &r, &[]), node("Add", &[&cur, &r], &a, &[])]);
        cur = a;
    }
    let file = dir.path("model.onnx");
    std::fs::write(&file, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(4), Some(width)] }], &[&cur], false, 17)).unwrap();
    file
}

#[test]
fn an_inference_goes_on_after_it_was_killed() {
    let dir = Folder::new("inference");
    let input = model(&dir, 30, 520);
    for (parts, memory) in [("15", 1 << 30), ("30", 1 << 30)] {
        let out = dir.path(&format!("out-{parts}"));
        dyne(&["partition", &input, "--devices", &dir.devices(memory), "--parts", parts, "--inferences", "3", "-o", &out]).unwrap();
        let whole = dyne(&["run", &out]).unwrap();
        let saves = dir.path(&format!("saves-{parts}"));
        let (text, killed) = with_kills(&["run", &out, "--resume", &saves, "--save-every", "1"], &saves, 20);
        assert!(killed > 0, "the run ended before it was killed once");
        assert_eq!(digest(&text), digest(&whole), "{parts} parts, killed {killed} times");
        // it stands in the folder that it is complete, and another model, other inputs or a fresh run are refused
        assert!(dyne(&["run", &out, "--save", &saves]).unwrap_err().contains("give --resume"));
        assert!(dyne(&["run", &out, "--resume", &saves, "--input-seed", "9"]).unwrap_err().contains("its inputs is not the same"));
    }
    let (a, b) = (dir.path("out-15"), dir.path("saves-30"));
    assert!(dyne(&["run", &a, "--resume", &b]).unwrap_err().contains("is of another run"));
}

#[test]
fn a_simulation_goes_on_after_it_was_killed() {
    let dir = Folder::new("simulation");
    for (kind, coefficient) in [("wave", "c = 0.5"), ("lbm", "tau = 0.8")] {
        let input = dir.path(&format!("{kind}.toml"));
        std::fs::write(&input, format!("[problem]\nkind = \"{kind}\"\ngrid = [64, 60]\nspacing = 1\ndt = 1\nsteps = 90\n\n[coefficients]\n{coefficient}\n")).unwrap();
        let plan = |parts: &str, out: &str| dyne(&["partition", &input, "--devices", &dir.devices(1 << 30), "--parts", parts, "-o", out]).unwrap();
        let (whole, slabs) = (dir.path(&format!("{kind}-whole")), dir.path(&format!("{kind}-slabs")));
        plan("1", &whole);
        plan("6", &slabs);
        let expected = digest(&dyne(&["run", &whole]).unwrap());
        for out in [&whole, &slabs] {
            let saves = format!("{out}-saves");
            let (text, killed) = with_kills(&["run", out, "--resume", &saves, "--save-every", "2"], &saves, 20);
            assert!(killed > 0, "the run ended before it was killed once");
            assert_eq!(digest(&text), expected, "{kind}, {out}, killed {killed} times");
        }
        // the state is the problem's, not the way's: what the whole grid saved goes on in slabs
        let text = dyne(&["run", &slabs, "--resume", &format!("{whole}-saves"), "--steps", "95"]).unwrap();
        assert!(text.contains("went on after 90 of 95 steps"), "{text}");
        assert_eq!(digest(&text), digest(&dyne(&["run", &whole, "--steps", "95"]).unwrap()));
    }
}

#[test]
fn a_training_goes_on_after_it_was_killed() {
    let dir = Folder::new("training");
    let input = model(&dir, 2, 16);
    let map = dir.devices(1 << 30);
    for (optimizer, guarantee, disk) in [("adam", "bit_exact", false), ("momentum", "deterministic", false), ("adam", "bit_exact", true)] {
        let out = dir.path(&format!("out-{optimizer}-{disk}"));
        dyne(&["partition", &input, "--devices", &map, "--task", "train", "--optimizer", optimizer, "--train-guarantee", guarantee, "-o", &out]).unwrap();
        let saves = format!("{out}-saves");
        let args = |steps| {
            let mut args = vec!["run", &out, "--steps", steps, "--resume", &saves, "--save-every", "1"];
            args.extend(disk.then_some("--weights-on-disk"));
            args
        };
        // the killed processes have more steps to do than they can, and the last one has two left: a training with no step
        // left to do is an error, and how far a process gets before it is killed depends on the computer
        assert_eq!(killed_often(&args("1000000"), &saves, 8), 8);
        let last = newest(&saves) + 2;
        let (last, more_steps, other) = (last.to_string(), (last + 2).to_string(), (last + 5).to_string());
        let text = dyne(&args(&last)).unwrap();
        let whole = dyne(&["run", &out, "--steps", &last]).unwrap();
        assert_eq!(digest(&text), digest(&whole), "{optimizer}, {guarantee}, on disk: {disk}, {last} steps");
        let losses = |t: &str| t.lines().filter(|l| l.contains("loss before the step")).map(str::to_string).collect::<Vec<_>>();
        assert_eq!(losses(&text), losses(&whole), "the losses of the steps before the save are there too");
        assert!(dyne(&args(&last)).unwrap_err().contains("nothing is left to do"));
        let more = dyne(&["run", &out, "--steps", &more_steps, "--resume", &saves]).unwrap();
        assert_eq!(digest(&more), digest(&dyne(&["run", &out, "--steps", &more_steps]).unwrap()));
        assert!(dyne(&["run", &out, "--steps", &other, "--rate", "1/7", "--resume", &saves]).unwrap_err().contains("its training is not the same"));
    }
}

#[test]
fn a_dense_network_s_training_goes_on() {
    let dir = Folder::new("dense");
    std::fs::copy(concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm"), dir.path("net.dynm")).unwrap();
    let train = |steps: &str, more: &[&str], out: &str| dyne(&[&["train", &dir.path("net.dynm"), "--devices", &dir.devices(1 << 20), "--optimizer", "adam", "--steps", steps, "-o", &dir.path(out)], more].concat());
    let whole = train("9", &[], "a").unwrap();
    let saves = dir.path("saves");
    train("4", &["--save", &saves, "--save-every", "2"], "b").unwrap();
    let text = train("9", &["--resume", &saves], "c").unwrap();
    assert!(text.contains("went on after 4 of 9 steps"), "{text}");
    assert_eq!(digest(&text), digest(&whole));
    assert!(train("9", &["--resume", &saves, "--verify-single"], "d").unwrap_err().contains("--verify-single"));
}

#[test]
fn what_is_not_saved_says_so() {
    let dir = Folder::new("not");
    std::fs::write(dir.path("heat.toml"), "[problem]\nkind = \"heat\"\ngrid = [16]\nspacing = 1\ndt = 1\nsteps = 1\n\n[coefficients]\nalpha = 0.2\n").unwrap();
    dyne(&["partition", &dir.path("heat.toml"), "--devices", &dir.devices(1 << 20), "-o", &dir.path("out")]).unwrap();
    assert!(dyne(&["run", &dir.path("out"), "--save", &dir.path("saves")]).unwrap_err().contains("--parts auto"));
}
