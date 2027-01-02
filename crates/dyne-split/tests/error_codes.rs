//! Every error code comes out of the command `dyne` (issue #616).
//!
//! For each code of [`ErrorCode::ALL`] there is one input with one fault in it. The command has to end with status
//! 1 and one line of JSON with that code and the details that belong to it, and may leave nothing behind, neither an
//! output folder nor a temporary one. The same command without the fault has to succeed: then it is the fault that
//! the code names, not something else about the input.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::{model_typed, node, numbers, tensor};
use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
use dyne_split::dcg;
use dyne_split::error::ErrorCode;
use dyne_split::rational::Rational;

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn dyne(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).current_dir(dir).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace('\r', "")
}

/// Every file below `dir` with its bytes, and every folder.
fn all_below(dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut found = BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.append(&mut all_below(&path));
            found.insert(path, None);
        } else {
            found.insert(path.clone(), Some(std::fs::read(&path).unwrap()));
        }
    }
    found
}

/// A folder of its own for every code, and the codes that have been seen.
struct Checked {
    dir: PathBuf,
    seen: Vec<ErrorCode>,
}

impl Checked {
    fn start(name: &str) -> Checked {
        let dir = std::env::temp_dir().join(format!("dyne-error-codes-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Checked { dir, seen: Vec::new() }
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) {
        std::fs::write(self.dir.join(name), bytes).unwrap();
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.dir.join(name)).unwrap()
    }

    /// `faulty` stops with `code`, whose details have the given keys, and changes no file; `sound`
    /// succeeds.
    fn code(&mut self, code: ErrorCode, keys: &[&str], faulty: &[&str], sound: &[&str]) {
        let name = code.as_str();
        let before = all_below(&self.dir);
        let o = dyne(&self.dir, faulty);
        let err = text(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{name}: dyne {faulty:?}: {err}");
        assert!(o.stdout.is_empty(), "{name}: {}", text(&o.stdout));
        assert_eq!(err.trim_end().lines().count(), 1, "{name}: {err}");
        let json = dyne_split::json::parse(err.trim_end()).unwrap_or_else(|e| panic!("{name}: {err}: {e:?}"));
        assert_eq!(json.get("code").and_then(|c| c.as_str()), Some(name), "{err}");
        assert!(json.get("message").and_then(|m| m.as_str()).is_some_and(|m| !m.is_empty()), "{err}");
        for key in keys {
            assert!(json.get("details").unwrap().get(key).is_some(), "{name}: the details have no {key}: {err}");
        }
        assert!(before == all_below(&self.dir), "{name}: the command that failed left something behind or changed a file");
        let o = dyne(&self.dir, sound);
        assert!(o.status.success(), "{name}, without the fault: dyne {sound:?}: {}", text(&o.stderr));
        self.seen.push(code);
        let _ = std::fs::remove_dir_all(self.dir.join("out"));
    }

    fn end(self) -> Vec<ErrorCode> {
        std::fs::remove_dir_all(&self.dir).unwrap();
        self.seen
    }
}

/// Six units in a row, each with the next in both directions, after `change`.
fn row(change: impl Fn(&mut Vec<Field>, &mut Vec<Unit>, &mut Vec<Coupling>)) -> String {
    let mut fields = vec![Field::new(0, Reach::Finite { hops: 1 })];
    let mut units: Vec<Unit> = (0..6).map(|u| Unit::new(u, 0, 1000, 100, r(50, 1))).collect();
    let link = |s: u64, d: u64| Coupling::new(s, d, r(1, 3), Timescale::Seconds(r(2, 1)), Kind::Info, 40);
    let mut couplings: Vec<Coupling> = (0..5).flat_map(|u| [link(u, u + 1), link(u + 1, u)]).collect();
    change(&mut fields, &mut units, &mut couplings);
    dcg::to_text(&CouplingGraph::new(fields, units, couplings).unwrap())
}

/// Two small computers; `network` is the rest of their network's line, `device` that of each device's.
fn map(network: &str, device: &str) -> String {
    format!("version: 1\nnetworks:\n  - {{id: wire, kind: wired, devices: [left, right]{network}}}\ndevices:\n  - {{id: left, class: cpu{device}}}\n  - {{id: right, class: cpu{device}}}\n")
}

/// What stops a graph on its devices.
fn graphs_and_devices() -> Vec<ErrorCode> {
    let mut c = Checked::start("graphs");
    c.write("row.dcg", row(|_, _, _| ()));
    c.write("two.yaml", map("", ""));
    let plain = ["partition", "--from-graph", "row.dcg", "--devices", "two.yaml", "--fallback-plans", "never", "-o", "out"];
    let with = |graph: &'static str, devices: &'static str, more: &[&'static str]| -> Vec<&'static str> {
        [&["partition", "--from-graph", graph, "--devices", devices, "--fallback-plans", "never", "-o", "out"][..], more].concat()
    };

    c.code(ErrorCode::NoDeviceMap, &[], &["partition", "--from-graph", "row.dcg", "-o", "out"], &plain);
    c.write("cut-short.dcg", &row(|_, _, _| ())[..200]);
    c.code(ErrorCode::BadInput, &["location", "reason"], &with("cut-short.dcg", "two.yaml", &[]), &plain);

    // unit 4 reads a sensor that only the second map has
    c.write("sensor.dcg", row(|_, u, _| u[4].sensor = Some("humidity".to_string())));
    c.write("sensor.yaml", map("", ", sensors: [humidity]"));
    c.code(ErrorCode::NoSensorDevice, &["unit", "sensor"], &with("sensor.dcg", "two.yaml", &[]), &with("sensor.dcg", "sensor.yaml", &[]));

    // units 1 and 2 belong together; pinned to both devices, or to one
    let together = |other: &'static str| row(|_, u, _| for (k, d) in [(1, "left"), (2, other)] { (u[k].group, u[k].pin) = (Some(7), Some(d.to_string())) });
    c.write("torn.dcg", together("right"));
    c.write("together.dcg", together("left"));
    c.code(ErrorCode::PinnedConflict, &["units", "devices"], &with("torn.dcg", "two.yaml", &[]), &with("together.dcg", "two.yaml", &[]));

    // a group of 300 bytes on devices of 250; and 600 bytes in all on 500
    c.write("group.dcg", row(|_, u, _| u[..3].iter_mut().for_each(|u| u.group = Some(1))));
    c.write("small.yaml", map("", ", memory_bytes: 250"));
    c.write("roomy.yaml", map("", ", memory_bytes: 100000"));
    c.code(ErrorCode::ConstraintTooLarge, &["group", "required_bytes", "largest_device_bytes"], &with("group.dcg", "small.yaml", &[]), &with("group.dcg", "roomy.yaml", &[]));
    c.code(ErrorCode::InfeasibleMemory, &["required_bytes", "available_bytes"], &with("row.dcg", "small.yaml", &[]), &with("row.dcg", "roomy.yaml", &[]));

    // in real time: 3 units of 1000 operations, 50 times a second, on devices of 100 000 operations a second
    c.write("slow.yaml", map("", ", flops: 100000"));
    c.code(ErrorCode::InfeasibleCompute, &["device", "required_s", "deadline_s"], &with("row.dcg", "slow.yaml", &["--mode", "realtime"]), &with("row.dcg", "two.yaml", &["--mode", "realtime"]));
    // links that act within 2 s over a network that takes 1 s
    c.write("late.yaml", map(", latency_s: 1", ""));
    c.code(ErrorCode::InfeasibleLatency, &["edge", "timescale_s", "latency_s"], &with("row.dcg", "late.yaml", &["--mode", "realtime"]), &with("row.dcg", "two.yaml", &["--mode", "realtime"]));
    // 40 bytes each way, 50 times a second, are 32 000 bits a second
    c.write("thin.yaml", map(", bandwidth_bps: 31999", ""));
    c.write("enough.yaml", map(", bandwidth_bps: 32000", ""));
    c.code(ErrorCode::InfeasibleBandwidth, &["interface", "network", "required_bps", "network_bps"], &with("row.dcg", "thin.yaml", &["--mode", "realtime"]), &with("row.dcg", "enough.yaml", &["--mode", "realtime"]));
    c.code(ErrorCode::InfeasiblePower, &["required_w", "limit_w"], &with("row.dcg", "two.yaml", &["--set", "power_budget_w=0.000000001"]), &with("row.dcg", "two.yaml", &["--set", "power_budget_w=100"]));

    // a unit that every other one exchanges with, of 5000 bytes, next to parts of 300 on devices of 1000
    c.write("whole.dcg", row(|f, u, l| {
        f.push(Field::new(1, Reach::Global));
        f[1].role = FieldRole::Global;
        u.push(Unit::new(6, 1, 1000, 5000, r(50, 1)));
        l.extend([0, 5].into_iter().flat_map(|k| [Coupling::new(k, 6, r(1, 3), Timescale::Seconds(r(2, 1)), Kind::Info, 8), Coupling::new(6, k, r(1, 3), Timescale::Seconds(r(2, 1)), Kind::Info, 8)]));
    }));
    c.write("tight.yaml", map("", ", memory_bytes: 1000"));
    c.code(ErrorCode::GlobalWithoutCoarse, &["field"], &with("whole.dcg", "tight.yaml", &[]), &with("whole.dcg", "roomy.yaml", &[]));

    // the ends of the row have to be on two devices, and no network joins these
    c.write("ends.dcg", row(|_, u, _| (u[0].pin, u[5].pin) = (Some("left".to_string()), Some("right".to_string()))));
    c.write("apart.yaml", "version: 1\nnetworks:\n  - {id: here, kind: wired, devices: [left]}\n  - {id: there, kind: wired, devices: [right]}\ndevices:\n  - {id: left, class: cpu}\n  - {id: right, class: cpu}\n");
    c.code(ErrorCode::TopologyDisconnected, &["components"], &with("ends.dcg", "apart.yaml", &[]), &with("ends.dcg", "two.yaml", &[]));
    c.end()
}

/// What stops a physics problem.
fn problems() -> Vec<ErrorCode> {
    let mut c = Checked::start("problems");
    let heat = |alpha: &str| format!("[problem]\nkind = \"heat\"\ngrid = [14, 6]\nspacing = 0.1\ndt = 0.01\nsteps = 5\n\n[coefficients]\nalpha = {alpha}\n");
    // alpha dt / dx² has to stay within 1/4: 0.3 and 0.2
    c.write("heat.toml", heat("0.2"));
    c.write("hot.toml", heat("0.3"));
    let split = |input: &'static str, more: &[&'static str]| -> Vec<&'static str> { [&["partition", input, "--devices", "2", "-o", "out"][..], more].concat() };
    let never = ["--fallback-plans", "never"];
    c.code(ErrorCode::Unstable, &["condition", "actual", "limit"], &split("hot.toml", &never), &split("heat.toml", &never));
    c.code(ErrorCode::NoFallback, &["device", "reason"], &["partition", "heat.toml", "--devices", "1", "--recovery", "rollback", "-o", "out"], &split("heat.toml", &["--recovery", "rollback"]));
    // a deadline is for the real-time mode: in the other one a device waits for its neighbours
    c.code(ErrorCode::ModeUnsupported, &["mode", "reason"], &split("heat.toml", &["--set", "deadline_s=0.5", "--fallback-plans", "never"]), &split("heat.toml", &never));

    // a converted model: a target that travels further than it reads, and a threshold that one step does not reach
    let convert = |more: &[&'static str]| split("heat.toml", &[&["--ai-mode", "structure-native", "--data-gen", "seed=5,count=16,distribution=uniform"][..], more].concat());
    c.code(ErrorCode::ReceptiveField, &["reach", "required"], &convert(&["--target", "kind=wave,c=3,dt=1,spacing=1"]), &convert(&[]));
    // the heat of the whole stays, so that the model fed with its own output is not shown to settle
    c.code(ErrorCode::StabilityUnverified, &["reason"], &convert(&["--recurrent"]), &convert(&["--recurrent", "--allow-unverified"]));
    let little = ["--direct-conversion", "forbid", "--max-steps", "1", "--metric-threshold"];
    c.code(ErrorCode::TaskMetric, &[], &convert(&[&little[..], &["0.999999999"]].concat()), &convert(&[&little[..], &["none"]].concat()));

    // a finished plan that was changed
    let o = dyne(&c.dir, &["partition", "heat.toml", "--devices", "2", "--fallback-plans", "never", "-o", "made"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let plan = c.read("made/plan.json");
    let verify = ["verify", "made"];
    for (code, keys, from, to) in [
        (ErrorCode::PlanVersion, &["version"][..], "\"version\":", "\"version\":9"),
        (ErrorCode::PlanInvalid, &["rule", "location", "reason"], "\"halo_width\":1", "\"halo_width\":2"),
    ] {
        let changed = plan.replacen(from, to, 1);
        assert_ne!(changed, plan);
        c.write("made/plan.json", &changed);
        // (the same command succeeds after the plan is put back)
        let before = all_below(&c.dir);
        let o = dyne(&c.dir, &verify);
        let err = text(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{err}");
        let json = dyne_split::json::parse(err.trim_end()).unwrap();
        assert_eq!(json.get("code").and_then(|x| x.as_str()), Some(code.as_str()), "{err}");
        assert!(keys.iter().all(|k| json.get("details").unwrap().get(k).is_some()), "{err}");
        assert!(before == all_below(&c.dir));
        c.write("made/plan.json", &plan);
        assert!(dyne(&c.dir, &verify).status.success());
        c.seen.push(code);
    }
    // another version of part 1 that reads two places of its neighbour instead of one, and part 1 itself
    let part = c.read("made/parts/part-0001.json");
    c.write("same.json", &part);
    c.write("wider.json", part.replace("\"halo_width\":1", "\"halo_width\":2"));
    c.code(ErrorCode::InterfaceMismatch, &["expected", "actual"], &["replace", "made", "--part", "1", "--artifact", "wider.json"], &["replace", "made", "--part", "1", "--artifact", "same.json"]);
    c.end()
}

/// What stops a model of operators.
fn models() -> Vec<ErrorCode> {
    let mut c = Checked::start("models");
    // y = Relu(x w), or with another operator, type of x, operator set or open dimension
    let model = |op: &str, opset: u64| {
        let nodes = [node("MatMul", &["x", "w"], "h", &[]), node(op, &["h"], "y", &[])];
        model_typed(&nodes, &[tensor("w", &[6, 8], &numbers(3, 48), false)], &[("x", 1, &[2, 6])], &["y"], false, opset)
    };
    c.write("good.onnx", model("Relu", 17));
    c.write("operator.onnx", model("Det", 17));
    c.write("opset.onnx", model("Relu", 3));
    let nodes = [node("MatMul", &["x", "w"], "h", &[]), node("Relu", &["h"], "y", &[])];
    // elements of type 8: text
    c.write("text.onnx", model_typed(&nodes, &[tensor("w", &[6, 8], &numbers(3, 48), false)], &[("x", 8, &[2, 6])], &["y"], false, 17));
    let open = common::Input { name: "x", int: false, dims: &[None, Some(6)] };
    // (a softmax: a chain of products alone is read as a network, whatever the number of its samples)
    let soft = [node("MatMul", &["x", "w"], "h", &[]), node("Softmax", &["h"], "y", &[])];
    c.write("open.onnx", common::model_with(&soft, &[tensor("w", &[6, 8], &numbers(3, 48), false)], &[open], &["y"], false, 17));
    let split = |input: &'static str| ["partition", input, "--devices", "2", "--fallback", "forbid", "--fallback-plans", "never", "-o", "out"];
    c.code(ErrorCode::UnsupportedOp, &["ops"], &split("operator.onnx"), &split("good.onnx"));
    c.code(ErrorCode::UnsupportedOpset, &["version", "supported"], &split("opset.onnx"), &split("good.onnx"));
    c.code(ErrorCode::UnsupportedDtype, &["dtype", "location"], &split("text.onnx"), &split("good.onnx"));
    c.code(ErrorCode::DynamicShape, &["input"], &split("open.onnx"), &[&split("open.onnx")[..], &["--input-shape", "2,6"]].concat());
    c.end()
}

#[test]
fn every_code_comes_out_of_the_command() {
    let mut seen = [graphs_and_devices(), problems(), models()].concat();
    seen.sort_unstable();
    let missing: Vec<_> = ErrorCode::ALL.iter().filter(|c| !seen.contains(c)).map(|c| c.as_str()).collect();
    assert!(missing.is_empty(), "no input here stops with {missing:?}");
    assert_eq!(seen.len(), ErrorCode::ALL.len());
}
