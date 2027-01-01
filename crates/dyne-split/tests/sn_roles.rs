//! A small vision-language-action model divided by roles with its weights kept: an encoder per camera, the global model, the
//! action computation repeated for every denoising step (`dyne_split::sn::roles`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

#[allow(dead_code)]
mod common;

use std::path::{Path, PathBuf};

use common::{int_attr, int_tensor, ints_attr, node, tensor, Input};

/// Two pictures of 6 numbers, each encoded into 2 tokens of 4; 3 words; 2 numbers of state; 5 steps of 3 joints.
fn model() -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &common::numbers(seed, dims.iter().product()).iter().map(|v| v * 0.6).collect::<Vec<_>>(), false);
    let constants = vec![
        w("encode", &[6, 8], 1), w("table", &[10, 4], 2), w("of_state", &[2, 4], 3), w("wq", &[4, 4], 4), w("wk", &[4, 4], 5), w("wv", &[4, 4], 6),
        w("action_in", &[3, 4], 7), w("time_in", &[1, 4], 8), w("aq", &[4, 4], 9), w("action_out", &[4, 3], 10),
        int_tensor("i0", &[], &[0]), int_tensor("i1", &[], &[1]), int_tensor("two_tokens", &[3], &[1, 2, 4]), int_tensor("one_token", &[3], &[1, 1, 4]), int_tensor("time_shape", &[2], &[1, 1]),
    ];
    let mut nodes = Vec::new();
    for c in ["0", "1"] {
        let n = |s: &str| format!("{s}{c}");
        nodes.push(node("Gather", &["images", &n("i")], &n("picture"), &[int_attr("axis", 1)]));
        nodes.push(node("MatMul", &[&n("picture"), "encode"], &n("e"), &[]));
        nodes.push(node("Tanh", &[&n("e")], &n("t"), &[]));
        nodes.push(node("Reshape", &[&n("t"), "two_tokens"], &n("tokens"), &[]));
    }
    nodes.extend([
        node("Gather", &["table", "words"], "spoken", &[int_attr("axis", 0)]),
        node("MatMul", &["state", "of_state"], "s", &[]),
        node("Reshape", &["s", "one_token"], "state_token", &[]),
        node("Concat", &["tokens0", "tokens1", "spoken", "state_token"], "prefix", &[int_attr("axis", 1)]),
        node("MatMul", &["prefix", "wq"], "q", &[]),
        node("MatMul", &["prefix", "wk"], "k", &[]),
        // (computed from the tokens element by element: by the global model, not where the tokens are)
        node("Mul", &["prefix", "prefix"], "squares", &[]),
        node("MatMul", &["squares", "wv"], "v", &[]),
        node("Transpose", &["k"], "kt", &[ints_attr("perm", &[0, 2, 1])]),
        node("MatMul", &["q", "kt"], "a", &[]),
        node("Softmax", &["a"], "p", &[int_attr("axis", -1)]),
        node("MatMul", &["p", "v"], "h", &[]),
        node("MatMul", &["h", "wk"], "hk", &[]),
        node("Transpose", &["hk"], "hkt", &[ints_attr("perm", &[0, 2, 1])]),
        node("MatMul", &["h", "wv"], "hv", &[]),
        // the action computation
        node("MatMul", &["x_t", "action_in"], "ax", &[]),
        node("Reshape", &["time", "time_shape"], "t1", &[]),
        node("MatMul", &["t1", "time_in"], "at", &[]),
        node("Add", &["ax", "at"], "ah", &[]),
        node("MatMul", &["ah", "aq"], "ahq", &[]),
        node("MatMul", &["ahq", "hkt"], "as", &[]),
        node("Softmax", &["as"], "ap", &[int_attr("axis", -1)]),
        node("MatMul", &["ap", "hv"], "ao", &[]),
        node("Add", &["ah", "ao"], "ar", &[]),
        node("MatMul", &["ar", "action_out"], "v_t", &[]),
    ]);
    let float = |name, dims| Input { name, int: false, dims };
    let inputs = [
        float("images", &[Some(1), Some(2), Some(6)][..]),
        Input { name: "words", int: true, dims: &[Some(1), Some(3)] },
        float("state", &[Some(1), Some(2)]),
        float("x_t", &[Some(1), Some(5), Some(3)]),
        float("time", &[Some(1)]),
    ];
    common::model_with(&nodes, &constants, &inputs, &["v_t"], false, 17)
}

const ROLES: &str = "encoder front images 0 6\nencoder side images 6 6\naction x_t\naction time\nloop x_t v_t time 4\n";

fn scratch(name: &str, roles: &str) -> (PathBuf, Vec<String>) {
    let dir = std::env::temp_dir().join(format!("dyne-sn-roles-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("m.onnx"), model()).unwrap();
    std::fs::write(dir.join("roles.txt"), roles).unwrap();
    let path = |f: &str| dir.join(f).to_str().unwrap().to_string();
    let words = ["partition", &path("m.onnx"), "--ai-mode", "structure-native", "--convert-mode", "inherit", "--roles-file", &path("roles.txt"), "--devices", "3", "-o", &path("out")];
    let words = words.iter().map(|w| w.to_string()).collect();
    (dir, words)
}

fn dyne(args: &[String]) -> Result<String, dyne_split::error::SplitError> {
    dyne_split::commands::main(args)
}

fn on(dir: &Path, command: &str, more: &[&str]) -> Result<String, dyne_split::error::SplitError> {
    let out = dir.join("out");
    dyne(&[command, out.to_str().unwrap()].iter().chain(more).map(|w| w.to_string()).collect::<Vec<_>>())
}

#[test]
fn the_roles_compute_what_the_whole_model_computes() {
    let (dir, args) = scratch("whole", ROLES);
    let text = dyne(&args).unwrap();
    // a camera's summary is its 2 tokens of 4 numbers; the correction the keys and values of the 8 tokens
    let file = std::fs::read_to_string(dir.join("out/inherit.json")).unwrap();
    let v = dyne_split::json::parse(&file).unwrap();
    let encoders = v.get("encoders").unwrap().as_arr().unwrap();
    assert!(encoders.iter().all(|e| e.get("summary_bytes").unwrap().as_u64() == Some(2 * 4 * 4)), "{file}");
    assert_eq!(v.get("correction_bytes").unwrap().as_u64(), Some(2 * 8 * 4 * 4));
    // small models that do not talk to each other are not a structure-native plan
    assert!(text.contains("kind distributed"), "{text}");
    let plan = std::fs::read_to_string(dir.join("out/plan.json")).unwrap();
    assert!(plan.contains(r#""neighbor_only":false"#) && plan.contains(r#""global_model":true"#), "{plan}");
    on(&dir, "verify", &[]).unwrap();
    let run = on(&dir, "run", &["--verify-single"]).unwrap();
    // the parts do the original's arithmetic, over all 4 steps
    assert!(run.contains("= 0e0, within 1e-4: yes") && run.contains("4 denoising steps"), "{run}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_device_can_be_named_for_every_role() {
    let named = "encoder front images 0 6 on node2\nencoder side images 6 6 on node0\naction x_t on node1\naction time\n";
    let (dir, args) = scratch("named", named);
    let text = dyne(&args).unwrap();
    for (role, device) in [("encoder front", "node2"), ("encoder side", "node0"), ("action computation", "node1")] {
        assert!(text.lines().any(|l| l.starts_with(role) && l.ends_with(device)), "{text}");
    }
    on(&dir, "verify", &[]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn wrong_declarations_are_named() {
    for (roles, word) in [
        ("encoder a images 0 7\nencoder b images 6 6\naction x_t\naction time\n", "two encoders"),
        ("encoder a pictures 0 6\naction x_t\naction time\n", "pictures"),
        ("encoder a images 0 6\n", "action"),
        ("encoder a images 0 6 on node0\naction x_t\naction time\n", "device"),
        ("encoder a images 0 6\naction x_t\nloop x_t v_t time 4\n", "loop"),
        ("encoder a images 0 6\naction x_t\ngripper\n", "line 3"),
    ] {
        let (dir, args) = scratch("wrong", roles);
        let e = dyne(&args).unwrap_err();
        assert!(e.message.contains(word), "{roles}: {}", e.message);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn it_computes_in_the_models_own_format_on_every_device() {
    let (dir, args) = scratch("format", ROLES);
    // (without its own devices and output)
    let base: Vec<String> = args.iter().take_while(|a| *a != "--devices").cloned().collect();
    common::computes_in_its_own_format(&dir, &base, 3, "f32");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Devices with `memory` bytes each, on one wired network, and one with much more that only a wireless network reaches.
fn map(memory: &[u64]) -> String {
    let ids: Vec<String> = (0..memory.len()).map(|k| format!("d{k}")).collect();
    let mut text = format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, devices: [{}]}}\n  - {{id: air, kind: wireless, devices: [d0, far]}}\ndevices:\n", ids.join(", "));
    for (id, m) in ids.iter().zip(memory) {
        text += &format!("  - {{id: {id}, class: cpu, memory_bytes: {m}}}\n");
    }
    text + "  - {id: far, class: cpu, memory_bytes: 1100}\n"
}

/// A global model that no device can hold is cut into consecutive pieces: the same numbers, every device within its memory,
/// and the plan says what the pieces send each other.
#[test]
fn a_global_model_too_large_for_a_device_is_cut() {
    use dyne_split::plan::PartitionPlan;
    use dyne_split::rational::Rational;
    let named = "encoder front images 0 6 on d0\nencoder side images 6 6 on d0\naction x_t on d1\naction time\nloop x_t v_t time 4\n";
    let mut pieces = Vec::new();
    for memory in [4000u64, 1100, 700] {
        let (dir, mut args) = scratch(&format!("cut-{memory}"), named);
        let device_yaml = dir.join("device.yaml");
        std::fs::write(&device_yaml, map(&[memory; 6])).unwrap();
        let at = args.iter().position(|a| a == "--devices").unwrap();
        args[at + 1] = device_yaml.to_str().unwrap().to_string();
        let text = dyne(&args).unwrap();
        let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("out/plan.json")).unwrap()).unwrap();
        let global = plan.global.as_ref().unwrap();
        on(&dir, "verify", &[]).unwrap();
        let took = std::cell::RefCell::new(Vec::new());
        let settings = dyne_split::commands::RunSettings { verify_single: true, ..Default::default() };
        let run = dyne_split::sn::roles::run_dir_timed(&dir.join("out"), &settings, &mut |role, device, seconds| took.borrow_mut().push((role.to_string(), device.to_string(), seconds))).unwrap();
        assert!(run.text.contains("= 0e0, within 1e-4: yes"), "{}", run.text);
        // every piece is computed once, the action computation in each of the 4 steps
        let took = took.into_inner();
        let n = global.pieces.len().max(1);
        assert_eq!((took.len(), took.iter().filter(|t| t.0.starts_with("global model")).count(), took.iter().filter(|t| t.0 == "action computation").count()), (2 + n + 4, n, 4));
        // what the run sent is what the plan says, and each network's load follows from it
        assert_eq!(run.traffic.as_ref().unwrap().total, plan.traffic.total);
        assert_eq!(run.traffic.as_ref().unwrap().networks, plan.traffic.networks);
        for (net, (_, row)) in plan.networks.iter().zip(&plan.traffic.networks) {
            let bits = row.interface.checked_add(row.summary).unwrap().checked_mul(Rational::from_int(8)).unwrap();
            assert_eq!(u128::from(net.load_bps), bits.num().div_ceil(bits.den()));
        }
        let sent = plan.traffic.per_inference.unwrap();
        // the lines say it too, part by part; tokens that two pieces read are sent to both
        let said = |what: &str| -> u64 { run.text.lines().filter(|l| l.starts_with(what)).map(|l| l.split(": ").nth(1).unwrap().split(' ').next().unwrap().parse::<u64>().unwrap()).sum() };
        if n > 1 {
            assert_eq!((said("summaries from"), said("corrections to"), said("global model, piece")), (sent.summary, sent.correction, sent.interface), "{}", run.text);
        } else {
            assert_eq!((said("summaries from part 0"), said("corrections to part 1")), (2 * 32, 256), "{}", run.text);
        }
        assert_eq!((sent.interface > 0, plan.structure_native.device_mapping), (n > 1, n == 1), "{text}");
        assert!(text.contains("kind distributed") && plan.structure_native.global_model);
        for (k, p) in global.pieces.iter().enumerate() {
            let small: u64 = plan.parts.iter().filter(|x| x.device == p.device).map(|x| x.memory_bytes).sum();
            assert!(10 * (p.memory_bytes + small) <= 9 * memory && p.device != "far", "{p:?}");
            assert_eq!(took[2 + k].1, p.device);
            // a wrong figure is found
            if k == 0 {
                let path = dir.join("out/plan.json");
                let good = std::fs::read_to_string(&path).unwrap();
                std::fs::write(&path, good.replacen(&format!("\"memory_bytes\":{}}}", p.memory_bytes), &format!("\"memory_bytes\":{}}}", p.memory_bytes - 1), 1)).unwrap();
                assert!(on(&dir, "verify", &[]).is_err());
            }
        }
        pieces.push(n);
        std::fs::remove_dir_all(&dir).unwrap();
    }
    assert!(pieces[0] == 1 && pieces[1] == 2 && pieces[2] > 2, "{pieces:?}");
    // too small for any cut
    let (dir, mut args) = scratch("cut-none", named);
    let device_yaml = dir.join("device.yaml");
    std::fs::write(&device_yaml, map(&[4000, 4000, 60, 60, 60, 60]).replace("4000", "700")).unwrap();
    let at = args.iter().position(|a| a == "--devices").unwrap();
    args[at + 1] = device_yaml.to_str().unwrap().to_string();
    let e = dyne(&args).unwrap_err();
    assert_eq!(e.code, dyne_split::error::ErrorCode::InfeasibleMemory, "{e:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Where the device map names devices for the global model (issue #584), it is there and, if it has to be cut, on those only.
#[test]
fn the_global_model_is_on_the_devices_the_map_names() {
    use dyne_split::plan::PartitionPlan;
    let named = "encoder front images 0 6 on d0\nencoder side images 6 6 on d0\naction x_t on d1\naction time\nloop x_t v_t time 4\n";
    let convert = |name: &str, yaml: String| {
        let (dir, mut args) = scratch(name, named);
        let device_yaml = dir.join("device.yaml");
        std::fs::write(&device_yaml, yaml).unwrap();
        let at = args.iter().position(|a| a == "--devices").unwrap();
        args[at + 1] = device_yaml.to_str().unwrap().to_string();
        let plan = dyne(&args).map(|_| {
            on(&dir, "verify", &[]).unwrap();
            assert!(on(&dir, "run", &["--verify-single"]).unwrap().contains("= 0e0, within 1e-4: yes"));
            PartitionPlan::from_json(&std::fs::read_to_string(dir.join("out/plan.json")).unwrap()).unwrap()
        });
        std::fs::remove_dir_all(&dir).unwrap();
        plan
    };
    let g = convert("holds", format!("global_model: d5\n{}", map(&[4000; 6]))).unwrap().global.unwrap();
    assert!(g.device == "d5" && g.pieces.is_empty());
    let g = convert("pieces", format!("global_model: [d5, d4, d3, d2]\n{}", map(&[700; 6]))).unwrap().global.unwrap();
    assert!(g.pieces.len() > 1 && g.pieces.iter().all(|p| ["d5", "d4", "d3", "d2"].contains(&p.device.as_str())), "{:?}", g.pieces);
    let e = convert("small", format!("global_model: d5\n{}", map(&[700; 6]))).unwrap_err();
    assert!(e.code.as_str() == "E_INFEASIBLE_MEMORY" && e.message.contains("`d5`"), "{}", e.message);
    // a role cannot be put on a device that gets no part
    let e = convert("no-part", map(&[4000; 6]).replace("{id: d1, class: cpu", "{id: d1, class: cpu, parts: false")).unwrap_err();
    assert!(e.message.contains("d1") && e.message.contains("parts: false"), "{}", e.message);
}

/// The realtime mode (issue #590): the action computation goes on with the corrections it has, and with everything in time it is the
/// synchronous run.
#[test]
fn the_action_computation_goes_on_with_older_corrections() {
    let named = "encoder front images 0 6 on d1\nencoder side images 6 6 on d2\naction x_t on d3\naction time\nloop x_t v_t time 4\n";
    for memory in [4000u64, 700] {
        // (with 700 bytes the global model is cut into pieces, which send each other their values)
        let (dir, mut args) = scratch(&format!("late-{memory}"), named);
        std::fs::write(dir.join("device.yaml"), map(&[memory; 6])).unwrap();
        let at = args.iter().position(|a| a == "--devices").unwrap();
        args[at + 1] = dir.join("device.yaml").to_str().unwrap().to_string();
        args.extend(["--mode", "realtime", "--rate-hz", "10"].map(str::to_string));
        dyne(&args).unwrap();
        on(&dir, "verify", &[]).unwrap();
        // a way takes a hundredth of a step
        let calm = on(&dir, "run", &[]).unwrap();
        assert!(calm.contains("32 steps, 10 per second") && calm.contains("used 0 times") && calm.contains("largest 0e0"), "{calm}");
        let (file, stats) = (dir.join("runtime.yaml"), dir.join("stats.json"));
        let late = |text: &str| {
            std::fs::write(&file, text).unwrap();
            let said = on(&dir, "run", &["--runtime", file.to_str().unwrap(), "--stats", stats.to_str().unwrap()]).unwrap();
            (said, std::fs::read_to_string(&stats).unwrap())
        };
        let (said, one) = late("message_delay_s: 0.1\ndrop_rate: 0.1\n");
        assert!(!said.contains("mean 0e0") && one.contains("\"finite\":true") && !one.contains("\"lost\":0,"), "{said}");
        assert_eq!(late("message_delay_s: 0.1\ndrop_rate: 0.1\n").1, one);
        // only losses: a use in which everything came has no error, whatever was before
        let (_, lost) = late("drop_rate: 0.03\nseed: 3\n");
        let errors: Vec<f64> = lost.split("\"errors\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|e| e.parse().unwrap()).collect();
        let first = errors.iter().position(|&e| e > 0.0).unwrap();
        assert!(errors[first..].contains(&0.0), "{errors:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
