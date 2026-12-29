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
