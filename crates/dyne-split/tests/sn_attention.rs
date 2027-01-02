//! A Transformer whose tokens have places, converted with its weights kept: near tokens in full, far ones as means
//! (`dyne_split::sn::attention`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

#[allow(dead_code)]
mod common;

use common::{int_attr, int_tensor, ints_attr, node, tensor};
use dyne_split::onnx_run::Tensor;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::turns::{self, run_apart, trace, Turn, Turns};
use dyne_split::oprun::{infer, infer_split, Devices, SplitRun};
use dyne_split::sn::attention::{rewrite, Reach, Rewritten};
use dyne_split::sn::places::Places;
use dyne_split::sn::Neighbors;

/// Places in a square of this side, a token each, and one token without a place.
const SIDE: usize = 8;
const N: usize = SIDE * SIDE;
const T: usize = N + 1;
/// The width of a token, in 2 heads of 6.
const C: usize = 12;

/// Two layers. In the first, queries, keys and values have weights of their own, and the queries and keys are multiplied by
/// numbers that depend on the token (as a rotary encoding does); in the second they come from one product.
/// Outputs: two numbers per place, and the token without a place. `alike`: what depends on the position is the same for all
/// places of a square of 2 by 2.
fn transformer(alike: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64, size: f64| tensor(name, dims, &common::numbers(seed, dims.iter().product()).iter().map(|v| v * size).collect::<Vec<_>>(), false);
    // the last of the numbers per token are those of the places
    let by_place = |name: &str, dims: &[usize], seed: u64, size: f64| {
        let (tokens, width) = (dims[1], dims[2] * dims.get(3).unwrap_or(&1));
        let mut v: Vec<f64> = common::numbers(seed, tokens * width).iter().map(|v| v * size).collect();
        for p in (0..N).filter(|_| alike) {
            for x in 0..width {
                v[(tokens - N + p) * width + x] = v[(tokens - N + corner(p)) * width + x];
            }
        }
        tensor(name, dims, &v, false)
    };
    let mut constants = vec![
        w("embed", &[3, C], 1, 0.8), by_place("position", &[1, N, C], 2, 0.5), w("class", &[1, 1, C], 3, 1.0), by_place("turn", &[1, T, 1, 6], 4, 1.0),
        tensor("root", &[], &[6f64.sqrt()], false), w("read", &[C, 2], 5, 0.7),
        int_tensor("heads", &[4], &[1, T as i64, 2, 6]), int_tensor("joined", &[5], &[1, T as i64, 3, 2, 6]), int_tensor("flat", &[3], &[1, T as i64, C as i64]),
        int_tensor("from1", &[1], &[1]), int_tensor("to1", &[1], &[1]), int_tensor("from0", &[1], &[0]), int_tensor("end", &[1], &[T as i64]), int_tensor("axis", &[1], &[1]),
        int_tensor("i0", &[], &[0]), int_tensor("i1", &[], &[1]), int_tensor("i2", &[], &[2]),
    ];
    let mut nodes = vec![node("MatMul", &["x", "embed"], "e", &[]), node("Add", &["e", "position"], "p", &[]), node("Concat", &["class", "p"], "t0", &[int_attr("axis", 1)])];
    for layer in 0..2 {
        let n = |s: &str| format!("{s}{layer}");
        let seed = 100 * (layer as u64 + 1);
        for (k, name) in ["scale_a", "scale_b"].iter().enumerate() {
            constants.push(tensor(&n(name), &[C], &common::numbers_in(seed + k as u64, C, 0.8, 1.2), false));
        }
        for (k, (name, dims)) in [("wq", [C, C]), ("wk", [C, C]), ("wv", [C, C]), ("w3", [C, 3 * C]), ("proj", [C, C]), ("up", [C, 2 * C]), ("down", [2 * C, C])].iter().enumerate() {
            constants.push(w(&n(name), dims, seed + 10 + k as u64, 0.6));
        }
        constants.push(w(&n("bias"), &[C], seed + 30, 0.3));
        nodes.push(node("LayerNormalization", &[&n("t"), &n("scale_a")], &n("a"), &[int_attr("axis", -1)]));
        if layer == 0 {
            for x in ["q", "k", "v"] {
                nodes.push(node("MatMul", &["a0", &format!("w{x}0")], &format!("{x}m0"), &[]));
                nodes.push(node("Add", &[&format!("{x}m0"), "bias0"], &format!("{x}b0"), &[]));
                nodes.push(node("Reshape", &[&format!("{x}b0"), "heads"], &format!("{x}r0"), &[]));
            }
            nodes.push(node("Mul", &["qr0", "turn"], "qs0", &[]));
            nodes.push(node("Mul", &["kr0", "turn"], "ks0", &[]));
            nodes.push(node("Transpose", &["qs0"], "q0", &[ints_attr("perm", &[0, 2, 1, 3])]));
            nodes.push(node("Transpose", &["ks0"], "k0", &[ints_attr("perm", &[0, 2, 3, 1])]));
            nodes.push(node("Transpose", &["vr0"], "v0", &[ints_attr("perm", &[0, 2, 1, 3])]));
        } else {
            nodes.push(node("MatMul", &["a1", "w31"], "m1", &[]));
            nodes.push(node("Reshape", &["m1", "joined"], "r1", &[]));
            nodes.push(node("Transpose", &["r1"], "s1", &[ints_attr("perm", &[2, 0, 3, 1, 4])]));
            nodes.push(node("Gather", &["s1", "i0"], "q1", &[int_attr("axis", 0)]));
            nodes.push(node("Gather", &["s1", "i1"], "kk1", &[int_attr("axis", 0)]));
            nodes.push(node("Transpose", &["kk1"], "k1", &[ints_attr("perm", &[0, 1, 3, 2])]));
            nodes.push(node("Gather", &["s1", "i2"], "v1", &[int_attr("axis", 0)]));
        }
        nodes.push(node("MatMul", &[&n("q"), &n("k")], &n("score"), &[]));
        nodes.push(node("Div", &[&n("score"), "root"], &n("scaled"), &[]));
        nodes.push(node("Softmax", &[&n("scaled")], &n("weights"), &[int_attr("axis", -1)]));
        nodes.push(node("MatMul", &[&n("weights"), &n("v")], &n("o"), &[]));
        nodes.push(node("Transpose", &[&n("o")], &n("ot"), &[ints_attr("perm", &[0, 2, 1, 3])]));
        nodes.push(node("Reshape", &[&n("ot"), "flat"], &n("of"), &[]));
        nodes.push(node("MatMul", &[&n("of"), &n("proj")], &n("op"), &[]));
        nodes.push(node("Add", &[&n("t"), &n("op")], &n("h"), &[]));
        nodes.push(node("LayerNormalization", &[&n("h"), &n("scale_b")], &n("b"), &[int_attr("axis", -1)]));
        nodes.push(node("MatMul", &[&n("b"), &n("up")], &n("u"), &[]));
        nodes.push(node("Relu", &[&n("u")], &n("ur"), &[]));
        nodes.push(node("MatMul", &[&n("ur"), &n("down")], &n("d"), &[]));
        nodes.push(node("Add", &[&n("h"), &n("d")], &format!("t{}", layer + 1), &[]));
    }
    nodes.push(node("Slice", &["t2", "from1", "end", "axis"], "placed", &[]));
    nodes.push(node("Slice", &["t2", "from0", "to1", "axis"], "c", &[]));
    nodes.push(node("MatMul", &["placed", "read"], "y", &[]));
    common::model_with(&nodes, &constants, &[common::Input { name: "x", int: false, dims: &[Some(1), Some(N), Some(3)] }], &["y", "c"], false, 17)
}

/// The first place of the square of 2 by 2 place `p` is in.
fn corner(p: usize) -> usize {
    p % SIDE / 2 * 2 + p / SIDE / 2 * 2 * SIDE
}

/// The four quarters of the square.
fn quarters() -> Vec<usize> {
    (0..N).map(|p| (p % SIDE) / (SIDE / 2) + 2 * (p / SIDE / (SIDE / 2))).collect()
}

fn converted(g: &OpGraph, reach: Reach) -> Rewritten {
    let places = Places::grid([SIDE, SIDE, 1], 1.0).unwrap();
    let graph = places.graph(&Neighbors::Coupling).unwrap();
    let of_input: Vec<Option<usize>> = (0..3 * N).map(|e| Some(e / 3)).collect();
    rewrite(g, &of_input, &places, &graph, &quarters(), reach).unwrap().expect("it has Attention between places")
}

fn worst(a: &[Tensor], b: &[Tensor]) -> f64 {
    a.iter().zip(b).flat_map(|(a, b)| a.data.iter().zip(&b.data)).map(|(x, y)| (x - y).abs() / (1.0 + y.abs())).fold(0.0, f64::max)
}

fn x() -> Vec<Tensor> {
    vec![common::input(&[1, N, 3], 9, false)]
}

/// Every worker by itself, and the counted run beside it: the same bits and the same messages.
fn run(r: &Rewritten) -> SplitRun {
    let counted = infer_split(&r.graph, &r.worker, &x()).unwrap();
    let (outputs, devices, bytes) = run_apart(&r.graph, &r.worker, &x()).unwrap();
    assert!(common::same_bits(&outputs, &counted.outputs) && (devices, &bytes) == (counted.devices, &counted.bytes));
    counted
}

/// The parts and the global model have nothing but their own numbers and those they were sent: each message is left out once, and the
/// result no longer has the bits of one device (issue #636). With groups of several tokens the difference from the original
/// would not show it: that is an approximation anyway.
#[test]
fn a_message_that_is_not_sent_is_noticed() {
    let g = OpGraph::from_onnx(&transformer(false), &[]).unwrap();
    for pool in [1, 2] {
        let r = converted(&g, Reach { halo: 1, pool });
        let one = infer(&r.graph, &x()).unwrap();
        let all = Turns { turns: vec![Turn { nodes: (0, r.graph.nodes.len()), streamed: Vec::new() }], ahead: false, piece: 1 << 20, kept: 1 << 20 };
        let messages: Vec<(usize, usize)> = trace(&r.graph, Devices::from(&r.worker)).unwrap().sent.iter().enumerate().flat_map(|(v, of)| (0..of.len()).map(move |i| (v, i))).collect();
        let (mut left_out, mut noticed) = (0, 0);
        for &(v, i) in &messages {
            let mut t = trace(&r.graph, Devices::from(&r.worker)).unwrap();
            t.sent[v].remove(i);
            left_out += 1;
            // (a value of which nothing is there stops the run)
            let run = std::panic::catch_unwind(|| turns::run(&r.graph, Some(&t), &all, &[x()]));
            noticed += usize::from(!matches!(run, Ok(Ok(run)) if common::same_bits(&one, &run.outputs[0])));
        }
        println!("groups of {pool}: {noticed} of {left_out} missing messages are noticed");
        assert!(left_out > 0 && noticed == left_out, "groups of {pool}: {noticed} of {left_out}");
    }
}

#[test]
fn groups_of_one_lose_nothing() {
    let g = OpGraph::from_onnx(&transformer(false), &[]).unwrap();
    let expected = infer(&g, &x()).unwrap();
    for halo in [0, 1, 2, 20] {
        let r = converted(&g, Reach { halo, pool: 1 });
        assert_eq!((r.attentions, r.free_tokens), (2, 1));
        let got = run(&r);
        let d = worst(&got.outputs, &expected);
        assert!(d < 1e-5, "halo {halo}: {d}");
        // the split computes what the same graph computes on one device
        assert!(common::same_bits(&got.outputs, &infer(&r.graph, &x()).unwrap()));
    }
}

#[test]
fn means_are_an_approximation_and_a_halo_over_everything_is_none() {
    let g = OpGraph::from_onnx(&transformer(false), &[]).unwrap();
    let expected = infer(&g, &x()).unwrap();
    let far: Vec<f64> = [2, 4].iter().map(|&pool| worst(&run(&converted(&g, Reach { halo: 1, pool })).outputs, &expected)).collect();
    assert!(far.iter().all(|&d| d > 1e-3), "{far:?}");
    // with every token in the halo the parts have nothing far away; the token without a place still sees means
    let r = converted(&g, Reach { halo: 20, pool: 4 });
    assert!(r.seen.iter().all(|&s| s == (N - N / 4, 0)), "{:?}", r.seen);
}

#[test]
fn the_mean_of_equal_tokens_stands_for_all_of_them() {
    let g = OpGraph::from_onnx(&transformer(true), &[]).unwrap();
    let mut x = x();
    x[0].data = (0..3 * N).map(|e| x[0].data[3 * corner(e / 3) + e % 3]).collect();
    let expected = infer(&g, &x).unwrap();
    // at a halo of 1 a group at the halo's edge has 2 tokens less; the number of those in the mean counts
    for halo in [0, 1] {
        let r = converted(&g, Reach { halo, pool: 2 });
        let d = worst(&infer_split(&r.graph, &r.worker, &x).unwrap().outputs, &expected);
        assert!(d < 1e-5, "halo {halo}: {d}");
    }
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-attention-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(args: &[&str]) -> Result<String, dyne_split::error::SplitError> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

/// Writes the model and where its numbers belong; the options every conversion here needs.
fn prepared(dir: &std::path::Path) -> Vec<String> {
    std::fs::write(dir.join("m.onnx"), transformer(false)).unwrap();
    std::fs::write(dir.join("elements.txt"), format!("input places 0 {N} 3\noutput places 0 {N} 2\noutput none {C}\n")).unwrap();
    let path = |f: &str| dir.join(f).to_str().unwrap().to_string();
    let words = ["partition", &path("m.onnx"), "--ai-mode", "structure-native", "--convert-mode", "inherit", "--places", "8x8", "--elements-file", &path("elements.txt"), "--devices", "4", "-o", &path("out")];
    words.iter().map(|w| w.to_string()).collect()
}

/// The realtime mode (issue #590): every device goes on with the newest message of each value, and with everything in time it is
/// the synchronous run.
#[test]
fn a_transformer_goes_on_with_late_messages() {
    use dyne_split::sn::realtime::{distance, moving, Given, Model, Numbers};
    let dir = scratch("realtime");
    let mut args = prepared(&dir);
    // (with a setting that is not the default, which the check of the directory has to find again)
    args.extend(["--mode", "realtime", "--rate-hz", "10", "--set", "latency_factor=5"].map(str::to_string));
    dyne(&args.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
    let out = dir.join("out");
    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert!(plan.mode == "realtime" && plan.analysis.notes.iter().any(|n| n.starts_with("realtime mode: ")));
    dyne(&["verify", out.to_str().unwrap()]).unwrap();

    let model = dyne_split::sn::tokens::Ready::from_dir(&out, &plan).unwrap();
    assert_eq!((model.workers(), model.shapes()), (5, vec![vec![1, N, 3]]));
    let input = |step: u64| -> Numbers { moving(&[3 * N], 3, step).into_iter().map(|x| x.into_iter().map(|v| f64::from(v as f32)).collect()).collect() };
    // without late messages it is the original model
    let whole: Numbers = infer(&OpGraph::from_onnx_file(&dir.join("m.onnx"), &[]).unwrap(), &[Tensor::new(dyne_split::onnx_run::Dtype::F32, vec![1, N, 3], input(5).concat()).unwrap()]).unwrap().into_iter().map(|t| t.data).collect();
    let off = distance(&model.run(&input(5), None).unwrap(), &whole);
    assert!(off < 1e-5, "{off}");
    let late = common::late_messages("attention", &model, &Given::Series(&|step| Ok(input(step))));
    assert!(late.mean_and_most().1 < 1.0, "{:?}", late.mean_and_most());

    // the command: 30 ms in a step of 100 ms are in time for the first exchanges of a use only
    let run = |file: &str| {
        std::fs::write(dir.join("runtime.yaml"), file).unwrap();
        dyne(&["run", out.to_str().unwrap(), "--runtime", dir.join("runtime.yaml").to_str().unwrap(), "--steps", "20"]).unwrap()
    };
    let text = run("version: 1\nmessage_delay_s: 0.00001\n");
    assert!(text.contains("0 lost; an older one was used 0 times") && text.contains("mean 0e0, largest 0e0"), "{text}");
    let text = run("version: 1\nmessage_delay_s: 0.03\n");
    assert!(text.contains("up to 1 steps old") && !text.contains("mean 0e0"), "{text}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_command_writes_a_plan_that_is_verified_and_run() {
    let dir = scratch("command");
    let base = prepared(&dir);
    let with = |more: &[&str]| dyne(&base.iter().map(String::as_str).chain(more.iter().copied()).collect::<Vec<_>>());
    let out = dir.join("out");
    let out = out.to_str().unwrap();
    let text = with(&[]).unwrap();
    assert!(text.contains("kind structure_native") && text.contains("2 Attentions with a halo of 1 and means over 1 places"), "{text}");
    dyne(&["verify", out]).unwrap();
    let run = dyne(&["run", out, "--verify-single"]).unwrap();
    assert!(run.contains("within 1e-4: yes"), "{run}");
    let bits = "with only its own and its received numbers, against the converted model on one device: the same bits: yes";
    assert!(run.contains(bits), "{run}");
    let plan = |dir: &str| std::fs::read_to_string(std::path::Path::new(dir).join("plan.json")).unwrap();
    let exact = plan(out);
    assert!(exact.contains(r#""conversion":"inherit""#) && exact.contains(r#""kind":"tolerance""#), "{exact}");
    // the same call, the same bytes
    with(&[]).unwrap();
    assert_eq!(plan(out), exact);

    // larger groups: an approximation, which needs data for its measure, sends less, and is not passed or failed
    assert!(with(&["--pool", "2"]).unwrap_err().message.contains("--data"));
    let line = |seed: u64| common::numbers(seed, 3 * N).iter().map(|v| format!("{:?}", *v as f32)).collect::<Vec<_>>().join(" ") + "\n";
    std::fs::write(dir.join("data.txt"), (0..4).map(line).collect::<String>()).unwrap();
    let text = with(&["--pool", "2", "--data", dir.join("data.txt").to_str().unwrap()]).unwrap();
    assert!(text.contains("an approximation: one_minus_relative_l2 = 0."), "{text}");
    dyne(&["verify", out]).unwrap();
    let run = dyne(&["run", out, "--verify-single"]).unwrap();
    assert!(run.contains("not passed or failed") && run.contains(bits), "{run}");
    let traffic = |text: &str| -> (u64, u64) {
        let v = dyne_split::json::parse(text).unwrap();
        let of = |name: &str| v.get("traffic").unwrap().get("per_inference").unwrap().get(name).unwrap().as_u64().unwrap();
        (of("summary_bytes"), of("correction_bytes"))
    };
    let (fine, coarse) = (traffic(&exact), traffic(&plan(out)));
    assert!(coarse.0 < fine.0 && coarse.1 < fine.1, "{fine:?} {coarse:?}");

    // the measure names every output of the model: another name is found
    let whole = plan(out);
    std::fs::write(std::path::Path::new(out).join("plan.json"), whole.replace(r#""output":"c""#, r#""output":"d""#)).unwrap();
    assert_ne!(plan(out), whole);
    assert!(dyne(&["verify", out]).unwrap_err().message.contains("every output"));
    std::fs::write(std::path::Path::new(out).join("plan.json"), whole).unwrap();
    // a changed file is found
    let part = std::path::Path::new(out).join("elements.txt");
    let text = std::fs::read_to_string(&part).unwrap();
    std::fs::write(&part, text.replacen("input places 0 1 3", "input places 1 1 3", 1)).unwrap();
    assert!(dyne(&["verify", out]).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn what_the_conversion_cannot_do_is_named() {
    let dir = scratch("wrong");
    let base = prepared(&dir);
    let with = |more: &[&str]| dyne(&base.iter().map(String::as_str).chain(more.iter().copied()).collect::<Vec<_>>()).unwrap_err();
    assert!(with(&["--global", "forbid"]).message.contains("--global"));
    assert!(with(&["--hidden", "8"]).message.contains("--hidden"));
    assert!(with(&["--pool", "0"]).message.contains("--pool"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// One Attention whose keys are computed straight from the joined tokens: `extra`, a stored token or an input of the
/// model, beside the patches.
fn joined(extra_is_input: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &common::numbers(seed, dims.iter().product()).iter().map(|v| v * 0.6).collect::<Vec<_>>(), false);
    let mut constants = vec![w("embed", &[3, C], 1), w("wq", &[C, C], 2), w("wk", &[C, C], 3), w("wv", &[C, C], 4), w("read", &[C, 2], 5), int_tensor("from1", &[1], &[1]), int_tensor("end", &[1], &[T as i64]), int_tensor("axis", &[1], &[1])];
    let mut inputs = vec![common::Input { name: "x", int: false, dims: &[Some(1), Some(N), Some(3)] }];
    if extra_is_input {
        inputs.push(common::Input { name: "extra", int: false, dims: &[Some(1), Some(1), Some(C)] });
    } else {
        constants.push(w("extra", &[1, 1, C], 6));
    }
    let nodes = [
        node("MatMul", &["x", "embed"], "e", &[]),
        node("Concat", &["extra", "e"], "t", &[int_attr("axis", 1)]),
        node("MatMul", &["t", "wq"], "q", &[]),
        node("MatMul", &["t", "wk"], "k", &[]),
        node("MatMul", &["t", "wv"], "v", &[]),
        node("Transpose", &["k"], "kt", &[ints_attr("perm", &[0, 2, 1])]),
        node("MatMul", &["q", "kt"], "a", &[]),
        node("Softmax", &["a"], "p", &[int_attr("axis", -1)]),
        node("MatMul", &["p", "v"], "o", &[]),
        node("Slice", &["o", "from1", "end", "axis"], "placed", &[]),
        node("MatMul", &["placed", "read"], "y", &[]),
    ];
    common::model_with(&nodes, &constants, &inputs, &["y"], false, 17)
}

#[test]
fn a_token_without_a_place_may_be_stored_or_given_and_stand_right_beside_the_others() {
    let places = Places::grid([SIDE, SIDE, 1], 1.0).unwrap();
    let graph = places.graph(&Neighbors::Coupling).unwrap();
    for given in [false, true] {
        let g = OpGraph::from_onnx(&joined(given), &[]).unwrap();
        let mut of_input: Vec<Option<usize>> = (0..3 * N).map(|e| Some(e / 3)).collect();
        let mut x = x();
        if given {
            of_input.extend([None; C]);
            x.push(common::input(&[1, 1, C], 12, false));
        }
        let expected = infer(&g, &x).unwrap();
        for (pool, near) in [(1, true), (2, false)] {
            let r = rewrite(&g, &of_input, &places, &graph, &quarters(), Reach { halo: 1, pool }).unwrap().unwrap();
            assert_eq!((r.attentions, r.free_tokens), (1, 1));
            let d = worst(&infer_split(&r.graph, &r.worker, &x).unwrap().outputs, &expected);
            assert_eq!(d < 1e-5, near, "given {given}, pool {pool}: {d}");
        }
    }
}

#[test]
fn it_computes_in_the_models_own_format_on_every_device() {
    let dir = scratch("format");
    let args = prepared(&dir);
    // (without its own devices and output)
    let base: Vec<String> = args.iter().take_while(|a| *a != "--devices").cloned().collect();
    common::computes_in_its_own_format(&dir, &base, 4, "f32");
    std::fs::remove_dir_all(&dir).unwrap();
}
