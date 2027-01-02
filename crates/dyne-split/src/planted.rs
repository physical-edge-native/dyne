//! Faults that the tests of this crate plant on purpose, to see that a run or a split says so. Compiled for these tests
//! only; the library and the commands have none of it.
//!
//! A run in which every part computes by itself ends like a run in which one computation stands for all parts: the same
//! bits, the same counts. So no comparison of results tells whether a command still takes the first way (issue #636).
//! A planted fault does: it is made where only the divided way passes, and the command must then report it. The same
//! holds for a check whose call is gone: nothing is wrong until something is.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

use std::cell::Cell;
use std::vec::Vec;

use crate::matching::Matching;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    /// One number less is sent in every message between parts.
    NumberNotSent,
    /// The first number that the parts of an inference compute by themselves is off, and what they send is as it should be.
    NumberOfTheParts,
    /// The loss that the parts find by themselves in a training step is off by a thousandth.
    LossOfTheParts,
    /// The first gradient that they find is off by a thousandth.
    GradientOfTheParts,
    /// The loss of the step that the training goes on with is off by a thousandth.
    SplitStep,
    /// The search gives a split whose first part fits on no device.
    PartTooLarge,
}

std::thread_local! {
    static PLANTED: Cell<Option<Fault>> = const { Cell::new(None) };
}

/// Runs `run` with `fault` planted in this thread.
fn with<T>(fault: Fault, run: impl FnOnce() -> T) -> T {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            PLANTED.set(None);
        }
    }
    PLANTED.set(Some(fault));
    let _off = Off;
    run()
}

pub(crate) fn off(fault: Fault, loss: f64) -> f64 {
    if PLANTED.get() == Some(fault) { loss * 1.001 } else { loss }
}

pub(crate) fn changed(mut sets: Vec<Vec<crate::onnx_run::Tensor>>) -> Vec<Vec<crate::onnx_run::Tensor>> {
    if PLANTED.get() == Some(Fault::NumberOfTheParts) {
        sets.iter_mut().for_each(|outputs| outputs[0].data[0] += 1.0);
    }
    sets
}

/// Who sends what: per value or layer, from which device to which, and the stretches of numbers.
type Sent = Vec<Vec<(usize, usize, Vec<(usize, usize)>)>>;

pub(crate) fn shortened(mut sent: Sent) -> Sent {
    if PLANTED.get() == Some(Fault::NumberNotSent) {
        for last in sent.iter_mut().flatten().filter_map(|x| x.2.last_mut()) {
            last.1 -= 1;
        }
    }
    sent
}

pub(crate) fn misplaced(mut m: Matching) -> Matching {
    if PLANTED.get() == Some(Fault::PartTooLarge) {
        m.parts[0].memory_bytes = 1 << 60;
    }
    m
}

mod tests {
    use std::format;
    use std::path::{Path, PathBuf};
    use std::string::{String, ToString};
    use std::vec;

    use super::*;
    use crate::error::{ErrorCode, SplitError};
    use crate::onnx_run::{Dtype, Tensor};
    use crate::opgraph::OpGraph;
    use crate::train::TrainGuarantee;

    const NETWORK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dyne-planted-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // a small writer of ONNX files (that of `tests/common` is for programs outside the library)
    fn varint(mut v: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
        out
    }
    fn number(field: u64, v: u64) -> Vec<u8> {
        [varint(field << 3), varint(v)].concat()
    }
    fn bytes(field: u64, body: &[u8]) -> Vec<u8> {
        [&varint(field << 3 | 2), &varint(body.len() as u64), body].concat()
    }
    fn tensor(name: &str, dims: &[usize], values: &[f64]) -> Vec<u8> {
        let raw: Vec<u8> = values.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect();
        [dims.iter().flat_map(|&d| number(1, d as u64)).collect(), number(2, 1), bytes(8, name.as_bytes()), bytes(9, &raw)].concat()
    }
    /// A node; a `Gemm` has its matrix with a row for every output.
    fn node(op: &str, inputs: &[&str], output: &str) -> Vec<u8> {
        let mut out: Vec<u8> = inputs.iter().flat_map(|i| bytes(1, i.as_bytes())).collect();
        out.extend([bytes(2, output.as_bytes()), bytes(3, output.as_bytes()), bytes(4, op.as_bytes())].concat());
        if op == "Gemm" {
            out.extend(bytes(5, &[bytes(1, b"transB"), number(3, 1), number(20, 2)].concat()));
        }
        out
    }
    /// A model with an input `x` and an output `y`, one row each.
    fn model(nodes: &[Vec<u8>], constants: &[Vec<u8>], inputs: usize, outputs: usize) -> Vec<u8> {
        let row = |name: &str, width: usize| {
            let shape: Vec<u8> = [1, width].iter().flat_map(|&d| bytes(1, &number(1, d as u64))).collect();
            [bytes(1, name.as_bytes()), bytes(2, &bytes(1, &[number(1, 1), bytes(2, &shape)].concat()))].concat()
        };
        let graph = [nodes.iter().flat_map(|n| bytes(1, n)).collect(), constants.iter().flat_map(|c| bytes(5, c)).collect(), bytes(11, &row("x", inputs)), bytes(12, &row("y", outputs))].concat();
        [number(1, 8), bytes(7, &graph), bytes(8, &number(2, 17))].concat()
    }
    fn numbers(seed: u64, n: usize) -> Vec<f64> {
        (0..n as u64).map(|k| ((seed * 7919 + k * 104_729) % 2003) as f64 / 1001.0 - 1.0).collect()
    }
    fn input(width: usize, seed: u64) -> Tensor {
        Tensor { name: String::new(), dtype: Dtype::F32, dims: vec![1, width], data: numbers(seed, width).into_iter().map(|v| f64::from(v as f32)).collect() }
    }
    fn same_bits(a: &[Tensor], b: &[Tensor]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.dims == b.dims && a.data.iter().zip(&b.data).all(|(x, y)| x.to_bits() == y.to_bits()))
    }

    /// Two dense layers; with `skip` the first one's result also goes past the activation, so that it is no chain.
    fn two_layers(skip: bool) -> Vec<u8> {
        let constants = [tensor("w1", &[8, 6], &numbers(1, 48)), tensor("b1", &[8], &numbers(2, 8)), tensor("w2", &[4, 8], &numbers(3, 32)), tensor("b2", &[4], &numbers(4, 4))];
        let mut nodes = vec![node("Gemm", &["x", "w1", "b1"], "h"), node("Tanh", &["h"], "r")];
        if skip {
            nodes.push(node("Add", &["h", "r"], "s"));
        }
        nodes.push(node("Gemm", &[if skip { "s" } else { "r" }, "w2", "b2"], "y"));
        model(&nodes, &constants, 6, 4)
    }

    fn dyne(args: &[&str]) -> Result<String, SplitError> {
        crate::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
    }

    fn s(path: &Path) -> &str {
        path.to_str().unwrap()
    }

    /// A split over two devices in `dir`, and what it runs.
    fn split(dir: &Path, name: &str, model: &[u8]) -> (PathBuf, PathBuf) {
        let (file, out) = (dir.join(format!("{name}.onnx")), dir.join(name));
        std::fs::write(&file, model).unwrap();
        let said = dyne(&["partition", s(&file), "--devices", "2", "-o", s(&out)]).unwrap();
        assert!(said.contains("part 1 on "), "{said}");
        (file, out)
    }

    /// `dyne run` of a model of operators and of a chain of dense layers: a number that is not sent is noticed, so the parts
    /// compute by themselves.
    #[test]
    fn a_run_notices_a_number_that_is_not_sent() {
        let dir = folder("run");
        for (name, skip) in [("operators", true), ("dense", false)] {
            let (_, out) = split(&dir, name, &two_layers(skip));
            let said = dyne(&["run", s(&out), "--verify-single"]).unwrap();
            assert!(said.contains("bit for bit: yes") && said.contains("each by itself"), "{said}");
            assert_eq!(said.contains("the weights read from their file"), !skip, "{said}");
            for how in [&["run", s(&out), "--verify-single"][..], &["run", s(&out)]] {
                let e = with(Fault::NumberNotSent, || dyne(how)).unwrap_err();
                if skip {
                    // the run goes on with 0, and what was sent is not what the plan says
                    assert!(e.code == ErrorCode::PlanInvalid && e.to_json().contains("REQ-EXC-2"), "{}", e.to_json());
                } else {
                    assert!(e.message.contains("was not sent"), "{}", e.message);
                }
            }
            if skip {
                // the amounts come from a table that says who sends what, so they do not show who computed: the values do
                let e = with(Fault::NumberOfTheParts, || dyne(&["run", s(&out), "--verify-single"])).unwrap_err();
                assert!(e.message.contains("bit for bit: NO"), "{}", e.to_json());
                let hash = |said: &str| said.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
                let plain = || dyne(&["run", s(&out)]).unwrap();
                assert!(hash(&plain()) == hash(&said) && with(Fault::NumberOfTheParts, || hash(&plain())) != hash(&said));
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// One Attention over the places of a square of 4 by 4, a token each: three numbers in, two out.
    fn transformer() -> Vec<u8> {
        let weights = [("e", [3, 4]), ("q", [4, 4]), ("k", [4, 4]), ("v", [4, 4]), ("o", [4, 2])];
        let constants: Vec<Vec<u8>> = weights.iter().enumerate().map(|(i, (name, dims))| tensor(&format!("w{name}"), dims, &numbers(i as u64 + 1, dims[0] * dims[1]))).collect();
        let turned = [node("Transpose", &["k0"], "k"), bytes(5, &[bytes(1, b"perm"), number(8, 0), number(8, 2), number(8, 1), number(20, 7)].concat())].concat();
        let nodes = [
            node("MatMul", &["x", "we"], "t"), node("MatMul", &["t", "wq"], "q"), node("MatMul", &["t", "wk"], "k0"), node("MatMul", &["t", "wv"], "v"), turned,
            node("MatMul", &["q", "k"], "score"), node("Softmax", &["score"], "share"), node("MatMul", &["share", "v"], "a"), node("Add", &["t", "a"], "r"), node("MatMul", &["r", "wo"], "y"),
        ];
        let rows = |name: &str, width: usize| {
            let shape: Vec<u8> = [1, 16, width].iter().flat_map(|&d| bytes(1, &number(1, d as u64))).collect();
            [bytes(1, name.as_bytes()), bytes(2, &bytes(1, &[number(1, 1), bytes(2, &shape)].concat()))].concat()
        };
        let graph = [nodes.iter().flat_map(|n| bytes(1, n)).collect(), constants.iter().flat_map(|c| bytes(5, c)).collect(), bytes(11, &rows("x", 3)), bytes(12, &rows("y", 2))].concat();
        [number(1, 8), bytes(7, &graph), bytes(8, &number(2, 17))].concat()
    }

    /// `dyne run` of a converted Transformer: the parts and the global model compute by themselves. With means over several
    /// tokens only the bits of the converted model show it, not the distance from the original.
    #[test]
    fn a_converted_transformer_notices_a_number_that_is_not_sent() {
        let dir = folder("transformer");
        std::fs::write(dir.join("m.onnx"), transformer()).unwrap();
        std::fs::write(dir.join("elements.txt"), "input places 0 16 3\noutput places 0 16 2\n").unwrap();
        let line = |seed: u64| numbers(seed, 48).iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ") + "\n";
        std::fs::write(dir.join("data.txt"), (0..3).map(line).collect::<String>()).unwrap();
        let (model, elements, data, out) = (dir.join("m.onnx"), dir.join("elements.txt"), dir.join("data.txt"), dir.join("out"));
        let words = ["partition", s(&model), "--ai-mode", "structure-native", "--convert-mode", "inherit", "--places", "4x4", "--elements-file", s(&elements), "--devices", "2", "-o", s(&out)];
        let more = ["--pool", "2", "--data", s(&data)];
        let (single, grouped) = (words.to_vec(), [&words[..], &more].concat());
        let run = || dyne(&["run", s(&out), "--verify-single"]);
        for (partition, noticed) in [(&single, "the converted model differs from the original"), (&grouped, "the partition plan breaks REQ-SP-8")] {
            dyne(partition).unwrap();
            let said = run().unwrap();
            assert!(said.contains("on one device: the same bits: yes"), "{said}");
            // the run makes the plan again first, and finds it there
            let e = with(Fault::NumberNotSent, run).unwrap_err();
            assert!(e.message.contains(noticed), "{}", e.to_json());
        }
        // the plan was made with the same fault, so the amounts agree
        assert!(with(Fault::NumberNotSent, || dyne(&single)).unwrap_err().message.contains("the converted model differs from the original"));
        let e = with(Fault::NumberNotSent, || dyne(&grouped).and_then(|_| run())).unwrap_err();
        assert!(e.message.contains("does not agree with one device") && e.message.contains("the same bits: no"), "{}", e.to_json());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The functions of the library behind them, with the same fault.
    #[test]
    fn the_parts_of_an_inference_and_of_a_training_step_are_apart() {
        let g = OpGraph::from_onnx(&two_layers(true), &[]).unwrap();
        let (x, target) = (vec![input(6, 5)], vec![input(4, 6)]);
        let halves: Vec<usize> = (0..g.points()).map(|p| p % 2).collect();
        let one = crate::oprun::infer(&g, &x).unwrap();
        let apart = || crate::oprun::turns::run_apart(&g, &halves, &x).unwrap().0;
        assert!(same_bits(&one, &apart()));
        assert!(!same_bits(&one, &with(Fault::NumberNotSent, apart)));
        // a chain of dense layers, read from its file, as `dyne run --inputs` runs it
        let dir = folder("chain");
        std::fs::write(dir.join("chain.onnx"), two_layers(false)).unwrap();
        let net = crate::dense_stream::DenseStream::from_onnx_file(dir.join("chain.onnx")).unwrap();
        let (halves_of_chain, limits) = ((0..net.units()).map(|u| u % 2).collect::<Vec<usize>>(), crate::dense_stream::Limits::default());
        let chain = || crate::dense_stream::infer_split(&net, &halves_of_chain, &[x[0].data.clone()], &limits);
        assert!(chain().is_ok() && with(Fault::NumberNotSent, chain).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        for guarantee in [TrainGuarantee::BitExact, TrainGuarantee::Deterministic] {
            let step = || crate::oprun::apart::sgd_step_apart(&g, &halves, &x, &target, 0.1, guarantee).unwrap().0;
            let counted = crate::oprun::sgd_step_split_in(&g, &halves, &x, &target, 0.1, 0, guarantee).unwrap().step;
            assert!(counted.same_bits(&step()));
            assert!(!counted.same_bits(&with(Fault::NumberNotSent, step)));
        }
    }

    /// `dyne train --verify-single` of a model of operators: what the parts find by themselves is part of the verdict, and
    /// what they sent is compared with what the step counted.
    #[test]
    fn a_training_notices_what_the_parts_do_by_themselves() {
        let dir = folder("train");
        let file = dir.join("model.onnx");
        std::fs::write(&file, two_layers(true)).unwrap();
        for guarantee in ["bit_exact", "deterministic"] {
            let train = || {
                let _ = std::fs::remove_dir_all(dir.join("out"));
                dyne(&["train", s(&file), "--devices", "2", "--steps", "2", "--train-guarantee", guarantee, "--verify-single", "-o", s(&dir.join("out"))])
            };
            let verdict = |said: &str| said.lines().filter(|l| l.starts_with("equal to one device bit for bit") || l.starts_with("a second split run gave")).map(|l| l.rsplit(": ").next().unwrap().to_string()).collect::<Vec<String>>();
            let said = train().unwrap();
            assert!(said.contains("by every part by itself"), "{said}");
            assert!(!verdict(&said).is_empty() && verdict(&said).iter().all(|v| v == "yes"), "{said}");
            // (the command ends with the report as its error, and nothing is written)
            for fault in [Fault::LossOfTheParts, Fault::GradientOfTheParts] {
                let e = with(fault, train).unwrap_err();
                let said = e.message.replace("; ", "\n");
                assert!(e.message.contains("does not keep its guarantee") && verdict(&said).iter().any(|v| v.starts_with("NO")), "{}", e.to_json());
            }
            let e = with(Fault::NumberNotSent, train).unwrap_err();
            assert!(e.message.contains("the parts by themselves sent other amounts"), "{}", e.to_json());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A step beyond the bound of the guarantee `deterministic` stops the training, for both kinds of models.
    #[test]
    fn a_step_beyond_its_bound_stops_the_training() {
        let dir = folder("bound");
        let file = dir.join("model.onnx");
        std::fs::write(&file, two_layers(true)).unwrap();
        for model in [s(&file), NETWORK] {
            let train = || {
                let _ = std::fs::remove_dir_all(dir.join("out"));
                dyne(&["train", model, "--devices", "2", "--steps", "1", "--train-guarantee", "deterministic", "-o", s(&dir.join("out"))])
            };
            train().unwrap();
            let e = with(Fault::SplitStep, train).unwrap_err();
            assert!(e.to_json().contains("step") && e.code != ErrorCode::BadInput, "{}", e.to_json());
            assert!(!dir.join("out").exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A split that breaks a rule is found before anything is written, on both ways to a plan.
    #[test]
    fn a_split_that_breaks_a_rule_is_not_written() {
        let dir = folder("placed");
        // (a model above the limit of couplings is matched on runs of rows, in `dense_stream`)
        let small = dir.join("small.onnx");
        std::fs::write(&small, two_layers(true)).unwrap();
        let wide = {
            let constants = [tensor("w1", &[1100, 1000], &vec![0.5; 1_100_000]), tensor("w2", &[2, 1100], &vec![0.25; 2200])];
            let nodes = [node("Gemm", &["x", "w1"], "h"), node("Tanh", &["h"], "r"), node("Gemm", &["r", "w2"], "y")];
            model(&nodes, &constants, 1000, 2)
        };
        let large = dir.join("large.onnx");
        std::fs::write(&large, wide).unwrap();
        assert!(crate::dense_stream::DenseStream::from_onnx_file(&large).unwrap().edges() > u128::from(crate::dense_stream::DEFAULT_EDGE_LIMIT));
        for file in [&small, &large, &PathBuf::from(NETWORK)] {
            let partition = || dyne(&["partition", s(file), "--devices", "2", "-o", s(&dir.join("out"))]);
            let e = with(Fault::PartTooLarge, partition).unwrap_err();
            assert!(e.to_json().contains("the split that was found breaks this rule") && e.to_json().contains("REQ-SP-5"), "{}", e.to_json());
            assert!(!dir.join("out").exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
