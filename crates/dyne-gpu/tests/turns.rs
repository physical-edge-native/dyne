//! Engines in the runner of `dyne run` (`dyne_split::oprun::turns`, issue #600): some devices compute with an engine, the
//! others with Dyne's own arithmetic, in one turn and in several. Needs no GPU; through ONNX Runtime only with the Cargo
//! feature `onnxruntime`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

#[path = "../../dyne-split/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

use dyne_gpu::cpu::DyneCpu;
use dyne_gpu::engine::PieceEngine;
use dyne_gpu::models::{self, drawn};
use dyne_gpu::Agreement;
use dyne_split::commands::{main, main_with};
use dyne_split::engine::{Engine, Engines, Grid, GridEngine, Loaded, Share, Stretch};
use dyne_split::error::{ErrorCode, SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::turns::{run_with, trace, Hooks, Turn, Turns};
use dyne_split::oprun::{infer, Devices};
use dyne_split::rational::Rational;

fn dyne() -> Box<dyn Engine> {
    Box::new(PieceEngine::new(DyneCpu::new()))
}

fn turns(g: &OpGraph, count: usize, ahead: bool) -> Turns {
    let n = g.nodes.len();
    Turns { turns: (0..count).map(|t| Turn { nodes: (t * n / count, (t + 1) * n / count), streamed: Vec::new() }).collect(), ahead, piece: 64, kept: 1 }
}

fn input(g: &OpGraph, seed: u64) -> Vec<Tensor> {
    let dtype = if g.format == Format::F32 { Dtype::F32 } else { Dtype::F64 };
    g.inputs.iter().map(|&v| Tensor::new(dtype, g.values[v].dims.clone(), drawn(seed, g.values[v].len(), g.format)).unwrap()).collect()
}

/// Two sets of inputs, for `most` ways to divide the model (each also on one device), on devices of which `with` have an engine, in one and three turns.
fn check(onnx: &[u8], agreement: Agreement, with: &[bool], most: usize, new: &mut dyn FnMut() -> Box<dyn Engine>) {
    let g = OpGraph::from_onnx(onnx, &[]).unwrap();
    let sets = [input(&g, 1), input(&g, 2)];
    let cpu: Vec<Vec<Tensor>> = sets.iter().map(|x| infer(&g, x).unwrap()).collect();
    for (a, devices) in common::assignments(g.points()).into_iter().rev().take(most).enumerate() {
        let traced = trace(&g, Devices::from(&devices)).unwrap();
        for of in [None, Some(&traced)] {
            let nd = of.map_or(1, |t| t.devices);
            let plain = run_with(&g, of, &turns(&g, 1, false), &sets, &mut Hooks::default()).unwrap();
            for count in [1, 3] {
                let mut engines: Vec<Option<Box<dyn Engine>>> = (0..nd).map(|d| (nd == 1 || with[d % with.len()]).then(&mut *new)).collect();
                let r = run_with(&g, of, &turns(&g, count, a % 2 == 0), &sets, &mut Hooks { engines: &mut engines, ..Hooks::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
                for (got, one) in r.outputs.iter().flatten().zip(cpu.iter().flatten()) {
                    assert!(got.dims == one.dims && agreement.holds(&got.data, &one.data), "assignment {a}, {count} turns: {}", dyne_gpu::backend::difference(&got.data, &one.data));
                }
                assert_eq!(r.bytes, plain.bytes);
                // what an engine is given is its device's own and what was sent to it (issue #636): all else is NaN here
                let mut engines: Vec<Option<Box<dyn Engine>>> = (0..nd).map(|d| (nd == 1 || with[d % with.len()]).then(&mut *new)).collect();
                let marked = run_with(&g, of, &turns(&g, count, a % 2 == 0), &sets, &mut Hooks { engines: &mut engines, mark_missing: true, ..Hooks::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
                for (got, one) in marked.outputs.iter().flatten().zip(r.outputs.iter().flatten()) {
                    assert!(common::same_bits(std::slice::from_ref(got), std::slice::from_ref(one)), "assignment {a}, {count} turns: an engine reads what its device was not sent");
                }
                assert_eq!((r.spent.len(), r.spent[0].len()), (count, nd));
            }
        }
    }
}

#[test]
fn engines_with_dynes_own_arithmetic_give_the_bits() {
    for (k, format) in [Format::F32, Format::F64].into_iter().enumerate() {
        for m in [models::dense(format, 2, 6, 3), models::attention(format, 3, 4, 2), models::convolution(format, 4, 2)] {
            check(&m.onnx, Agreement::BitExact, [&[true, false, true], &[true; 3]][k], usize::MAX, &mut dyne);
        }
        check(&common::encoder(3, k == 1, true), Agreement::BitExact, &[false, true, true], usize::MAX, &mut dyne);
        check(&common::graph_network(k == 1), Agreement::BitExact, &[true, true, false], usize::MAX, &mut dyne);
    }
}

/// The other side: an element left out of a message to a device with an engine shows.
#[test]
fn an_element_that_was_not_sent_to_an_engine_shows() {
    let m = models::dense(Format::F32, 2, 6, 3);
    let g = OpGraph::from_onnx(&m.onnx, &[]).unwrap();
    let sets = [input(&g, 1)];
    let one = infer(&g, &sets[0]).unwrap();
    let devices = common::assignments(g.points()).into_iter().next_back().unwrap();
    let whole = trace(&g, Devices::from(&devices)).unwrap();
    let mut messages = 0;
    for v in 0..whole.sent.len() {
        for k in 0..whole.sent[v].len() {
            let mut less = whole.clone();
            let elements = &mut less.sent[v][k].2;
            elements.last_mut().unwrap().1 -= 1;
            elements.retain(|s| s.0 < s.1);
            let mut engines: Vec<Option<Box<dyn Engine>>> = (0..less.devices).map(|_| Some(dyne())).collect();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_with(&g, Some(&less), &turns(&g, 1, false), &sets, &mut Hooks { engines: &mut engines, mark_missing: true, ..Hooks::default() })));
            let same = matches!(r, Ok(Ok(r)) if common::same_bits(&r.outputs[0], &one));
            assert!(!same, "value {v}, message {k}");
            messages += 1;
        }
    }
    assert!(messages > 3, "{messages}");
}

#[cfg(feature = "onnxruntime")]
#[test]
fn engines_with_onnx_runtime_agree_within_the_tolerance() {
    use dyne_gpu::ort::{Choice, OrtBackend, Provider};
    let m = models::attention(Format::F32, 3, 4, 2);
    check(&m.onnx, Agreement::of_another_runtime(Format::F32), &[true, false, true], 1, &mut || Box::new(PieceEngine::new(OrtBackend::start(Choice::Only(Provider::Cpu), Format::F32).unwrap())));
}

/// An engine that states a tolerance, and whose results are `off` beside those of Dyne's own arithmetic.
struct Other {
    inner: Box<dyn Engine>,
    off: f64,
}

impl Engine for Other {
    fn name(&self) -> String {
        "a stand-in".to_string()
    }
    fn plan_name(&self) -> Option<String> {
        Some("stand-in".to_string())
    }
    fn tolerance(&self, _format: Format) -> Option<Rational> {
        Rational::new(1, 1000)
    }
    fn load(&mut self, g: &OpGraph, stretch: &Stretch) -> SplitResult<Loaded> {
        self.inner.load(g, stretch)
    }
    fn reads(&self, loaded: Loaded) -> &[Share] {
        self.inner.reads(loaded)
    }
    fn compute(&mut self, loaded: Loaded, given: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        let mut out = self.inner.compute(loaded, given)?;
        out.iter_mut().flat_map(|t| &mut t.data).for_each(|x| *x += self.off);
        Ok(out)
    }
    fn unload(&mut self, loaded: Loaded) -> SplitResult<()> {
        self.inner.unload(loaded)
    }
}

/// Makes stand-ins, and counts them.
struct StandIns {
    off: f64,
    made: usize,
}

impl Engines for StandIns {
    fn network(&mut self, wanted: &str, format: Format) -> SplitResult<Box<dyn Engine>> {
        assert_eq!((wanted, format), ("stand-in", Format::F32));
        self.made += 1;
        Ok(Box::new(Other { inner: dyne(), off: self.off }))
    }
    fn grid(&mut self, _wanted: &str, _grid: &Grid) -> SplitResult<Box<dyn GridEngine>> {
        Err(SplitError::bad_input("test", "not asked"))
    }
}

fn args(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

/// A dense model split over a cpu and a gpu (or two cpus), in four parts.
fn split(dir: &Path, second: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let (model, map, out) = (dir.join("m.onnx"), dir.join("device.yaml"), dir.join(format!("out-{second}")));
    std::fs::write(&model, models::dense(Format::F32, 4, 32, 4).onnx).unwrap();
    std::fs::write(&map, format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, devices: [a, b]}}\ndevices:\n  - {{id: a, class: cpu, flops: 1e9}}\n  - {{id: b, class: {second}, flops: 1e9}}\n")).unwrap();
    main(&args(&["partition", &model.to_string_lossy(), "--devices", &map.to_string_lossy(), "--parts", "4", "-o", &out.to_string_lossy()])).unwrap_or_else(|e| panic!("{}", e.to_json()));
    out
}

#[test]
fn the_command_gives_the_gpus_an_engine_and_says_the_tolerance() {
    let dir = std::env::temp_dir().join(format!("dyne-gpu-turns-{}", std::process::id()));
    let out = split(&dir, "gpu");
    let run = |words: &[&str], off: f64| -> SplitResult<(String, usize)> {
        let mut make = StandIns { off, made: 0 };
        let text = main_with(&args(&[&["run", &*out.to_string_lossy()], words].concat()), &mut make)?;
        Ok((text, make.made))
    };
    let schedule = std::fs::read_to_string(out.join("schedule.json")).unwrap();
    assert!(schedule.contains(r#""devices":["a","b"]"#), "{schedule}");
    let (text, made) = run(&["--engine", "stand-in", "--verify-single"], 1e-5).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(made, 1);
    for line in ["a computed with Dyne's own arithmetic\n", "b computed with a stand-in\n", "within 1/1000 of (1 + |value|), not bit for bit\n", "compared with one device: within the tolerance of 1/1000\n"] {
        assert!(text.contains(line), "{line}{text}");
    }
    assert!(!text.contains("bit for bit: yes"), "{text}");
    // outside the tolerance the command fails
    let e = run(&["--engine", "stand-in", "--verify-single"], 0.1).unwrap_err().to_json();
    assert!(e.contains("OUTSIDE the tolerance of 1/1000"), "{e}");
    // without the option nothing is different
    let (text, made) = run(&["--verify-single"], 0.1).unwrap();
    assert!(made == 0 && text.contains("equal to one device bit for bit: yes\n") && !text.contains("computed with"), "{text}");

    // `dyne` itself has no engine; a map without a gpu has no use for one; a saved run goes on with the same engines only
    let asked = |out: &Path, more: &[&str]| args(&[&["run", &*out.to_string_lossy()], more].concat());
    let e = main(&asked(&out, &["--engine", "cuda"])).unwrap_err().to_json();
    assert!(e.contains("not with cuda") && e.contains("dyne-gpu"), "{e}");
    let cpus = split(&dir, "cpu");
    let e = main_with(&asked(&cpus, &["--engine", "cuda"]), &mut StandIns { off: 0.0, made: 0 }).unwrap_err();
    assert!(e.code == ErrorCode::BadInput && e.to_json().contains("class gpu"), "{}", e.to_json());
    let saves = dir.join("saves");
    run(&["--engine", "stand-in", "--save", &saves.to_string_lossy(), "--save-every", "1"], 0.0).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let e = run(&["--resume", &saves.to_string_lossy()], 0.0).unwrap_err().to_json();
    assert!(e.contains("engines"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
