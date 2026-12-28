//! Running the output directory of a conversion, split (`dyne_split::sn::run`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::{Path, PathBuf};

use dyne_split::commands::RunSettings;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::sn::run::{is_converted, run_dir, Loaded};
use dyne_split::sn::{self, Data, Distribution, Elements, GlobalSetting, LinearModel, Original, Places, Settings};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-run-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn settings() -> RunSettings {
    RunSettings { steps: None, verify_single: true, input_seed: 3, inputs: None, outputs: None, ..RunSettings::default() }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// An image of 1 colour and 4 by 8 pixels with 2 numbers without a place in, one value per pixel and 1 number
/// without a place out, as a dense linear map; converted by training.
fn image_model() -> (Original, sn::Converted) {
    let (inputs, outputs) = (34, 33);
    let a: Vec<f64> = (0..inputs * outputs).map(|k| ((k * 7 % 23) as f64 - 11.0) / 200.0).collect();
    let original = Original::Linear(LinearModel::from_matrix(Format::F32, outputs, inputs, &a, &vec![0.25; outputs]));
    let elements = Elements::from_text("input image 1 4 8 2\ninput none 2\noutput image 1 4 8 2\noutput none 1\n").unwrap();
    let s = Settings { elements: Some(elements), metric_threshold: None, max_steps: 20, hidden: 5, batch: 4, data: Data::generated(4, 16, Distribution::Uniform), ..Settings::default() };
    let c = sn::convert(&original, &Places::grid([4, 2, 1], 1.0).unwrap(), &DeviceMapInput::from_nodes(4).unwrap(), &s).unwrap();
    (original, c)
}

fn stats(dir: &Path) -> dyne_split::commands::RunReport {
    run_dir(dir, &settings()).unwrap().unwrap()
}

#[test]
fn a_written_conversion_runs_split_with_the_bits_of_one_device_and_of_the_conversion_itself() {
    let dir = scratch("image");
    let (_, c) = image_model();
    c.write(dir.join("out")).unwrap();
    assert!(is_converted(&dir.join("out")) && !is_converted(&dir));
    assert_eq!(run_dir(&dir, &settings()).unwrap(), None);
    // the model read back is the model that was written: the same bits as in memory
    let loaded = Loaded::from_dir(&dir.join("out")).unwrap();
    let x: Vec<f64> = (0..34).map(|k| ((k * 5 % 17) as f64 - 8.0) / 8.0).collect();
    let split = loaded.run_split(&x).unwrap();
    assert_eq!(bits(&split.outputs), bits(&c.run_original(&x).unwrap()));
    assert_eq!(bits(&split.outputs), bits(&loaded.run_single(&x).unwrap()));
    // what crossed is what the plan's interfaces carry
    assert_eq!(split.exchanged, c.run(&c.arrangement.input(&x)).unwrap().exchanged);
    assert_eq!((split.summaries, split.corrections), (4, 4));
    // from tensor files, and the outputs to one
    let (inputs, outputs) = (dir.join("in"), dir.join("res"));
    std::fs::create_dir_all(&inputs).unwrap();
    std::fs::write(inputs.join("input_0.pb"), Tensor::new(Dtype::F32, vec![1, 1, 4, 8], x[..32].to_vec()).unwrap().to_bytes()).unwrap();
    std::fs::write(inputs.join("input_1.pb"), Tensor::new(Dtype::F32, vec![2], x[32..].to_vec()).unwrap().to_bytes()).unwrap();
    let with_files = RunSettings { inputs: Some(inputs.clone()), outputs: Some(outputs.clone()), ..settings() };
    let r = run_dir(&dir.join("out"), &with_files).unwrap().unwrap();
    assert_eq!((bits(&r.values), r.equal_to_single, r.steps), (bits(&split.outputs), Some(true), 1));
    assert_eq!(bits(&Tensor::from_file(outputs.join("output_0.pb")).unwrap().data), bits(&split.outputs));
    for i in &c.plan.interfaces {
        assert!(r.measured.contains(&(i.id, i.a, i.b, i.exchange.bytes_a_to_b, 1)) && r.measured.contains(&(i.id, i.b, i.a, i.exchange.bytes_b_to_a, 1)));
    }
    assert!(r.text.contains("converted model (structure_native): 4 small models") && r.text.contains("bit for bit: yes"), "{}", r.text);
    // another number of inputs, or more steps than its form allows
    std::fs::remove_file(inputs.join("input_1.pb")).unwrap();
    assert_eq!(run_dir(&dir.join("out"), &with_files).unwrap_err().code.as_str(), "E_BAD_INPUT");
    assert_eq!(run_dir(&dir.join("out"), &RunSettings { steps: Some(2), ..settings() }).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_changed_file_stops_the_run() {
    let dir = scratch("changed");
    let (_, c) = image_model();
    for name in ["parts/part-0001.json", "parts/part-0002.weights.json", "global.json", "neighbors.json", "layout.json"] {
        let out = dir.join(name.replace('/', "-"));
        c.write(&out).unwrap();
        let text = std::fs::read_to_string(out.join(name)).unwrap();
        std::fs::write(out.join(name), text + " ").unwrap();
        assert_eq!(run_dir(&out, &settings()).unwrap_err().code.as_str(), "E_PLAN_INVALID", "{name}");
        std::fs::remove_file(out.join(name)).unwrap();
        if name != "layout.json" {
            assert!(run_dir(&out, &settings()).is_err(), "{name}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_classical_part_exact_coefficients_and_a_missing_global_model_run_as_in_memory() {
    let dir = scratch("kinds");
    // heat on a line: exact coefficients at every place, and a constant from outside
    let n = 12;
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().map(|j| (j, if i == j { 0.5 } else { 0.25 })).collect()).collect();
    let step = LinearModel { format: Format::F64, inputs: n, rows, constant: (0..n).map(|i| if i == 0 { 0.1 } else { 0.0 }).collect() };
    let original = Original::Linear(step.clone());
    let (places, devices) = (Places::sequence(n).unwrap(), DeviceMapInput::from_nodes(3).unwrap());
    let base = Settings { direct_conversion: false, metric_threshold: None, max_steps: 10, hidden: 4, batch: 4, data: Data::generated(4, 16, Distribution::Uniform), ..Settings::default() };
    let trained = sn::convert(&original, &places, &devices, &base).unwrap();
    let x: Vec<f64> = (0..n).map(|k| ((k * 5 % 7) as f64 - 3.0) / 3.0).collect();
    let mixed = trained.replace_solver(1, &step, &original).unwrap();
    let direct = sn::convert(&original, &places, &devices, &Settings { direct_conversion: true, ..base.clone() }).unwrap();
    let per_place = sn::convert(&original, &places, &devices, &Settings { direct_conversion: true, share_weights: Some(false), ..base.clone() }).unwrap();
    let without = sn::convert(&original, &places, &devices, &Settings { global: GlobalSetting::Forbid, ..base }).unwrap();
    for (name, c) in [("mixed", &mixed), ("direct", &direct), ("per-place", &per_place), ("without", &without)] {
        let out = dir.join(name);
        c.write(&out).unwrap();
        let loaded = Loaded::from_dir(&out).unwrap();
        let split = loaded.run_split(&x).unwrap();
        assert_eq!(bits(&split.outputs), bits(&c.run(&x).unwrap().outputs), "{name}");
        assert_eq!(split.summaries, if name == "without" { 0 } else { 3 }, "{name}");
        assert_eq!(stats(&out).equal_to_single, Some(true), "{name}");
        // the output fed back, step by step
        let three = run_dir(&out, &RunSettings { steps: Some(3), ..settings() }).unwrap().unwrap();
        let mut u: Vec<f64> = {
            let mut rng = sn::data::Rng(3);
            (0..n).map(|_| rng.symmetric()).collect()
        };
        for _ in 0..3 {
            u = c.run(&u).unwrap().outputs;
        }
        assert_eq!((bits(&three.values), three.steps), (bits(&u), 3), "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_converted_directory_runs_split_before_and_after_dyne_replace() {
    let dir = scratch("replace");
    let (heat, out) = (dir.join("heat.toml"), dir.join("out"));
    std::fs::write(&heat, "[problem]\nkind = \"heat\"\ngrid = [6, 4]\nspacing = 0.05\ndt = 0.001\nsteps = 4\n\n[coefficients]\nalpha = 0.5\n").unwrap();
    let command = |args: &[&str]| dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap();
    let (heat, at) = (heat.to_str().unwrap(), out.to_str().unwrap());
    command(&["partition", heat, "--devices", "2", "--ai-mode", "structure-native", "--direct-conversion", "forbid", "--metric-threshold", "none", "--max-steps", "5", "--data-gen", "seed=3,count=16", "-o", at]);
    let before = stats(&out);
    // the problem's own steps, from its own initial values
    assert_eq!((before.steps, before.equal_to_single), (4, Some(true)));
    command(&["replace", at, "--part", "1", "--solver", heat]);
    let after = stats(&out);
    assert_eq!((after.steps, after.equal_to_single), (4, Some(true)));
    assert_eq!(before.measured, after.measured);
    assert_ne!(before.values_sha256, after.values_sha256);
    let solvers: Vec<String> = Loaded::from_dir(&out).unwrap().plan.parts.iter().map(|p| p.solver.clone()).collect();
    assert_eq!((solvers.len(), solvers[1].as_str()), (2, "classical"));
    let _ = std::fs::remove_dir_all(&dir);
}
