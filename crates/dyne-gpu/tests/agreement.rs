//! What a plan says when another runtime computes its parts, and the choice of the runtime's provider. Needs no GPU and
//! no ONNX Runtime.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_gpu::backend::difference;
use dyne_gpu::{models, Agreement};
use dyne_split::commands::{main, verify};
use dyne_split::num::Format;
use dyne_split::plan::PartitionPlan;
use dyne_split::rational::Rational;

#[test]
fn a_tolerance_is_checked_number_by_number() {
    let t = Agreement::Within(Rational::new(1, 100).unwrap());
    assert!(t.holds(&[1.0, 100.9], &[1.01, 100.0]));
    assert!(!t.holds(&[1.0, 102.0], &[1.0, 100.0]));
    assert!(!t.holds(&[1.0], &[1.0, 2.0]));
    assert!(!t.holds(&[f64::NAN], &[1.0]) && t.holds(&[f64::NAN, f64::INFINITY], &[f64::NAN, f64::INFINITY]));
    assert!(!Agreement::BitExact.holds(&[0.0], &[-0.0]));
    assert_eq!(difference(&[3.0, 1.0], &[1.0, 1.0]), 1.0);
    assert!(difference(&[f64::NAN], &[1.0]).is_infinite());
    // the weaker of two
    let (single, double) = (Agreement::of_another_runtime(Format::F32), Agreement::of_another_runtime(Format::F64));
    assert_eq!(double.and(single), single);
    assert_eq!(Agreement::BitExact.and(double), double);
}

#[test]
fn a_plan_says_the_tolerance_and_never_bit_for_bit() {
    let dir = std::env::temp_dir().join(format!("dyne-gpu-plan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (model, map, out) = (dir.join("m.onnx"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&model, models::dense(Format::F32, 1, 16, 2).onnx).unwrap();
    std::fs::write(&map, "version: 1\nnetworks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    let args = ["partition", &model.to_string_lossy(), "--devices", &map.to_string_lossy(), "-o", &out.to_string_lossy()].map(String::from);
    main(&args).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let path = out.join("plan.json");
    let before = std::fs::read_to_string(&path).unwrap();
    let mut plan = PartitionPlan::from_json(&before).unwrap();
    assert_eq!(plan.guarantees.equivalence, "bit_exact");
    assert!(!before.contains("\"backend\""));

    // Dyne's own arithmetic changes nothing
    Agreement::BitExact.record("dyne", &mut plan);
    assert_eq!(plan.to_json(), before);

    Agreement::of_another_runtime(Format::F32).record("onnxruntime-cuda", &mut plan);
    let text = plan.to_json();
    assert!(!text.contains("bit_exact") && text.contains(r#""tolerance":"1/10000","backend":"onnxruntime-cuda""#), "{text}");
    assert_eq!(PartitionPlan::from_json(&text).unwrap(), plan);
    std::fs::write(&path, &text).unwrap();
    verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));

    // such a plan cannot claim the bits
    for wrong in [text.replace(r#""kind":"tolerance""#, r#""kind":"bit_exact""#), text.replace(r#""tolerance":"1/10000","#, "")] {
        assert_ne!(wrong, text);
        std::fs::write(&path, wrong).unwrap();
        let e = verify(&out).unwrap_err().to_json();
        assert!(e.contains("guarantees.equivalence"), "{e}");
    }

    // a wider tolerance the plan had stays
    plan.guarantees.equivalence_tolerance = Rational::new(1, 10);
    Agreement::of_another_runtime(Format::F32).record("onnxruntime-cuda", &mut plan);
    assert_eq!(plan.guarantees.equivalence_tolerance, Rational::new(1, 10));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "onnxruntime")]
#[test]
fn the_choice_of_a_provider() {
    use dyne_gpu::ort::{Choice, Provider};
    assert_eq!(Choice::parse("auto").unwrap().candidates(), [Provider::Cuda, Provider::DirectMl]);
    assert_eq!(Choice::parse("cpu").unwrap().candidates(), [Provider::Cpu]);
    assert_eq!(Choice::parse("directml").unwrap(), Choice::Only(Provider::DirectMl));
    assert!(Choice::parse("gpu").unwrap_err().to_json().contains("auto, cuda, directml, cpu"));
    // one version in the three places that name it
    let version = dyne_gpu::ort::ORT_VERSION;
    assert!(include_str!("../../dyne-split/src/fallback_ort.rs").contains(&format!("ORT_VERSION: &str = \"{version}\"")));
    assert!(include_str!("../../../scripts/gpu_check.py").contains(&format!("ORT = '{version}'")));
}
