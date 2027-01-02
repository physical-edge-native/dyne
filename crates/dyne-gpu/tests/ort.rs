//! The route to a GPU, through ONNX Runtime's CPU provider, and what happens without a GPU (issue #569).
//!
//! Only with the Cargo feature `onnxruntime`. Needs a Python with numpy and onnxruntime 1.29.0, the package without GPU
//! support: `DYNE_PYTHON`, or `python3`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(feature = "onnxruntime")]

use dyne_gpu::models::{self, drawn, Made};
use dyne_gpu::ort::{Choice, OrtBackend, Provider, ORT_VERSION};
use dyne_gpu::parts;
use dyne_gpu::session::Session;
use dyne_gpu::{Agreement, Backend};
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::infer;

const CPU: Choice = Choice::Only(Provider::Cpu);

fn python() -> String {
    std::env::var("DYNE_PYTHON").unwrap_or_else(|_| "python3".to_string())
}

fn agrees(m: &Made, format: Format) {
    let g = OpGraph::from_onnx(&m.onnx, &[]).unwrap();
    let dtype = if format == Format::F32 { Dtype::F32 } else { Dtype::F64 };
    let inputs = [Tensor::new(dtype, m.input.clone(), drawn(3, m.input.iter().product(), format)).unwrap()];
    let cpu = infer(&g, &inputs).unwrap();
    let n = g.points();
    let scattered: Vec<usize> = drawn(5, n, Format::F64).iter().map(|x| ((x + 1.0) * 1.5) as usize).collect();
    for devices in [vec![0; n], (0..n).map(|p| p * 2 / n).collect(), scattered] {
        let pieces = parts::write(&g, &devices).unwrap();
        let backend = OrtBackend::start(CPU, format).unwrap();
        assert!(backend.device().starts_with("CPU, onnxruntime "), "{}", backend.device());
        let mut s = Session::new(&g, &pieces, vec![Box::new(backend)], &vec![0; pieces.devices]).unwrap();
        // never bit for bit, also where the numbers happen to be the same
        assert_eq!(s.agreement(), Agreement::of_another_runtime(format));
        // (a loaded file is computed again and again)
        for _ in 0..2 {
            let got = s.run(&inputs).unwrap();
            assert!(s.agreement().holds(&got.outputs[0].data, &cpu[0].data), "{}: {}", m.name, dyne_gpu::backend::difference(&got.outputs[0].data, &cpu[0].data));
        }
    }
}

#[test]
fn the_parts_agree_with_the_cpu_within_the_tolerance() {
    for format in [Format::F32, Format::F64] {
        agrees(&models::dense(format, 3, 16, 3), format);
        agrees(&models::attention(format, 6, 8, 2), format);
    }
    // (ONNX Runtime has no 64-bit convolution on the CPU)
    agrees(&models::convolution(Format::F32, 8, 4), Format::F32);
}

#[test]
fn a_missing_kernel_is_an_error_that_names_it() {
    let m = models::convolution(Format::F64, 6, 2);
    let g = OpGraph::from_onnx(&m.onnx, &[]).unwrap();
    let pieces = parts::write(&g, &vec![0; g.points()]).unwrap();
    let mut backend = OrtBackend::start(CPU, Format::F64).unwrap();
    let e = backend.load(&pieces.pieces[0]).unwrap_err().to_json();
    assert!(e.contains("Conv") && e.contains("part-0-stage-0.onnx"), "{e}");
    // the process goes on
    let small = models::dense(Format::F64, 1, 4, 1);
    let g = OpGraph::from_onnx(&small.onnx, &[]).unwrap();
    backend.load(&parts::write(&g, &vec![0; g.points()]).unwrap().pieces[0]).unwrap();
}

#[test]
fn without_a_gpu_it_is_an_error_and_never_the_cpu() {
    for (choice, names) in [(Choice::Auto, vec!["no GPU can be used", "cuda: ", "directml: "]), (Choice::Only(Provider::Cuda), vec!["CUDAExecutionProvider cannot be used"]), (Choice::Only(Provider::DirectMl), vec!["DmlExecutionProvider cannot be used"])] {
        let e = OrtBackend::start(choice, Format::F32).err().expect("this test is for a computer whose onnxruntime has no GPU").to_json();
        assert!(names.iter().all(|n| e.contains(n)) && e.contains("CPUExecutionProvider"), "{e}");
    }
}

#[test]
fn another_version_and_a_missing_python_are_errors() {
    let e = OrtBackend::start_with(&python(), Some("0.0.1"), CPU, Format::F32).err().unwrap().to_json();
    assert!(e.contains("version 0.0.1 is required") && e.contains(ORT_VERSION), "{e}");
    let e = OrtBackend::start_with("no-such-python", None, CPU, Format::F32).err().unwrap().to_json();
    assert!(e.contains("no-such-python cannot be started"), "{e}");
}
