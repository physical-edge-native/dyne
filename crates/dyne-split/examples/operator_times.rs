//! How long inference of small ONNX models takes with Dyne's operators, on one thread (issue #623). The models are made by
//! `python -m dyne_export.operator_times`, which calls this program and compares with ONNX Runtime.
//!
//!     cargo run --release -p dyne-split --example operator_times -- FOLDER [--repeat N]
//!
//! Every folder in `FOLDER` holds a `model.onnx` and its inputs, `input_0.pb`, `input_1.pb`, ... Prints one line of JSON
//! per model: the shortest time of `N` runs in seconds (reading the model is not counted) and the SHA-256 of the outputs'
//! numbers, which must not change with a faster operator nor between computers. The numbers are also written to
//! `dyne.bin` in the model's folder (64 bits each, little-endian).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::onnx_run::Tensor;
use dyne_split::opgraph::OpGraph;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let folder = std::path::PathBuf::from(args.first().expect("a folder of models"));
    let repeat: usize = args.iter().position(|a| a == "--repeat").map_or(3, |k| args[k + 1].parse().expect("--repeat takes a number"));
    let mut models: Vec<_> = std::fs::read_dir(&folder).expect("the folder").map(|e| e.expect("an entry").path()).filter(|p| p.join("model.onnx").is_file()).collect();
    models.sort();
    for dir in models {
        let inputs: Vec<Tensor> = (0..)
            .map(|k| dir.join(format!("input_{k}.pb")))
            .take_while(|p| p.is_file())
            .map(|p| Tensor::from_file(&p).unwrap_or_else(|e| panic!("{p:?}: {e:?}")))
            .collect();
        let g = OpGraph::from_onnx_file(dir.join("model.onnx"), &[]).unwrap_or_else(|e| panic!("{dir:?}: {e:?}"));
        let (mut best, mut bytes) = (f64::INFINITY, Vec::new());
        for _ in 0..repeat {
            let start = std::time::Instant::now();
            let out = dyne_split::oprun::infer(&g, &inputs).unwrap_or_else(|e| panic!("{dir:?}: {e:?}"));
            best = best.min(start.elapsed().as_secs_f64());
            bytes = out.iter().flat_map(|t| t.data.iter().flat_map(|x| x.to_bits().to_le_bytes())).collect();
        }
        std::fs::write(dir.join("dyne.bin"), &bytes).expect("the outputs can be written");
        let name = dir.file_name().expect("a name").to_string_lossy();
        println!("{{\"model\":\"{name}\",\"seconds\":{best},\"sha256\":\"{}\"}}", dyne_split::sha256::sha256_hex(&bytes));
    }
}
