//! ONNX Runtime as a backend: on a GPU through CUDA or DirectML, or on the CPU. Only with the Cargo feature
//! `onnxruntime`, which is off by default.
//!
//! Nothing is linked. [`OrtBackend`] starts a Python interpreter (`python3`, or the value of the environment variable
//! `DYNE_PYTHON`) with the program `ort_worker.py`, which is compiled into this crate as text, and keeps it open: a
//! piece is loaded once and computed many times. Values go through pipes as little-endian numbers.
//!
//! **Choosing.** [`Choice::parse`] reads `cuda`, `directml`, `cpu` and `auto`. `auto` takes the first GPU provider that
//! starts, CUDA before DirectML. It never takes the CPU: without a GPU it is an error that says why each one failed.
//! ONNX Runtime by itself goes on with the CPU when a provider cannot start; here that is an error too.
//!
//! **The version** must be [`ORT_VERSION`], the one Dyne's operators were compared with, unless the environment variable
//! `DYNE_ANY_ORT` is `1`.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};

use crate::onnx;
use crate::parts::{Piece, Port};
use crate::{Agreement, Backend, PieceId};

/// The same version as `dyne_split::fallback_ort::ORT_VERSION`. DirectML's package has no such version.
pub const ORT_VERSION: &str = "1.29.0";

const PROGRAM: &str = include_str!("ort_worker.py");

/// What ONNX Runtime computes with (its "execution provider").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    Cuda,
    DirectMl,
    Cpu,
}

impl Provider {
    /// ONNX Runtime's name for it.
    pub const fn ort_name(self) -> &'static str {
        match self {
            Provider::Cuda => "CUDAExecutionProvider",
            Provider::DirectMl => "DmlExecutionProvider",
            Provider::Cpu => "CPUExecutionProvider",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Provider::Cuda => "cuda",
            Provider::DirectMl => "directml",
            Provider::Cpu => "cpu",
        }
    }

    pub const fn is_gpu(self) -> bool {
        !matches!(self, Provider::Cpu)
    }
}

/// What the caller asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// Any GPU.
    Auto,
    Only(Provider),
}

impl Choice {
    pub fn parse(text: &str) -> SplitResult<Choice> {
        match text {
            "auto" => Ok(Choice::Auto),
            "cuda" => Ok(Choice::Only(Provider::Cuda)),
            "directml" => Ok(Choice::Only(Provider::DirectMl)),
            "cpu" => Ok(Choice::Only(Provider::Cpu)),
            _ => Err(SplitError::bad_input("provider", format!("{text} is none of auto, cuda, directml, cpu"))),
        }
    }

    /// The providers to try, in order.
    pub fn candidates(self) -> Vec<Provider> {
        match self {
            Choice::Auto => vec![Provider::Cuda, Provider::DirectMl],
            Choice::Only(p) => vec![p],
        }
    }
}

fn failed(what: &str, why: impl Into<String>) -> SplitError {
    SplitError::bad_input(format!("ONNX Runtime ({what})"), why)
}

/// The open Python process.
struct Worker {
    child: Child,
    to: Option<BufWriter<ChildStdin>>,
    from: BufReader<ChildStdout>,
    /// What the process prints on its error output; removed at the end.
    log: PathBuf,
}

impl Worker {
    fn start(python: &str) -> SplitResult<Worker> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let log = std::env::temp_dir().join(format!("dyne-gpu-{}-{}.log", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let errors = File::create(&log).map_err(|e| SplitError::io(&log, &e))?;
        // -I: the interpreter loads nothing from the working directory or the user's settings
        let child = Command::new(python).args(["-I", "-c", PROGRAM]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(errors).spawn();
        let mut child = child.map_err(|e| {
            let _ = std::fs::remove_file(&log);
            failed("start", format!("{python} cannot be started: {e}"))
        })?;
        let to = child.stdin.take().map(BufWriter::new);
        let from = BufReader::new(child.stdout.take().expect("a pipe"));
        Ok(Worker { child, to, from, log })
    }

    /// The last lines the process printed.
    fn said(&self) -> String {
        let text = std::fs::read(&self.log).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        lines[lines.len().saturating_sub(4)..].join(" | ")
    }

    fn ended(&self) -> SplitError {
        failed("process", format!("the Python process ended: {}", self.said()))
    }

    /// Sends a request and returns the words of its answer; `Err(text)` is what the process said went wrong.
    fn ask(&mut self, line: &str, blocks: &[&[u8]]) -> SplitResult<Result<String, String>> {
        let to = self.to.as_mut().expect("open until dropped");
        // a process that has ended breaks the pipe; its answer, if there is one, says why
        let _ = writeln!(to, "{line}").and_then(|()| blocks.iter().try_for_each(|b| to.write_all(b))).and_then(|()| to.flush());
        let mut answer = Vec::new();
        self.from.read_until(b'\n', &mut answer).map_err(|_| self.ended())?;
        let answer = String::from_utf8_lossy(&answer).trim_end().to_string();
        match answer.split_once(' ').unwrap_or((&answer, "")) {
            ("ok", words) => Ok(Ok(words.to_string())),
            ("error", text) => Ok(Err(text.to_string())),
            _ => Err(self.ended()),
        }
    }

    fn take(&mut self, n: usize) -> SplitResult<Vec<u8>> {
        let mut out = vec![0; n];
        self.from.read_exact(&mut out).map_err(|_| self.ended())?;
        Ok(out)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // the end of its input ends the process
        drop(self.to.take());
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.log);
    }
}

struct Loaded {
    session: String,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
}

/// Computes pieces with ONNX Runtime.
pub struct OrtBackend {
    worker: Worker,
    provider: Provider,
    version: String,
    gpu: String,
    pieces: Vec<Loaded>,
    partly: usize,
    format: Format,
    seconds: f64,
}

impl OrtBackend {
    /// Starts ONNX Runtime with the provider asked for, for pieces in `format`, and computes a small file with it.
    pub fn start(choice: Choice, format: Format) -> SplitResult<OrtBackend> {
        let python = std::env::var("DYNE_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let required = (std::env::var("DYNE_ANY_ORT").as_deref() != Ok("1")).then_some(ORT_VERSION);
        OrtBackend::start_with(&python, required, choice, format)
    }

    /// [`OrtBackend::start`] with a given interpreter and, if `required` says one, only with that version.
    pub fn start_with(python: &str, required: Option<&str>, choice: Choice, format: Format) -> SplitResult<OrtBackend> {
        let mut worker = Worker::start(python)?;
        let hello = worker.ask("hello", &[])?.map_err(|e| failed("start", format!("{e} (pip install numpy and onnxruntime, onnxruntime-gpu[cuda,cudnn] or onnxruntime-directml)")))?;
        let (version, available) = hello.split_once(' ').unwrap_or((&hello, ""));
        if let Some(required) = required.filter(|r| *r != version) {
            return Err(failed("version", format!("version {required} is required and the interpreter has {version} (pip install it, or DYNE_ANY_ORT=1 to take any version)")));
        }
        // one number doubled: shows that the provider starts and computes
        let port = |name| onnx::Port { name, elem_type: onnx::type_of(format), dims: &[4] };
        let probe = onnx::model(&[onnx::node("Add", &["x", "x"], "y", &[])], &[], &[port("x")], &[port("y")]);
        let mut why = Vec::new();
        for provider in choice.candidates() {
            match worker.ask(&format!("load {} {}", provider.ort_name(), probe.len()), &[&probe])? {
                Err(e) => why.push(format!("{}: {e}", provider.name())),
                Ok(words) => {
                    let session = words.split(' ').next().unwrap_or("0").to_string();
                    let gpu = if provider.is_gpu() { worker.ask("gpu", &[])?.unwrap_or_default() } else { String::new() };
                    let ports = |name: &str| vec![Port { name: name.to_string(), value: 0, elements: vec![0, 1, 2, 3], int: false }];
                    let mut made = OrtBackend { worker, provider, version: version.to_string(), gpu, pieces: vec![Loaded { session, inputs: ports("x"), outputs: ports("y") }], partly: 0, format, seconds: 0.0 };
                    let dtype = made.dtype(false);
                    let y = made.run(0, &[Tensor::new(dtype, vec![4], vec![1.0, -2.0, 0.5, 3.0])?])?;
                    if y[0].data != [2.0, -4.0, 1.0, 6.0] {
                        return Err(failed("check", format!("{} gives {:?} for [1, -2, 0.5, 3] doubled", provider.ort_name(), y[0].data)));
                    }
                    made.pieces.clear();
                    made.seconds = 0.0;
                    return Ok(made);
                }
            }
        }
        let asked = if choice == Choice::Auto { "no GPU can be used".to_string() } else { format!("{} cannot be used", choice.candidates()[0].ort_name()) };
        let said = worker.said();
        let said = if said.is_empty() { said } else { format!("; it printed: {said}") };
        Err(failed("provider", format!("{asked} by onnxruntime {version} (it has {available}): {}{said}", why.join("; "))))
    }

    pub fn provider(&self) -> Provider {
        self.provider
    }

    /// ONNX Runtime's version.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// How many of the loaded pieces have operators that ONNX Runtime left on the CPU.
    pub fn partly_on_cpu(&self) -> usize {
        self.partly
    }

    /// The time ONNX Runtime took for all pieces computed so far, without the way through the pipes.
    pub fn seconds(&self) -> f64 {
        self.seconds
    }

    fn dtype(&self, int: bool) -> Dtype {
        match (int, self.format) {
            (true, _) => Dtype::I64,
            (_, Format::F32) => Dtype::F32,
            (_, Format::F64) => Dtype::F64,
        }
    }
}

impl Backend for OrtBackend {
    fn device(&self) -> String {
        let what = match (self.provider, self.gpu.as_str()) {
            (Provider::Cpu, _) => "CPU".to_string(),
            // (nvidia-smi does not say which adapter DirectML took)
            (Provider::DirectMl, _) => "GPU, the system's default adapter".to_string(),
            (_, "") => "GPU".to_string(),
            (_, gpu) => format!("GPU {gpu}"),
        };
        format!("{what}, onnxruntime {} {}", self.version, self.provider.ort_name())
    }

    fn plan_name(&self) -> Option<String> {
        Some(format!("onnxruntime-{}", self.provider.name()))
    }

    fn agreement(&self, format: Format) -> Agreement {
        Agreement::of_another_runtime(format)
    }

    fn load(&mut self, piece: &Piece) -> SplitResult<PieceId> {
        let answer = self.worker.ask(&format!("load {} {}", self.provider.ort_name(), piece.onnx.len()), &[&piece.onnx])?;
        let words = answer.map_err(|e| failed("load", format!("{} on {}: {e}", piece.file_name(), self.provider.name())))?;
        let (session, whole) = words.split_once(' ').unwrap_or((&words, "1"));
        self.partly += usize::from(whole == "0");
        self.pieces.push(Loaded { session: session.to_string(), inputs: piece.inputs.clone(), outputs: piece.outputs.clone() });
        Ok(self.pieces.len() - 1)
    }

    fn run(&mut self, piece: PieceId, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        let p = self.pieces.get(piece).ok_or_else(|| failed("run", format!("no piece {piece} is loaded")))?;
        if inputs.len() != p.inputs.len() || inputs.iter().zip(&p.inputs).any(|(t, p)| t.data.len() != p.elements.len()) {
            return Err(failed("run", "the inputs are not those of the piece"));
        }
        let blocks: Vec<Vec<u8>> = inputs
            .iter()
            .zip(&p.inputs)
            .map(|(t, port)| match self.dtype(port.int) {
                Dtype::I64 => t.data.iter().flat_map(|&x| (x as i64).to_le_bytes()).collect(),
                Dtype::F32 => t.data.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
                Dtype::F64 => t.data.iter().flat_map(|x| x.to_le_bytes()).collect(),
            })
            .collect();
        let sizes: Vec<(Dtype, usize)> = p.outputs.iter().map(|port| (self.dtype(port.int), port.elements.len())).collect();
        let line = format!("run {}", p.session);
        let words = self.worker.ask(&line, &blocks.iter().map(Vec::as_slice).collect::<Vec<_>>())?.map_err(|e| failed("run", e))?;
        self.seconds += words.parse().unwrap_or(0.0);
        let mut out = Vec::with_capacity(sizes.len());
        for (dtype, n) in sizes {
            let data = match dtype {
                Dtype::F32 => self.worker.take(4 * n)?.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().expect("4 bytes")))).collect(),
                Dtype::F64 => self.worker.take(8 * n)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes"))).collect(),
                Dtype::I64 => self.worker.take(8 * n)?.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().expect("8 bytes")) as f64).collect(),
            };
            out.push(Tensor::new(dtype, vec![n], data)?);
        }
        Ok(out)
    }
}
