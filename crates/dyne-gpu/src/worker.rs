//! A Python program that is started once, kept open and asked over pipes.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use dyne_split::error::{SplitError, SplitResult};

/// The open Python process.
pub struct Worker {
    child: Child,
    to: Option<BufWriter<ChildStdin>>,
    from: BufReader<ChildStdout>,
    /// What the process prints on its error output; removed at the end.
    log: PathBuf,
    /// What it computes with, for errors.
    what: &'static str,
}

impl Worker {
    pub fn start(python: &str, program: &str, what: &'static str) -> SplitResult<Worker> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let log = std::env::temp_dir().join(format!("dyne-gpu-{}-{}.log", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let errors = File::create(&log).map_err(|e| SplitError::io(&log, &e))?;
        // -I: the interpreter loads nothing from the working directory or the user's settings
        let child = Command::new(python).args(["-I", "-c", program]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(errors).spawn();
        let mut child = child.map_err(|e| {
            let _ = std::fs::remove_file(&log);
            SplitError::bad_input(format!("{what} (start)"), format!("{python} cannot be started: {e}"))
        })?;
        let to = child.stdin.take().map(BufWriter::new);
        let from = BufReader::new(child.stdout.take().expect("a pipe"));
        Ok(Worker { child, to, from, log, what })
    }

    /// The last lines the process printed.
    pub fn said(&self) -> String {
        let text = std::fs::read(&self.log).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        lines[lines.len().saturating_sub(4)..].join(" | ")
    }

    fn ended(&self) -> SplitError {
        SplitError::bad_input(format!("{} (process)", self.what), format!("the Python process ended: {}", self.said()))
    }

    /// Sends a request and returns the words of its answer; `Err(text)` is what the process said went wrong.
    pub fn ask(&mut self, line: &str, blocks: &[&[u8]]) -> SplitResult<Result<String, String>> {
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

    pub fn take(&mut self, n: usize) -> SplitResult<Vec<u8>> {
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
