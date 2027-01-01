//! `dyne measure`: how fast this computer computes and reads, as the two figures of a device map that the estimate of a run
//! in turns is made from (issue #571; [`crate::schedule`]).
//!
//! - `flops`: the operations per second of Dyne's matrix product on one thread, in the number format asked for. A device
//!   of a run is one thread, so this is not what the whole processor can do.
//! - `storage_bytes_per_s`: reading a file from its beginning to its end, as the runs do. A file that was used lately is in
//!   the system's memory and not read from the disk, which cannot be told from here: on Linux the file is read past that
//!   memory (`O_DIRECT`), elsewhere the command says that the figure may be the memory's.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::format;
use std::io::Read;
use std::path::Path;
use std::string::{String, ToString};
use std::time::Instant;
use std::vec;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::products::{add_products, Real};

/// Operations per second of products of `128 x 768` with `768 x 1024` numbers: the best of several, which other work on
/// the computer disturbs least.
#[cold]
pub fn products_per_second(format: Format) -> f64 {
    fn of<T: Real>(number: impl Fn(usize) -> T) -> f64 {
        let (rows, inner, cols) = (128usize, 768usize, 1024usize);
        let (a, b): (Vec<T>, Vec<T>) = ((0..rows * inner).map(&number).collect(), (0..inner * cols).map(&number).collect());
        let mut best = f64::INFINITY;
        for _ in 0..8 {
            let mut sum = vec![T::default(); rows * cols];
            let started = Instant::now();
            add_products(&a, inner, 0, &b, cols, &mut sum, cols, 0);
            best = best.min(started.elapsed().as_secs_f64());
            std::hint::black_box(&sum);
        }
        2.0 * (rows * inner * cols) as f64 / best
    }
    match format {
        Format::F32 => of(|e| (e % 97) as f32 / 97.0),
        Format::F64 => of(|e| (e % 97) as f64 / 97.0),
    }
}

/// Bytes per second from `path`, and whether they came from the disk for certain. Reads up to 2 GiB.
#[cold]
pub fn reading(path: &Path) -> SplitResult<(f64, bool)> {
    const PIECE: usize = 1 << 20;
    let io = |e: std::io::Error| SplitError::io(path, &e);
    let past_memory = open_past_memory(path);
    let direct = past_memory.is_some();
    let mut file = match past_memory {
        Some(f) => f,
        None => std::fs::File::open(path).map_err(io)?,
    };
    // (reading past the memory asks for a place that is a multiple of the disk's block size)
    let mut room = vec![0u8; PIECE + 4096];
    let first = room.as_ptr().align_offset(4096).min(4096);
    let (started, mut bytes) = (Instant::now(), 0u64);
    while bytes < 2 << 30 {
        let n = file.read(&mut room[first..first + PIECE]).map_err(io)?;
        bytes += n as u64;
        // (a shorter piece is the end; past it, a file read past the memory has no place to read from)
        if n < PIECE {
            break;
        }
    }
    if bytes < 16 << 20 {
        return Err(SplitError::bad_input(path.display().to_string(), format!("{bytes} bytes are too few to measure the reading with: a file of 16 MiB or more, for example the model's weights")));
    }
    Ok((bytes as f64 / started.elapsed().as_secs_f64(), direct))
}

#[cfg(target_os = "linux")]
fn open_past_memory(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    // O_DIRECT, whose value depends on the processor's family
    let flag = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200000 } else if cfg!(any(target_arch = "x86_64", target_arch = "x86", target_arch = "riscv64")) { 0o40000 } else { return None };
    std::fs::OpenOptions::new().read(true).custom_flags(flag).open(path).ok()
}

#[cfg(not(target_os = "linux"))]
fn open_past_memory(_path: &Path) -> Option<std::fs::File> {
    None
}

/// What `dyne measure [FILE]` prints: lines for the device's entry in `device.yaml`.
#[cold]
pub fn text(file: Option<&Path>, format: Format) -> SplitResult<String> {
    let three = |x: f64| -> String {
        // three digits say what is known
        let power = 10f64.powf(x.log10().floor() - 2.0);
        format!("{:.0}", (x / power).round() * power)
    };
    let mut out = format!("    flops: {}  # one thread, products of {} numbers, measured\n", three(products_per_second(format)), if format == Format::F32 { "32-bit" } else { "64-bit" });
    match file {
        Some(path) => {
            let (speed, direct) = reading(path)?;
            out += &format!("    storage_bytes_per_s: {}  # measured{}\n", three(speed), if direct { "" } else { "; if the file was used lately, this is the speed of the memory it is kept in and not the disk's" });
        }
        None => out += "# storage_bytes_per_s: give a file of 16 MiB or more, such as the model's weights, to measure the reading\n",
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figures_for_a_device_map() {
        let path = std::env::temp_dir().join(format!("dyne-speed-{}", std::process::id()));
        std::fs::write(&path, vec![1u8; (16 << 20) + 5]).unwrap();
        let text = text(Some(&path), Format::F32).unwrap();
        let map = format!("networks:\n  - {{id: lan, kind: wired, devices: [here]}}\ndevices:\n  - id: here\n    class: cpu\n{text}");
        let d = &crate::device_map::DeviceMap::parse(&map).unwrap().devices[0];
        assert!(d.flops.is_some() && d.storage_bytes_per_s.is_some(), "{text}");
        std::fs::write(&path, [1u8; 5]).unwrap();
        assert!(reading(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
