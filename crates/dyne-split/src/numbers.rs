//! The stored numbers of a model: in memory, or left in their file and read a piece at a time (issue #561).
//!
//! A model of operators holds each of its weights as 64-bit numbers, twice the size of a 32-bit file, whether or
//! not they are needed at the same time. [`Numbers`] is either that ([`Numbers::Held`]) or the place of the
//! numbers in a file ([`Numbers::Stored`]). Both are read through a [`Reader`], which gives element `e` as the same
//! 64-bit number in both cases (a 32-bit number widens exactly).
//!
//! A reader of stored numbers keeps a bounded amount of the file: blocks of [`BLOCK_BYTES`], as many as the
//! caller allows. Reading along the file is one read per block; reading a matrix by its columns stays cheap as
//! long as one block of every row that is touched fits (the blocks are found by their number, so rows that lie a
//! constant distance apart do not push each other out until the cache is full).
//!
//! A read that fails (the file is gone or was cut) gives not-a-number and is remembered: [`Reader::finish`] returns
//! it as an error, so one check at the end is enough to know that every number was the file's.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::string::ToString;
use std::sync::Arc;
use std::vec;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
use crate::num::Format;

/// The size of the pieces a [`Reader`] keeps.
pub const BLOCK_BYTES: usize = 64 << 10;

/// Where numbers are in a file: little-endian, one after another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    path: Arc<PathBuf>,
    offset: u64,
    dtype: Format,
    len: usize,
}

/// The numbers of one stored tensor, in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub enum Numbers {
    Held(Vec<f64>),
    Stored(Place),
}

impl Numbers {
    /// `len` numbers of type `dtype` from byte `offset` of a file. The file must be long enough now; it must stay as
    /// it is while the numbers are used.
    pub fn in_file(path: impl AsRef<Path>, offset: u64, dtype: Format, len: usize) -> SplitResult<Numbers> {
        let path = path.as_ref();
        let size = std::fs::metadata(path).map_err(|e| SplitError::io(path, &e))?.len();
        let end = (len as u64).checked_mul(dtype.bytes()).and_then(|b| b.checked_add(offset));
        if end.is_none_or(|end| end > size) {
            return Err(SplitError::bad_input(path.display().to_string(), format!("{len} numbers of {} bytes at byte {offset} of a file of {size} bytes", dtype.bytes())));
        }
        Ok(Numbers::Stored(Place { path: Arc::new(path.to_path_buf()), offset, dtype, len }))
    }

    pub fn len(&self) -> usize {
        match self {
            Numbers::Held(v) => v.len(),
            Numbers::Stored(p) => p.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The numbers as a slice, if they are in memory.
    pub fn held(&self) -> Option<&[f64]> {
        match self {
            Numbers::Held(v) => Some(v),
            Numbers::Stored(_) => None,
        }
    }

    /// All the numbers in memory.
    pub fn to_vec(&self) -> SplitResult<Vec<f64>> {
        match self {
            Numbers::Held(v) => Ok(v.clone()),
            Numbers::Stored(p) => {
                let mut r = self.reader(BLOCK_BYTES);
                let out = (0..p.len).map(|e| r.get(e)).collect();
                r.finish()?;
                Ok(out)
            }
        }
    }

    /// A reader that keeps at most `cache_bytes` of the file (at least one block). It costs nothing for numbers in
    /// memory.
    pub fn reader(&self, cache_bytes: usize) -> Reader<'_> {
        let blocks = match self {
            Numbers::Held(_) => 0,
            // no more blocks than the numbers have
            Numbers::Stored(p) => (cache_bytes / BLOCK_BYTES).clamp(1, (p.len * p.dtype.bytes() as usize).div_ceil(BLOCK_BYTES).max(1)),
        };
        Reader { numbers: self, file: None, blocks: vec![(usize::MAX, Vec::new()); blocks], error: None }
    }
}

/// Reads single elements of [`Numbers`]. See the module documentation for what it keeps and how errors are given.
#[derive(Debug)]
pub struct Reader<'a> {
    numbers: &'a Numbers,
    file: Option<File>,
    /// Block `b` of the file is kept at `blocks[b % blocks.len()]`, with its number.
    blocks: Vec<(usize, Vec<u8>)>,
    error: Option<SplitError>,
}

impl Reader<'_> {
    /// Element `e`. Outside the numbers, or after a failed read: not-a-number, and [`Reader::finish`] says why.
    #[inline]
    pub fn get(&mut self, e: usize) -> f64 {
        match self.numbers {
            Numbers::Held(v) => match v.get(e) {
                Some(&x) => x,
                None => self.outside(e),
            },
            Numbers::Stored(p) => {
                if e >= p.len {
                    return self.outside(e);
                }
                let width = p.dtype.bytes() as usize;
                let at = e * width;
                let (b, inside) = (at / BLOCK_BYTES, at % BLOCK_BYTES);
                let slot = b % self.blocks.len();
                if self.blocks[slot].0 != b && !self.load(p, b, slot) {
                    return f64::NAN;
                }
                let raw = &self.blocks[slot].1[inside..inside + width];
                match p.dtype {
                    Format::F32 => f64::from(f32::from_le_bytes(raw.try_into().expect("four bytes"))),
                    Format::F64 => f64::from_le_bytes(raw.try_into().expect("eight bytes")),
                }
            }
        }
    }

    #[cold]
    fn outside(&mut self, e: usize) -> f64 {
        if self.error.is_none() {
            self.error = Some(SplitError::bad_input("stored numbers", format!("element {e} of {}", self.numbers.len())));
        }
        f64::NAN
    }

    #[cold]
    fn load(&mut self, p: &Place, b: usize, slot: usize) -> bool {
        if self.error.is_some() {
            return false;
        }
        let bytes = p.len * p.dtype.bytes() as usize;
        let size = BLOCK_BYTES.min(bytes - b * BLOCK_BYTES);
        let read = |file: &mut Option<File>, into: &mut Vec<u8>| -> std::io::Result<()> {
            if file.is_none() {
                *file = Some(File::open(&**p.path)?);
            }
            let f = file.as_mut().expect("opened above");
            f.seek(SeekFrom::Start(p.offset + (b * BLOCK_BYTES) as u64))?;
            into.resize(size, 0);
            f.read_exact(into)
        };
        let kept = &mut self.blocks[slot];
        kept.0 = usize::MAX;
        match read(&mut self.file, &mut kept.1) {
            Ok(()) => {
                kept.0 = b;
                true
            }
            Err(e) => {
                self.error = Some(SplitError::io(&p.path, &e));
                false
            }
        }
    }

    /// The first error of this reader, if a read failed.
    pub fn finish(self) -> SplitResult<()> {
        self.error.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorCode;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dyne-numbers-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn values(n: usize) -> Vec<f64> {
        (0..n).map(|k| f64::from(((k as f32) * 0.37).sin() * 1e3)).collect()
    }

    /// The same bits from the file as from memory: along it, by columns, back and forth, with one block and more.
    #[test]
    fn numbers_left_in_a_file_read_as_those_in_memory() {
        let (rows, cols) = (300, 257);
        let held = Numbers::Held(values(rows * cols));
        for (dtype, name) in [(Format::F32, "f32.bin"), (Format::F64, "f64.bin")] {
            let path = scratch(name);
            let mut raw = vec![7u8; 13]; // the numbers begin at an odd byte
            for &x in held.held().unwrap() {
                match dtype {
                    Format::F32 => raw.extend_from_slice(&(x as f32).to_le_bytes()),
                    Format::F64 => raw.extend_from_slice(&x.to_le_bytes()),
                }
            }
            std::fs::write(&path, &raw).unwrap();
            let stored = Numbers::in_file(&path, 13, dtype, rows * cols).unwrap();
            assert_eq!((stored.len(), stored.held()), (rows * cols, None));
            assert_eq!(stored.to_vec().unwrap(), held.to_vec().unwrap());
            for cache in [0, 3 * BLOCK_BYTES, 1 << 30] {
                let (mut a, mut b) = (stored.reader(cache), held.reader(cache));
                assert!(a.blocks.len() * BLOCK_BYTES <= cache.max(BLOCK_BYTES));
                let by_columns = (0..cols).flat_map(|c| (0..rows).map(move |r| r * cols + c));
                let jumping = (0..5000).map(|k| k * 7919 % (rows * cols));
                for e in by_columns.chain(jumping) {
                    assert_eq!(a.get(e).to_bits(), b.get(e).to_bits());
                }
                a.finish().unwrap();
                b.finish().unwrap();
            }
        }
    }

    #[test]
    fn a_failed_read_is_an_error_at_the_end_and_never_a_number() {
        let path = scratch("cut.bin");
        std::fs::write(&path, vec![0u8; 4 * 40_000]).unwrap();
        // longer than the file, also where the size does not fit a number
        assert_eq!(Numbers::in_file(&path, 0, Format::F32, 40_001).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Numbers::in_file(&path, 8, Format::F64, usize::MAX).unwrap_err().code, ErrorCode::BadInput);
        assert!(Numbers::in_file(scratch("none.bin"), 0, Format::F32, 1).is_err());
        let n = Numbers::in_file(&path, 0, Format::F32, 40_000).unwrap();
        std::fs::write(&path, vec![0u8; 4 * 20_000]).unwrap(); // cut after it was opened as a model
        let mut r = n.reader(BLOCK_BYTES);
        assert_eq!(r.get(0), 0.0);
        assert!(r.get(39_999).is_nan() && r.get(20_000).is_nan());
        assert_eq!(r.finish().unwrap_err().code, ErrorCode::BadInput);
        assert!(n.to_vec().is_err());
        // an element that does not exist
        let held = Numbers::Held(vec![1.0]);
        let mut r = held.reader(0);
        assert!(r.get(1).is_nan() && r.get(0) == 1.0);
        assert!(r.finish().is_err());
    }
}
