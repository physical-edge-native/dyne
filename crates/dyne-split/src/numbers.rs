//! The stored numbers of a model: in memory, or left in their file and read a piece at a time (issue #561).
//!
//! A model of operators holds each of its weights as 64-bit numbers, twice the size of a 32-bit file, whether or
//! not they are needed at the same time. [`Numbers`] is either that ([`Numbers::Held`]) or the place of the
//! numbers in a file ([`Numbers::Stored`]); the weights of a model that is being trained are held in 32 bits if the
//! model is one of 32 bits ([`Numbers::Narrow`]). All are read through a [`Reader`], which gives element `e` as the same
//! 64-bit number in every case (a 32-bit number widens exactly).
//!
//! A reader of stored numbers keeps a bounded amount of the file: blocks of [`BLOCK_BYTES`], as many as the
//! caller allows. Reading along the file is one read per block; reading a matrix by its columns stays cheap as
//! long as one block of every row that is touched fits (the blocks are found by their number, so rows that lie a
//! constant distance apart do not push each other out until the cache is full).
//!
//! A read that fails (the file is gone or was cut) gives not-a-number and is remembered: [`Reader::finish`] returns
//! it as an error, so one check at the end is enough to know that every number was the file's.
//!
//! [`leave_weights`] reads an ONNX file for that: everything but its large weights, which it leaves in the file.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::borrow::Cow;
use std::format;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::string::ToString;
use std::string::String;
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
    /// In memory as 32-bit numbers: the weights of a 32-bit model while it is trained.
    Narrow(Vec<f32>),
    Stored(Place),
}

impl From<Vec<f64>> for Numbers {
    fn from(v: Vec<f64>) -> Numbers {
        Numbers::Held(v)
    }
}

impl Numbers {
    /// All the numbers in memory as 32-bit numbers, for a tensor whose numbers all are (`Err` if a read fails).
    pub(crate) fn narrow(&self) -> SplitResult<Cow<'_, [f32]>> {
        match self {
            Numbers::Narrow(v) => Ok(Cow::Borrowed(v)),
            Numbers::Held(v) => {
                debug_assert!(v.iter().all(|&x| f64::from(x as f32) == x || x.is_nan()), "32-bit numbers");
                Ok(Cow::Owned(v.iter().map(|&x| x as f32).collect()))
            }
            Numbers::Stored(_) => {
                let mut r = self.reader(BLOCK_BYTES);
                let out = (0..self.len()).map(|e| r.get(e) as f32).collect();
                r.finish()?;
                Ok(Cow::Owned(out))
            }
        }
    }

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
            Numbers::Narrow(v) => v.len(),
            Numbers::Stored(p) => p.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The numbers as a slice, if they are in memory as 64-bit numbers.
    pub fn held(&self) -> Option<&[f64]> {
        match self {
            Numbers::Held(v) => Some(v),
            Numbers::Narrow(_) | Numbers::Stored(_) => None,
        }
    }

    /// All the numbers in memory.
    pub fn to_vec(&self) -> SplitResult<Vec<f64>> {
        match self {
            Numbers::Held(v) => Ok(v.clone()),
            Numbers::Narrow(v) => Ok(v.iter().map(|&x| f64::from(x)).collect()),
            Numbers::Stored(p) => {
                let mut r = self.reader(BLOCK_BYTES);
                let out = (0..p.len).map(|e| r.get(e)).collect();
                r.finish()?;
                Ok(out)
            }
        }
    }

    /// The numbers as a slice: those in memory, or all of them read from the file for as long as the caller keeps
    /// the result.
    pub fn slice(&self) -> SplitResult<Cow<'_, [f64]>> {
        match self {
            Numbers::Held(v) => Ok(Cow::Borrowed(v)),
            Numbers::Narrow(_) | Numbers::Stored(_) => self.to_vec().map(Cow::Owned),
        }
    }

    /// The numbers to be changed: brought into memory first if they are in the file (which is not changed).
    pub fn held_mut(&mut self) -> SplitResult<&mut Vec<f64>> {
        if self.held().is_none() {
            *self = Numbers::Held(self.to_vec()?);
        }
        match self {
            Numbers::Held(v) => Ok(v),
            Numbers::Narrow(_) | Numbers::Stored(_) => unreachable!("held since the line above"),
        }
    }

    /// The type the numbers have in the file, if they are there.
    pub fn stored_type(&self) -> Option<Format> {
        match self {
            Numbers::Held(_) | Numbers::Narrow(_) => None,
            Numbers::Stored(p) => Some(p.dtype),
        }
    }

    /// The SHA-256 of the numbers in order, each in `format`, little-endian, as 64 hexadecimal digits. Numbers left in
    /// a file are read in pieces.
    pub fn sha256(&self, format: Format) -> SplitResult<String> {
        let mut hash = crate::sha256::Sha256::new();
        let mut bytes: Vec<u8> = Vec::new();
        match self {
            Numbers::Held(v) => {
                for piece in v.chunks(8192) {
                    bytes.clear();
                    match format {
                        Format::F32 => piece.iter().for_each(|&x| bytes.extend_from_slice(&(x as f32).to_le_bytes())),
                        Format::F64 => piece.iter().for_each(|&x| bytes.extend_from_slice(&x.to_le_bytes())),
                    }
                    hash.update(&bytes);
                }
            }
            Numbers::Narrow(v) => {
                for piece in v.chunks(8192) {
                    bytes.clear();
                    match format {
                        Format::F32 => piece.iter().for_each(|x| bytes.extend_from_slice(&x.to_le_bytes())),
                        Format::F64 => piece.iter().for_each(|&x| bytes.extend_from_slice(&f64::from(x).to_le_bytes())),
                    }
                    hash.update(&bytes);
                }
            }
            // the file holds them in this form already
            Numbers::Stored(p) if p.dtype == format => {
                let mut file = File::open(&**p.path).map_err(|e| SplitError::io(&p.path, &e))?;
                file.seek(SeekFrom::Start(p.offset)).map_err(|e| SplitError::io(&p.path, &e))?;
                let mut left = p.len * p.dtype.bytes() as usize;
                while left > 0 {
                    bytes.resize(left.min(BLOCK_BYTES), 0);
                    file.read_exact(&mut bytes).map_err(|e| SplitError::io(&p.path, &e))?;
                    hash.update(&bytes);
                    left -= bytes.len();
                }
            }
            Numbers::Stored(_) => return Numbers::Held(self.to_vec()?).sha256(format),
        }
        Ok(hash.finish_hex())
    }

    /// Writes the numbers `first..first + into.len()` into `into`, in 32 bits; a number of 64 bits is rounded. They are read
    /// from the file in large pieces: the way to bring a whole tensor into memory. Returns the bytes read.
    pub(crate) fn read_narrow(&self, first: usize, into: &mut [f32]) -> SplitResult<u64> {
        let n = into.len();
        let mut at = 0;
        self.in_pieces(first, n, &mut |dtype, bytes| match dtype {
            Format::F32 => bytes.chunks_exact(4).for_each(|b| {
                into[at] = f32::from_le_bytes(b.try_into().expect("four bytes"));
                at += 1;
            }),
            Format::F64 => bytes.chunks_exact(8).for_each(|b| {
                into[at] = f64::from_le_bytes(b.try_into().expect("eight bytes")) as f32;
                at += 1;
            }),
        })
    }

    /// [`Numbers::read_narrow`] in 64 bits.
    pub(crate) fn read_wide(&self, first: usize, into: &mut [f64]) -> SplitResult<u64> {
        let n = into.len();
        let mut at = 0;
        self.in_pieces(first, n, &mut |dtype, bytes| match dtype {
            Format::F32 => bytes.chunks_exact(4).for_each(|b| {
                into[at] = f64::from(f32::from_le_bytes(b.try_into().expect("four bytes")));
                at += 1;
            }),
            Format::F64 => bytes.chunks_exact(8).for_each(|b| {
                into[at] = f64::from_le_bytes(b.try_into().expect("eight bytes"));
                at += 1;
            }),
        })
    }

    /// Hands over the bytes of `n` numbers from `first` on that are in a file, a mebibyte at a time.
    fn in_pieces(&self, first: usize, n: usize, take: &mut dyn FnMut(Format, &[u8])) -> SplitResult<u64> {
        let Numbers::Stored(p) = self else { return Err(SplitError::bad_input("stored numbers", "these are in memory and not in a file")) };
        if first + n > p.len {
            return Err(SplitError::bad_input("stored numbers", format!("numbers up to {} of {}", first + n, p.len)));
        }
        let io = |e: std::io::Error| SplitError::io(&**p.path, &e);
        let width = p.dtype.bytes();
        let mut file = File::open(&**p.path).map_err(io)?;
        file.seek(SeekFrom::Start(p.offset + first as u64 * width)).map_err(io)?;
        let mut left = n * width as usize;
        let mut bytes = vec![0u8; left.min(1 << 20)];
        while left > 0 {
            let piece = left.min(bytes.len());
            file.read_exact(&mut bytes[..piece]).map_err(io)?;
            take(p.dtype, &bytes[..piece]);
            left -= piece;
        }
        Ok(n as u64 * width)
    }

    /// A reader that keeps at most `cache_bytes` of the file (at least one block). It costs nothing for numbers in
    /// memory.
    pub fn reader(&self, cache_bytes: usize) -> Reader<'_> {
        let blocks = match self {
            Numbers::Held(_) | Numbers::Narrow(_) => 0,
            // no more blocks than the numbers have
            Numbers::Stored(p) => (cache_bytes / BLOCK_BYTES).clamp(1, (p.len * p.dtype.bytes() as usize).div_ceil(BLOCK_BYTES).max(1)),
        };
        Reader { numbers: self, file: None, blocks: vec![(usize::MAX, Vec::new()); blocks], error: None }
    }
}

/// A new file of numbers of one type, written while it is read elsewhere or before: what a computation keeps outside the
/// memory. Its room is taken when it is made, and it is removed with this value, also when the computation stops with an
/// error (not when the process is killed). It never is a file that was there before, so nothing that is read can be
/// overwritten.
#[derive(Debug)]
pub struct NumbersFile {
    path: Arc<PathBuf>,
    file: File,
    dtype: Format,
    len: usize,
    bytes: Vec<u8>,
}

impl Drop for NumbersFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&**self.path);
    }
}

impl NumbersFile {
    /// A file of `len` zeros at `path`, where nothing may be yet. The zeros are written, so that a disk that is too small is
    /// an error now, saying how much is needed, and not in the middle of the computation.
    pub fn create(path: &Path, dtype: Format, len: usize) -> SplitResult<NumbersFile> {
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| SplitError::io(path, &e))?;
        let mut out = NumbersFile { path: Arc::new(path.to_path_buf()), file, dtype, len, bytes: Vec::new() };
        let (needed, mut there) = (len as u64 * dtype.bytes(), 0u64);
        let zeros = vec![0u8; 1 << 20];
        while there < needed {
            let piece = (needed - there).min(zeros.len() as u64);
            out.file.write_all(&zeros[..piece as usize]).map_err(|e| {
                SplitError::io(path, &std::io::Error::new(e.kind(), format!("{e}: {needed} bytes are needed here for numbers kept on disk, and there was room for about {there}")))
            })?;
            there += piece;
        }
        Ok(out)
    }

    /// Numbers `first..first + len` of the file, as they are when they are read.
    pub fn numbers(&self, first: usize, len: usize) -> Numbers {
        assert!(first + len <= self.len, "numbers beyond the end of the file");
        Numbers::Stored(Place { path: self.path.clone(), offset: first as u64 * self.dtype.bytes(), dtype: self.dtype, len })
    }

    /// Writes `x`, numbers of the file's type, from number `first` on.
    pub fn write(&mut self, first: usize, x: &[f64]) -> SplitResult<()> {
        assert!(first + x.len() <= self.len, "numbers beyond the end of the file");
        self.bytes.clear();
        put_numbers(self.dtype, x, &mut self.bytes);
        let to = SeekFrom::Start(first as u64 * self.dtype.bytes());
        self.file.seek(to).and_then(|_| self.file.write_all(&self.bytes)).map_err(|e| SplitError::io(&self.path, &e))
    }
}

/// Adds the little-endian bytes of the numbers `x` in type `dtype`.
pub(crate) fn put_numbers(dtype: Format, x: &[f64], bytes: &mut Vec<u8>) {
    match dtype {
        Format::F32 => x.iter().for_each(|&x| bytes.extend_from_slice(&(x as f32).to_le_bytes())),
        Format::F64 => x.iter().for_each(|&x| bytes.extend_from_slice(&x.to_le_bytes())),
    }
}

/// The bytes of an ONNX file in which every initializer of `min_bytes` or more of raw or packed floating-point numbers
/// is replaced by a reference to where the numbers are in the file itself (ONNX's external data, with the file's
/// own name as the location). The numbers are skipped, not read, so the result is small however large the file is.
/// A model read from the result with the file's directory is the model of the file.
pub fn leave_weights(path: impl AsRef<Path>, min_bytes: u64) -> SplitResult<Vec<u8>> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| SplitError::io(path, &e))?;
    let size = file.metadata().map_err(|e| SplitError::io(path, &e))?.len();
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        // a name that cannot be written into the model: the whole file then
        return std::fs::read(path).map_err(|e| SplitError::io(path, &e));
    };
    let mut r = crate::onnx_ops::Reader::new(file);
    let mut out = Vec::new();
    while let Some((field, wire)) = r.tag(size)? {
        if (field, wire) != (7, 2) {
            copy_field(&mut r, field, wire, size, &mut out)?;
            continue;
        }
        let len = r.len(size)?;
        let end = r.pos + len;
        let mut graph = Vec::new();
        while let Some((field, wire)) = r.tag(end)? {
            if (field, wire) != (5, 2) {
                copy_field(&mut r, field, wire, end, &mut graph)?;
                continue;
            }
            let len = r.len(end)?;
            if len < min_bytes {
                put_bytes(5, &r.bytes(len)?, &mut graph);
                continue;
            }
            let stop = r.pos + len;
            let mut tensor = Vec::new();
            while let Some((field, wire)) = r.tag(stop)? {
                // raw bytes, packed 32-bit and packed 64-bit numbers are the same bytes in the file
                if wire != 2 || !matches!(field, 4 | 9 | 10) {
                    copy_field(&mut r, field, wire, stop, &mut tensor)?;
                    continue;
                }
                let len = r.len(stop)?;
                if len < min_bytes {
                    put_bytes(field, &r.bytes(len)?, &mut tensor);
                    continue;
                }
                for (key, value) in [("location", name.to_string()), ("offset", r.pos.to_string()), ("length", len.to_string())] {
                    let mut entry = Vec::new();
                    put_bytes(1, key.as_bytes(), &mut entry);
                    put_bytes(2, value.as_bytes(), &mut entry);
                    put_bytes(13, &entry, &mut tensor);
                }
                put_varint(14 << 3, &mut tensor);
                put_varint(1, &mut tensor);
                r.skip(len)?;
            }
            put_bytes(5, &tensor, &mut graph);
        }
        put_bytes(7, &graph, &mut out);
    }
    Ok(out)
}

fn put_varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_bytes(field: u64, body: &[u8], out: &mut Vec<u8>) {
    put_varint(field << 3 | 2, out);
    put_varint(body.len() as u64, out);
    out.extend_from_slice(body);
}

fn copy_field<R: Read + Seek>(r: &mut crate::onnx_ops::Reader<R>, field: u64, wire: u8, end: u64, out: &mut Vec<u8>) -> SplitResult<()> {
    match wire {
        2 => {
            let len = r.len(end)?;
            put_bytes(field, &r.bytes(len)?, out);
        }
        0 => {
            put_varint(field << 3, out);
            put_varint(r.varint()?, out);
        }
        1 | 5 => {
            put_varint(field << 3 | u64::from(wire), out);
            out.extend_from_slice(&r.bytes(if wire == 1 { 8 } else { 4 })?);
        }
        _ => return r.skip_value(wire, end),
    }
    Ok(())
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
            Numbers::Narrow(v) => match v.get(e) {
                Some(&x) => f64::from(x),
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

    /// Adds the elements `e`, `e + step`, ... (`n` of them) at the end of `into`: as [`Reader::get`] gives them one by one, and
    /// faster where they lie side by side. `false` if one is not a number of the format `T`.
    pub(crate) fn extend<T: crate::products::Real>(&mut self, into: &mut Vec<T>, e: usize, step: isize, n: usize) -> bool {
        let numbers = self.numbers;
        match numbers {
            Numbers::Narrow(v) if step == 1 && e + n <= v.len() => {
                T::narrow(&v[e..e + n], into);
                return true;
            }
            Numbers::Stored(p) if step == 1 && p.dtype == Format::F32 && e + n <= p.len => {
                const IN_BLOCK: usize = BLOCK_BYTES / 4;
                let mut at = e;
                while at < e + n {
                    let (b, inside) = (at / IN_BLOCK, at % IN_BLOCK);
                    let count = (IN_BLOCK - inside).min(e + n - at);
                    let slot = b % self.blocks.len();
                    if self.blocks[slot].0 != b && !self.load(p, b, slot) {
                        break;
                    }
                    let raw = &self.blocks[slot].1[inside * 4..(inside + count) * 4];
                    T::extend_narrow(into, raw.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().expect("four bytes"))));
                    at += count;
                }
                // (after a failed read: not-a-number)
                T::extend_narrow(into, (at..e + n).map(|_| f32::NAN));
                return true;
            }
            _ => {}
        }
        (0..n as isize).all(|i| T::of(self.get(e.wrapping_add_signed(i * step))).map(|x| into.push(x)).is_some())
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

    /// Gives back the memory of the kept pieces, and the open file; the reader can go on.
    pub fn forget(&mut self) {
        self.file = None;
        for b in self.blocks.iter_mut().filter(|b| b.0 != usize::MAX) {
            *b = (usize::MAX, Vec::new());
        }
    }

    /// Whether every read so far succeeded: the first error, if one did not.
    pub fn check(&self) -> SplitResult<()> {
        self.error.clone().map_or(Ok(()), Err)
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

    #[test]
    fn a_new_file_of_numbers_is_written_read_and_removed_and_no_file_is_overwritten() {
        for dtype in [Format::F32, Format::F64] {
            let path = scratch(&format!("new-{}", dtype.bytes()));
            let mut file = NumbersFile::create(&path, dtype, 300_000).unwrap();
            assert_eq!(std::fs::metadata(&path).unwrap().len(), 300_000 * dtype.bytes());
            let x = values(100_000);
            // out of order, and a reader made before the numbers were written
            let (first, last) = (file.numbers(0, 100_000), file.numbers(200_000, 100_000));
            file.write(200_000, &x).unwrap();
            for (k, piece) in x.chunks(30_000).enumerate().rev() {
                file.write(k * 30_000, piece).unwrap();
            }
            assert!(first.to_vec().unwrap() == x && last.to_vec().unwrap() == x);
            assert!(file.numbers(100_000, 100_000).to_vec().unwrap().iter().all(|&v| v == 0.0));
            // a file that is there is not touched, by an error either
            let e = NumbersFile::create(&path, dtype, 1).unwrap_err();
            assert_eq!(e.code, ErrorCode::BadInput, "{e:?}");
            assert_eq!(first.to_vec().unwrap(), x);
            drop(file);
            assert!(!path.exists());
        }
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
            assert_eq!(stored.slice().unwrap(), held.slice().unwrap());
            assert_eq!((stored.stored_type(), held.stored_type()), (Some(dtype), None));
            let mut changed = stored.clone();
            changed.held_mut().unwrap()[0] = 7.0;
            assert_eq!((changed.held().unwrap()[0], stored.reader(0).get(0)), (7.0, held.held().unwrap()[0]));
            for cache in [0, 3 * BLOCK_BYTES, 1 << 30] {
                let (mut a, mut b) = (stored.reader(cache), held.reader(cache));
                assert!(a.blocks.len() * BLOCK_BYTES <= cache.max(BLOCK_BYTES));
                let by_columns = (0..cols).flat_map(|c| (0..rows).map(move |r| r * cols + c));
                let jumping = (0..5000).map(|k| k * 7919 % (rows * cols));
                for e in by_columns.chain(jumping) {
                    assert_eq!(a.get(e).to_bits(), b.get(e).to_bits());
                }
                a.forget();
                assert!(a.blocks.iter().all(|k| k.1.capacity() == 0));
                assert_eq!(a.get(5).to_bits(), b.get(5).to_bits());
                a.check().unwrap();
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
