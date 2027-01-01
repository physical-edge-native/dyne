//! Saved states of a long run on disk, to go on from after the whole process stopped (issue #572;
//! `docs/design/2027-01-01-parts-in-turns.md`).
//!
//! # A save
//!
//! A save is a folder `save-N` of the folder the user names, where `N` counts what is done (turns or steps). It holds the
//! run's files and `save.json`: what the run is ([`Identity`]), `N`, and the size and the checksum of every file. It is
//! written as `save-N.tmp`, forced to the disk, and then gets its name, which a file system does in one step; only then the
//! save before it is removed. So at every moment there is a whole save, if there ever was one: a process that is killed
//! while it writes leaves a `.tmp` folder, which the next one removes.
//!
//! The saves of a [`crate::heal`]-ing run are something else: they are in the memory of the devices that are left when one
//! is lost, and are gone when the process stops.
//!
//! # Which run a save belongs to
//!
//! A run goes on from a save only if its identity is the same: the hash of the plan, of the model's or problem's file and of
//! the inputs, and a checksum of the stored numbers. Otherwise, and for a damaged file, it stops with `E_BAD_INPUT`; it
//! does not begin again by itself, because that could throw away a night's work unnoticed.
//!
//! # How often
//!
//! [`Saves::due`]: after every `every` turns or steps if the user says so, else when the time since the last save is twenty
//! times what that save took, so that saving takes about a twentieth of the run.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::format;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::string::{String, ToString};
use std::time::{Duration, Instant};
use std::vec;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::plan::J;

/// The user's wish (`--save`, `--resume`, `--save-every`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveSettings {
    pub folder: PathBuf,
    /// Go on from the save in the folder (from the beginning if there is none). `false`: a folder with a save is refused.
    pub resume: bool,
    pub every: Option<u64>,
}

/// A checksum that tells accidental damage and mistaken files, not an attacker's; much faster than SHA-256, which would take
/// longer than writing the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checksum(u64);

impl Checksum {
    pub fn new() -> Checksum {
        Checksum(0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn word(&mut self, x: u64) {
        // (one multiplication by an odd number and a rotation: every bit of a word changes what comes after it)
        self.0 = (self.0 ^ x).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(31);
    }

    /// Adds bytes. The same bytes in other pieces give another checksum unless the pieces are multiples of eight bytes.
    pub fn update(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for w in &mut words {
            self.word(u64::from_le_bytes(w.try_into().expect("eight bytes")));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.word(u64::from_le_bytes(last) ^ (rest.len() as u64) << 56);
        }
    }

    pub fn finish(mut self) -> u64 {
        self.word(0x5A);
        self.0 ^ self.0 >> 29
    }
}

impl Default for Checksum {
    fn default() -> Self {
        Checksum::new()
    }
}

/// The checksum of a file's bytes.
#[cold]
pub fn checksum_of(path: &Path) -> SplitResult<u64> {
    let io = |e: std::io::Error| SplitError::io(path, &e);
    let mut file = File::open(path).map_err(io)?;
    let (mut sum, mut bytes) = (Checksum::new(), vec![0u8; 1 << 20]);
    loop {
        // (whole pieces, whatever one read gives)
        let mut have = 0;
        while have < bytes.len() {
            match file.read(&mut bytes[have..]).map_err(io)? {
                0 => break,
                n => have += n,
            }
        }
        sum.update(&bytes[..have]);
        if have < bytes.len() {
            return Ok(sum.finish());
        }
    }
}

/// Which run it is: names and hashes, in a fixed order.
pub type Identity = Vec<(&'static str, String)>;

/// One file of a save while it is written.
pub struct Part {
    path: PathBuf,
    file: std::io::BufWriter<File>,
    sum: Checksum,
    size: u64,
}

impl Part {
    /// Adds bytes, in pieces of a multiple of eight (the last may be any).
    pub fn write(&mut self, bytes: &[u8]) -> SplitResult<()> {
        self.sum.update(bytes);
        self.size += bytes.len() as u64;
        self.file.write_all(bytes).map_err(|e| SplitError::io(&self.path, &e))
    }

    /// Copies a file whole.
    #[cold]
    pub fn copy(&mut self, from: &Path) -> SplitResult<()> {
        let io = |e: std::io::Error| SplitError::io(from, &e);
        let mut file = File::open(from).map_err(io)?;
        let (mut left, mut bytes) = (file.metadata().map_err(io)?.len(), vec![0u8; 1 << 20]);
        while left > 0 {
            let n = left.min(bytes.len() as u64) as usize;
            file.read_exact(&mut bytes[..n]).map_err(io)?;
            self.write(&bytes[..n])?;
            left -= n as u64;
        }
        Ok(())
    }

    #[cold]
    pub fn numbers(&mut self, x: impl Iterator<Item = f64>) -> SplitResult<()> {
        let mut bytes = Vec::with_capacity(1 << 16);
        for v in x {
            bytes.extend_from_slice(&v.to_le_bytes());
            if bytes.len() == 1 << 16 {
                self.write(&bytes)?;
                bytes.clear();
            }
        }
        if bytes.is_empty() { Ok(()) } else { self.write(&bytes) }
    }
}

/// A save that was found.
pub struct Found {
    folder: PathBuf,
    /// How many turns or steps were done.
    pub done: u64,
    files: Vec<(String, u64, u64)>,
}

impl Found {
    /// The path of one of its files, which was read once and is as it was written. It stays until the next save is done.
    #[cold]
    pub fn checked(&self, name: &str) -> SplitResult<PathBuf> {
        let path = self.folder.join(name);
        let (_, size, sum) = self.files.iter().find(|f| f.0 == name).ok_or_else(|| SplitError::bad_input(path.display().to_string(), "the save is damaged: the file is not in its list"))?;
        let there = std::fs::metadata(&path).map_err(|e| SplitError::io(&path, &e))?.len();
        if there != *size || checksum_of(&path)? != *sum {
            return Err(SplitError::bad_input(path.display().to_string(), format!("the save is damaged: {there} bytes are not the {size} that were written, or not the same")));
        }
        Ok(path)
    }

    /// The bytes of one of its files, which must be as they were written.
    #[cold]
    pub fn read(&self, name: &str) -> SplitResult<Vec<u8>> {
        let path = self.folder.join(name);
        let damaged = |why: String| SplitError::bad_input(path.display().to_string(), format!("the save is damaged: {why}"));
        let (_, size, sum) = self.files.iter().find(|f| f.0 == name).ok_or_else(|| damaged("the file is not in its list".to_string()))?;
        let bytes = std::fs::read(&path).map_err(|e| SplitError::io(&path, &e))?;
        let mut found = Checksum::new();
        bytes.chunks(1 << 16).for_each(|c| found.update(c));
        if bytes.len() as u64 != *size || found.finish() != *sum {
            return Err(damaged(format!("{} bytes are not the {size} that were written, or not the same", bytes.len())));
        }
        Ok(bytes)
    }

    #[cold]
    pub fn numbers(&self, name: &str) -> SplitResult<Vec<f64>> {
        Ok(self.read(name)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes"))).collect())
    }
}

/// The folder of a run's saves.
pub struct Saves {
    folder: PathBuf,
    identity: Identity,
    every: Option<u64>,
    /// what was done at the last save, when it was finished, and how long it took
    last: (u64, Instant, Duration),
    /// how many saves were written, their time together and the bytes of the last one
    pub written: (u64, Duration, u64),
}

impl Saves {
    /// Opens the user's folder, and the save in it if the run is to go on. `unit`: what is counted, for messages.
    #[cold]
    pub fn open(settings: &SaveSettings, identity: Identity) -> SplitResult<(Saves, Option<Found>)> {
        let folder = &settings.folder;
        std::fs::create_dir_all(folder).map_err(|e| SplitError::io(folder, &e))?;
        let mut there: Vec<(u64, PathBuf)> = Vec::new();
        for entry in std::fs::read_dir(folder).map_err(|e| SplitError::io(folder, &e))? {
            let path = entry.map_err(|e| SplitError::io(folder, &e))?.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            let Some(number) = name.strip_prefix("save-") else { continue };
            if number.strip_suffix(".tmp").is_some_and(|n| n.parse::<u64>().is_ok()) {
                // (left by a process that stopped while it wrote it)
                std::fs::remove_dir_all(&path).map_err(|e| SplitError::io(&path, &e))?;
            } else if let Ok(n) = number.parse() {
                there.push((n, path));
            }
        }
        there.sort();
        let mut done = 0;
        let found = match there.pop() {
            Some((_, path)) if !settings.resume => {
                return Err(SplitError::bad_input("--save", format!("{} holds the save of a run: give --resume to go on from it, or another folder", path.display())));
            }
            Some((n, path)) => {
                let f = read_list(&path, n, &identity)?;
                done = n;
                Some(f)
            }
            None => None,
        };
        // (a process that stopped between giving a save its name and removing the one before left both)
        for (_, path) in there {
            std::fs::remove_dir_all(&path).map_err(|e| SplitError::io(&path, &e))?;
        }
        Ok((Saves { folder: folder.clone(), identity, every: settings.every, last: (done, Instant::now(), Duration::ZERO), written: (0, Duration::ZERO, 0) }, found))
    }

    /// Whether to save now that `done` turns or steps are done.
    #[cold]
    pub fn due(&self, done: u64) -> bool {
        match self.every {
            Some(n) => done >= self.last.0 + n,
            None => done > self.last.0 && self.last.1.elapsed() >= self.last.2 * 20,
        }
    }

    /// How many more turns or steps to compute before asking [`Saves::due`] again, for a run that has to stop its devices for
    /// a save, when the last `n` took `time`.
    #[cold]
    pub fn until_due(&self, done: u64, n: u64, time: Duration) -> u64 {
        match self.every {
            Some(every) => (self.last.0 + every).saturating_sub(done).max(1),
            None => {
                let left = (self.last.2 * 20).saturating_sub(self.last.1.elapsed());
                let each = time.as_secs_f64() / n.max(1) as f64;
                if each > 0.0 { ((left.as_secs_f64() / each).ceil() as u64).max(1) } else { 1 }
            }
        }
    }

    /// Saves: `write` makes the files, each with the function it is given.
    #[cold]
    pub fn save(&mut self, done: u64, write: impl FnOnce(&mut dyn FnMut(&str, &mut dyn FnMut(&mut Part) -> SplitResult<()>) -> SplitResult<()>) -> SplitResult<()>) -> SplitResult<()> {
        let started = Instant::now();
        let to = self.folder.join(format!("save-{done}"));
        let tmp = self.folder.join(format!("save-{done}.tmp"));
        std::fs::create_dir(&tmp).map_err(|e| SplitError::io(&tmp, &e))?;
        let mut files: Vec<(String, u64, u64)> = Vec::new();
        write(&mut |name, fill| {
            let path = tmp.join(name);
            let file = File::create(&path).map_err(|e| SplitError::io(&path, &e))?;
            let mut part = Part { path: path.clone(), file: std::io::BufWriter::with_capacity(1 << 20, file), sum: Checksum::new(), size: 0 };
            fill(&mut part)?;
            let io = |e: std::io::Error| SplitError::io(&path, &e);
            part.file.flush().map_err(io)?;
            part.file.get_ref().sync_all().map_err(io)?;
            files.push((name.to_string(), part.size, part.sum.finish()));
            Ok(())
        })?;
        let n = |x: u64| J::Num(x as u128);
        let list = files.iter().map(|(name, size, sum)| J::Obj(vec![("name", J::Str(name.clone())), ("bytes", n(*size)), ("checksum", J::Str(format!("{sum:016x}")))])).collect();
        let text = J::Obj(vec![("version", n(1)), ("run", J::Obj(self.identity.iter().map(|(k, v)| (*k, J::Str(v.clone()))).collect())), ("done", n(done)), ("files", J::Arr(list))]).text() + "\n";
        let path = tmp.join("save.json");
        let io = |e: std::io::Error| SplitError::io(&path, &e);
        let mut file = File::create(&path).map_err(io)?;
        file.write_all(text.as_bytes()).and_then(|()| file.sync_all()).map_err(io)?;
        drop(file);
        sync_folder(&tmp);
        std::fs::rename(&tmp, &to).map_err(|e| SplitError::io(&to, &e))?;
        sync_folder(&self.folder);
        let before = self.folder.join(format!("save-{}", self.last.0));
        if self.last.0 != done && before.exists() {
            std::fs::remove_dir_all(&before).map_err(|e| SplitError::io(&before, &e))?;
        }
        let took = started.elapsed();
        self.last = (done, Instant::now(), took);
        self.written = (self.written.0 + 1, self.written.1 + took, files.iter().map(|f| f.1).sum());
        Ok(())
    }

    /// What saving took, for the report of a run.
    #[cold]
    pub fn text(&self) -> String {
        match self.written {
            (0, _, _) => "no state was saved: the run ended before the first save was due\n".to_string(),
            (n, time, bytes) => format!("the state was saved {n} times in {}, {} together; the last save has {bytes} bytes\n", self.folder.display(), crate::schedule::seconds(time.as_secs_f64())),
        }
    }
}

/// Forces a folder's list of names to the disk, where the system can do that (not on Windows).
fn sync_folder(path: &Path) {
    if let Ok(f) = File::open(path) {
        let _ = f.sync_all();
    }
}

#[cold]
fn read_list(folder: &Path, done: u64, identity: &Identity) -> SplitResult<Found> {
    let path = folder.join("save.json");
    let damaged = || SplitError::bad_input(path.display().to_string(), "the save is damaged: this is not the list of its files");
    let text = std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?;
    let v = crate::json::parse(&text).map_err(|_| damaged())?;
    if v.get("version").and_then(Value::as_u64) != Some(1) || v.get("done").and_then(Value::as_u64) != Some(done) {
        return Err(damaged());
    }
    let run = v.get("run").ok_or_else(damaged)?;
    for (key, value) in identity {
        if run.get(key).and_then(Value::as_str) != Some(value) {
            return Err(SplitError::bad_input("--resume", format!("the save in {} is of another run: its {key} is not the same", folder.display())));
        }
    }
    let files: Option<Vec<(String, u64, u64)>> = v.get("files").and_then(Value::as_arr).ok_or_else(damaged)?.iter().map(|f| Some((f.get("name")?.as_str()?.to_string(), f.get("bytes")?.as_u64()?, u64::from_str_radix(f.get("checksum")?.as_str()?, 16).ok()?))).collect();
    Ok(Found { folder: folder.to_path_buf(), done, files: files.ok_or_else(damaged)? })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("dyne-saves-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn write(saves: &mut Saves, done: u64, x: &[f64]) {
        saves.save(done, |file| file("numbers", &mut |p| p.numbers(x.iter().copied()))).unwrap();
    }

    #[test]
    fn the_last_save_is_found_and_one_that_was_not_finished_is_not() {
        let dir = folder("last");
        let settings = SaveSettings { folder: dir.clone(), resume: true, every: Some(2) };
        let identity: Identity = vec![("plan", "a".to_string())];
        let (mut saves, found) = Saves::open(&settings, identity.clone()).unwrap();
        assert!(found.is_none() && !saves.due(1) && saves.due(2));
        write(&mut saves, 2, &[1.0]);
        write(&mut saves, 4, &[f64::NAN, -0.0]);
        // a process that was killed while it wrote the next one
        std::fs::create_dir(dir.join("save-6.tmp")).unwrap();
        std::fs::write(dir.join("save-6.tmp/numbers"), b"half").unwrap();
        let (_, found) = Saves::open(&settings, identity.clone()).unwrap();
        let found = found.unwrap();
        assert_eq!(found.done, 4);
        assert_eq!(found.numbers("numbers").unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [f64::NAN.to_bits(), (-0.0f64).to_bits()]);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "the one before and the unfinished one are gone");
        // another run, and a folder that is not to be gone on from
        assert!(Saves::open(&settings, vec![("plan", "b".to_string())]).err().unwrap().message.contains("another run"));
        assert!(Saves::open(&SaveSettings { resume: false, ..settings.clone() }, identity.clone()).err().unwrap().message.contains("--resume"));
        // one changed byte
        let file = dir.join("save-4/numbers");
        let mut bytes = std::fs::read(&file).unwrap();
        bytes[3] ^= 1;
        std::fs::write(&file, bytes).unwrap();
        let (_, found) = Saves::open(&settings, identity).unwrap();
        assert!(found.unwrap().read("numbers").unwrap_err().message.contains("damaged"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_checksum_sees_every_bit_and_the_length() {
        let of = |b: &[u8]| {
            let mut c = Checksum::new();
            c.update(b);
            c.finish()
        };
        let bytes: Vec<u8> = (0..43).collect();
        for i in 0..bytes.len() * 8 {
            let mut other = bytes.clone();
            other[i / 8] ^= 1 << (i % 8);
            assert_ne!(of(&bytes), of(&other), "bit {i}");
        }
        assert_ne!(of(&[0; 8]), of(&[0; 16]));
        assert_ne!(of(&[0; 3]), of(&[0; 4]));
    }
}
