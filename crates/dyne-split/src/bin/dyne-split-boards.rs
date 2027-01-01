//! `dyne-split-boards`: the message of every board of a plan, and the checksum it must report (issue #573).
//!
//!     dyne-split-boards out/ --addresses boards.txt [--steps N] [--gen G] -o messages/
//!
//! `out/` is a directory of `dyne partition` whose parts are all on microcontrollers; `boards.txt` has a line per
//! device of the map: its name and `ip:port`. For every part it writes `part-NNNN.json`, the message for
//! `dyne/cfg/<board>`, and one table `expected.json` with the part, the device, the file to send to the board and the
//! CRC-32. The values behind the CRC-32 come from the run on the PC, compared with one device bit for bit.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::PathBuf;

use dyne_split::error::SplitError;
use dyne_split::part_boards::{part_boards, read_addresses};

fn run(args: &[String]) -> Result<String, SplitError> {
    let bad = |what: &str, why: &str| SplitError::bad_input(what, why);
    let (mut dir, mut addresses, mut out, mut steps, mut generation) = (None, None, None, None, 1u32);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or_else(|| bad(a, "a value is missing"));
        match a.as_str() {
            "--addresses" => addresses = Some(PathBuf::from(value()?)),
            "--steps" => steps = Some(value()?.parse().map_err(|_| bad(a, "not a number of steps"))?),
            "--gen" => generation = value()?.parse().map_err(|_| bad(a, "not a whole number"))?,
            "-o" => out = Some(PathBuf::from(value()?)),
            _ if dir.is_none() && !a.starts_with('-') => dir = Some(PathBuf::from(a)),
            _ => return Err(bad(a, "usage: dyne-split-boards out/ --addresses boards.txt [--steps N] [--gen G] -o messages/")),
        }
    }
    let dir = dir.ok_or_else(|| bad("arguments", "the plan's directory is missing"))?;
    let addresses = addresses.ok_or_else(|| bad("--addresses", "missing"))?;
    let out = out.ok_or_else(|| bad("-o", "missing"))?;
    let text = std::fs::read_to_string(&addresses).map_err(|e| SplitError::io(&addresses, &e))?;
    let boards = part_boards(&dir, &read_addresses(&text)?, steps, generation)?;
    std::fs::create_dir_all(&out).map_err(|e| SplitError::io(&out, &e))?;
    let write = |name: String, text: String| std::fs::write(out.join(&name), text).map_err(|e| SplitError::io(&out.join(&name), &e));
    let (mut table, mut said) = (Vec::new(), String::new());
    for b in &boards {
        write(format!("part-{:04}.json", b.part), b.message.clone())?;
        table.push(format!("{{\"part\":{},\"device\":\"{}\",\"file\":\"{}\",\"crc32\":\"0x{:08X}\"}}", b.part, b.device, b.file, b.expected_crc32));
        said += &format!("part {} on {}: send {} to the board, it must report 0x{:08X}\n", b.part, b.device, b.file, b.expected_crc32);
    }
    write("expected.json".to_string(), format!("[{}]\n", table.join(",")))?;
    Ok(said)
}

fn main() {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(text) => print!("{text}"),
        Err(e) => e.exit(),
    }
}
