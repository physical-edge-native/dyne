//! `dyne-split-boards`: what every board of a plan needs to run its part, and the checksum it must report (issues #573 and
//! #574).
//!
//!     dyne-split-boards out/ --addresses boards.txt [--steps N] [--gen G] -o messages/
//!     dyne-split-boards out/ --addresses boards.txt [--steps N] [--input-seed S | --inputs FOLDER] --join global|DEVICE
//!
//!     dyne-split-boards --as-board part.wasm message.json PORT
//!     dyne-split-boards --untrained NXxNY,VALUES,WIDTH device.yaml out/
//!
//! `out/` is a directory of `dyne partition`; `boards.txt` has a line per device of the map: its name and `ip:port`.
//!
//! **A physics problem** whose parts are all on microcontrollers: for every part it writes `part-NNNN.json`, the message for
//! `dyne/cfg/<board>`, and one table `expected.json` with the part, the device, the file to send to the board and the
//! CRC-32.
//!
//! **A converted model** (`--ai-mode structure-native`): it writes the parts' files too, `parts/part-NNNN.wasm` in the same
//! folder, because they contain the input (`--input-seed` or `--inputs`, as for `dyne run`). `boards.txt` needs a line
//! `global ip:port` for the global model. With `--join` this computer takes part in the boards' run, as the global model or as the
//! small model of a device that is not a board. Start it before or after the boards: everyone waits for everyone.
//!
//! **A Poisson problem**: the same as for a converted model, with its global component in the place of the global model. The
//! input is the problem's.
//!
//! **`--as-board`** runs one part's file here as a board would, for practising without boards, and prints the checksum.
//!
//! **`--untrained`** writes the directory of a converted model of a given size whose weights mean nothing, to measure what such a
//! model costs on boards: NX by NY places, VALUES numbers in and out of each, small models of width WIDTH.
//!
//! The values behind the CRC-32 are those of the run on one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::PathBuf;

use dyne_split::board::crc32;
use dyne_split::commands::RunSettings;
use dyne_split::error::SplitError;
use dyne_split::part_boards::{join, part_boards, poisson_run, read_addresses, run_as_board, small_model_boards, PartBoard, GLOBAL};
use dyne_split::peer::Waits;
use dyne_split::problem_file::read_file;

const USAGE: &str = "usage: dyne-split-boards out/ --addresses boards.txt [--steps N] [--gen G] [--input-seed S | --inputs FOLDER] (-o messages/ | --join global|DEVICE)";

fn run(args: &[String]) -> Result<String, SplitError> {
    let bad = |what: &str, why: &str| SplitError::bad_input(what, why);
    if let [first, file, message, port] = args {
        if first == "--as-board" {
            let read = |p: &String| std::fs::read(p).map_err(|e| SplitError::io(std::path::Path::new(p), &e));
            let message = String::from_utf8(read(message)?).map_err(|_| bad("message", "not UTF-8 text"))?;
            let done = run_as_board(&read(file)?, &message, port.parse().map_err(|_| bad(port, "not a port"))?, &Waits::default())?;
            return Ok(format!("{{\"crc32\":\"0x{:08X}\",\"sent\":{},\"resend\":{}}}\n", crc32(&done.values), done.traffic.sent, done.traffic.resent));
        }
    }
    if let [first, size, devices, out] = args {
        if first == "--untrained" {
            let numbers: Option<Vec<usize>> = size.split(['x', ',']).map(|n| n.parse().ok()).collect();
            let Some([nx, ny, values, width]) = numbers.as_deref() else { return Err(bad(size, "expected NXxNY,VALUES,WIDTH")) };
            let path = std::path::Path::new(devices);
            let map = dyne_split::device_map::DeviceMapInput::from_yaml(&std::fs::read_to_string(path).map_err(|e| SplitError::io(path, &e))?)?;
            dyne_split::sn::command::write_files(std::path::Path::new(out), &map, &dyne_split::sn::boards::untrained([*nx, *ny], *values, *width, &map)?, &[])?;
            return Ok(format!("a model of {nx} x {ny} places with untrained weights: for measuring, its outputs mean nothing\n"));
        }
    }
    let (mut dir, mut addresses, mut out, mut who, mut generation) = (None, None, None, None, 1u32);
    let mut settings = RunSettings::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or_else(|| bad(a, "a value is missing"));
        match a.as_str() {
            "--addresses" => addresses = Some(PathBuf::from(value()?)),
            "--steps" => settings.steps = Some(value()?.parse().map_err(|_| bad(a, "not a number of steps"))?),
            "--gen" => generation = value()?.parse().map_err(|_| bad(a, "not a whole number"))?,
            "--input-seed" => settings.input_seed = value()?.parse().map_err(|_| bad(a, "not a whole number"))?,
            "--inputs" => settings.inputs = Some(PathBuf::from(value()?)),
            "--join" => who = Some(value()?.clone()),
            "-o" => out = Some(PathBuf::from(value()?)),
            _ if dir.is_none() && !a.starts_with('-') => dir = Some(PathBuf::from(a)),
            _ => return Err(bad(a, USAGE)),
        }
    }
    let (Some(dir), Some(addresses)) = (dir, addresses) else { return Err(bad("arguments", USAGE)) };
    let text = std::fs::read_to_string(&addresses).map_err(|e| SplitError::io(&addresses, &e))?;
    let addresses = read_addresses(&text)?;
    let problem = dir.join("problem.toml");
    let models = if dyne_split::sn::run::is_converted(&dir) {
        Some(small_model_boards(&dir, &addresses, &settings, generation)?)
    } else if problem.exists() && read_file(&problem).map_err(SplitError::from)?.kind == "poisson" {
        if settings.steps.is_some() {
            return Err(bad("--steps", "a Poisson problem is solved once, by as many iterations as it needs"));
        }
        Some(poisson_run(&dir, &addresses, generation)?)
    } else {
        None
    };
    if let Some(who) = who {
        let models = models.ok_or_else(|| bad("--join", "only a converted model and a Poisson problem have devices that are not boards"))?;
        let part = if who == GLOBAL { None } else { Some(models.boards.iter().find(|b| b.device == who).map(|b| b.part).ok_or_else(|| bad("--join", "no part is on this device"))?) };
        // (the plan is read and the files are made: from here on this computer answers at once)
        println!("ready to take part as {who}");
        let joined = join(&models, part, &Waits::default())?;
        let t = joined.traffic;
        let mut said = format!("took part as {who} in {} uses of the model (or iterations of the solve): {} messages, {} bytes, {} sent again\n", models.uses, t.sent, t.sent_bytes, t.resent);
        match part {
            Some(p) => said += &format!("part {p}: 0x{:08X}, expected 0x{:08X}\n", crc32(&joined.values), models.boards[p].expected_crc32),
            None if !joined.values.is_empty() => said += &format!("outputs without a place: {:?}\n", joined.values),
            None => {}
        }
        return Ok(said);
    }
    let out = out.ok_or_else(|| bad("arguments", USAGE))?;
    let boards: Vec<PartBoard> = match &models {
        Some(m) => m.boards.clone(),
        None => part_boards(&dir, &addresses, settings.steps, generation)?,
    };
    std::fs::create_dir_all(out.join("parts")).map_err(|e| SplitError::io(&out, &e))?;
    let write = |name: String, bytes: &[u8]| std::fs::write(out.join(&name), bytes).map_err(|e| SplitError::io(&out.join(&name), &e));
    for m in models.iter().flat_map(|m| &m.models.modules) {
        write(m.path.clone(), &m.bytes)?;
    }
    if models.is_none() {
        std::fs::remove_dir(out.join("parts")).ok(); // (only an empty one)
    }
    let (mut table, mut said) = (Vec::new(), String::new());
    for b in &boards {
        write(format!("part-{:04}.json", b.part), b.message.as_bytes())?;
        table.push(format!("{{\"part\":{},\"device\":\"{}\",\"file\":\"{}\",\"crc32\":\"0x{:08X}\"}}", b.part, b.device, b.file, b.expected_crc32));
        said += &if b.on_board {
            format!("part {} on {}: send {} to the board, it must report 0x{:08X}\n", b.part, b.device, b.file, b.expected_crc32)
        } else {
            format!("part {} on {}: run this command there with --join {} instead of -o, it must report 0x{:08X}\n", b.part, b.device, b.device, b.expected_crc32)
        };
    }
    write("expected.json".to_string(), format!("[{}]\n", table.join(",")).as_bytes())?;
    if models.is_some_and(|m| m.models.global_node().is_some()) {
        said += "the global model takes part from this computer: the same command with --join global instead of -o\n";
    }
    Ok(said)
}

fn main() {
    match run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        Ok(text) => print!("{text}"),
        Err(e) => e.exit(),
    }
}
