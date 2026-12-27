//! `dyne-resource device.yaml -o resource.yaml`: fills the blanks of a device map and writes the canonical
//! `resource.yaml` (the command `dyne resource` of issue #561, as its own small binary until the commands are
//! unified). All the work is in `dyne_split::resource`.
//!
//! On failure: one line of JSON `{"code":…,"message":…,"details":{…}}` on the standard error output, exit status
//! 1, and no output file.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::path::PathBuf;
use std::process::ExitCode;

use dyne_split::error::SplitError;
use dyne_split::resource::write_resource_file;

fn run() -> Result<(), SplitError> {
    let (mut input, mut out): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-o" | "--output" => match args.next() {
                Some(p) => out = Some(p.into()),
                None => return Err(SplitError::bad_input("-o", "expected a file name after -o")),
            },
            "-h" | "--help" => {
                println!("usage: dyne-resource <device.yaml> -o <resource.yaml>");
                return Ok(());
            }
            _ if a.starts_with('-') => return Err(SplitError::bad_input(a.as_str(), "unknown option (usage: dyne-resource <device.yaml> -o <resource.yaml>)")),
            _ if input.is_none() => input = Some(a.into()),
            _ => return Err(SplitError::bad_input(a.as_str(), "more than one device map was given")),
        }
    }
    let input = input.ok_or_else(SplitError::no_device_map)?;
    let out = out.ok_or_else(|| SplitError::bad_input("-o", "the output file is required (-o resource.yaml)"))?;
    write_resource_file(&input, &out).map(|_| ())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            e.report();
            ExitCode::from(dyne_split::error::EXIT_FAILURE as u8)
        }
    }
}
