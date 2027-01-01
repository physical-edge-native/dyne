//! What each microcontroller needs to run its part of a plan on the firmware `node-esp32`, and what it must report
//! (issue #573).
//!
//! The configuration of a part is in the part's own file ([`crate::part_module`]), and the firmware reads it there. What
//! the file cannot know is which board has which address and how many steps to run. [`part_boards`] writes that as one
//! short message per board, from the plan's directory:
//!
//! ```text
//! {"gen":1,"cluster":{"steps":40,"step_period_ms":0},"node":{"idx":P},
//!  "part":{"crc32":C,"peers":[{"part":Q,"peer":"192.168.50.31:4210"}]},"mode":{"field_every":0,"rt_every":100}}
//! ```
//!
//! `C` is the CRC-32 of the configuration in the part's file: a board that holds another part, or a part of another plan,
//! refuses the message. The expected result is the CRC-32 of the part's values at the end, from `dyne run` of the same
//! directory, which is compared with the run on one device first. So a board that reports it has the bits of one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::path::Path;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::board::crc32;
use crate::commands::{run_verified, RunSettings};
use crate::error::SplitError;
use crate::part_module::{read_part_module, section_of};
use crate::plan::PartitionPlan;

/// One board's part of a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartBoard {
    pub part: usize,
    /// The device of the plan's device map.
    pub device: String,
    /// The part's file, relative to the plan's directory.
    pub file: String,
    /// The message for `dyne/cfg/<board>`.
    pub message: String,
    /// The CRC-32 the board must report at the end (`"crc32"` in its status).
    pub expected_crc32: u32,
}

/// Reads the boards' addresses: one line per device, its name in the device map and `ip:port`; `#` starts a comment.
pub fn read_addresses(text: &str) -> Result<BTreeMap<String, String>, SplitError> {
    let mut out = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let bad = |why: &str| SplitError::bad_input(format!("addresses, line {}", n + 1), why);
        let words: Vec<&str> = line.split_whitespace().collect();
        let [device, address] = words[..] else { return Err(bad("expected a device and its address, ip:port")) };
        if address.parse::<std::net::SocketAddrV4>().is_err() {
            return Err(bad("the address is not an IPv4 address with a port"));
        }
        if out.insert(device.to_string(), address.to_string()).is_some() {
            return Err(bad("this device has an address already"));
        }
    }
    Ok(out)
}

/// The messages and expected results of every part of the plan in `dir` for `steps` steps (`None`: the problem's).
/// `generation` is the number the boards repeat in their answer.
///
/// `E_MODE_UNSUPPORTED` for a plan that does not run in the synchronous mode or has a part without a file of its own;
/// `E_BAD_INPUT` when a board has no address; the errors of `dyne run` otherwise.
pub fn part_boards(dir: &Path, addresses: &BTreeMap<String, String>, steps: Option<u64>, generation: u32) -> Result<Vec<PartBoard>, SplitError> {
    let path = dir.join("plan.json");
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?)?;
    if plan.mode != "exact" {
        return Err(SplitError::mode_unsupported(&plan.mode, "the firmware runs the parts of a plan in the synchronous mode only"));
    }
    let run = run_verified(dir, &RunSettings { steps, verify_single: true, ..RunSettings::default() })?;
    if run.equal_to_single != Some(true) {
        return Err(SplitError::plan_invalid("REQ-MAP-3", "parts", "the split run does not have the values of the run on one device"));
    }
    if run.steps == 0 || run.steps > u64::from(u32::MAX) {
        return Err(SplitError::bad_input("steps", "the firmware counts steps from 1 to 4294967295"));
    }
    let units: usize = plan.parts.iter().flat_map(|p| &p.units).map(|(a, b)| (b - a + 1) as usize).sum();
    let per_unit = run.values.len() / units.max(1);
    let address = |part: usize| -> Result<&String, SplitError> {
        let device = &plan.parts[part].device;
        addresses.get(device).ok_or_else(|| SplitError::bad_input("addresses", format!("the device {device} (part {part}) has none")))
    };
    let mut out = Vec::with_capacity(plan.parts.len());
    for (i, part) in plan.parts.iter().enumerate() {
        let Some(file) = part.artifact.as_ref().filter(|a| a.ends_with(".wasm")) else {
            return Err(SplitError::mode_unsupported("exact", format!("part {i} on {} has no file for a microcontroller", part.device)));
        };
        address(i)?;
        let path = dir.join(file);
        let bytes = std::fs::read(&path).map_err(|e| SplitError::io(&path, &e))?;
        let config = read_part_module(&bytes)?;
        let mut peers = Vec::with_capacity(config.links.len());
        for &(_, other) in &config.links {
            peers.push(format!("{{\"part\":{other},\"peer\":\"{}\"}}", address(other)?));
        }
        let values: Vec<f64> = config.own.iter().flat_map(|&v| run.values[v * per_unit..(v + 1) * per_unit].iter().copied()).collect();
        out.push(PartBoard {
            part: i,
            device: part.device.clone(),
            file: file.clone(),
            message: format!(
                "{{\"gen\":{generation},\"cluster\":{{\"steps\":{},\"step_period_ms\":0}},\"node\":{{\"idx\":{i}}},\"part\":{{\"crc32\":{},\"peers\":[{}]}},\"mode\":{{\"field_every\":0,\"rt_every\":100}}}}",
                run.steps,
                dyne_wire::envelope::crc32(section_of(&bytes)?),
                peers.join(",")
            ),
            expected_crc32: crc32(&values),
        });
    }
    Ok(out)
}
