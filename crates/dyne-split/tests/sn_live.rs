//! A converted model that keeps running while its devices change (`dyne_split::sn::live`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::PathBuf;

use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::rational::Rational;
use dyne_split::resource::Resource;
use dyne_split::sn::live::Live;
use dyne_split::sn::{self, Converted, Data, Distribution, LinearModel, Original, Places, Settings};

/// Four computers in a row, each wired to the next; `memory` of the last one but one in bytes.
fn row(memory: u64) -> DeviceMapInput {
    let mut yaml = "version: 1\nnetworks:\n".to_string();
    (0..3).for_each(|k| yaml += &format!("  - id: w{k}\n    kind: wired\n    devices: [d{k}, d{}]\n", k + 1));
    yaml += "devices:\n";
    (0..4).for_each(|k| yaml += &format!("  - id: d{k}\n    class: cpu\n{}", if k == 2 { format!("    memory_bytes: {memory}\n") } else { String::new() }));
    DeviceMapInput::from_yaml(&yaml).unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-live-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// A heat-like step on a line of `n` places with a source at its start, converted for `devices`.
fn line(n: usize, devices: &DeviceMapInput, more: Settings) -> Converted {
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().map(|j| (j, if i == j { 0.5 } else { 0.24 })).collect()).collect();
    let step = LinearModel { format: Format::F64, inputs: n, rows, constant: (0..n).map(|i| if i == 0 { 0.1 } else { 0.0 }).collect() };
    let s = Settings { recurrent: true, allow_unverified: true, metric_threshold: None, data: Data::generated(4, 16, Distribution::Uniform), ..more };
    sn::convert(&Original::Linear(step), &Places::sequence(n).unwrap(), devices, &s).unwrap()
}

/// The conversion's output directory, with the graph the command writes.
fn written(name: &str, c: &Converted) -> PathBuf {
    let dir = scratch(name);
    c.write(&dir).unwrap();
    std::fs::write(dir.join("graph.dcg"), dyne_split::dcg::to_text(&c.coupling)).unwrap();
    dir
}

fn start(n: usize) -> Vec<f64> {
    (0..n).map(|k| ((k * 5 % 7) as f64 - 3.0) / 3.0).collect()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn weights(c: &Converted) -> Vec<(String, String)> {
    c.artifacts.iter().filter(|(name, _)| name.ends_with(".weights.json") || name == "global.json").cloned().collect()
}

#[test]
fn a_directory_read_back_is_the_conversion_that_was_written() {
    let devices = row(1 << 30);
    for (name, more) in [
        ("shared", Settings::default()),
        ("per-place", Settings { share_weights: Some(false), ..Settings::default() }),
        ("trained", Settings { direct_conversion: false, max_steps: 5, hidden: 4, batch: 3, ..Settings::default() }),
        ("two-hops", Settings { halo: 2, ..Settings::default() }),
    ] {
        let c = line(16, &devices, more);
        let mut live = Live::from_dir(&written(name, &c)).unwrap();
        assert_eq!(live.converted().model.neighbors, c.model.neighbors, "{name}");
        assert_eq!(live.converted().model.outside, c.model.outside, "{name}");
        // a link that is lost and comes back: two revisions on, the plan is the first one again
        let mut resource = devices.resource().unwrap();
        for strength in [Rational::ZERO, Rational::ONE] {
            assert!(resource.set_observed_strength("w1", strength).unwrap());
            assert!(live.revise(&resource, &[]).unwrap().is_some());
        }
        let now = live.converted();
        assert_eq!(weights(now), weights(&c), "{name}");
        let mut plan = now.plan.clone();
        plan.input.devices_sha256.clone_from(&c.plan.input.devices_sha256);
        assert_eq!(plan, c.plan, "{name}");
        assert_eq!(plan.guarantees.task_metric.as_ref().unwrap().batch, (name == "trained").then_some(3));
    }
}

#[test]
fn a_lost_link_changes_the_neighbours_between_two_steps_and_nothing_else() {
    let devices = row(1 << 30);
    let c = line(16, &devices, Settings::default());
    let mut live = Live::from_dir(&written("link", &c)).unwrap();
    assert_eq!(live.step().unwrap_err().code.as_str(), "E_BAD_INPUT");
    live.set_state(start(16)).unwrap();
    for _ in 0..3 {
        live.step().unwrap();
    }
    let undisturbed = live.clone();
    let state = live.state().unwrap().to_vec();
    let mut resource = devices.resource().unwrap();
    // the same revision: nothing is decided, and nothing may be moved
    assert_eq!(live.revise(&resource, &[]).unwrap(), None);
    assert_eq!(live.revise(&resource, &[(0, "d1".to_string())]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    resource.set_observed_strength("w1", Rational::ZERO).unwrap();
    let revised = live.revise(&resource, &[]).unwrap().unwrap();
    assert_eq!((revised.revision, revised.joined.len(), revised.parted.len(), revised.moved.len()), (resource.revision, 0, 1, 0));
    // the global model stays where it is and reaches the two parts on its side of the cut
    assert_eq!(revised.degraded.len(), 2);
    assert_eq!(revised.warnings[0].code.as_str(), "W_DEGRADED");
    assert_eq!(bits(live.state().unwrap()), bits(&state));
    assert_eq!(weights(live.converted()), weights(&c));
    // it runs on, split as on one device, without the pair that was parted
    for _ in 0..2 {
        let single = live.run_single(live.state().unwrap()).unwrap();
        let out = live.step().unwrap();
        assert_eq!(bits(&out.outputs), bits(&single));
        assert!(out.exchanged.iter().all(|&(a, b, _)| !revised.parted.contains(&(a.min(b), a.max(b)))));
        assert_eq!(out.summaries, 2);
    }
    // and is another result than with the link
    let mut other = undisturbed.clone();
    other.step().unwrap();
    other.step().unwrap();
    assert_ne!(bits(live.state().unwrap()), bits(other.state().unwrap()));
    // the link comes back: from the same state the same bits as if nothing had been
    resource.set_observed_strength("w1", Rational::ONE).unwrap();
    let back = live.revise(&resource, &[]).unwrap().unwrap();
    assert_eq!((back.joined.clone(), back.degraded.len(), back.warnings.len()), (revised.parted.clone(), 0, 0));
    live.set_state(state).unwrap();
    live.step().unwrap();
    live.step().unwrap();
    assert_eq!(bits(live.state().unwrap()), bits(other.state().unwrap()));
}

#[test]
fn a_part_of_a_lost_device_goes_on_with_its_weights_on_another() {
    let devices = row(1 << 30);
    let c = line(16, &devices, Settings::default());
    let last = c.plan.parts.iter().find(|p| p.device == "d3").unwrap().id;
    let mut live = Live::from_dir(&written("device", &c)).unwrap();
    live.set_state(start(16)).unwrap();
    live.step().unwrap();
    let mut undisturbed = live.clone();
    let mut resource = devices.resource().unwrap();
    resource.set_alive("d3", false).unwrap();
    // a wrong or missing answer to the question who takes over leaves the model as it was
    for moves in [vec![], vec![(last, "d9".to_string())], vec![(7, "d2".to_string())], vec![(last, "d3".to_string())]] {
        assert_eq!(live.revise(&resource, &moves).unwrap_err().code.as_str(), "E_BAD_INPUT", "{moves:?}");
        assert_eq!(live.plan(), &c.plan);
    }
    let revised = live.revise(&resource, &[(last, "d2".to_string())]).unwrap().unwrap();
    assert_eq!(revised.moved, [(last, "d3".to_string(), "d2".to_string())]);
    assert_eq!((revised.joined.len(), revised.parted.len(), revised.degraded.len()), (0, 0, 0));
    let plan = live.plan();
    assert_eq!(plan.parts[last].device, "d2");
    assert!(plan.interfaces.iter().all(|i| !i.link.contains(&"d3".to_string())) && plan.global.as_ref().unwrap().device != "d3");
// nothing goes over the wire to the lost device, and what the two parts on one device exchange is no traffic
    assert!(plan.traffic.networks.iter().any(|(id, r)| id == "w2" && r.interface.is_zero() && r.summary.is_zero()));
    assert!(plan.traffic.total.interface < c.plan.traffic.total.interface);
    assert_eq!(weights(live.converted()), weights(&c));
    // every neighbour is still there, so it gives the bits it would have given
    for _ in 0..3 {
        live.step().unwrap();
        undisturbed.step().unwrap();
    }
    assert_eq!(bits(live.state().unwrap()), bits(undisturbed.state().unwrap()));
}

#[test]
fn a_device_takes_no_more_than_its_memory() {
    let plenty = line(16, &row(1 << 30), Settings::default());
    let most = plenty.plan.parts.iter().map(|p| p.memory_bytes).max().unwrap();
    let devices = row(most * 3 / 2);
    let c = line(16, &devices, Settings::default());
    let mut live = Live::from_dir(&written("memory", &c)).unwrap();
    let mut resource: Resource = devices.resource().unwrap();
    resource.set_alive("d3", false).unwrap();
    let last = c.plan.parts.iter().find(|p| p.device == "d3").unwrap().id;
    assert_eq!(live.revise(&resource, &[(last, "d2".to_string())]).unwrap_err().code.as_str(), "E_INFEASIBLE_MEMORY");
    assert_eq!(live.plan(), &c.plan);
    assert!(live.revise(&resource, &[(last, "d1".to_string())]).unwrap().is_some());
}
