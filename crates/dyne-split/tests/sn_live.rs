//! A converted model that keeps running while its devices change (`dyne_split::sn::live`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

#[allow(dead_code)]
mod common;

use std::path::PathBuf;

use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::rational::Rational;
use dyne_split::resource::Resource;
use dyne_split::sn::live::Live;
use dyne_split::sn::{self, Converted, Data, Distribution, LinearModel, Original, Places, Settings};

/// `n` computers in a row, each wired to the next; with a fifth, wired to the third too, of `memory` bytes.
fn row(n: usize, memory: u64) -> DeviceMapInput {
    let mut yaml = "version: 1\nnetworks:\n".to_string();
    (0..3).for_each(|k| yaml += &format!("  - id: w{k}\n    kind: wired\n    devices: [d{k}, d{}]\n", k + 1));
    if n > 4 {
        yaml += "  - id: w4\n    kind: wired\n    devices: [d2, d4]\n";
    }
    yaml += "devices:\n";
    (0..n).for_each(|k| yaml += &format!("  - id: d{k}\n    class: cpu\n{}", if k == 4 { format!("    memory_bytes: {memory}\n") } else { String::new() }));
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
    let devices = row(4, 0);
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
        // (the pair that was parted and is back has a reason of its own)
        assert!(common::decisions_as_interfaces(&plan) > 0);
        plan.decisions.clone_from(&c.plan.decisions);
        assert_eq!(plan, c.plan, "{name}");
        assert_eq!(plan.guarantees.task_metric.as_ref().unwrap().batch, (name == "trained").then_some(3));
    }
}

#[test]
fn a_lost_link_changes_the_neighbours_between_two_steps_and_nothing_else() {
    let devices = row(4, 0);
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
    assert_eq!(live.revise(&resource, &[(0, Some("d1".to_string()))]).unwrap_err().code.as_str(), "E_BAD_INPUT");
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
fn a_part_of_a_lost_device_goes_on_with_its_weights_on_a_free_one() {
    let devices = row(4, 0);
    let c = line(16, &devices, Settings::default());
    let last = c.plan.parts.iter().find(|p| p.device == "d3").unwrap().id;
    let mut live = Live::from_dir(&written("device", &c)).unwrap();
    live.set_state(start(16)).unwrap();
    live.step().unwrap();
    let mut undisturbed = live.clone();
    // a fifth device comes in, and the fourth is lost
    let joined = |memory: u64| -> Resource {
        let mut resource = devices.resource().unwrap();
        assert!(resource.refresh(&row(5, memory).map).unwrap());
        resource.set_alive("d3", false).unwrap();
        resource
    };
    let resource = joined(1 << 30);
    let to = |d: &str| Some(d.to_string());
    // a wrong or missing answer to the question who takes over leaves the model as it was: nobody, a device that is not
    // there, a part that is not there, the lost device itself, one that has a part, a stop of a part that can run
    for moves in [vec![], vec![(last, to("d9"))], vec![(7, to("d4"))], vec![(last, to("d3"))], vec![(last, to("d2"))], vec![(last, to("d4")), (0, None)]] {
        assert_eq!(live.revise(&resource, &moves).unwrap_err().code.as_str(), "E_BAD_INPUT", "{moves:?}");
        assert_eq!(live.plan(), &c.plan);
    }
    assert_eq!(live.revise(&joined(64), &[(last, to("d4"))]).unwrap_err().code.as_str(), "E_INFEASIBLE_MEMORY");
    let revised = live.revise(&resource, &[(last, to("d4"))]).unwrap().unwrap();
    assert_eq!(revised.moved, [(last, "d3".to_string(), "d4".to_string())]);
    assert_eq!((revised.joined.len(), revised.parted.len(), revised.degraded.len(), revised.stopped.len()), (0, 0, 0, 0));
    let plan = live.plan();
    assert_eq!(plan.parts[last].device, "d4");
    assert!(plan.interfaces.iter().all(|i| !i.link.contains(&"d3".to_string())) && plan.global.as_ref().unwrap().device != "d3");
    let sent = |id: &str| plan.traffic.networks.iter().find(|(n, _)| n == id).map(|(_, r)| r.interface.is_zero());
    assert_eq!((sent("w2"), sent("w4")), (Some(true), Some(false)));
    assert_eq!(weights(live.converted()), weights(&c));
    // every neighbour is still there, so it gives the bits it would have given
    for _ in 0..3 {
        live.step().unwrap();
        undisturbed.step().unwrap();
    }
    assert_eq!(bits(live.state().unwrap()), bits(undisturbed.state().unwrap()));
}

#[test]
fn a_part_without_a_device_stops_and_goes_on_when_it_is_back() {
    let devices = row(4, 0);
    let c = line(16, &devices, Settings::default());
    let last = c.plan.parts.iter().find(|p| p.device == "d3").unwrap().id;
    let mut live = Live::from_dir(&written("stopped", &c)).unwrap();
    live.set_state(start(16)).unwrap();
    live.step().unwrap();
    let before = live.state().unwrap().to_vec();
    let mut resource = devices.resource().unwrap();
    resource.set_alive("d3", false).unwrap();
    let revised = live.revise(&resource, &[(last, None)]).unwrap().unwrap();
    assert_eq!((revised.stopped.clone(), revised.degraded.clone(), revised.parted.len()), (vec![last], vec![last], 1));
    assert!(revised.warnings.iter().any(|w| w.code.as_str() == "W_DEGRADED" && w.to_json().contains("stopped_parts")));
    // the neighbours are those a decision from the start gives for these devices, and nothing is sent to or from it
    let fresh = sn::neighbors::decide(&c.graph, &c.model.part_of_place, &c.device_of_part, &resource).unwrap();
    assert_eq!(live.converted().decided, fresh);
    assert!(live.plan().interfaces.iter().all(|i| i.a != last && i.b != last));
    let mut lost_nothing = Live::from_dir(&written("whole", &c)).unwrap();
    lost_nothing.set_state(before.clone()).unwrap();
    let whole = lost_nothing.step().unwrap().outputs;
    let of_last: Vec<bool> = c.model.part_of_place.iter().map(|&p| p == last).collect();
    let single = live.run_single(&before).unwrap();
    let out = live.step().unwrap();
    assert_eq!(bits(&out.outputs), bits(&single));
    let after = live.state().unwrap().to_vec();
    for i in 0..16 {
        // its places give no output and keep their last values; the others read those values, which are still the
        // right ones in the first step, so they give the bits of the model that lost nothing
        assert!(of_last[i] || after[i].to_bits() == whole[i].to_bits(), "{i}");
        assert_eq!(out.outputs[i].is_nan(), of_last[i], "{i}");
        assert!(!of_last[i] || after[i].to_bits() == before[i].to_bits(), "{i}");
        assert!(after[i].is_finite());
    }
    assert_ne!(bits(&after), bits(&before));
    // from the same state the same bits, as often as it is asked for
    for _ in 0..2 {
        live.set_state(before.clone()).unwrap();
        live.step().unwrap();
        assert_eq!(bits(live.state().unwrap()), bits(&after));
    }
    // in the second step the last values are old ones
    live.step().unwrap();
    lost_nothing.step().unwrap();
    let edge = (0..16).filter(|&i| !of_last[i] && live.state().unwrap()[i].to_bits() != lost_nothing.state().unwrap()[i].to_bits()).collect::<Vec<_>>();
    assert!(!edge.is_empty() && edge.iter().all(|&i| c.graph.adj[i].iter().any(|&j| of_last[j])), "{edge:?}");
    live.set_state(after.clone()).unwrap();
    // a use with an input: what it says of the stopped part's places is not known to anyone
    let mut told = after.clone();
    (0..16).filter(|&i| of_last[i]).for_each(|i| told[i] = 100.0);
    assert_eq!(bits(&live.run(&told).unwrap().outputs), bits(&live.run(&after).unwrap().outputs));
    assert_eq!(bits(&live.run_single(&told).unwrap()), bits(&live.run(&after).unwrap().outputs));
    // another change while it is stopped: it need not be named again; then its device is back
    resource.set_observed_strength("w0", Rational::ZERO).unwrap();
    assert_eq!(live.revise(&resource, &[]).unwrap().unwrap().stopped, [last]);
    resource.set_observed_strength("w0", Rational::ONE).unwrap();
    resource.set_alive("d3", true).unwrap();
    let back = live.revise(&resource, &[]).unwrap().unwrap();
    assert!(back.stopped.is_empty() && back.degraded.is_empty() && back.warnings.is_empty());
    let mut fresh = Live::from_dir(&written("stopped-again", &c)).unwrap();
    fresh.set_state(after).unwrap();
    fresh.step().unwrap();
    live.step().unwrap();
    assert_eq!(bits(live.state().unwrap()), bits(fresh.state().unwrap()));
}

#[test]
fn last_values_are_read_in_every_round_as_on_one_device() {
    let devices = row(4, 0);
    // two rounds of exchange per step: the coefficients are applied twice
    let mut c = line(16, &devices, Settings::default());
    c.model.rounds = 2;
    let mut again = devices.resource().unwrap();
    again.set_observed_strength("w0", Rational::new(1, 2).unwrap()).unwrap();
    assert!(c.redecide(&again).unwrap());
    let mut live = Live::from_dir(&written("rounds", &c)).unwrap();
    live.set_state(start(16)).unwrap();
    live.step().unwrap();
    let mut resource = again;
    resource.set_alive("d1", false).unwrap();
    let part = c.plan.parts.iter().find(|p| p.device == "d1").unwrap().id;
    assert_eq!(live.revise(&resource, &[(part, None)]).unwrap().unwrap().stopped, [part]);
    for _ in 0..3 {
        let single = live.run_single(live.state().unwrap()).unwrap();
        let out = live.step().unwrap();
        assert_eq!(bits(&out.outputs), bits(&single));
        assert_eq!(out.outputs.iter().filter(|v| v.is_nan()).count(), c.model.places_of(part).len());
        assert!(live.state().unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn a_part_whose_device_is_no_longer_listed_waits_for_it() {
    let devices = row(4, 0);
    let c = line(16, &devices, Settings::default());
    let last = c.plan.parts.iter().find(|p| p.device == "d3").unwrap().id;
    let mut live = Live::from_dir(&written("unlisted", &c)).unwrap();
    live.set_state(start(16)).unwrap();
    live.step().unwrap();
    // the device map without the fourth device, then with another change, then as it was
    let mut resource = devices.resource().unwrap();
    let whole = devices.map.clone();
    let fewer = DeviceMapInput::from_yaml(&devices.yaml.replace("  - id: w2\n    kind: wired\n    devices: [d2, d3]\n", "").replace("  - id: d3\n    class: cpu\n", "")).unwrap().map;
    assert!(resource.refresh(&fewer).unwrap());
    assert!(!resource.devices.iter().any(|d| d.id == "d3"));
    assert_eq!(live.revise(&resource, &[]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let revised = live.revise(&resource, &[(last, None)]).unwrap().unwrap();
    assert_eq!(revised.stopped, [last]);
    assert_eq!(live.plan().input.devices_sha256, resource.sha256());
    let single = live.run_single(live.state().unwrap()).unwrap();
    assert_eq!(bits(&live.step().unwrap().outputs), bits(&single));
    resource.set_observed_strength("w0", Rational::new(1, 2).unwrap()).unwrap();
    assert_eq!(live.revise(&resource, &[]).unwrap().unwrap().stopped, [last]);
    assert!(resource.refresh(&whole).unwrap());
    assert!(live.revise(&resource, &[]).unwrap().unwrap().stopped.is_empty());
    live.step().unwrap();
    assert!(live.state().unwrap().iter().all(|v| v.is_finite()));
}
