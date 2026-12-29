//! Self-healing, what is prepared at the split (issue #561): a fallback plan for the loss of every device, single
//! points of failure, and where states are saved.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::commands::{partition, partition_alone, Input, PartitionSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::ErrorCode;
use dyne_split::heal::{fallback_path, partition_with_fallbacks, resource_without, HealSettings, Recovery};

const HEAT: &str = "\
[problem]
kind = \"heat\"
grid = [18, 12]
spacing = 0.05
dt = 0.001
steps = 40

[coefficients]
alpha = 0.5
";

/// Three computers on one cable.
const THREE: &str = "\
networks:
  - {id: cable, kind: wired, devices: [a, b, c]}
devices:
  - {id: a, class: cpu}
  - {id: b, class: cpu}
  - {id: c, class: cpu}
";

/// `mid` joins two cables; without it `left` and the two on the right cannot reach each other.
const BRIDGE: &str = "\
networks:
  - {id: west, kind: wired, devices: [left, mid]}
  - {id: east, kind: wired, devices: [mid, right1, right2]}
devices:
  - {id: left, class: cpu}
  - {id: mid, class: cpu}
  - {id: right1, class: cpu, flops: 4000000000}
  - {id: right2, class: cpu, flops: 4000000000}
";

fn heat() -> Input {
    Input::Problem { file: dyne_split::problem_file::parse(HEAT).unwrap(), text: HEAT.to_string() }
}

fn devices(yaml: &str) -> DeviceMapInput {
    DeviceMapInput::from_yaml(yaml).unwrap()
}

#[test]
fn every_device_has_a_fallback_plan_equal_to_the_split_without_it() {
    let settings = PartitionSettings::default();
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &HealSettings::default()).unwrap();
    // two devices have a fallback plan each but none for a second loss
    let allow = HealSettings { allow_no_fallback: true, ..HealSettings::default() };
    // the plan itself is the ordinary one, with where its states are saved and the fallback plans named
    let plain = partition_alone(&heat(), &devices(THREE), &settings).unwrap();
    assert!(prepared.partitioned.plan.parts.iter().all(|p| p.checkpoint_on.len() == 1));
    let parts: Vec<_> = prepared.partitioned.plan.parts.iter().map(|p| p.without_saves()).collect();
    assert_eq!(parts, plain.plan.parts);
    assert_eq!(prepared.partitioned.plan.interfaces, plain.plan.interfaces);
    // a plan without self-healing has none of its keys
    let text = plain.plan.to_json();
    assert!(!text.contains("checkpoint") && !text.contains("saved_states") && !text.contains("suspended") && !text.contains("recovery") && text.contains("\"fallbacks\":[]"));
    let named: Vec<(String, String)> = ["a", "b", "c"].iter().map(|d| (d.to_string(), format!("fallback/without-{d}.json"))).collect();
    assert_eq!(prepared.partitioned.plan.fallbacks, named);
    assert!(prepared.single_points.is_empty());
    assert_eq!(prepared.recovery, Recovery::Rollback);
    for f in &prepared.fallbacks {
        let plan = &f.partitioned.plan;
        // an ordinary plan over the two that remain
        assert_eq!(plan.parts.len(), 2);
        assert!(plan.parts.iter().all(|p| p.device != f.failed_device));
        assert!(f.unreachable.is_empty());
        plan.verify(&f.partitioned.demand).unwrap();
        // the lost device stays in resource.yaml, as not alive
        let resource = resource_without(&devices(THREE), &f.failed_device, &plan.input.devices_sha256).unwrap().expect("the plan's resource.yaml");
        assert_eq!(resource.to_yaml().matches("alive: false").count(), 1);
        // the same parts and interfaces as a split of a device map that never had the device
        let rest: Vec<&str> = ["a", "b", "c"].into_iter().filter(|d| *d != f.failed_device).collect();
        let yaml = format!(
            "networks:\n  - {{id: cable, kind: wired, devices: [{}]}}\ndevices:\n  - {{id: {}, class: cpu}}\n  - {{id: {}, class: cpu}}\n",
            rest.join(", "),
            rest[0],
            rest[1]
        );
        let fresh = partition_with_fallbacks(&heat(), &devices(&yaml), &settings, &allow).unwrap().partitioned;
        assert_eq!(plan.parts, fresh.plan.parts, "without {}", f.failed_device);
        assert_eq!(plan.interfaces, fresh.plan.interfaces, "without {}", f.failed_device);
    }
    // the same input gives the same bytes
    let again = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &HealSettings::default()).unwrap();
    assert_eq!(prepared.fallback_files(), again.fallback_files());
    assert_eq!(prepared.partitioned.plan.to_json(), again.partitioned.plan.to_json());
}

/// The saved states a device holds, its own last one and those of others, are part of its part's memory (REQ-SP-5),
/// and the plan says what one save sends.
#[test]
fn the_plan_counts_the_saved_states() {
    let settings = PartitionSettings::default();
    let heal = HealSettings { checkpoint_interval: 7, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &heal).unwrap();
    let plain = partition(&heat(), &devices(THREE), &settings).unwrap().plan;
    let plan = &prepared.partitioned.plan;
    // a place's state is one number of 8 bytes; a keeps the copies of b and c, and b the one of a
    let state: Vec<u64> = plan.parts.iter().map(|p| p.units.iter().map(|&(a, b)| (b - a + 1) * 8).sum()).collect();
    let held = [state[0] + state[1] + state[2], state[1] + state[0], state[2]];
    let c = plan.checkpoint.as_ref().expect("figures of the saves");
    assert_eq!((c.interval_steps, c.bytes_per_checkpoint), (7, state.iter().sum::<u64>()));
    assert_eq!(c.held, ["a", "b", "c"].iter().map(|d| d.to_string()).zip(held).collect::<Vec<_>>());
    for ((p, q), h) in plan.parts.iter().zip(&plain.parts).zip(held) {
        assert_eq!((p.saved_states_bytes, p.memory_bytes), (h, q.memory_bytes + h), "{}", p.device);
    }
    // written and read back; the traffic's classes are what they were
    assert_eq!(&dyne_split::plan::PartitionPlan::from_json(&plan.to_json()).unwrap(), plan);
    assert_eq!(plan.traffic, plain.traffic);
    // the plan for the time after a loss has the figures of its own places
    for f in &prepared.fallbacks {
        let c = f.partitioned.plan.checkpoint.as_ref().unwrap();
        assert!(c.held.iter().all(|h| h.0 != f.failed_device) && c.bytes_per_checkpoint == 18 * 12 * 8, "{c:?}");
    }
    // saves that make up what is lost from the neighbours keep no state
    let made_up = HealSettings { recovery: Some(Recovery::Reconstruct), ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &made_up).unwrap();
    assert!(prepared.partitioned.plan.checkpoint.is_none() && prepared.partitioned.plan.parts.iter().all(|p| p.saved_states_bytes == 0));
}

#[test]
fn states_are_saved_on_the_nearest_devices_by_cost_then_id() {
    let settings = PartitionSettings::default();
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &HealSettings::default()).unwrap();
    let on: Vec<(String, Vec<String>)> = prepared.partitioned.plan.parts.iter().map(|p| p.device.clone()).zip(prepared.checkpoint_on.iter().cloned()).collect();
    // all three reach each other at the same cost: the smallest other id
    for (device, saved_on) in &on {
        let expect = if device == "a" { "b" } else { "a" };
        assert_eq!(saved_on, &vec![expect.to_string()], "part on {device}");
    }
    let two = HealSettings { replicas: 2, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &two).unwrap();
    assert!(prepared.checkpoint_on.iter().all(|c| c.len() == 2));
    // nothing is saved when nothing is restored
    let none = HealSettings { recovery: Some(Recovery::None), ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &none).unwrap();
    assert!(prepared.checkpoint_on.iter().all(|c| c.is_empty()));
    assert_eq!(prepared.fallbacks.len(), 3);
}

#[test]
fn a_device_without_a_fallback_plan_stops_the_split_or_is_recorded() {
    let settings = PartitionSettings::default();
    let one = devices("networks:\n  - {id: cable, kind: wired, devices: [only]}\ndevices:\n  - {id: only, class: cpu}\n");
    let e = partition_with_fallbacks(&heat(), &one, &settings, &HealSettings::default()).unwrap_err();
    assert_eq!(e.code, ErrorCode::NoFallback);
    assert!(e.to_json().contains("\"device\":\"only\""), "{}", e.to_json());
    let allow = HealSettings { allow_no_fallback: true, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &one, &settings, &allow).unwrap();
    assert!(prepared.fallbacks.is_empty() && prepared.partitioned.plan.fallbacks.is_empty());
    assert_eq!(prepared.single_points.len(), 1);
    assert_eq!(prepared.single_points[0].device, "only");
    let d = prepared.partitioned.plan.decisions.iter().find(|d| d.rule == "W_NO_FALLBACK").unwrap();
    assert!(d.evidence.contains(&("devices".to_string(), "only".to_string())));
}

#[test]
fn when_the_rest_falls_apart_the_fastest_group_goes_on() {
    let settings = PartitionSettings::default();
    // without the bridge, `left` alone (1e10 operations per second) is faster than the two on the right together
    // (8e9), so `left` goes on
    let none = HealSettings { recovery: Some(Recovery::None), ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(BRIDGE), &settings, &none).unwrap();
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "mid").unwrap();
    let used: Vec<&str> = f.partitioned.plan.parts.iter().map(|p| p.device.as_str()).collect();
    assert_eq!(used, ["left"]);
    assert_eq!(f.unreachable, ["right1", "right2"]);
    let d = f.partitioned.plan.decisions.iter().find(|d| d.rule == "REQ-HEAL-1").unwrap();
    assert!(d.evidence.contains(&("unused_devices".to_string(), "right1,right2".to_string())));
    // the devices left out are alive in the fallback plan's resource.yaml: only the lost one is not
    let resource = resource_without(&devices(BRIDGE), "mid", &f.partitioned.plan.input.devices_sha256).unwrap().unwrap();
    assert_eq!(resource.to_yaml().matches("alive: false").count(), 1);
    // losing an end leaves one group: nothing is left out
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "left").unwrap();
    assert!(f.unreachable.is_empty());
    assert_eq!(f.partitioned.plan.parts.len(), 3);
}

#[test]
fn going_back_needs_a_save_inside_the_group_that_goes_on() {
    let settings = PartitionSettings::default();
    let rollback = HealSettings { allow_no_fallback: true, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(BRIDGE), &settings, &rollback).unwrap();
    // mid's state is saved on one device it reaches directly; the plan without mid runs on `left` alone, so it
    // is valid exactly when that device is `left`
    let p = prepared.partitioned.plan.parts.iter().position(|p| p.device == "mid").unwrap();
    let saved_on_left = prepared.checkpoint_on[p] == ["left"];
    assert_eq!(prepared.fallbacks.iter().any(|f| f.failed_device == "mid"), saved_on_left);
    assert_eq!(prepared.single_points.iter().any(|s| s.device == "mid"), !saved_on_left);
    // with a save on every neighbour there is always one inside
    let three = HealSettings { replicas: 3, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(BRIDGE), &settings, &three).unwrap();
    assert_eq!(prepared.fallbacks.len(), 4);
}

#[test]
fn the_fallback_plans_are_written_with_the_plan() {
    let dir = std::env::temp_dir().join(format!("dyne-heal-{}-write", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &PartitionSettings::default(), &HealSettings::default()).unwrap();
    prepared.write(&out, &heat(), &devices(THREE)).unwrap();
    let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
    assert!(plan.contains("\"fallbacks\":[{\"failed_device\":\"a\",\"plan\":\"fallback/without-a.json\"}"), "{plan}");
    for f in &prepared.fallbacks {
        let text = std::fs::read_to_string(out.join(&f.path)).unwrap();
        let read = dyne_split::plan::PartitionPlan::from_json(&text).unwrap();
        assert_eq!(read, f.partitioned.plan);
        // no copy of resource.yaml: device.yaml and the plan's hash give it again, and another map does not
        assert!(!out.join(f.path.replace(".json", ".resource.yaml")).exists());
        let hash = &read.input.devices_sha256;
        assert!(resource_without(&devices(THREE), &f.failed_device, hash).unwrap().is_some());
        assert!(resource_without(&devices(BRIDGE), "mid", hash).unwrap().is_none());
    }
    assert_eq!(fallback_path("room a/1"), "fallback/without-room%20a%2f1.json");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_plan_file_carries_what_was_prepared() {
    let settings = PartitionSettings::default();
    let one = devices("networks:\n  - {id: cable, kind: wired, devices: [x, y]}\ndevices:\n  - {id: x, class: cpu}\n  - {id: y, class: mcu, memory_bytes: 256}\n");
    // y alone cannot hold the problem, so x has no fallback plan
    let heal = HealSettings { allow_no_fallback: true, recovery: Some(Recovery::Reconstruct), ..HealSettings::default() };
    let mut settings_auto = settings.clone();
    settings_auto.matcher.parts = dyne_split::matching::Parts::Auto;
    let prepared = partition_with_fallbacks(&heat(), &one, &settings_auto, &heal).unwrap();
    let plan = &prepared.partitioned.plan;
    assert_eq!(prepared.single_points.len(), 1);
    assert_eq!(prepared.single_points[0].device, "x");
    assert_eq!(plan.single_points.len(), 1);
    assert_eq!(plan.guarantees.recovery.as_deref(), Some("approximate"));
    let text = plan.to_json();
    assert!(text.contains("\"guarantees\":{") && text.contains("\"recovery\":\"approximate\""), "{text}");
    assert!(text.contains("{\"failed_device\":\"x\",\"plan\":null,\"reason\":"), "{text}");
    assert!(text.contains("{\"failed_device\":\"y\",\"plan\":\"fallback/without-y.json\"}"), "{text}");
    let read = dyne_split::plan::PartitionPlan::from_json(&text).unwrap();
    assert_eq!(&read, plan);
    assert_eq!(read.to_json(), text);
    // going back to saves: the devices that hold them are in the parts
    let rollback = HealSettings { allow_no_fallback: true, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&heat(), &devices(THREE), &settings, &rollback).unwrap();
    let text = prepared.partitioned.plan.to_json();
    assert!(text.contains("\"checkpoint_on\":[\"b\"]") && text.contains("\"checkpoint_on\":[\"a\"]"), "{text}");
    assert!(!text.contains("recovery"));
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&text).unwrap(), prepared.partitioned.plan);
}

/// The states that are saved need room: the error says that they are the reason, how much they take and what changes
/// it.
#[test]
fn a_memory_too_small_for_the_saves_is_explained() {
    // the problem fits on two devices with a little more than half of its state each, a second copy does not
    let yaml = |bytes: u64| format!("networks:\n  - {{id: cable, kind: wired, devices: [x, y]}}\ndevices:\n  - {{id: x, class: cpu, memory_bytes: {bytes}}}\n  - {{id: y, class: cpu, memory_bytes: {bytes}}}\n");
    let settings = PartitionSettings::default();
    let allow = HealSettings { allow_no_fallback: true, ..HealSettings::default() };
    let small = devices(&yaml(2600));
    let e = partition_with_fallbacks(&heat(), &small, &settings, &allow).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_MEMORY", "{}", e.to_json());
    for word in ["saved states", "--replicas", "--recovery", "memory_share", "device x"] {
        assert!(e.message.contains(word), "{word}: {}", e.message);
    }
    assert!(e.details.to_json().contains("\"saved_states_bytes\":"), "{}", e.to_json());
    // the advice holds
    let without = HealSettings { recovery: Some(Recovery::None), ..allow };
    assert!(partition_with_fallbacks(&heat(), &small, &settings, &without).is_ok());
}

/// The fallback plans that are handed over as they are made, with the first split's tables given back before, are byte for
/// byte the ones that are kept, single points of failure and saves included.
#[test]
fn fallback_plans_handed_over_are_the_ones_that_are_kept() {
    // six devices, one of them too small to matter, and one that alone joins two networks
    let yaml = "networks:\n  - {id: left, kind: wired, devices: [a, b, m]}\n  - {id: right, kind: wired, devices: [m, x, y, z]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu, flops: 2e9}\n  - {id: m, class: cpu}\n  - {id: x, class: cpu}\n  - {id: y, class: cpu, flops: 3e9}\n  - {id: z, class: mcu}\n";
    let map = devices(yaml);
    let input = heat();
    for (mode, recovery) in [("exact", Recovery::Rollback), ("exact", Recovery::None), ("realtime", Recovery::Reconstruct)] {
        for parts in [dyne_split::matching::Parts::All, dyne_split::matching::Parts::Auto] {
            let mut settings = PartitionSettings { mode: mode.to_string(), ..PartitionSettings::default() };
            settings.matcher.parts = parts;
            settings.matcher.latency_factor = 1;
            let heal = HealSettings { recovery: Some(recovery), allow_no_fallback: true, ..HealSettings::default() };
            let kept = partition_with_fallbacks(&input, &map, &settings, &heal);
            let mut files = Vec::new();
            let mut take = |name, bytes| { files.push((name, bytes)); Ok(()) };
            let handed_over = dyne_split::heal::partition_with_fallback_files(&input, &map, &settings, &heal, dyne_split::heal::Files { take: &mut take, without_demand: true });
            match (kept, handed_over) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a.partitioned.plan.to_json(), b.plan.to_json());
                    assert!(b.demand.units.is_empty() && !a.partitioned.demand.units.is_empty());
                    let mut all: Vec<(String, Vec<u8>)> = a.fallback_files().into_iter().map(|(name, text)| (name, text.into_bytes())).chain(a.fallback_modules()).collect();
                    all.sort();
                    // (the parts' descriptions of the plan itself come too, where they are not kept)
                    let own = |f: &(String, Vec<u8>)| a.partitioned.artifacts.iter().any(|x| x.0 == f.0 && x.1.as_bytes() == f.1);
                    assert_eq!(files.iter().filter(|f| own(f)).count() + b.artifacts.len(), a.partitioned.artifacts.len());
                    files.retain(|f| !own(f));
                    files.sort();
                    assert_eq!(all, files);
                    assert!(a.fallbacks.len() + a.single_points.len() == 6);
                }
                (a, b) => assert_eq!(a.err().map(|e| e.to_json()), b.err().map(|e| e.to_json()), "{mode}"),
            }
        }
    }
}

/// A copy of the global component needs a component, and a second device that can hold it.
#[test]
fn a_replica_needs_a_global_component() {
    let heal = HealSettings { global_replica: true, ..HealSettings::default() };
    let e = partition_with_fallbacks(&heat(), &devices(THREE), &PartitionSettings::default(), &heal).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("global_replica"), "{}", e.to_json());
}

/// Where the parts of a converted model go after a loss: to a device without a part that has the memory and a way to
/// the neighbours; every part that can have one gets one, and the others wait.
#[test]
fn a_part_that_moves_as_it_is_goes_to_a_free_device_that_can_take_it() {
    use dyne_split::heal::moves_of_parts;
    // three strips on a, b and c; two free devices: `small` has little memory, `big` a slower way
    let map = |more: &str| {
        // (`apart`: no way between the two free devices but over a, b and c)
        let (room, link) = more.strip_suffix(" apart").map_or((more, "  - {id: link, kind: wired, bandwidth_bps: 1000, devices: [big, small]}\n"), |room| (room, ""));
        devices(&format!(
            "networks:\n{link}  - {{id: cable, kind: wired, bandwidth_bps: 1000000000, devices: [a, b, c, small]}}\n  - {{id: slow, kind: wired, bandwidth_bps: 1000000, devices: [a, b, c, big]}}\n  - {{id: island, kind: wired, devices: [far]}}\ndevices:\n  - {{id: a, class: cpu}}\n  - {{id: b, class: cpu}}\n  - {{id: c, class: cpu}}\n  - {{id: big, class: cpu}}\n  - {{id: far, class: cpu}}\n  - {{id: single, class: cpu, numeric: f32}}\n  - {{id: small, class: cpu, memory_bytes: {room}}}\n"
        ))
    };
    let mut plan = partition(&heat(), &devices(THREE), &PartitionSettings::default()).unwrap().plan;
    // (memory set by hand, so that parts 0 and 2 fit `small` and part 1 does not)
    for (p, m) in plan.parts.iter_mut().zip([500, 5000, 500]) {
        p.memory_bytes = m;
    }
    let home: Vec<Option<String>> = plan.parts.iter().map(|p| Some(p.device.clone())).collect();
    let after = |room: &str, lost: &[&str], placed: &[Option<String>]| {
        let mut r = map(room).resource().unwrap();
        for d in lost {
            r.set_alive(d, false).unwrap();
        }
        moves_of_parts(&plan, placed, &r, (9, 10)).into_iter().map(|(p, d)| (p, d.unwrap_or("waits".to_string()))).collect::<Vec<_>>()
    };
    let expect = |list: &[(usize, &str)]| list.iter().map(|&(p, d)| (p, d.to_string())).collect::<Vec<_>>();
    assert_eq!(after("1000", &[], &home), []);
    // the fast way first; what does not fit goes over the slow one
    assert_eq!(after("1000", &["a"], &home), expect(&[(0, "small")]));
    assert_eq!(after("1000", &["b"], &home), expect(&[(1, "big")]));
    assert_eq!(after("1000", &["a", "b"], &home), expect(&[(0, "small"), (1, "big")]));
    // 90 % of 555 bytes are less than 500
    assert_eq!(after("555", &["a"], &home), expect(&[(0, "big")]));
    // three parts and two devices: the last waits; and part 0 leaves `big` to part 1, which fits nowhere else
    assert_eq!(after("1000", &["a", "b", "c"], &home), expect(&[(0, "small"), (1, "big"), (2, "waits")]));
    // without a way between them, the two cannot hold parts that exchange values
    assert_eq!(after("1000 apart", &["a", "b", "c"], &home), expect(&[(0, "big"), (1, "waits"), (2, "waits")]));
    assert_eq!(after("1000", &["a", "b", "small"], &home), expect(&[(0, "big"), (1, "waits")]));
    // a waiting part takes a device that came back
    let waiting = [Some("small".to_string()), None, Some("c".to_string())];
    assert_eq!(after("1000", &["big", "a"], &waiting), expect(&[(1, "b")]));
}
